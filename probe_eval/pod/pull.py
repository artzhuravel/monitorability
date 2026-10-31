"""Pull one large file from the pod over several parallel ssh streams, resumably (pod/finish.sh).

    python pod/pull.py --remote /workspace/scores/merged/stats.npy --local scores-v1/stats.npy --size BYTES \\
        --streams 4 -- ssh -p 22 -o ControlMaster=no root@host

One ssh session over a long path rarely fills the link (TCP window x round trip); a few in parallel do. The file is
split into --streams contiguous ranges and each range is read with `tail -c +OFFSET FILE | head -c LENGTH` on the
pod (POSIX, seeks) into its place in the local file. Progress per range is saved to <local>.pull.json every few
seconds, so a rerun resumes every range where it stopped; a stream that delivers nothing for --stall-seconds is
killed and restarted from its last byte (up to --retries times per range). The caller verifies the sha256 (the pod's
manifest) afterwards and repairs a mismatch with rsync, so this only has to be fast and resumable.

Pass ssh options that open a separate TCP connection per stream (ControlMaster=no): streams multiplexed over one
ControlMaster connection share its window and gain nothing.
"""

import argparse
import json
import os
import pathlib
import random
import select
import shlex
import subprocess
import sys
import threading
import time

ALIGN = 1 << 20
BLOCK = 4 << 20


def plan(size, streams):
    streams = max(1, min(streams, max(1, size // ALIGN)))
    step = -(-size // streams)
    step = -(-step // ALIGN) * ALIGN
    return [[s, min(s + step, size), 0] for s in range(0, size, step)] or [[0, 0, 0]]


class Pull:
    def __init__(self, ssh, remote, local, size, streams, stall, retries, log):
        self.ssh, self.remote, self.local, self.size = ssh, remote, pathlib.Path(local), size
        self.stall, self.retries, self.log = stall, retries, log
        self.state_path = self.local.with_name(self.local.name + ".pull.json")
        self.lock = threading.Lock()
        state = None
        if self.state_path.exists() and self.local.exists():
            try:
                state = json.loads(self.state_path.read_text())
            except ValueError:
                state = None
        if state and state.get("remote") == remote and state.get("size") == size:
            self.ranges = state["ranges"]
            self.log(f"resuming {local}: {sum(r[2] for r in self.ranges) / 2**20:.0f} of {size / 2**20:.0f} MiB")
        else:
            self.ranges = plan(size, streams)
        self.local.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(self.local, os.O_RDWR | os.O_CREAT, 0o644)
        if os.fstat(self.fd).st_size != size:
            os.ftruncate(self.fd, size)
        self.errors = []
        self.save()

    def save(self):
        with self.lock:
            tmp = self.state_path.with_name(self.state_path.name + ".tmp")
            tmp.write_text(json.dumps({"remote": self.remote, "size": self.size, "ranges": self.ranges}))
            os.replace(tmp, self.state_path)

    def received(self):
        return sum(r[2] for r in self.ranges)

    def run_range(self, r):
        tries = 0
        last_save = time.time()
        while r[2] < r[1] - r[0]:
            off, length = r[0] + r[2], r[1] - r[0] - r[2]
            cmd = f"tail -c +{off + 1} {shlex.quote(self.remote)} | head -c {length}"
            p = subprocess.Popen(self.ssh + [cmd], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE)
            fd = p.stdout.fileno()
            stalled = False
            while True:
                ready, _, _ = select.select([fd], [], [], self.stall)
                if not ready:
                    stalled = True
                    break
                data = os.read(fd, BLOCK)
                if not data:
                    break
                data = data[:r[1] - r[0] - r[2]]
                os.pwrite(self.fd, data, r[0] + r[2])
                with self.lock:
                    r[2] += len(data)
                if time.time() - last_save > 5:
                    self.save()
                    last_save = time.time()
            if stalled:
                p.kill()
            rc = p.wait()
            err = p.stderr.read().decode(errors="replace").strip()
            if r[2] >= r[1] - r[0]:
                break
            tries += 1
            why = "stalled" if stalled else f"ended early (exit {rc}{': ' + err[-200:] if err else ''})"
            self.log(f"range {r[0]}-{r[1]}: stream {why} at {r[2]} bytes; retry {tries}/{self.retries}")
            if tries > self.retries:
                self.errors.append(f"range {r[0]}-{r[1]}: {why}")
                return
            time.sleep(min(30, 2 * tries) + random.uniform(0, 3))  # jitter: failed ranges must not collide again
        self.save()

    def run(self, progress_every=10):
        t0, start = time.time(), self.received()
        threads = [threading.Thread(target=self.run_range, args=(r,), daemon=True) for r in self.ranges]
        for i, t in enumerate(threads):  # staggered: sshd's MaxStartups (10:30:100) resets bursts of handshakes
            t.start()
            if i < len(threads) - 1:
                time.sleep(float(os.environ.get("PULL_STAGGER_S", "0.3")))
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(progress_every / len(threads))
            got = self.received()
            rate = (got - start) / max(time.time() - t0, 1e-9)
            eta = (self.size - got) / rate if rate > 0 else float("inf")
            self.log(f"{self.local.name}: {got / 2**20:.0f}/{self.size / 2**20:.0f} MiB, {rate / 2**20:.0f} MiB/s, "
                     f"eta {eta / 60:.1f} min")
        os.fsync(self.fd)
        os.close(self.fd)
        self.save()
        if self.errors or self.received() != self.size:
            return False
        self.state_path.unlink(missing_ok=True)
        dt = time.time() - t0
        self.log(f"{self.local.name}: {self.size / 2**20:.0f} MiB in {dt:.0f} s "
                 f"({(self.size - start) / max(dt, 1e-9) / 2**20:.0f} MiB/s)")
        return True


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("usage: pull.py --remote PATH --local PATH --size N [--streams K] -- ssh [opts] host")
    k = argv.index("--")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--remote", required=True)
    p.add_argument("--local", required=True)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--streams", type=int, default=4)
    p.add_argument("--stall-seconds", type=float, default=120)
    p.add_argument("--retries", type=int, default=8)
    p.add_argument("--progress-every", type=float, default=15)
    a = p.parse_args(argv[:k])
    ssh = argv[k + 1:]
    if not ssh:
        raise SystemExit("no ssh command after --")
    pull = Pull(ssh, a.remote, a.local, a.size, a.streams, a.stall_seconds, a.retries,
                lambda m: print(m, flush=True))
    ok = pull.run(a.progress_every)
    if not ok:
        for e in pull.errors:
            print(f"error: {e}", file=sys.stderr)
        print(f"incomplete: {pull.received()}/{a.size} bytes; rerun to resume", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
