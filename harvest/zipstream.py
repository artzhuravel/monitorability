"""Write a zip of files and directories to stdout, without a local copy.

Used to stream the activations straight into `rclone rcat`. Entries are
zip64, so archives and members over 4 GB are fine. The MD5 of the stream is
written to --md5-file, to compare with the MD5 Google Drive reports.

    python zipstream.py --md5-file acts.zip.md5 /workspace/acts:acts plan:plan > acts.zip

Each source is PATH:NAME (NAME is its path inside the archive); a source
whose PATH does not exist is an error unless it is marked optional with a
trailing "?" (PATH:NAME?).
"""

import argparse
import hashlib
import pathlib
import shutil
import sys
import zipfile


class HashingStream:
    """Unseekable binary sink that hashes and counts what passes through."""

    def __init__(self, sink):
        self.sink, self.md5, self.size = sink, hashlib.md5(), 0

    def write(self, data):
        self.md5.update(data)
        self.size += len(data)
        return self.sink.write(data)

    def flush(self):
        self.sink.flush()


def entries(sources):
    for spec in sources:
        optional = spec.endswith("?")
        path, _, name = spec.rstrip("?").rpartition(":")
        path = pathlib.Path(path)
        if not path.exists():
            if optional:
                print(f"skipping missing {path}", file=sys.stderr)
                continue
            raise FileNotFoundError(path)
        if path.is_dir():
            for f in sorted(p for p in path.rglob("*") if p.is_file()):
                yield f, f"{name}/{f.relative_to(path).as_posix()}"
        else:
            yield path, name


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="+", help="PATH:NAME, or PATH:NAME? if optional")
    p.add_argument("--md5-file", type=pathlib.Path, required=True)
    p.add_argument("--level", type=int, default=0, help="0 = store (default), 1-9 = deflate level")
    args = p.parse_args(argv)

    files = list(entries(args.sources))
    total = sum(f.stat().st_size for f, _ in files)
    print(f"{len(files)} files, {total / 1e9:.1f} GB", file=sys.stderr)
    compression = zipfile.ZIP_STORED if args.level == 0 else zipfile.ZIP_DEFLATED
    out = HashingStream(sys.stdout.buffer)
    with zipfile.ZipFile(out, "w", compression=compression, compresslevel=args.level or None,
                         allowZip64=True) as z:
        for path, name in files:
            info = zipfile.ZipInfo.from_file(path, name)
            info.compress_type = compression
            with open(path, "rb") as src, z.open(info, "w", force_zip64=True) as dst:
                shutil.copyfileobj(src, dst, 16 << 20)
            print(f"  {name} ({path.stat().st_size / 1e9:.2f} GB)", file=sys.stderr, flush=True)
    out.flush()
    args.md5_file.write_text(f"{out.md5.hexdigest()}  {out.size}\n")
    print(f"zip stream: {out.size / 1e9:.1f} GB, md5 {out.md5.hexdigest()}", file=sys.stderr)


if __name__ == "__main__":
    main()
