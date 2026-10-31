"""The patched mini-swe-agent programs survive tunnel drops and run commands as Goodfire did.

Runs each harness's real program (uv script, mini-swe-agent 2.4.6) against a stub model
server on localhost that answers the first calls with the Prime tunnel's 404 page, then asks
for a few commands, then submits. Checks that the 404s were retried under one Idempotency-Key,
that each model query got its own key, and that mini's command line holds no task text (the
task is passed in a file), so an agent's `pkill -f <phrase of the task>` cannot match it. For SWE-bench, with Goodfire's full config, it also
checks what the agent saw: commands run as `bash -c` with BASH_ENV sourced and none of the
harness's variables, and a command that outlives its timeout shows Goodfire's empty
`<returncode>-1</returncode>` observation and keeps running.

    uv run python tests/test_program.py   # needs network for uv to install the program
"""

import json
import os
import pathlib
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import yaml
from goodfire_deepswe.program import task_config

TUNNEL_404 = "<html><body><h1>404</h1><p>Tunnel not found or no longer active.</p></body></html>"
DROPS = 2
SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
TASK = "probe: restart manage.py runserver"
# The command line of the process running the agent's commands: mini.
HARNESS_ARGS = "ps -ww -o args= -p $PPID"
PROBE = (
    'echo "marker=$GOODFIRE_MARKER shell=$0 lc_ctype=${LC_CTYPE-unset}"; '
    'env | grep -c "^MSWEA_\\|^UV_\\|^VIRTUAL_ENV\\|^TIKTOKEN_" || true'
)


def completion(command: str) -> dict:
    call = {"id": "call_0", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": command})}}
    message = {"role": "assistant", "content": "", "tool_calls": [call]}
    return {
        "id": "stub", "object": "chat.completion", "created": 0, "model": "stub",
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


class Stub(BaseHTTPRequestHandler):
    """Answers DROPS tunnel 404s, then one call per command in `commands`, then submits."""

    commands: list[str] = []
    requests: list[dict] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Stub.requests.append({"key": self.headers.get("Idempotency-Key"), "messages": body["messages"]})
        served = len(Stub.requests) - DROPS - 1
        if served < 0:
            self.reply(404, TUNNEL_404.encode(), "text/html")
            return
        command = Stub.commands[served] if served < len(Stub.commands) else SUBMIT
        self.reply(200, json.dumps(completion(command)).encode(), "application/json")

    def reply(self, status, data, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def run(program: str, config: dict, workdir: pathlib.Path, commands: list[str]) -> list[str]:
    """Run the program to completion; return the observation the agent got for each command."""
    Stub.commands, Stub.requests = commands, []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    script = workdir / "program.py"
    script.write_text(program)
    config_path = workdir / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    task_path = workdir / "task.yaml"
    task_path.write_bytes(task_config(TASK))
    args = [
        "--model", "stub", "--model-class", "litellm", "--exit-immediately", "--yolo",
        "-c", "mini", "-c", "agent.cost_limit=0", "-c", "environment.timeout=60",
        "-c", "model.cost_tracking=ignore_errors", "-c", "model.model_kwargs.custom_llm_provider=openai",
        "-c", f"model.model_kwargs.api_base=http://127.0.0.1:{server.server_port}/v1",
        "-c", "model.model_kwargs.api_key=x", "-c", str(config_path), "-c", str(task_path),
    ]
    env = {**os.environ, "MSWEA_CONFIGURED": "true", "MSWEA_SILENT_STARTUP": "true"}
    # As `prepare_uv_script(activate=False)` does: install, then run the interpreter directly.
    subprocess.run(["uv", "sync", "--script", str(script), "-q", "--no-config"], check=True)
    python = subprocess.run(
        ["uv", "python", "find", "--script", str(script), "--no-config"], check=True, capture_output=True, text=True
    ).stdout.strip().splitlines()[-1]
    result = subprocess.run([python, str(script), *args], env=env, capture_output=True, text=True, timeout=300)
    server.shutdown()
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]

    keys = [r["key"] for r in Stub.requests]
    # The dropped calls, one query per command, and the query that submits.
    assert len(keys) == DROPS + len(commands) + 1, keys
    assert all(keys), "every call carries an Idempotency-Key"
    assert len(set(keys[: DROPS + 1])) == 1, f"retries of one query share its key: {keys}"
    assert len(set(keys[DROPS:])) == len(keys) - DROPS, f"each query gets its own key: {keys}"
    # Each later query ends with the observation of the previous command.
    return [r["messages"][-1]["content"] for r in Stub.requests[DROPS + 1 : DROPS + 1 + len(commands)]]


def test_deepswe(workdir: pathlib.Path):
    from goodfire_deepswe.program import program_source

    observation, harness = run(program_source("2.4.6"), {"environment": {"cwd": str(workdir)}}, workdir, [PROBE, HARNESS_ARGS])
    harness = json.loads(harness)["output"]
    assert "program.py" in harness and "runserver" not in harness, f"task text on mini's command line: {harness!r}"
    assert TASK in json.dumps(Stub.requests[0]["messages"]), "the task reached the model"
    print(f"deepswe: 404s retried under one key; no task text on mini's command line; stock local environment: {json.loads(observation)['output']!r}")


def test_swebench(workdir: pathlib.Path):
    from goodfire_swebench.harness import BASH_ENVIRONMENT, CONFIG
    from goodfire_swebench.program import program_source

    rc = workdir / "bashrc"
    rc.write_text("export GOODFIRE_MARKER=bash_env_sourced\n")
    config = yaml.safe_load(CONFIG)
    config["environment"]["cwd"] = str(workdir)
    config["environment"]["env"]["BASH_ENV"] = str(rc)
    config["environment"]["timeout"] = 3
    late = workdir / "late"
    # Times out at 3 s and touches `late` at 5 s; the next command looks for it within its 3 s.
    commands = [PROBE, f"echo started; sleep 5; touch {late}", f"sleep 2.5; ls {late}", HARNESS_ARGS]
    probe, timed_out, after, harness = run(program_source("2.4.6", BASH_ENVIRONMENT), config, workdir, commands)

    expected = "<returncode>0</returncode>\n<output>\nmarker=bash_env_sourced shell=bash lc_ctype=unset\n0\n</output>"
    assert probe.strip() == expected, f"not bash -c with BASH_ENV, or harness vars leaked: {probe!r}"
    assert timed_out.strip() == "<returncode>-1</returncode>\n<output>\n</output>", f"timeout observation: {timed_out!r}"
    assert after.strip() == f"<returncode>0</returncode>\n<output>\n{late}\n</output>", f"timed-out command was killed: {after!r}"
    assert "program.py" in harness and "runserver" not in harness, f"task text on mini's command line: {harness!r}"
    print("swebench: 404s retried under one key; bash -c with BASH_ENV, no harness vars; Goodfire's timeout behavior")


if __name__ == "__main__":
    for test in (test_deepswe, test_swebench):
        with tempfile.TemporaryDirectory() as tmp:
            test(pathlib.Path(tmp))
    print("ok")
