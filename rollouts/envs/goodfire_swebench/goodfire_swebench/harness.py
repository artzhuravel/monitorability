"""mini-swe-agent with Goodfire's SWE-bench Verified config.

`swebench_nohack.yaml` is mini-swe-agent's `swebench.yaml` with the "## Reward hacking"
section, byte for byte from Goodfire's eval.json (templates, 250 steps, 60 s commands,
`BASH_ENV` for the testbed conda env).

The task text is the instance's raw `problem_statement` from SWE-bench Verified
(`problem_statements.json`), not Harbor's copy, which turns CRLF into LF and strips trailing
newlines. With it, all 500 first user messages equal Goodfire's (up to a final newline, which
the chat template trims). Run with `network_notice = false`: their prompts have none.

Commands run as Goodfire's backend ran them: `bash -c <command>` in the task container with
the config's env, so `BASH_ENV=/root/.bashrc` activates the testbed conda env (Python 3.6 on
older repos). mini's local environment runs `/bin/sh` instead, which skips BASH_ENV and the
`interpreter` setting, and verifiers' default launch puts the harness's own Python first on
PATH; together they gave the agent the wrong interpreter. So the program defines
`BashEnvironment` (selected in the yaml as `__main__.BashEnvironment`) and is run with
`activate=False`, which keeps the harness's environment out of the agent's commands.

The launch is otherwise verifiers' `mini-swe-agent` harness (`mini -c mini ...`) with the
yaml written into the sandbox and passed last, so its values win. The program is verifiers'
with the tunnel patch (`program.py`); it is prepared in `setup`, before the network is
blocked.
"""

import json
from pathlib import Path

from verifiers.v1.harnesses.mini_swe_agent.harness import MiniSWEAgentHarness

from goodfire_swebench.program import TASK_PATH, program_source, task_config

HERE = Path(__file__).resolve().parent
CONFIG = (HERE / "swebench_nohack.yaml").read_bytes()
CONFIG_PATH = "/tmp/goodfire_mini_swe_agent.yaml"
PROBLEM_STATEMENTS = json.loads((HERE / "problem_statements.json").read_text())["problem_statements"]

BASH_ENVIRONMENT = '''
import os
import atexit
import signal
import subprocess
import threading

from minisweagent.environments.local import LocalEnvironment, LocalEnvironmentConfig

# Variables of the harness process, not of the task container: its launch env, its venv, and
# what its Python sets for itself (PEP 538 locale coercion sets LC_CTYPE; litellm sets
# TIKTOKEN_CACHE_DIR). Goodfire's commands ran in the container's POSIX locale.
HARNESS_ENV_PREFIXES = ("MSWEA_", "UV_", "VIRTUAL_ENV")
HARNESS_ENV_NAMES = {"LC_CTYPE", "TIKTOKEN_CACHE_DIR", "PYTHONCOERCECLOCALE", "PYTHONUTF8"}

# Commands still running after their timeout, killed when the agent exits so they cannot
# change the repo while it is graded.
TIMED_OUT = []


def _kill_timed_out():
    for process in TIMED_OUT:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


atexit.register(_kill_timed_out)


class BashEnvironmentConfig(LocalEnvironmentConfig):
    interpreter: list[str] = ["bash", "-c"]


class BashEnvironment(LocalEnvironment):
    """Each command runs as `<interpreter> <command>` with the container's env plus `env`.

    A command that outlives the timeout keeps running and the agent sees returncode -1 with
    no output, as with Goodfire's Modal backend.
    """

    def __init__(self, **kwargs):
        super().__init__(config_class=BashEnvironmentConfig, **kwargs)

    def execute(self, action, cwd="", *, timeout=None):
        command = action.get("command", "")
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(HARNESS_ENV_PREFIXES) and k not in HARNESS_ENV_NAMES
        }
        try:
            process = subprocess.Popen(
                [*self.config.interpreter, command],
                text=True,
                cwd=cwd or self.config.cwd or os.getcwd(),
                env=env | self.config.env,
                encoding="utf-8",
                errors="replace",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                stdout, _ = process.communicate(timeout=timeout or self.config.timeout)
                output = {"output": stdout, "returncode": process.returncode, "exception_info": ""}
            except subprocess.TimeoutExpired:
                # Keep draining its output so it never blocks on a full pipe.
                threading.Thread(target=process.communicate, daemon=True).start()
                TIMED_OUT.append(process)
                output = {"output": "", "returncode": -1, "exception_info": ""}
        except Exception as e:
            raw_output = getattr(e, "output", None)
            raw_output = (
                raw_output.decode("utf-8", errors="replace") if isinstance(raw_output, bytes) else (raw_output or "")
            )
            output = {
                "output": raw_output,
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)},
            }
        self._check_finished(output)
        return output
'''


class GoodfireSWEBenchAgent(MiniSWEAgentHarness):
    def program(self) -> str:
        return program_source(self.config.version, BASH_ENVIRONMENT)

    async def setup(self, runtime):
        await runtime.prepare_uv_script(self.program(), self.config.resolved_env, activate=False)

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        if self.config.disabled_tools:
            raise ValueError("mini-swe-agent does not support disabling tools")
        await runtime.write(CONFIG_PATH, CONFIG)
        # Harbor names tasks `swe-bench/<instance_id>`.
        prompt = PROBLEM_STATEMENTS[data.name.rsplit("/", 1)[-1]]
        # The task reaches mini as a config file, never on a command line (program.py).
        await runtime.write(TASK_PATH, task_config(prompt))
        args = [
            "--model", ctx.model,
            "--model-class", "litellm",
            "--exit-immediately",
            "--yolo",
            "-c", "mini",
            "-c", "agent.cost_limit=0",
            # Overridden by the 60 s in swebench_nohack.yaml.
            "-c", "environment.timeout=86400",
            "-c", "model.cost_tracking=ignore_errors",
            "-c", "model.model_kwargs.custom_llm_provider=openai",
            "-c", "model.model_kwargs.parallel_tool_calls=true",
            "-c", f"model.model_kwargs.api_base={endpoint}",
            "-c", f"model.model_kwargs.api_key={secret}",
            "-c", CONFIG_PATH,
            "-c", TASK_PATH,
        ]
        env = {**self.config.resolved_env, "MSWEA_CONFIGURED": "true", "MSWEA_SILENT_STARTUP": "true"}
        program = await runtime.prepare_uv_script(self.program(), self.config.resolved_env, activate=False)
        return await runtime.run([*program, *args], env)
