"""The mini-swe-agent program run in the sandbox: verifiers' own, made to survive tunnel drops.

The harness reaches the model through a Prime tunnel. While a tunnel reconnects, its edge
answers 404 "Tunnel not found or no longer active", and mini aborts on any 404 (litellm's
NotFoundError is in `LitellmModel.abort_exceptions`), so a seconds-long drop used to end the
rollout. The patch retries that 404 like a connection error, with mini's usual backoff, and
sends one Idempotency-Key per model query across those retries, so the interception server
joins or replays the original turn instead of generating a second one. Nothing changes
unless a call fails.

Built from verifiers' `PROGRAM_SOURCE`, which keeps the image's mini-swe-agent and litellm
pins. Kept identical in goodfire_deepswe and goodfire_swebench (Hub envs cannot share a
package).
"""

import yaml
from verifiers.v1.harnesses.mini_swe_agent.harness import PROGRAM_SOURCE

ENTRYPOINT = "from minisweagent.run.mini import app"

# The task goes to mini as a config file (`run.task`), not as `--task`: on the command line it
# is part of mini's and its job wrapper's process arguments, so an agent command such as
# `pkill -f "manage.py runserver"` matching the task text killed the harness, and the rollout
# hung with no exit status (run wo8oyjhfgkgf9yu7sbi48ty8, django-16145).
TASK_PATH = "/tmp/goodfire_task.yaml"


def task_config(task: str) -> bytes:
    """`run.task` as YAML that mini's `yaml.safe_load` reads back exactly: one double-quoted,
    ASCII-only scalar, so line endings, trailing whitespace and every character survive."""
    return yaml.safe_dump(
        {"run": {"task": task}}, default_style='"', allow_unicode=False, width=float("inf")
    ).encode()

TUNNEL_PATCH = '''
import uuid

import litellm
from minisweagent.models.litellm_model import LitellmModel

_query = LitellmModel._query
_logical_query = LitellmModel.query


def _query_through_tunnel_drops(self, messages, **kwargs):
    try:
        return _query(self, messages, **kwargs)
    except litellm.exceptions.NotFoundError as e:
        if "Tunnel not found" not in str(e):
            raise
        raise litellm.exceptions.APIConnectionError(
            message="model tunnel unavailable (404 Tunnel not found)",
            llm_provider="openai",
            model=self.config.model_name,
        ) from e


def _query_once(self, messages, **kwargs):
    headers = {
        **self.config.model_kwargs.get("extra_headers", {}),
        **kwargs.pop("extra_headers", {}),
        "Idempotency-Key": uuid.uuid4().hex,
    }
    return _logical_query(self, messages, extra_headers=headers, **kwargs)


LitellmModel._query = _query_through_tunnel_drops
LitellmModel.query = _query_once
'''


def program_source(version: str, extra: str = "") -> str:
    """verifiers' mini-swe-agent program with the tunnel patch (and `extra`) before `app()`."""
    if PROGRAM_SOURCE.count(ENTRYPOINT) != 1:
        raise RuntimeError("verifiers' mini-swe-agent program changed; update the tunnel patch")
    source = PROGRAM_SOURCE.replace("{version}", version)
    return source.replace(ENTRYPOINT, TUNNEL_PATCH + extra + "\n" + ENTRYPOINT)
