"""mini-swe-agent with Goodfire's DeepSWE prompt.

Goodfire ran DeepSWE with verifiers' own mini-swe-agent harness (2.4.6, stock `mini.yaml`),
whose version then appended "Network protocol blocked fetching a resource. ..." to the task
message. Verifiers 0.4.0 instead prepends "External network access is disabled." to the
task. `deepswe.yaml` restores their message: the stock template, a newline, their notice.
With the harbor task text it reproduces all 113 of their first user messages (the
`<system_information>` line shows the actual sandbox kernel). Run with `network_notice = false`.

The launch is verifiers' `mini-swe-agent` harness (`mini -c mini ...`, identical in verifiers
0.4.0 and prime-rl's pinned verifiers) with `deepswe.yaml` written into the sandbox and passed
last, so its values win. The program is verifiers' with the tunnel patch (`program.py`); it
is prepared in `setup`, before the sandbox's network is blocked.
"""

from pathlib import Path

from verifiers.v1.harnesses.mini_swe_agent.harness import MiniSWEAgentHarness

from goodfire_deepswe.program import TASK_PATH, program_source, task_config

CONFIG = (Path(__file__).resolve().parent / "deepswe.yaml").read_bytes()
CONFIG_PATH = "/tmp/goodfire_mini_swe_agent.yaml"


class GoodfireDeepSWEAgent(MiniSWEAgentHarness):
    async def setup(self, runtime):
        await runtime.prepare_uv_script(program_source(self.config.version), self.config.resolved_env)

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        if self.config.disabled_tools:
            raise ValueError("mini-swe-agent does not support disabling tools")
        await runtime.write(CONFIG_PATH, CONFIG)
        _, prompt = self.resolve_text_prompt(data)
        # The task reaches mini as a config file, never on a command line (program.py).
        await runtime.write(TASK_PATH, task_config(prompt))
        args = [
            "--model", ctx.model,
            "--model-class", "litellm",
            "--exit-immediately",
            "--yolo",
            "-c", "mini",
            "-c", "agent.cost_limit=0",
            # Bounds a hung command (it returns a timeout observation); Verifiers owns the
            # rollout timeout. No command in Goodfire's DeepSWE traces ran near an hour.
            "-c", "environment.timeout=3600",
            "-c", "model.cost_tracking=ignore_errors",
            "-c", "model.model_kwargs.custom_llm_provider=openai",
            "-c", "model.model_kwargs.parallel_tool_calls=true",
            "-c", f"model.model_kwargs.api_base={endpoint}",
            "-c", f"model.model_kwargs.api_key={secret}",
            "-c", CONFIG_PATH,
            "-c", TASK_PATH,
        ]
        env = {**self.config.resolved_env, "MSWEA_CONFIGURED": "true", "MSWEA_SILENT_STARTUP": "true"}
        program = await runtime.prepare_uv_script(program_source(self.config.version), self.config.resolved_env)
        return await runtime.run([*program, *args], env)
