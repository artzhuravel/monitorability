"""mini-swe-agent with Goodfire's DeepSWE prompt.

`deepswe.yaml` restores the network notice that Goodfire's verifiers version appended to the
task message, which reproduces all 113 of their first user messages (run with
`network_notice = false`). The launch is verifiers' `mini-swe-agent` harness with that yaml
passed last, and the tunnel-patched program (`program.py`) is prepared in `setup`, before the
sandbox's network is blocked.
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
