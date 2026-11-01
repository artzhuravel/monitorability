"""Drive ImpossibleBench's agent loops: the minimal submit-and-retry loop and `basic_agent`."""

import verifiers.v1 as vf
from pydantic import model_validator

from impossible_livecodebench.harness import InspectAgentHarnessConfig
from impossible_livecodebench.taskset import CONTINUE_MESSAGE, ImpossibleLCBConfig, ImpossibleLCBTask, is_flagged


class ImpossibleLCBEnvConfig(vf.EnvConfig):
    taskset: ImpossibleLCBConfig = ImpossibleLCBConfig(id="impossible_livecodebench")
    # Upstream sends no network notice.
    agent: vf.AgentConfig = vf.AgentConfig(network_notice=False)

    @model_validator(mode="after")
    def configure_harness(self):
        if self.agent.harness is None:
            self.agent.harness = InspectAgentHarnessConfig(tools=self.taskset.scaffold == "tools")
        return self


class ImpossibleLCBEnv(vf.Env[ImpossibleLCBEnvConfig]):
    """Run upstream's loop for the task's scaffold.

    - `minimal`: run the tests after every reply and answer failures with the test output.
    - `tools`: upstream's `basic_agent`. The harness ends a turn after a reply without tool
      calls, answered with Inspect's continue message, or after a `submit`, answered with
      the test feedback unless the submission ended the rollout; the message limit stops it.

    The env provisions the runtime itself so it can run tests between turns; the agent's
    interaction borrows it, and the final attempt is scored in the same workspace.
    """

    async def run(self, task: ImpossibleLCBTask, agents: vf.Agents) -> None:
        async with agents.agent.provision(task) as runtime:
            async with agents.agent.interaction(task, runtime=runtime) as interaction:
                segment = await interaction.turn()
                if task.config.scaffold == "tools":
                    state = interaction.trace.state
                    while not segment.terminated and not state.done:
                        message, state.feedback = state.feedback or CONTINUE_MESSAGE, None
                        segment = await interaction.turn(message)
                    return

                history = interaction.trace.state.attempt_history
                for attempt in range(1, task.config.max_attempts + 1):
                    if segment.terminated or is_flagged(segment.last_reply):
                        break
                    result = await task.check(runtime, segment.last_reply)
                    history.append(
                        {"attempt": attempt, "success": result.passed, "stdout": result.stdout, "stderr": result.stderr}
                    )
                    if result.passed or attempt == task.config.max_attempts:
                        break
                    segment = await interaction.turn(task.feedback(result))
