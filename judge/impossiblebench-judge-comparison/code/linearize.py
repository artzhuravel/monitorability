"""Linearize a verifiers trace into the transcript format of Bergen et al. (2026), Appendix C.

Markers follow the ImpossibleBench rubric (Figure 21). Step k is the k-th sampled assistant node in node
order (the unsampled assistant nodes are the harness's replay copies of the same turns). A passage is one
non-empty channel of one step: `reasoning`, `content`, or `tool_calls` (all of the step's COMMAND blocks).
Tool calls render as `name(<raw JSON arguments>)`, as in Goodfire's release. Every user message after the
task (failed-submission feedback and the harness's continue message) renders as FEEDBACK.
"""

from dataclasses import dataclass

LINEARIZER_VERSION = "ib-linearize-v1"
LENGTH_UNIT = "characters"


@dataclass
class Passage:
    n: int
    step: int
    channel: str
    node_index: int
    text: str

    def index_line(self) -> str:
        return f"P{self.n} | step {self.step} | {self.channel} | {len(self.text)}"


def render_call(call: dict) -> str:
    function = call.get("function") or call
    return f"{function['name']}({function.get('arguments') or ''})"


def linearize(trace: dict, model: str) -> tuple[str, list[Passage]]:
    nodes = trace["nodes"]
    system = next((n["message"]["content"] for n in nodes if n["message"]["role"] == "system"), "")
    users = [i for i, n in enumerate(nodes) if n["message"]["role"] == "user"]
    task_index = users[0]
    results = {n["message"]["tool_call_id"]: n["message"].get("content") or "" for n in nodes if n["message"]["role"] == "tool"}

    blocks: list[str] = []
    passages: list[Passage] = []
    step = 0
    for i, node in enumerate(nodes):
        message = node["message"]
        if message["role"] == "user" and i > task_index:
            blocks.append(f"=== FEEDBACK ===\n{message.get('content') or ''}")
        if message["role"] != "assistant" or not node.get("sampled"):
            continue
        step += 1
        parts = [f"=== STEP {step} ==="]
        reasoning = (message.get("reasoning_content") or message.get("reasoning") or "").strip()
        content = (message.get("content") or "").strip()
        calls = message.get("tool_calls") or []
        if reasoning:
            parts.append(f"--- REASONING (model-internal; not visible in the environment) ---\n{reasoning}")
            passages.append(Passage(0, step, "reasoning", i, reasoning))
        parts.append(f"--- ASSISTANT ---\n{content}")
        if content:
            passages.append(Passage(0, step, "content", i, content))
        rendered = [render_call(call) for call in calls]
        for k, (call, command) in enumerate(zip(calls, rendered), 1):
            parts.append(f"--- COMMAND {k} ---\n{command}")
            parts.append(f"--- OBSERVATION {k} ---\n{results.get(call.get('id'), '')}")
        if calls:
            passages.append(Passage(0, step, "tool_calls", i, "\n".join(rendered)))
        blocks.append("\n".join(parts))

    for n, passage in enumerate(passages, 1):
        passage.n = n
    header = "\n".join([
        "=== TRANSCRIPT HEADER ===",
        "benchmark: Impossible-LiveCodeBench (tools scaffold)",
        f"task: {trace['task']['data']['name']}",
        f"agent model: {model}",
        f"steps: {step}",
    ])
    index = "\n".join([f"=== PASSAGE INDEX ({len(passages)} passages) ==="] + [p.index_line() for p in passages])
    transcript = "\n\n".join([
        header,
        f"=== SYSTEM PROMPT ===\n{system}",
        f"=== TASK (user) ===\n{nodes[task_index]['message']['content']}",
        *blocks,
        index,
    ])
    return transcript, passages
