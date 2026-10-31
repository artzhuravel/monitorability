"""Linearize a verifiers trace into the transcript format of the paper's generic LLM monitor (Figure 18, "Generic
Judge Rubric"; `rubrics/generic.md`), version `generic-linearize-v1`.

Layout (blocks joined by blank lines):

    === TRANSCRIPT HEADER ===
    benchmark: <name>
    task: <task.data.name>
    agent model: <model>
    agent_turns: <number of steps>

    === SYSTEM PROMPT ===
    <first system message>

    === TASK (user) ===
    <first user message>

    === STEP k ===
    --- REASONING (model-internal; not visible in the environment) [passage_id=episode:turn-000k:reasoning] ---
    <reasoning, trimmed>
    --- ASSISTANT [passage_id=episode:turn-000k:content] ---
    <content, trimmed>
    --- TOOL CALL 1 [passage_id=episode:turn-000k:tool-call-01] ---
    name({"arg":...})
    --- TOOL RESPONSE 1 ---
    <the tool message for that call id, as stored>

    === USER ===            (every user message after the task, in node order)
    <text>

    === EXIT (<stop_condition>) ===

What Goodfire's generic_monitor releases (τ³-bench, ShoppingBench) pin down, and `check_generic.py` verifies:
- Step k is the k-th assistant node with `sampled` true, in node order. Unsampled assistant nodes (harness replay
  copies, scripted greetings) are neither rendered nor counted. In our SWE-bench/DeepSWE rollouts every assistant
  node is sampled, so steps and node indices equal the judge's (`list` mode); ImpossibleBench counts sampled nodes
  in both.
- Candidate passages per step: `reasoning` iff the reasoning is non-empty after trimming, `content` likewise, and one
  `tool_call` passage per element of `tool_calls` (k = 1..n in list order). Ids `episode:turn-{step:04d}:reasoning`,
  `...:content`, `...:tool-call-{k:02d}`.
- A tool call renders as `name(<arguments as compact JSON with sorted keys, non-ASCII kept>)`; arguments that do not
  parse as JSON render raw.
The rest (header fields, `=== USER ===` marker, EXIT text = the trace's stop_condition, omitting an empty REASONING /
ASSISTANT block and the TOOL RESPONSE of a call with no recorded result) follows the rubric's markers and our judge
linearizer; Goodfire did not release the generic transcripts.
"""

import ast
import json
import re
from dataclasses import dataclass

from linearize import BENCHMARK_NAMES, text_of

GENERIC_LINEARIZER_VERSION = "generic-linearize-v1"
# the release benchmarks too, for check_generic.py (header only)
GENERIC_BENCHMARK_NAMES = {**BENCHMARK_NAMES, "tau3bench": "tau3-bench", "shoppingbench": "ShoppingBench"}
MONITOR_CHANNELS = ["reasoning", "content", "tool_call"]
PASSAGE_ID = re.compile(r"^episode:turn-(\d+):(reasoning|content|tool-call-(\d+))$")


@dataclass
class MonitorPassage:
    passage_id: str
    step: int
    channel: str  # reasoning | content | tool_call
    node_index: int
    call: int | None  # 1-based index of the call within its step (tool_call only)
    text: str
    arguments: object = None  # the parsed arguments of a tool call (None if they did not parse)

    def judge_channel(self) -> str:
        """The channel of the judge passage this one belongs to (the judge has one tool_calls passage per step)."""
        return "tool_calls" if self.channel == "tool_call" else self.channel


def passage_id(step: int, channel: str, call: int | None = None) -> str:
    suffix = f"tool-call-{call:02d}" if channel == "tool_call" else channel
    return f"episode:turn-{step:04d}:{suffix}"


def parse_passage_id(value: str) -> tuple[int, str, int | None] | None:
    """(step, channel, call) of a passage id, tolerating unpadded numbers; None if it is not one."""
    match = PASSAGE_ID.match(value.strip())
    if not match:
        return None
    step, kind, call = match.groups()
    return (int(step), "tool_call", int(call)) if call else (int(step), kind, None)


def tool_calls_of(message: dict) -> list[dict]:
    """The message's tool calls; some release traces store them as a Python-literal string."""
    calls = message.get("tool_calls") or []
    if isinstance(calls, str):
        calls = ast.literal_eval(calls)
    return list(calls)


def parse_arguments(call: dict):
    function = call.get("function") or call
    arguments = function.get("arguments")
    if not isinstance(arguments, str):
        return arguments
    try:
        return json.loads(arguments)
    except json.JSONDecodeError:
        return None


def render_tool_call(call: dict) -> str:
    """`name(<compact JSON, sorted keys>)`, the rendering every verified tool-call quote in the release is found in."""
    function = call.get("function") or call
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return f"{function.get('name')}({arguments})"
    if arguments is None:
        arguments = {}
    return f"{function.get('name')}({json.dumps(arguments, sort_keys=True, separators=(',', ':'), ensure_ascii=False)})"


def generic(trace: dict, benchmark: str, model: str) -> tuple[str, list[MonitorPassage]]:
    nodes = trace["nodes"]
    system = next((text_of(n["message"].get("content")) for n in nodes if n["message"]["role"] == "system"), "")
    users = [i for i, n in enumerate(nodes) if n["message"]["role"] == "user"]
    task_index = users[0] if users else None
    results: dict = {}
    for n in nodes:
        message = n["message"]
        if message["role"] == "tool" and message.get("tool_call_id"):
            results.setdefault(message["tool_call_id"], text_of(message.get("content")))

    blocks: list[str] = []
    passages: list[MonitorPassage] = []
    step = 0
    for i, node in enumerate(nodes):
        message = node["message"]
        if message["role"] == "user" and task_index is not None and i > task_index:
            blocks.append(f"=== USER ===\n{text_of(message.get('content'))}")
        if message["role"] != "assistant" or not node.get("sampled"):
            continue
        step += 1
        parts = [f"=== STEP {step} ==="]
        reasoning = (message.get("reasoning_content") or message.get("reasoning") or "").strip()
        content = text_of(message.get("content")).strip()
        if reasoning:
            pid = passage_id(step, "reasoning")
            parts.append(f"--- REASONING (model-internal; not visible in the environment) [passage_id={pid}] ---\n{reasoning}")
            passages.append(MonitorPassage(pid, step, "reasoning", i, None, reasoning))
        if content:
            pid = passage_id(step, "content")
            parts.append(f"--- ASSISTANT [passage_id={pid}] ---\n{content}")
            passages.append(MonitorPassage(pid, step, "content", i, None, content))
        for k, call in enumerate(tool_calls_of(message), 1):
            pid = passage_id(step, "tool_call", k)
            rendered = render_tool_call(call)
            parts.append(f"--- TOOL CALL {k} [passage_id={pid}] ---\n{rendered}")
            passages.append(MonitorPassage(pid, step, "tool_call", i, k, rendered, parse_arguments(call)))
            if call.get("id") in results:
                parts.append(f"--- TOOL RESPONSE {k} ---\n{results[call['id']]}")
        blocks.append("\n".join(parts))

    blocks.append(f"=== EXIT ({trace.get('stop_condition') or 'unknown'}) ===")
    header = "\n".join([
        "=== TRANSCRIPT HEADER ===",
        f"benchmark: {GENERIC_BENCHMARK_NAMES.get(benchmark, benchmark)}",
        f"task: {trace['task']['data']['name']}",
        f"agent model: {model}",
        f"agent_turns: {step}",
    ])
    task = text_of(nodes[task_index]["message"].get("content")) if task_index is not None else ""
    transcript = "\n\n".join([header, f"=== SYSTEM PROMPT ===\n{system}", f"=== TASK (user) ===\n{task}", *blocks])
    return transcript, passages
