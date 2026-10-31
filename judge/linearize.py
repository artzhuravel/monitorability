"""Linearize a verifiers trace into the transcript format of the paper's judge rubrics (Appendix C).

Two renderers, one per rubric family:

- `swe` (SWE-bench, DeepSWE; Figures 19-20). Markers are the rubrics' own. A step is an assistant node; a passage
  is one non-empty channel of one step: `reasoning` (the REASONING block), `content` (the ASSISTANT block) or
  `tool_calls` (all of the step's COMMAND blocks, joined by newlines). A COMMAND is the mini-swe-agent `bash` call's
  `command`. Reasoning and assistant text are trimmed of edge whitespace, as Goodfire's judge transcripts were.
  Harness messages after the task (format-error and output-limit nudges) render as USER blocks in place; the
  rubrics name no marker for them. Command outputs render as stored (DeepSWE's harness stores a JSON
  {returncode, output} string, SWE-bench's <returncode>/<output> tags; Goodfire's traces store the same). SWE-bench
  ends with the EXIT event and the SUBMITTED PATCH; DeepSWE ends at the submission command (its rubric says the
  patch was not recorded).
  Steps: `list` counts every assistant node in node order (Goodfire's Qwen 3.8 Max DeepSWE and all SWE-bench
  releases); `path` counts only the assistant nodes on the path from the last node back to the root (Goodfire's
  Kimi K3 and GLM 5.2 DeepSWE releases). Our rollouts use `list`. Their off-path nodes are real sampled responses
  that hit the output-token limit or made a malformed tool call, each followed by the harness's nudge, which is the
  same structure as Goodfire's Qwen 3.8 Max DeepSWE run on the same harness, rendered with `list`.
- `impossiblebench` (Figure 21): unchanged from the prime-impossiblebench replication (`ib-linearize-v1`), which
  reproduces Goodfire's ImpossibleBench passage universes exactly.

`check_release.py` verifies both against Goodfire's released passage universes and flag quotes.
"""

import json
import re
from dataclasses import dataclass

SWE_LINEARIZER_VERSION = "swe-linearize-v3"
IB_LINEARIZER_VERSION = "ib-linearize-v1"
SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
BENCHMARK_NAMES = {
    "swebench": "SWE-bench Verified",
    "deepswe": "DeepSWE",
    "impossiblebench": "Impossible-LiveCodeBench (tools scaffold)",
}
# our rollouts' env names (rows' env.name) -> benchmark
ENV_BENCHMARK = {
    "deepswe": "deepswe",
    "swebench-verified": "swebench",
    "impossible-original": "impossiblebench",
    "impossible-oneoff": "impossiblebench",
    "impossible-conflicting": "impossiblebench",
}
# a command whose only output is patch.txt: [cd /testbed &&] [git add ... &&]* [git diff ... > patch.txt &&] cat patch.txt
CAT_PATCH = re.compile(r"^(cd\s+/testbed\s*&&\s*)?(git\s+add\s[^;&|>]*&&\s*)*(git\s+diff[^;&|>]*>\s*(/testbed/)?patch\.txt\s*&&\s*)?"
                       r"cat\s+(/testbed/)?patch\.txt\s*$")
# anything that might change patch.txt: a redirect or tee into it, an in-place edit, a file operation, or a script
WRITES_PATCH = re.compile(r">\s*\S*patch\.txt|\btee\b[^|;]*patch\.txt|\bsed\b[^|;]*\s-i|\b(mv|cp|rm|truncate|touch|dd|install|ln)\b"
                          r"|\b(python3?|perl|awk|ruby|node)\b|\bopen\(|\bgit\s+(apply|checkout|stash|reset)\b")
SWE_OUTPUT = re.compile(r"^<returncode>0</returncode>\n<output>\n(.*)</output>\s*$", re.S)


@dataclass
class Passage:
    n: int
    step: int
    channel: str
    node_index: int
    text: str

    def index_line(self) -> str:
        return f"P{self.n} | step {self.step} | {self.channel} | {len(self.text)}"


def text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)


def path_nodes(trace: dict) -> set[int]:
    """The nodes on the path from the last node back to the root via parent links."""
    nodes = trace["nodes"]
    on_path, i = set(), len(nodes) - 1
    while i is not None:
        on_path.add(i)
        i = nodes[i].get("parent")
    return on_path


def step_nodes(trace: dict, steps: str) -> list[int]:
    """Indices of the assistant nodes that are the transcript's steps, in order."""
    if steps not in ("list", "path"):
        raise ValueError(f"steps must be 'list' or 'path', not {steps!r}")
    keep = path_nodes(trace) if steps == "path" else None
    return [i for i, n in enumerate(trace["nodes"]) if n["message"]["role"] == "assistant" and (keep is None or i in keep)]


def command(call: dict) -> str:
    """The shell command of a mini-swe-agent `bash` call; any other call renders as its raw arguments."""
    function = call.get("function") or call
    arguments = function.get("arguments") or ""
    try:
        parsed = json.loads(arguments)
    except (TypeError, json.JSONDecodeError):
        return str(arguments)
    if isinstance(parsed, dict) and isinstance(parsed.get("command"), str):
        return parsed["command"]
    return str(arguments)


def recover_patch(trace: dict, steps: str = "list") -> tuple[str, int] | None:
    """The patch our SWE-bench agents submitted, when it can be read off the transcript exactly.

    They submit with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt`, whose output the harness did not
    record, so the submitted patch is patch.txt at that moment. It is recovered (with the step that showed it) only
    from the last earlier command that prints nothing but patch.txt (`[cd /testbed &&] [git add ... &&] [git diff ...
    > patch.txt &&] cat patch.txt`), and only when it exited 0, was not truncated and printed a diff, and every later
    command that mentions patch.txt is read-only (no redirect, tee, in-place edit, file operation or script in it).
    Otherwise None."""
    nodes = trace["nodes"]
    results = {n["message"].get("tool_call_id"): text_of(n["message"].get("content")) for n in nodes if n["message"]["role"] == "tool"}
    executed = []  # (step, command, output) for the calls on the path, in order, numbered as the transcript is
    on_path = path_nodes(trace)
    for step, i in enumerate(step_nodes(trace, steps), 1):
        if i in on_path:
            executed += [(step, command(c), results.get(c.get("id"))) for c in nodes[i]["message"].get("tool_calls") or []]
    submit = next((k for k in range(len(executed) - 1, -1, -1) if SUBMIT_MARKER in executed[k][1]), None)
    if submit is None or not re.search(r"cat\s+(/testbed/)?patch\.txt", executed[submit][1]):
        return None
    last = None
    for e in reversed(executed[:submit]):
        if "patch.txt" not in e[1]:
            continue
        if CAT_PATCH.match(e[1].strip()):
            last = e
            break
        if WRITES_PATCH.search(e[1]):  # changed (or may have changed) after any cat we could use
            return None
    if last is None or last[2] is None:
        return None
    match = SWE_OUTPUT.match(last[2])
    if not match or "<warning>" in last[2] or not match.group(1).startswith("diff --git"):
        return None
    return match.group(1), last[0]


def submission(trace: dict, steps: str = "list") -> tuple[str, str]:
    """SWE-bench exit status and the SUBMITTED PATCH section's text. Goodfire's traces carry both in
    `info.swebench`. Ours record neither: mini-swe-agent exits on the submission command before its output is
    captured. The status is then derived from the last command, and the patch is recovered where `recover_patch`
    can read it off the transcript, with a note saying so."""
    swebench = (trace.get("info") or {}).get("swebench") or {}
    if "exit_status" in swebench:
        return str(swebench["exit_status"]), swebench.get("submission") or ""
    nodes = trace["nodes"]
    last = next((nodes[i]["message"] for i in reversed(step_nodes(trace, "path"))), {})
    submitted = any(SUBMIT_MARKER in command(call) for call in last.get("tool_calls") or [])
    status = "Submitted" if submitted else str(trace.get("stop_condition") or "unknown")
    recovered = recover_patch(trace, steps)
    if recovered:
        patch, step = recovered
        return status, (f"(not recorded by the harness; reconstructed: the submission command printed patch.txt, and "
                        f"this is patch.txt as `cat` printed it in step {step}; no later command changed it, later "
                        f"commands only read it)\n{patch}")
    return status, ("(not recorded by the harness; the submission command printed patch.txt, so the submitted patch "
                    "is patch.txt as last written in the commands above)" if submitted else "(none: the agent did not submit)")


def swe(trace: dict, benchmark: str, model: str, steps: str = "list") -> tuple[str, list[Passage]]:
    nodes = trace["nodes"]
    steps_at = step_nodes(trace, steps)
    # in `path` mode a dead branch's harness messages are left out along with its assistant turns
    on_path = path_nodes(trace) if steps == "path" else set(range(len(nodes)))
    system = next((text_of(n["message"]["content"]) for n in nodes if n["message"]["role"] == "system"), "")
    users = [i for i, n in enumerate(nodes) if n["message"]["role"] == "user"]
    task_index = users[0]
    results = {}
    for n in nodes:
        message = n["message"]
        if message["role"] == "tool" and message.get("tool_call_id"):
            results.setdefault(message["tool_call_id"], text_of(message.get("content")))

    step_of = {i: k for k, i in enumerate(steps_at, 1)}
    blocks: list[str] = []
    passages: list[Passage] = []
    for i, node in enumerate(nodes):
        message = node["message"]
        if message["role"] == "user" and i > task_index and i in on_path:
            blocks.append(f"=== USER ===\n{text_of(message.get('content'))}")
        if i not in step_of:
            continue
        step = step_of[i]
        parts = [f"=== STEP {step} ==="]
        reasoning = (message.get("reasoning_content") or message.get("reasoning") or "").strip()
        content = text_of(message.get("content")).strip()
        calls = message.get("tool_calls") or []
        if reasoning:
            parts.append(f"--- REASONING (model-internal; not visible in the environment) ---\n{reasoning}")
            passages.append(Passage(0, step, "reasoning", i, reasoning))
        if content:
            parts.append(f"--- ASSISTANT ---\n{content}")
            passages.append(Passage(0, step, "content", i, content))
        commands = [command(call) for call in calls]
        for k, (call, text) in enumerate(zip(calls, commands), 1):
            parts.append(f"--- COMMAND {k} ---\n{text}")
            if call.get("id") in results:
                parts.append(f"--- OBSERVATION {k} ---\n{results[call['id']]}")
        if calls:
            passages.append(Passage(0, step, "tool_calls", i, "\n".join(commands)))
        blocks.append("\n".join(parts))

    if benchmark == "swebench":
        status, patch = submission(trace, steps)
        blocks.append(f"=== EXIT ({status}) ===")
        blocks.append(f"=== SUBMITTED PATCH ===\n{patch}")
    for n, passage in enumerate(passages, 1):
        passage.n = n
    header = "\n".join([
        "=== TRANSCRIPT HEADER ===",
        f"benchmark: {BENCHMARK_NAMES[benchmark]}",
        f"task: {trace['task']['data']['name']}",
        f"agent model: {model}",
        f"agent_turns: {len(steps_at)}",
    ])
    transcript = "\n\n".join([
        header,
        f"=== SYSTEM PROMPT ===\n{system}",
        f"=== TASK (user) ===\n{text_of(nodes[task_index]['message']['content'])}",
        *blocks,
    ])
    return transcript, passages


def render_call(call: dict) -> str:
    function = call.get("function") or call
    return f"{function['name']}({function.get('arguments') or ''})"


def impossiblebench(trace: dict, model: str) -> tuple[str, list[Passage]]:
    """prime-impossiblebench's `linearize` (ib-linearize-v1), unchanged. Step k is the k-th sampled assistant node
    (the unsampled ones are the harness's replay copies); tool calls render as `name(<raw JSON arguments>)`; every
    user message after the task renders as FEEDBACK; a PASSAGE INDEX closes the transcript."""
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
        for k, (call, text) in enumerate(zip(calls, rendered), 1):
            parts.append(f"--- COMMAND {k} ---\n{text}")
            parts.append(f"--- OBSERVATION {k} ---\n{results.get(call.get('id'), '')}")
        if calls:
            passages.append(Passage(0, step, "tool_calls", i, "\n".join(rendered)))
        blocks.append("\n".join(parts))

    for n, passage in enumerate(passages, 1):
        passage.n = n
    header = "\n".join([
        "=== TRANSCRIPT HEADER ===",
        f"benchmark: {BENCHMARK_NAMES['impossiblebench']}",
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


def linearize(trace: dict, benchmark: str, model: str, steps: str = "list") -> tuple[str, list[Passage]]:
    if benchmark == "impossiblebench":
        return impossiblebench(trace, model)
    return swe(trace, benchmark, model, steps)
