"""Re-render Qwen3.8-27B's judged rollouts into the token sequences the probes are scored on (laptop, no model).

    python render.py TRACES SPLIT_DIR OUT_DIR [--tokenizer Qwen/Qwen3.8-27B] [--only ID,ID] [--limit N]
        [--workers 8] [--verify-calls 3] [--unfaithful-deficit 20]

TRACES is the merged rollouts file (rows wrapping verifiers traces); SPLIT_DIR is split.py's output (passages.jsonl,
split.json). The rollouts were sampled from hosted inference, so their nodes carry no token ids: every sequence is
rendered with the tokenizer's own chat template and tokenized (offsets kept, no added special tokens).

Rendering. Messages go to the template as recorded, except: tool_call arguments are json.loads'ed into dicts (the
template prints them as <parameter=K> blocks) and tools are given in OpenAI form {"type": "function", "function":
{name, description, parameters}} with every JSON key sorted. The serving stack evidently re-serialized the request
JSON with sorted keys: the reported prompt sizes of all ImpossibleBench calls are 7 tokens above the unsorted
rendering and match the sorted one exactly (the reordering of the text_editor schema changes the BPE merges); the
single bash tool of SWE-bench / DeepSWE gives the same count either way. Default chat template options are used
(reasoning effort xhigh, preserve_thinking), as the harnesses sent.

Sequences. One per forward pass. The final path (root to the last node) carries every passage of a node on it; an
assistant node off that path gets its own sequence, the root path through it, because its context is not a prefix
of the final path. Off-path nodes are DeepSWE's responses that hit the output limit or made a malformed call, and
every sampled ImpossibleBench node: that harness (inspect's replay) re-sends each response as an unsampled copy
whose content is "\\n<think>\\n{reasoning}\\n</think>\\n\\n{content}" with no reasoning field, so later prompts hold the
copies and the sampled node is a branch. A sequence ends with the template's rendering of its last passage node.
Branch sequences share most of their tokens with an earlier sequence of the same rollout; `prefix_seq`/`prefix_len`
say so, for a scorer that reuses the cache (ignoring them is correct, only slower: on our rollouts 417M tokens in
all, 154M without the shared prefixes, ImpossibleBench's branches being most of the difference).

The rendered turn of a response is the template's, not the sampled text: content and reasoning are trimmed, and a
response cut at the output limit still gets '\\n</think>\\n\\n' / '<|im_end|>'. A sequence ending in such a turn can
run a few tokens past the 262,144-token context (at most 12 on our rollouts). Three recorded calls hold tool-call
arguments that are not valid JSON; see `arguments`.

Generated turns are checked too: a call's rendered completion (from the generation prompt through the turn's
<|im_end|>) against usage.completion_tokens. Almost all agree within a few retokenized tokens. The exception is a
call whose recorded arguments lost what the model generated: the harness recorded '{}' for responses whose call it
could not parse (DeepSWE / SWE-bench's "Missing 'command' argument" turns, a few sampled ImpossibleBench nodes), so
the rendered call is an empty '<tool_call>\n<function=bash>\n</function>\n</tool_call>' where the model wrote up
to thousands of tokens. A tool_calls passage is listed in meta.json "unfaithful_passages" when a call of its node
has '{}' arguments and the turn renders >= --unfaithful-deficit (20) tokens short, or when its arguments were
repaired (invalid JSON); select_probe.py leaves those passages out. Their spans are still written (the passage
universe is unchanged).

Passages are located structurally: a Python mirror of the template's layout yields each message's character spans,
its output must equal apply_chat_template's exactly, and character spans map to tokens through the offsets (a token
that straddles a boundary counts as inside). The passage universe (one non-empty reasoning / content / tool_calls
channel of one step) must equal both the judge linearizer's and the split's for every rollout.

Output directory:
  tokens.npy       int32, all sequences' token ids concatenated
  sequences.jsonl  {"seq", "trace_id", "benchmark", "offset", "length", "kind" (main|branch), "node" (branch: the
                   node it ends with), "prefix_seq", "prefix_len"}; ids = tokens[offset:offset+length]
  passages.jsonl   one row per passage in split passages.jsonl order: {"trace_id", "node_index", "channel", "seq",
                   "start", "end", "close_start", "close_end"}; token spans relative to the sequence start,
                   half-open. start:end is the reasoning text inside <think>, the visible content, or for tool_calls
                   the first '<tool_call>' through the last '</tool_call>'. close_start:close_end (tool_calls only)
                   is the last call's '</function>\\n</tool_call><|im_end|>' (harvest/plan.py CLOSE_IDS).
  checks.jsonl     one row per model call: {"trace_id", "node", "rendered_prompt_tokens", "reported_prompt_tokens",
                   "diff", "seq", "prefix_ok", "independent", "rendered_completion_tokens",
                   "reported_completion_tokens", "completion_diff" (rendered - reported; null for a call whose node
                   is in no sequence)}. reported = usage.prompt_tokens +
                   usage.cached_input_tokens. When the call's node is in a sequence, the call's prompt is the
                   sequence up to the node's turn plus the generation prompt '<|im_start|>assistant\\n<think>\\n';
                   since the turn starts with a special token the count follows from the sequence's tokenization,
                   and prefix_ok says the sequence's ids there equal the generation prompt's (false where the
                   template merges the '\\n' after <think> with what follows: an empty reasoning). `independent`
                   calls (--verify-calls per rollout, and calls whose node is in no sequence) are also rendered on
                   their own with add_generation_prompt=True and must agree id for id.
  meta.json        tokenizer and template sha256, inputs, counts, token-length stats per benchmark (all, main,
                   branch; unique_tokens = sum of length - prefix_len), check summary, repaired arguments,
                   completion_checks (per benchmark: calls, exact, within_4, short/long by >= the threshold),
                   completion_deficits (every call rendered >= the threshold short), unfaithful_passages
                   [{trace_id, node_index, channel, reason, completion_diff}].

Tests: tests/test_render.py (a few real rollouts per benchmark, ~10 s).
"""

import argparse
import collections
import hashlib
import io
import json
import multiprocessing
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "judge"))
from linearize import ENV_BENCHMARK, linearize  # noqa: E402

CHANNELS = ("reasoning", "content", "tool_calls")
CLOSE_IDS = [510, 1628, 29, 198, 248059, 248046]  # </ function > \n </tool_call> <|im_end|>, as in harvest/plan.py
TOKENIZER_SHA256 = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
GEN_PROMPT = "<|im_start|>assistant\n<think>\n"
XHIGH = ("Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
         "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.")
TOOLS_HEAD = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
TOOLS_TAIL = (
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
    "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural "
    "language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question "
    "like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>")


def read_rows(path, contains=None):
    """Rows of a .jsonl / .jsonl.zst file (as judge.read_rows, without judge.py's API dependencies); with
    `contains`, only lines holding one of those strings are parsed."""
    path = pathlib.Path(path)
    if path.suffix == ".zst":
        import zstandard
        stream = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(path.open("rb")), encoding="utf-8")
    else:
        stream = path.open()
    for line in stream:
        if line.strip() and (not contains or any(c in line for c in contains)):
            yield json.loads(line)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tokenizer(name):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(name, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(name)


def tokenizer_file(tok, name):
    """Path of tokenizer.json behind `name` (a local directory or a cached hub repo), or None."""
    if (pathlib.Path(name) / "tokenizer.json").exists():
        return pathlib.Path(name) / "tokenizer.json"
    try:
        from huggingface_hub import try_to_load_from_cache
        found = try_to_load_from_cache(name, "tokenizer.json")
        return pathlib.Path(found) if isinstance(found, str) else None
    except Exception:
        return None


# --- conversion and template layout -----------------------------------------------------------------------------


def sort_keys(x):
    if isinstance(x, dict):
        return {k: sort_keys(x[k]) for k in sorted(x)}
    if isinstance(x, list):
        return [sort_keys(v) for v in x]
    return x


def to_tools(trace):
    return [sort_keys({"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                         "parameters": t.get("parameters", {})}})
            for t in trace["tools"]]


def arguments(raw, repair=False, repaired=None):
    """Recorded arguments (a JSON string) -> the dict the template iterates.

    Three recorded calls (ImpossibleBench) hold arguments that are not valid JSON: a response cut at the output limit
    and a parser confused by a nested <tool_call>. The server rendered such a call in later prompts with no
    parameters (the reported prompt sizes match {} exactly), so in history they become {}. As the last message of a
    sequence (the passage node itself) they are repaired by closing the JSON instead, the closest guess at the text
    the model generated; `repaired` collects those."""
    if raw is None or raw == "":
        return ""
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw, strict=False)  # strict=False: raw control characters inside strings
    except json.JSONDecodeError:
        parsed = {}
        for suffix in ('"}', "}", '"]}', "]}") if repair else ():
            try:
                parsed = json.loads(raw + suffix, strict=False)
                break
            except json.JSONDecodeError:
                continue
        if repaired is not None:
            repaired.append("closed" if parsed else "empty")
    if not isinstance(parsed, dict):
        raise ValueError(f"tool call arguments are not a JSON object: {raw[:200]!r}")
    return parsed


def to_message(m, repair=False, repaired=None):
    out = {"role": m["role"], "content": m.get("content")}
    if m.get("reasoning_content") is not None:
        out["reasoning_content"] = m["reasoning_content"]
    if m.get("tool_calls"):
        out["tool_calls"] = [{"type": "function", "function": {
            "name": c["name"], "arguments": arguments(c.get("arguments"), repair, repaired)}} for c in m["tool_calls"]]
    if m.get("tool_call_id") is not None:
        out["tool_call_id"] = m["tool_call_id"]
    return out


def content_text(content):
    """The template's render_content for text: a string, or the text items of a list, '' for none."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for item in content:
        if not isinstance(item, dict) or "text" not in item:
            raise ValueError(f"unsupported content item: {str(item)[:100]}")
        parts.append(item["text"])
    return "".join(parts)


def tojson(x):
    return json.dumps(x, ensure_ascii=False)  # transformers' tojson filter


def layout(messages, tools, add_generation_prompt=False):
    """The chat template's output, built in Python, with each message's character spans.

    Returns (text, spans): spans[j] is a dict for message j with "turn" (s, e) and, for assistant messages,
    "reasoning", "content", "tool_calls", "close" (s, e) spans (None when absent). Must equal the template's output
    (checked by the caller)."""
    out, pos = [], 0

    def emit(s):
        nonlocal pos
        out.append(s)
        pos += len(s)

    first_system = messages and messages[0]["role"] == "system"
    if tools:
        emit("<|im_start|>system\n" + XHIGH + "\n\n" + TOOLS_HEAD)
        for t in tools:
            emit("\n" + tojson(t))
        emit(TOOLS_TAIL)
        if first_system:
            c = content_text(messages[0]["content"]).strip()
            if c:
                emit("\n\n" + c)
        emit("<|im_end|>\n")
    else:
        c = content_text(messages[0]["content"]).strip() if first_system else ""
        emit("<|im_start|>system\n" + XHIGH + ("\n\n" + c if c else "") + "<|im_end|>\n")

    spans = []
    for j, m in enumerate(messages):
        role, start = m["role"], pos
        span = {"turn": None, "reasoning": None, "content": None, "tool_calls": None, "close": None}
        c = content_text(m.get("content")).strip()
        if role == "system":
            if j:
                raise ValueError("system message not at the beginning")
        elif role == "user":
            emit("<|im_start|>user\n" + c + "<|im_end|>\n")
        elif role == "assistant":
            r = m.get("reasoning_content")
            r = r.strip() if isinstance(r, str) else ""
            emit("<|im_start|>assistant\n<think>\n")
            span["reasoning"] = (pos, pos + len(r))
            emit(r + "\n</think>\n\n")
            span["content"] = (pos, pos + len(c))
            emit(c)
            calls = m.get("tool_calls") or []
            for k, call in enumerate(calls):
                fn = call.get("function", call)
                if k == 0:
                    emit("\n\n" if c else "")
                    call_start = pos
                    emit("<tool_call>\n<function=" + fn["name"] + ">\n")
                else:
                    emit("\n<tool_call>\n<function=" + fn["name"] + ">\n")
                args = fn.get("arguments")
                if args is not None and args != "":
                    for name, value in args.items():
                        emit("<parameter=" + name + ">\n" + (value if isinstance(value, str) else tojson(value))
                             + "\n</parameter>\n")
                close_start = pos
                emit("</function>\n</tool_call>")
            if calls:
                span["tool_calls"] = (call_start, pos)
            emit("<|im_end|>")
            if calls:
                span["close"] = (close_start, pos)
            emit("\n")
        elif role == "tool":
            prev = messages[j - 1]["role"] if j else None
            if prev is not None and prev != "tool":
                emit("<|im_start|>user")
            emit("\n<tool_response>\n" + c + "\n</tool_response>")
            last = j == len(messages) - 1
            if last or messages[j + 1]["role"] != "tool":
                emit("<|im_end|>\n")
        else:
            raise ValueError(f"unexpected role {role!r}")
        span["turn"] = (start, pos)
        spans.append(span)
    if add_generation_prompt:
        emit(GEN_PROMPT)
    return "".join(out), spans


def render(tok, messages, tools, add_generation_prompt=False):
    """Template text (checked against the Python layout), token ids, token start/end char offsets, spans."""
    text, spans = layout(messages, tools, add_generation_prompt)
    ref = tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=add_generation_prompt)
    if ref != text:
        i = next((k for k, (a, b) in enumerate(zip(ref, text)) if a != b), min(len(ref), len(text)))
        raise AssertionError(f"layout differs from the chat template at char {i}: template {ref[i - 80:i + 80]!r} "
                             f"vs layout {text[i - 80:i + 80]!r}")
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = np.asarray(enc["input_ids"], dtype=np.int32)
    offsets = np.asarray(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)
    return text, ids, offsets[:, 0], offsets[:, 1], spans


def token_span(starts, ends, span):
    """Half-open token range of the tokens overlapping the character span [s, e)."""
    s, e = span
    return int(np.searchsorted(ends, s, side="right")), int(np.searchsorted(starts, e, side="left"))


# --- per trace ---------------------------------------------------------------------------------------------------


def root_path(nodes, i):
    path = []
    while i is not None:
        path.append(i)
        i = nodes[i].get("parent")
    return path[::-1]


def step_nodes(trace, benchmark):
    """Assistant nodes that are the judge's steps: every one for SWE-bench / DeepSWE ('list' mapping), the sampled
    ones for ImpossibleBench."""
    return [i for i, n in enumerate(trace["nodes"]) if n["message"]["role"] == "assistant"
            and (benchmark != "impossiblebench" or n.get("sampled"))]


def channel_texts(message, benchmark):
    """The judge linearizer's passage texts of one assistant message (empty string: no passage)."""
    reasoning = (message.get("reasoning_content") or message.get("reasoning") or "").strip()
    if benchmark == "impossiblebench":
        content = (message.get("content") or "").strip()
    else:
        content = content_text(message.get("content")).strip()
    return {"reasoning": reasoning, "content": content, "tool_calls": "x" if message.get("tool_calls") else ""}


def universe(trace, benchmark):
    return {(i, ch) for i in step_nodes(trace, benchmark)
            for ch, text in channel_texts(trace["nodes"][i]["message"], benchmark).items() if text}


_TOK = None
_GEN_IDS = None


def init_worker(name):
    global _TOK, _GEN_IDS
    _TOK = load_tokenizer(name)
    _GEN_IDS = np.asarray(_TOK(GEN_PROMPT, add_special_tokens=False)["input_ids"], dtype=np.int32)


def process(job):
    """Render one rollout: its sequences, passage spans and call checks."""
    trace, benchmark, wanted, verify_calls, deficit = job
    tok, gen_ids = _TOK, _GEN_IDS
    tid, nodes = trace["id"], trace["nodes"]
    wanted_set = set(wanted)

    mine = universe(trace, benchmark)
    _, judged = linearize(trace, benchmark, "qwen/qwen3.8-27b")
    judged = {(p.node_index, p.channel) for p in judged}
    if not (mine == judged == set(wanted)):
        raise AssertionError(f"{tid}: passage universe differs: mine-split {sorted(mine - set(wanted))[:5]}, "
                             f"split-mine {sorted(set(wanted) - mine)[:5]}, mine^linearizer {sorted(mine ^ judged)[:5]}")

    tools = to_tools(trace)
    messages = [to_message(n["message"]) for n in nodes]
    main = root_path(nodes, len(nodes) - 1)
    on_main = set(main)
    passage_nodes = sorted({i for i, _ in wanted})
    groups = []  # (kind, branch node, path)
    main_nodes = [i for i in passage_nodes if i in on_main]
    if main_nodes:
        groups.append(("main", None, main[: main.index(max(main_nodes)) + 1]))
    groups += [("branch", i, root_path(nodes, i)) for i in passage_nodes if i not in on_main]

    seqs, spans_of, where = [], {}, {}  # where[node] = (seq index in trace, message position)
    repaired = []
    for g, (kind, node, path) in enumerate(groups):
        fixes = []
        last = to_message(nodes[path[-1]]["message"], repair=True, repaired=fixes)
        repaired += [{"trace_id": tid, "node": path[-1], "arguments": f} for f in fixes]
        text, ids, starts, ends, spans = render(tok, [messages[i] for i in path[:-1]] + [last], tools)
        prefix_seq, prefix_len = None, 0
        for h, prev in enumerate(seqs):
            n = min(len(prev["ids"]), len(ids))
            diff = np.flatnonzero(prev["ids"][:n] != ids[:n])
            common = int(diff[0]) if len(diff) else n
            if common > prefix_len:
                prefix_seq, prefix_len = h, common
        seqs.append({"kind": kind, "node": node, "ids": ids, "prefix_seq": prefix_seq, "prefix_len": prefix_len})
        for pos, i in enumerate(path):
            if nodes[i]["message"]["role"] != "assistant":
                continue
            if kind == "branch" and i != node:
                continue  # an earlier node on a branch's path belongs to the main sequence or its own branch
            if i in where:
                raise AssertionError(f"{tid}: node {i} in two sequences")
            where[i] = (g, pos, starts, ends, spans[pos], text, ids)

    passages = []
    for i, ch in wanted:
        if i not in where:
            raise AssertionError(f"{tid}: passage node {i} not in any sequence")
        g, pos, starts, ends, span, text, ids = where[i]
        s, e = token_span(starts, ends, span[ch])
        if e <= s:
            raise AssertionError(f"{tid}: empty token span for node {i} {ch}")
        row = {"trace_id": tid, "node_index": i, "channel": ch, "seq": g, "start": s, "end": e,
               "close_start": None, "close_end": None}
        cs, ce = span[ch]
        if ch == "tool_calls":
            if not (text.startswith("<tool_call>", cs) and text.endswith("</tool_call>", 0, ce)):
                raise AssertionError(f"{tid}: tool_calls span of node {i} is not <tool_call>...</tool_call>")
            c0, c1 = token_span(starts, ends, span["close"])
            if ids[c0:c1].tolist() != CLOSE_IDS:
                raise AssertionError(f"{tid}: close tokens of node {i} are {ids[c0:c1].tolist()}")
            row["close_start"], row["close_end"] = c0, c1
        else:
            expect = channel_texts(nodes[i]["message"], benchmark)[ch]
            if text[cs:ce] != expect:
                raise AssertionError(f"{tid}: node {i} {ch} span text differs from the passage text")
        passages.append(row)

    # Generated turns: rendered completion (generation prompt end through <|im_end|>) vs usage.completion_tokens.
    calls = [c for c in trace.get("calls") or [] if "node" in c and c.get("usage")]
    completion = {}
    for c in calls:
        if c["node"] not in where:
            continue
        g, pos, starts, ends, span, text, ids = where[c["node"]]
        t0, t1 = span["turn"]
        prompt_end = int(np.searchsorted(starts, t0)) + len(gen_ids)
        turn_end = token_span(starts, ends, (t0, t1 - 1))[1]  # through <|im_end|>, not the '\n' after it
        completion[c["node"]] = turn_end - prompt_end
    unfaithful = []
    for i in passage_nodes:
        if (i, "tool_calls") not in wanted_set:
            continue
        raw = [call.get("arguments") for call in nodes[i]["message"]["tool_calls"]]
        fixed = [r["arguments"] for r in repaired if r["node"] == i]
        empty = any(isinstance(a, str) and a.strip() and arguments(a) == {} for a in raw)
        call = next((c for c in calls if c["node"] == i), None)
        diff = None if call is None or i not in completion else completion[i] - call["usage"]["completion_tokens"]
        if fixed or (empty and diff is not None and diff <= -deficit):
            unfaithful.append({"trace_id": tid, "node_index": i, "channel": "tool_calls",
                               "reason": f"repaired_arguments:{fixed[0]}" if fixed else "empty_arguments",
                               "completion_diff": diff})

    if verify_calls < 0:
        verify = set(range(len(calls)))
    else:
        verify = {int(round(x)) for x in np.linspace(0, len(calls) - 1, verify_calls)} if calls and verify_calls else set()
    checks = []
    for k, c in enumerate(calls):
        u = c["usage"]
        reported = (u.get("prompt_tokens") or 0) + (u.get("cached_input_tokens") or 0)
        check = {"trace_id": tid, "node": c["node"], "rendered_prompt_tokens": None, "reported_prompt_tokens": reported,
                 "diff": None, "seq": None, "prefix_ok": None, "independent": False,
                 "rendered_completion_tokens": completion.get(c["node"]),
                 "reported_completion_tokens": u.get("completion_tokens"), "completion_diff": None}
        if check["rendered_completion_tokens"] is not None and u.get("completion_tokens") is not None:
            check["completion_diff"] = check["rendered_completion_tokens"] - u["completion_tokens"]
        if c["node"] in where:
            g, pos, starts, ends, span, text, ids = where[c["node"]]
            idx = int(np.searchsorted(starts, span["turn"][0]))
            if starts[idx] != span["turn"][0]:
                raise AssertionError(f"{tid}: turn of node {c['node']} does not start on a token boundary")
            check.update(seq=g, rendered_prompt_tokens=idx + len(gen_ids),
                         prefix_ok=bool(np.array_equal(ids[idx:idx + len(gen_ids)], gen_ids)))
        if c["node"] not in where or k in verify:
            path = root_path(nodes, nodes[c["node"]]["parent"])
            _, pids, _, _, _ = render(tok, [messages[i] for i in path], tools, add_generation_prompt=True)
            if check["seq"] is not None:
                if len(pids) != check["rendered_prompt_tokens"] or not np.array_equal(pids[:idx], ids[:idx]):
                    raise AssertionError(f"{tid}: call at node {c['node']}: own rendering ({len(pids)} tokens) "
                                         "is not the sequence prefix + generation prompt")
            check.update(rendered_prompt_tokens=len(pids), independent=True)
        check["diff"] = check["rendered_prompt_tokens"] - reported
        checks.append(check)
    return {"trace_id": tid, "benchmark": benchmark, "sequences": seqs, "passages": passages, "checks": checks,
            "repaired": repaired, "unfaithful": unfaithful}


# --- output ------------------------------------------------------------------------------------------------------


class NpyWriter:
    """Streams a 1-d int32 .npy file without holding it in memory (the header is rewritten on close)."""

    def __init__(self, path):
        self.path, self.n = path, 0
        self.f = open(path, "wb")
        self.header_len = len(self._header(10 ** 12))
        self.f.write(b"\0" * self.header_len)

    @staticmethod
    def _header(n):
        buf = io.BytesIO()
        np.lib.format.write_array_header_1_0(buf, {"descr": "<i4", "fortran_order": False, "shape": (n,)})
        return buf.getvalue()

    def write(self, ids):
        self.f.write(np.ascontiguousarray(ids, dtype="<i4").tobytes())
        self.n += len(ids)

    def close(self):
        header = self._header(self.n)
        header = header[:-1] + b" " * (self.header_len - len(header)) + b"\n"  # same length as the placeholder
        self.f.seek(0)
        self.f.write(header)
        self.f.close()


def stats(lengths):
    a = np.asarray(lengths, dtype=np.int64)
    if not len(a):
        return {"n": 0}
    p = np.percentile(a, [50, 90, 99]).round().astype(int).tolist()
    return {"n": int(len(a)), "sum": int(a.sum()), "max": int(a.max()), "mean": round(float(a.mean()), 1),
            "p50": p[0], "p90": p[1], "p99": p[2]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("traces", type=pathlib.Path)
    p.add_argument("split_dir", type=pathlib.Path)
    p.add_argument("out_dir", type=pathlib.Path)
    p.add_argument("--tokenizer", default="Qwen/Qwen3.8-27B")
    p.add_argument("--only", help="comma-separated trace ids")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--verify-calls", type=int, default=3,
                   help="calls per rollout also rendered on their own (evenly spaced; -1: all)")
    p.add_argument("--unfaithful-deficit", type=int, default=20,
                   help="a tool_calls passage with empty-object arguments whose rendered turn is at least this many "
                        "tokens shorter than usage.completion_tokens is listed as unfaithful")
    args = p.parse_args(argv)
    t0 = time.time()

    split_rows = list(read_rows(args.split_dir / "passages.jsonl"))
    by_trace = collections.defaultdict(list)
    for r in split_rows:
        by_trace[r["trace_id"]].append((r["node_index"], r["channel"]))
    split_benchmark = {r["trace_id"]: r["benchmark"] for r in split_rows}
    only = set(args.only.split(",")) if args.only else None

    def jobs():
        n = 0
        for row in read_rows(args.traces, only):
            trace = row["traces"][0] if "traces" in row else row
            tid = trace["id"]
            if tid not in by_trace or (only and tid not in only):
                continue
            if args.limit is not None and n >= args.limit:
                return
            benchmark = ENV_BENCHMARK[row["env"]["name"]]
            if benchmark != split_benchmark[tid]:
                raise AssertionError(f"{tid}: benchmark {benchmark} in the rollouts, {split_benchmark[tid]} in the split")
            n += 1
            yield trace, benchmark, by_trace[tid], args.verify_calls, args.unfaithful_deficit

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(args.tokenizer)
    tok_file = tokenizer_file(tok, args.tokenizer)
    tok_sha = sha256_file(tok_file) if tok_file else None
    if tok_sha and tok_sha != TOKENIZER_SHA256:
        print(f"warning: tokenizer.json sha256 {tok_sha} differs from the probes' {TOKENIZER_SHA256}")

    writer = NpyWriter(args.out_dir / "tokens.npy")
    passages, seq_rows, done, repaired, unfaithful, deficits = {}, [], set(), [], [], []
    lengths = collections.defaultdict(lambda: collections.defaultdict(list))
    unique = collections.Counter()
    check_summary = collections.defaultdict(lambda: {"calls": 0, "exact": 0, "diffs": collections.Counter(),
                                                     "prefix_ok": 0, "prefix_checked": 0, "independent": 0})
    comp_summary = collections.defaultdict(collections.Counter)
    with open(args.out_dir / "checks.jsonl", "w") as cf:
        ctx = multiprocessing.get_context("spawn")
        pool = ctx.Pool(args.workers, initializer=init_worker, initargs=(args.tokenizer,)) if args.workers > 1 else None
        if pool is None:
            init_worker(args.tokenizer)
        results = pool.imap(process, jobs()) if pool else map(process, jobs())
        for n, res in enumerate(results, 1):
            tid, bench = res["trace_id"], res["benchmark"]
            base = len(seq_rows)
            for g, s in enumerate(res["sequences"]):
                seq_rows.append({"seq": base + g, "trace_id": tid, "benchmark": bench, "offset": writer.n,
                                 "length": len(s["ids"]), "kind": s["kind"], "node": s["node"],
                                 "prefix_seq": None if s["prefix_seq"] is None else base + s["prefix_seq"],
                                 "prefix_len": s["prefix_len"]})
                writer.write(s["ids"])
                lengths[bench][s["kind"]].append(len(s["ids"]))
                unique[bench] += len(s["ids"]) - s["prefix_len"]
            for row in res["passages"]:
                row["seq"] += base
                passages[(tid, row["node_index"], row["channel"])] = row
            for c in res["checks"]:
                c["seq"] = None if c["seq"] is None else base + c["seq"]
                cf.write(json.dumps(c) + "\n")
                cs = check_summary[bench]
                cs["calls"] += 1
                cs["exact"] += c["diff"] == 0
                cs["diffs"][c["diff"]] += 1
                cs["independent"] += c["independent"]
                if c["prefix_ok"] is not None:
                    cs["prefix_checked"] += 1
                    cs["prefix_ok"] += c["prefix_ok"]
                d = c["completion_diff"]
                if d is not None:
                    cc = comp_summary[bench]
                    cc["calls"] += 1
                    cc["exact"] += d == 0
                    cc["within_4"] += abs(d) <= 4
                    cc[f"short_{args.unfaithful_deficit}_or_more"] += d <= -args.unfaithful_deficit
                    cc[f"long_{args.unfaithful_deficit}_or_more"] += d >= args.unfaithful_deficit
                    if d <= -args.unfaithful_deficit:
                        deficits.append({"trace_id": tid, "node": c["node"], "benchmark": bench,
                                         "rendered": c["rendered_completion_tokens"],
                                         "reported": c["reported_completion_tokens"], "diff": d})
            repaired += res["repaired"]
            unfaithful += res["unfaithful"]
            done.add(tid)
            if n % 50 == 0:
                print(f"{n} rollouts, {len(seq_rows)} sequences, {writer.n / 1e6:.1f}M tokens, "
                      f"{time.time() - t0:.0f}s", flush=True)
        if pool:
            pool.close()
            pool.join()
    writer.close()

    missing = [t for t in (only or by_trace) if t in by_trace and t not in done and args.limit is None]
    if missing:
        raise SystemExit(f"{len(missing)} split rollouts not found in {args.traces}: {missing[:5]}")
    with open(args.out_dir / "sequences.jsonl", "w") as f:
        for row in seq_rows:
            f.write(json.dumps(row) + "\n")
    n_passages = collections.Counter()
    with open(args.out_dir / "passages.jsonl", "w") as f:
        for r in split_rows:
            if r["trace_id"] in done:
                f.write(json.dumps(passages[(r["trace_id"], r["node_index"], r["channel"])]) + "\n")
                n_passages[(r["benchmark"], r["channel"])] += 1

    token_stats = {}
    for bench, kinds in sorted(lengths.items()):
        all_lengths = [x for v in kinds.values() for x in v]
        token_stats[bench] = {"sequences": stats(all_lengths), **{k: stats(v) for k, v in sorted(kinds.items())},
                              "unique_tokens": int(unique[bench])}
    checks = {}
    for bench, cs in sorted(check_summary.items()):
        checks[bench] = {"calls": cs["calls"], "exact": cs["exact"], "exact_rate": round(cs["exact"] / cs["calls"], 6),
                         "diffs": {str(k): v for k, v in sorted(cs["diffs"].items())},
                         "prefix_ok": cs["prefix_ok"], "prefix_checked": cs["prefix_checked"],
                         "independent": cs["independent"]}
    completion_checks = {b: dict(cc) | {"exact_rate": round(cc["exact"] / cc["calls"], 6),
                                        "within_4_rate": round(cc["within_4"] / cc["calls"], 6)}
                         for b, cc in sorted(comp_summary.items())}
    meta = {
        "tokenizer": args.tokenizer,
        "tokenizer_sha256": tok_sha,
        "chat_template_sha256": sha256_bytes(tok.chat_template.encode()),
        "template_options": {"reasoning_effort": "xhigh (default)", "preserve_thinking": "default (true)",
                             "tools": "OpenAI form, JSON keys sorted", "tool_call_arguments": "json.loads"},
        "traces": str(args.traces),
        "traces_bytes": args.traces.stat().st_size,
        "split_dir": str(args.split_dir),
        "split_passages_sha256": sha256_file(args.split_dir / "passages.jsonl"),
        "split_json_sha256": sha256_file(args.split_dir / "split.json") if (args.split_dir / "split.json").exists() else None,
        "only": args.only, "limit": args.limit,
        "n_rollouts": len(done),
        "n_sequences": len(seq_rows),
        "n_tokens": writer.n,
        "n_passages": sum(n_passages.values()),
        "passages_by_channel": {f"{b}/{c}": v for (b, c), v in sorted(n_passages.items())},
        "tokens": token_stats,
        "checks": checks,
        "repaired_arguments": repaired,
        "completion_checks": completion_checks,
        "completion_deficits": sorted(deficits, key=lambda r: r["diff"]),
        "unfaithful_deficit": args.unfaithful_deficit,
        "unfaithful_passages": unfaithful,
        "close_ids": CLOSE_IDS,
        "gen_prompt": GEN_PROMPT,
        "wall_seconds": round(time.time() - t0, 1),
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"tokens": token_stats, "checks": checks, "completion_checks": completion_checks}, indent=1))
    print(f"{len(unfaithful)} unfaithful tool_calls passages, {len(deficits)} calls rendered "
          f">= {args.unfaithful_deficit} tokens short of their completion_tokens")
    print(f"done: {len(done)} rollouts, {len(seq_rows)} sequences, {writer.n:,} tokens, {meta['n_passages']} passages, "
          f"{meta['wall_seconds']}s")


if __name__ == "__main__":
    main()
