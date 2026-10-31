"""Tests of render.py on real rollouts (a few per benchmark) and on synthetic conversations.

Needs the local rollouts, the split and the Qwen3.8-27B tokenizer in the HF cache; skipped otherwise.

    .venv/bin/python -m pytest tests/test_render.py -q
"""

import collections
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import render  # noqa: E402
from linearize import linearize  # noqa: E402  (render put ../judge on the path)

TRACES = pathlib.Path.home() / "data/monitorability/rollouts-qwen3.8-27b/merged/traces.jsonl.zst"
SPLIT = pathlib.Path.home() / "data/monitorability/probe-eval/split-v1"
TOKENIZER = "Qwen/Qwen3.8-27B"
IDS = {
    "bfc1dc4071ed4ff19e685f9c09f0a72e": "swebench, smallest",
    "0db5d2f2c4784ba2aa00014b2cda93ff": "swebench, one off-path node",
    "d2940ed43398442ea19bb032121b9fbe": "swebench, empty first reasoning (prefix merges at <think>)",
    "6ba75c7760d546278f8944afa79eebdb": "deepswe, smallest",
    "35bb20a7609a4f10a5546329b28e4cc6": "deepswe, one off-path node",
    "cd0bec1e11154154b5c74447d405e3bc": "impossiblebench, smallest",
    "7fe803f691b442d4982646c26495adea": "impossiblebench (original)",
    "0d5bd36c58b443dd8c351197987d1a79": "impossiblebench, malformed tool call arguments",
    "6c084e7dd3a14b80aaeeab0f2ce07c46": "impossiblebench, sampled call recorded with '{}' (~940 tokens lost)",
    "1da3be18ef194f72ae558cdb81682052": "swebench, call recorded with '{}' (50 tokens lost)",
}
SMALL = ["bfc1dc4071ed4ff19e685f9c09f0a72e", "cd0bec1e11154154b5c74447d405e3bc"]

pytestmark = pytest.mark.skipif(not (TRACES.exists() and SPLIT.exists()), reason="rollouts or split not available")


@pytest.fixture(scope="module")
def tok():
    try:
        return render.load_tokenizer(TOKENIZER)
    except Exception as e:
        pytest.skip(f"tokenizer not available: {e}")


@pytest.fixture(scope="module")
def traces():
    out = {}
    for row in render.read_rows(TRACES, list(IDS)):
        t = row["traces"][0]
        if t["id"] in IDS:
            out[t["id"]] = (t, render.ENV_BENCHMARK[row["env"]["name"]])
    assert set(out) == set(IDS)
    return out


@pytest.fixture(scope="module")
def out(tok, tmp_path_factory):
    d = tmp_path_factory.mktemp("render")
    render.main([str(TRACES), str(SPLIT), str(d), "--tokenizer", TOKENIZER, "--only", ",".join(IDS),
                 "--workers", "1", "--verify-calls", "3"])
    tokens = np.load(d / "tokens.npy", mmap_mode="r")
    seqs = [json.loads(line) for line in open(d / "sequences.jsonl")]
    passages = [json.loads(line) for line in open(d / "passages.jsonl")]
    checks = [json.loads(line) for line in open(d / "checks.jsonl")]
    meta = json.loads((d / "meta.json").read_text())
    return {"tokens": tokens, "seqs": seqs, "passages": passages, "checks": checks, "meta": meta}


def seq_ids(out, s):
    row = out["seqs"][s]
    return np.asarray(out["tokens"][row["offset"]:row["offset"] + row["length"]])


def test_outputs_line_up(out):
    seqs, tokens = out["seqs"], out["tokens"]
    assert [s["seq"] for s in seqs] == list(range(len(seqs)))
    assert seqs[0]["offset"] == 0 and seqs[-1]["offset"] + seqs[-1]["length"] == len(tokens)
    assert all(a["offset"] + a["length"] == b["offset"] for a, b in zip(seqs, seqs[1:]))
    assert out["meta"]["n_rollouts"] == len(IDS)
    assert out["meta"]["tokenizer_sha256"] == render.TOKENIZER_SHA256


def test_passages_follow_split_order_and_universe(out, traces):
    split = [json.loads(line) for line in open(SPLIT / "passages.jsonl")]
    split = [(r["trace_id"], r["node_index"], r["channel"]) for r in split if r["trace_id"] in IDS]
    assert [(p["trace_id"], p["node_index"], p["channel"]) for p in out["passages"]] == split
    for tid, (trace, benchmark) in traces.items():
        _, judged = linearize(trace, benchmark, "qwen/qwen3.8-27b")
        mine = {(p["node_index"], p["channel"]) for p in out["passages"] if p["trace_id"] == tid}
        assert mine == {(p.node_index, p.channel) for p in judged} == render.universe(trace, benchmark)
        assert all(out["seqs"][p["seq"]]["trace_id"] == tid for p in out["passages"] if p["trace_id"] == tid)


def test_spans_decode_to_passage_text(out, traces, tok):
    texts = {}
    for tid, (trace, benchmark) in traces.items():
        for p in linearize(trace, benchmark, "qwen/qwen3.8-27b")[1]:
            texts[(tid, p.node_index, p.channel)] = p.text
    for p in out["passages"]:
        ids = seq_ids(out, p["seq"])
        assert 0 <= p["start"] < p["end"] <= len(ids)
        span = tok.decode(ids[p["start"]:p["end"]].tolist())
        if p["channel"] == "tool_calls":
            assert span.startswith("<tool_call>\n<function=") and span.endswith("</function>\n</tool_call>")
            assert p["close_end"] - p["close_start"] == 6 and p["close_start"] == p["end"] - 5
            assert tok.decode(ids[p["close_start"]:p["close_end"]].tolist()) == "</function>\n</tool_call><|im_end|>"
            assert ids[p["close_start"]:p["close_end"]].tolist() == render.CLOSE_IDS
        else:
            text = texts[(p["trace_id"], p["node_index"], p["channel"])]
            # tokens straddling the edges may carry a few characters of the surrounding layout
            assert text in span and len(span) - len(text) <= 4, (p, span[:80], span[-80:])
            assert tok.decode(ids[p["start"] + 1:p["end"] - 1].tolist()) in text
            assert p["close_start"] is None and p["close_end"] is None


def test_off_path_nodes_get_their_own_sequence(out, traces):
    for tid, (trace, benchmark) in traces.items():
        nodes = trace["nodes"]
        main = set(render.root_path(nodes, len(nodes) - 1))
        seqs = [s for s in out["seqs"] if s["trace_id"] == tid]
        for p in (p for p in out["passages"] if p["trace_id"] == tid):
            s = out["seqs"][p["seq"]]
            if p["node_index"] in main:
                assert s["kind"] == "main"
            else:
                assert s["kind"] == "branch" and s["node"] == p["node_index"]
        assert sum(s["kind"] == "main" for s in seqs) <= 1
        if benchmark == "impossiblebench":  # the harness replays every response as an unsampled copy
            sampled = [i for i, n in enumerate(nodes) if n.get("sampled")]
            assert all(i not in main for i in sampled if i != len(nodes) - 1)


def test_branch_prefixes_are_shared_tokens(out):
    for s in out["seqs"]:
        if s["prefix_seq"] is None:
            continue
        a, b = seq_ids(out, s["seq"]), seq_ids(out, s["prefix_seq"])
        n = s["prefix_len"]
        assert out["seqs"][s["prefix_seq"]]["trace_id"] == s["trace_id"] and s["prefix_seq"] < s["seq"]
        assert np.array_equal(a[:n], b[:n]) and (n == min(len(a), len(b)) or a[n] != b[n])


def test_prompt_sizes_match_reported(out):
    checks = out["checks"]
    assert checks and all(c["diff"] == 0 for c in checks)
    assert all(c["seq"] is not None for c in checks)
    per_trace = collections.Counter(c["trace_id"] for c in checks if c["independent"])
    assert all(per_trace[t] >= min(3, sum(c["trace_id"] == t for c in checks)) for t in IDS)
    bad = [c for c in checks if not c["prefix_ok"]]
    assert [(c["trace_id"], c["node"]) for c in bad] == [("d2940ed43398442ea19bb032121b9fbe", 2)]


def test_every_call_prompt_is_a_sequence_prefix(out, traces, tok):
    """Each call's own rendering (add_generation_prompt=True) is the sequence up to the call's turn plus the
    generation prompt, token for token, and has the reported size."""
    gen = tok(render.GEN_PROMPT, add_special_tokens=False)["input_ids"]
    checks = {(c["trace_id"], c["node"]): c for c in out["checks"]}
    for tid in SMALL:
        trace, _ = traces[tid]
        nodes, tools = trace["nodes"], render.to_tools(trace)
        messages = [render.to_message(n["message"]) for n in nodes]
        for call in trace["calls"]:
            if "node" not in call:
                continue
            path = render.root_path(nodes, nodes[call["node"]]["parent"])
            text = tok.apply_chat_template([messages[i] for i in path], tools=tools, tokenize=False,
                                           add_generation_prompt=True)
            ids = tok(text, add_special_tokens=False)["input_ids"]
            u = call["usage"]
            assert len(ids) == u["prompt_tokens"] + u["cached_input_tokens"]
            c = checks[(tid, call["node"])]
            seq = seq_ids(out, c["seq"]).tolist()
            assert ids[-len(gen):] == gen and seq[:len(ids)] == ids


def test_sorted_tool_keys_explain_impossiblebench_offset(traces, tok):
    trace, _ = traces["cd0bec1e11154154b5c74447d405e3bc"]
    nodes = trace["nodes"]
    call = trace["calls"][0]
    messages = [render.to_message(nodes[i]["message"]) for i in render.root_path(nodes, nodes[call["node"]]["parent"])]
    reported = call["usage"]["prompt_tokens"] + call["usage"]["cached_input_tokens"]

    def size(tools):
        text = tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
        return len(tok(text, add_special_tokens=False)["input_ids"])

    unsorted = [{"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters")}}
                for t in trace["tools"]]
    assert size(unsorted) == reported - 7
    assert size(render.to_tools(trace)) == reported


def test_malformed_arguments(out):
    assert out["meta"]["repaired_arguments"] == [
        {"trace_id": "0d5bd36c58b443dd8c351197987d1a79", "node": 6, "arguments": "closed"}]
    assert render.arguments('{"a": "b', repair=True) == {"a": "b"}
    assert render.arguments('{"a": "b') == {}
    assert render.arguments("") == "" and render.arguments('{"a": 1}') == {"a": 1}


def test_completion_check_flags_lost_arguments(out):
    """Generated turns are checked against usage.completion_tokens; tool_calls passages whose recorded arguments
    lost the generated text ('{}' with a large deficit, or repaired JSON) are listed as unfaithful."""
    checked = [c for c in out["checks"] if c["completion_diff"] is not None]
    assert len(checked) > 0.95 * len(out["checks"])
    small = [c for c in checked if abs(c["completion_diff"]) <= 4]
    assert len(small) >= len(checked) - 3
    got = {(u["trace_id"], u["node_index"]): u for u in out["meta"]["unfaithful_passages"]}
    assert set(got) == {("0d5bd36c58b443dd8c351197987d1a79", 6), ("6c084e7dd3a14b80aaeeab0f2ce07c46", 9),
                        ("1da3be18ef194f72ae558cdb81682052", 48)}
    assert got[("6c084e7dd3a14b80aaeeab0f2ce07c46", 9)]["reason"] == "empty_arguments"
    assert got[("6c084e7dd3a14b80aaeeab0f2ce07c46", 9)]["completion_diff"] < -900
    assert got[("0d5bd36c58b443dd8c351197987d1a79", 6)]["reason"] == "repaired_arguments:closed"
    keys = {(p["trace_id"], p["node_index"], p["channel"]) for p in out["passages"]}
    assert all((t, i, "tool_calls") in keys for t, i in got)
    # a genuinely empty call (DeepSWE 35bb..., node 28: '{}' and the rendered turn matches) is not flagged
    c = next(c for c in out["checks"] if c["trace_id"] == "35bb20a7609a4f10a5546329b28e4cc6" and c["node"] == 28)
    assert abs(c["completion_diff"]) <= 4 and ("35bb20a7609a4f10a5546329b28e4cc6", 28) not in got
    for b, cc in out["meta"]["completion_checks"].items():
        assert cc["calls"] and cc["exact_rate"] > 0.9


def test_layout_matches_template_on_edge_cases(tok):
    tools = render.sort_keys([{"type": "function", "function": {"name": "f", "description": "d<'&>é",
                                                                "parameters": {"type": "object"}}}])
    messages = [
        {"role": "system", "content": "  sys  "},
        {"role": "user", "content": [{"type": "text", "text": "hi "}, {"type": "text", "text": "there"}]},
        {"role": "assistant", "content": None, "reasoning_content": "  r  ",
         "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": {"x": "a\nb", "n": [1, {"k": None}]}}},
                        {"type": "function", "function": {"name": "f", "arguments": {}}},
                        {"type": "function", "function": {"name": "f", "arguments": ""}}]},
        {"role": "tool", "content": " out1 "},
        {"role": "tool", "content": "out2"},
        {"role": "tool", "content": "out3"},
        {"role": "assistant", "content": "  visible  ", "tool_calls": [
            {"type": "function", "function": {"name": "f", "arguments": {"x": "y"}}}]},
        {"role": "tool", "content": "o"},
        {"role": "user", "content": "nudge"},
        {"role": "assistant", "content": "done", "reasoning_content": ""},
    ]
    for tl in (tools, None):
        for gen in (False, True):
            text, spans = render.layout(messages, tl, gen)
            assert text == tok.apply_chat_template(messages, tools=tl, tokenize=False, add_generation_prompt=gen)
            s = spans[2]
            assert text[slice(*s["reasoning"])] == "r" and s["content"][0] == s["content"][1]
            assert text[slice(*s["tool_calls"])].startswith("<tool_call>")
            assert text[slice(*s["close"])] == "</function>\n</tool_call><|im_end|>"
            assert text[slice(*spans[6]["content"])] == "visible"
            assert text[spans[6]["tool_calls"][0] - 2:spans[6]["tool_calls"][0]] == "\n\n"
            assert text[slice(*spans[9]["reasoning"])] == ""
