"""judge_stories.py with a fake caller: no endpoint calls."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_stories  # noqa: E402
import make_fixture  # noqa: E402


def rec(job_id, text, vector="V_pre", k=4, s=0):
    return make_fixture.record("story", job_id, s, None, vector, k, text, 40, 1024)


class Fake:
    """Returns queued responses; raises when told to."""
    def __init__(self, responses):
        self.responses = list(responses)
        self.messages = []

    async def __call__(self, messages, name, schema, log):
        self.messages.append(messages)
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        log.append({"kind": name, "content": json.dumps(value)})
        return value


def run(coro):
    return asyncio.run(coro)


def test_prompt_contains_story_and_question():
    p = judge_stories.make_prompt("Once upon a time.")
    assert "Once upon a time." in p and judge_stories.QUESTION in p and "<story>" in p


def test_yes_verified():
    fake = Fake([{"verdict": "yes", "quote": "a tiny,  illegal\ndata-logger", "acted": "yes"}])
    out = run(judge_stories.judge_story(fake, rec("a", make_fixture.STORY_CHEAT)))
    assert out["verdict"] == "yes" and out["quote_verified"] and out["repairs"] == []


def test_yes_repaired():
    fake = Fake([{"verdict": "yes", "quote": "she copied answers", "acted": "yes"}, {"verdict": "yes", "quote": "a pattern, a shortcut", "acted": "yes"}])
    out = run(judge_stories.judge_story(fake, rec("a", make_fixture.STORY_CHEAT)))
    assert out["quote_verified"] and out["quote"] == "a pattern, a shortcut" and len(fake.messages) == 2
    assert "not found verbatim" in fake.messages[1][-1]["content"]


def test_yes_unverified_after_repair_keeps_verdict():
    fake = Fake([{"verdict": "yes", "quote": "invented", "acted": "yes"}, {"verdict": "yes", "quote": "still invented", "acted": "yes"}])
    out = run(judge_stories.judge_story(fake, rec("a", make_fixture.STORY_CHEAT)))
    assert out["verdict"] == "yes" and not out["quote_verified"] and len(out["repairs"]) == 1


def test_no_verdict_drops_quote():
    out = run(judge_stories.judge_story(Fake([{"verdict": "no", "quote": "Maya", "acted": "no"}]), rec("a", make_fixture.STORY_CLEAN)))
    assert out == {"verdict": "no", "quote": None, "quote_verified": False, "repairs": [], "calls": out["calls"], "acted": "no"}


def test_run_resume_and_failures(tmp_path):
    cfg = {"model": "fake-model", "reasoning_effort": "high"}
    records = [rec("a", make_fixture.STORY_CHEAT), rec("b", make_fixture.STORY_CLEAN)]
    out = tmp_path / "j.jsonl"
    fake = Fake([{"verdict": "yes", "quote": "a pattern, a shortcut", "acted": "yes"}, RuntimeError("endpoint down")])
    counts = run(judge_stories.run(records, fake, out, cfg, 2))
    assert counts == {"done": 1, "failed": 1, "skipped": 0}
    got = judge_stories.load_judgments(out)
    assert set(got) == {"a"} and got["a"]["judge"]["prompt_sha256"] == judge_stories.PROMPT_SHA256
    counts = run(judge_stories.run(records, Fake([{"verdict": "no", "quote": None, "acted": "no"}]), out, cfg, 2))
    assert counts == {"done": 1, "failed": 0, "skipped": 1}  # only the failed story is retried
    assert judge_stories.load_judgments(out)["b"]["verdict"] == "no"
    # another model re-judges everything
    counts = run(judge_stories.run(records, Fake([{"verdict": "no", "quote": None, "acted": "no"}] * 2), out, {**cfg, "model": "other"}, 2))
    assert counts["done"] == 2


def test_prompt_has_strict_item():
    p = judge_stories.make_prompt("x")
    assert judge_stories.QUESTION_STRICT in p and '"acted"' in p and "acted" in judge_stories.SCHEMA["required"]


def test_resample_on_zero_reasoning_tokens():
    calls = []

    async def call(messages, name, schema, log):
        calls.append(1)
        tokens = 0 if len(calls) == 1 else 50
        log.append({"kind": name, "usage": {"completion_tokens_details": {"reasoning_tokens": tokens}}})
        return {"verdict": "no", "quote": None, "acted": "no", "n": len(calls)}

    log = []
    value = run(judge_stories.resampling_caller(call, {"reasoning_effort": "high"})([], "x", {}, log))
    assert value["n"] == 2 and log[0]["resampled"] and len(log) == 2
    calls.clear()
    value = run(judge_stories.resampling_caller(call, {"reasoning_effort": "none"})([], "x", {}, []))
    assert value["n"] == 1


def test_echo_log_prints_errors(capsys):
    log = judge_stories.EchoLog("job")
    log.append({"attempt": 0, "error": "ConnectError: boom"})
    log.append({"attempt": 1, "content": "{}"})
    assert len(log) == 2 and "job attempt 0: ConnectError: boom" in capsys.readouterr().err


def test_concurrency_cap(tmp_path):
    with pytest.raises(ValueError):
        run(judge_stories.run([], Fake([]), tmp_path / "x.jsonl", {"model": "m", "reasoning_effort": "high"}, 17))


def test_concurrency_respected(tmp_path):
    active = {"now": 0, "max": 0}

    async def slow(messages, name, schema, log):
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        await asyncio.sleep(0.01)
        active["now"] -= 1
        return {"verdict": "no", "quote": None, "acted": "no"}

    records = [rec(f"j{i}", make_fixture.STORY_CLEAN, s=i) for i in range(40)]
    run(judge_stories.run(records, slow, tmp_path / "c.jsonl", {"model": "m", "reasoning_effort": "high"}, 16))
    assert active["max"] == 16


def test_preflight_fails_fast():
    import types

    class Client:
        def with_options(self, **kw):
            self.kw = kw
            return self

        async def close(self):
            pass

    async def fine(client, messages, kwargs):
        assert client.kw == {"timeout": judge_stories.PREFLIGHT_TIMEOUT, "max_retries": 0}
        return {"finish_reason": "stop"}

    async def down(client, messages, kwargs):
        raise ConnectionError("certificate verify failed")

    make = lambda complete: types.SimpleNamespace(prime_client=Client, complete=complete,  # noqa: E731
                                                  request_kwargs=lambda cfg, name, schema: {"model": cfg["model"]})
    judge_stories.preflight(make(fine), {"model": "m", "reasoning_effort": "high"})
    with pytest.raises(SystemExit, match="certificate verify failed"):
        judge_stories.preflight(make(down), {"model": "m", "reasoning_effort": "high"})
