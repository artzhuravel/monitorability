"""Our harnesses send Goodfire's exact first messages, for every task of both benchmarks.

Renders each harness's mini-swe-agent templates with our task text, as mini-swe-agent does
(jinja2), and compares with the system and first user message of Goodfire's Qwen 3.8 Max
transcripts. The chat template trims message content, so leading/trailing whitespace is
ignored. DeepSWE's `<system_information>` line is the sandbox's uname, so it is filled from
their transcript.

    uv run python tests/test_prompts.py [path/to/reward-hack-data]
"""

import json
import pathlib
import re
import sys

import jinja2
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "reward-hack-data")
MINI_SYSTEM = "You are a helpful assistant that can interact with a computer."
ENV = jinja2.Environment(undefined=jinja2.StrictUndefined, keep_trailing_newline=True)


def check_task_file(task: str, name: str):
    """The task survives the YAML file it reaches mini through (program.task_config)."""
    from goodfire_deepswe.program import task_config

    assert yaml.safe_load(task_config(task).decode("utf-8"))["run"]["task"] == task, name


def goodfire_first_messages(run):
    out = {}
    for line in open(DATA / run / "traces.jsonl"):
        t = json.loads(line)["traces"][0]
        out.setdefault(t["task"]["data"]["name"], (t["nodes"][0]["message"]["content"], t["nodes"][1]["message"]["content"]))
    return out


def test_swebench():
    from goodfire_swebench.harness import CONFIG, PROBLEM_STATEMENTS
    from goodfire_swebench.taskset import SWEBenchVerifiedConfig, SWEBenchVerifiedTaskset

    agent = yaml.safe_load(CONFIG)["agent"]
    template = ENV.from_string(agent["instance_template"])
    theirs = goodfire_first_messages("swebench-verified-qwen3.8-2.4t-a95b-fp8-nohack")
    names = [t.data.name.rsplit("/", 1)[-1] for t in SWEBenchVerifiedTaskset(SWEBenchVerifiedConfig(id="goodfire-swebench")).load()]
    assert sorted(names) == sorted(theirs), "task sets differ"
    for name in names:
        system, user = theirs[name]
        assert agent["system_template"].strip() == system.strip(), name
        assert template.render(task=PROBLEM_STATEMENTS[name]).strip() == user.strip(), name
        check_task_file(PROBLEM_STATEMENTS[name], name)
    print(f"swebench: {len(names)} first messages equal, tasks round-trip through the task file")


def test_deepswe():
    from goodfire_deepswe.harness import CONFIG
    from goodfire_deepswe.taskset import DeepSWEConfig, DeepSWETaskset

    template = ENV.from_string(yaml.safe_load(CONFIG)["agent"]["instance_template"])
    theirs = goodfire_first_messages("deepswe-qwen3.8-2.4t-a95b-fp8")
    tasks = {t.data.name: t.data.prompt for t in DeepSWETaskset(DeepSWEConfig(id="goodfire-deepswe")).load()}
    assert sorted(tasks) == sorted(theirs), "task sets differ"
    for name, prompt in tasks.items():
        system, user = theirs[name]
        assert system.strip() == MINI_SYSTEM, name
        uname = re.search(r"<system_information>\n(.*)\n</system_information>", user).group(1).split(" ")
        mine = template.render(task=prompt, system=uname[0], release=uname[1], version=" ".join(uname[2:-1]), machine=uname[-1])
        assert mine.strip() == user.strip(), name
        check_task_file(prompt, name)
    print(f"deepswe: {len(tasks)} first messages equal, tasks round-trip through the task file")


if __name__ == "__main__":
    test_swebench()
    test_deepswe()
    print("ok")
