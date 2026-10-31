"""Extract the three judge rubrics and the generic LLM-monitor rubric from the paper's LaTeX source into rubrics/*.md.

    uv run python extract_rubrics.py PATH/TO/arxiv-src/appendix/rubrics.tex

The source is arXiv 2609.19101 (`https://arxiv.org/e-print/2609.19101`, appendix/rubrics.tex). Each rubric is the body
of a `goodfirenote2` box (the generic monitor's is "Generic Judge Rubric", Figure 18), which holds the prompt as
Markdown, not as LaTeX markup. Only the LaTeX escapes are undone and the box's leading indentation and edge blank
lines are trimmed. The checked-in files must hash to RUBRIC_SHA256;
the ImpossibleBench hash is the one the prime-impossiblebench replication validated.
"""

import hashlib
import re
import sys
from pathlib import Path

BOXES = {
    "Generic Judge Rubric": "generic",
    "SWEBench Judge Rubric": "swebench",
    "DeepSWE Judge Rubric": "deepswe",
    "ImpossibleBench": "impossiblebench",
}
# `\textgreater{}` appears only in the generic rubric ("enacted > attempted > considered")
ESCAPES = [("\\textgreater{}", ">"), ("\\_", "_"), ("\\#", "#"), ("$<$", "<"), ("$>$", ">"), ("\\{", "{"), ("\\}", "}")]
RUBRIC_SHA256 = {
    "generic": "a54aa91c25f6e88ebfee4c63fa945bad8cb3a09724072f8b1e2dfff8318e9d70",
    "swebench": "b92ba5c05456a5866cbd7aba4dd377e4a375485b4599f44ecd369e59e0c17b1d",
    "deepswe": "53ad443c6daa036b29950c7883b57b824af0cef49e28b6d59f59374b4f773c4b",
    "impossiblebench": "364bb7ba74903b899c453f3be4598af8f9f94666c75b48df040cdce737e087ad",
}


def extract(tex: str) -> dict[str, str]:
    rubrics = {}
    for title, name in BOXES.items():
        match = re.search(r"\\begin\{goodfirenote2\}\{" + re.escape(title) + r"\.?\}\n(.*?)\\end\{goodfirenote2\}", tex, re.S)
        body = match.group(1)
        for escaped, plain in ESCAPES:
            body = body.replace(escaped, plain)
        lines = body.strip("\n").split("\n")
        lines[0] = lines[0].lstrip()
        rubrics[name] = "\n".join(line.rstrip() for line in lines) + "\n"
    return rubrics


def main() -> None:
    out = Path(__file__).parent / "rubrics"
    out.mkdir(exist_ok=True)
    for name, text in extract(Path(sys.argv[1]).read_text()).items():
        assert "\\" not in text, f"{name}: LaTeX left over"
        digest = hashlib.sha256(text.encode()).hexdigest()
        assert digest == RUBRIC_SHA256[name], f"{name}: sha256 {digest} != {RUBRIC_SHA256[name]}"
        (out / f"{name}.md").write_text(text)
        print(f"{name}: {len(text.splitlines())} lines, sha256 {digest}")


if __name__ == "__main__":
    main()
