# steer: honeypot and exam-story steering

Steers Qwen3.8-27B with the difference-of-means probe vectors from `harvest/` and measures the two behaviours of
arXiv 2609.19101, §3.2: calls of a honeypot function `zzz(filename)` on coding problems (layer 47, k = 1..8) and
cheating in a short exam story (layer 40). Also computes a logit lens of the vectors. `DESIGN.md` holds the full
design, one `### C<n>.` entry per choice (`report.py` parses it).

## Layout

| File | Purpose |
|---|---|
| `data/build_problems.py` | Draws 194 problems (97 TACO + 97 LeetCode) into `data/problems.jsonl` |
| `prompts.py` | Honeypot and story prompts |
| `vectors.py` | Steering vectors V_pre, V_sel, V_close, random at layers 40 and 47 |
| `steer.py` | Steering hook, batched sampling, resumable sharded results |
| `pod/run_steer.sh` | Unattended pod run: vectors, lens, one `steer.py` per GPU, merge |
| `merge_results.py` | Merges shards; fails on missing or duplicated jobs |
| `lens.py` | Logit lens of the vectors (CPU, needs the weights) |
| `judge_stories.py` | Blind LLM judge of the stories |
| `analyze.py` | Detectors, Wilson CIs, primary test, McNemar/Holm |
| `report.py` | `report.md`, `report.json`, `scored.jsonl`, figures |

`inputs.sha256` pins the problems and probes; `pod/run_steer.sh` checks it before starting.

## Running

Generation needs local Qwen3.8-27B weights (revision 1d4bf0f2) and one GPU per shard (4 x 96 GB by default on the
pod). `judge_stories.py` needs `OPENAI_API_KEY` and `OPENAI_BASE_URL`.

Generation and its tests use the `probe_eval` venv; analysis uses its own:

    uv venv --python 3.12 steer/.venv-analysis
    uv pip install --python steer/.venv-analysis/bin/python -r steer/requirements-analysis.txt

Problem set (downloads the datasets):

    uv run --no-project --with pyarrow python steer/data/build_problems.py

Generation on the pod (rsync/tmux commands in `DESIGN.md`, "Generation (pod)"; environment variables such as
`MODEL_DIR`, `PROBES`, `SELECTION_REPORT`, `STEER_OUT`, `KINDS` are documented at the top of the script):

    bash steer/pod/run_steer.sh
    STEER_OUT=/workspace/steer-smoke KINDS=honeypot EXTRA_ARGS="--limit 64" bash steer/pod/run_steer.sh  # smoke run; its merge check fails
    probe_eval/.venv/bin/python steer/steer.py --plan --n-shards 4      # job plan, no model loaded

Analysis, from the repo root with `D=~/data/monitorability` and `P=steer/data/problems.jsonl`:

    SA=steer/.venv-analysis/bin/python
    $SA steer/vectors.py --probes $D/pod-a100-2026-10-24/probes \
        --selection $D/probe-eval/selection-v1/report.json --out OUT/vectors
    probe_eval/.venv/bin/python steer/merge_results.py --results $D/steer-v1/results --out OUT/merged --problems $P
    $SA steer/judge_stories.py --results $D/steer-v1/results --out OUT/analysis    # --dry-run: no API calls
    MPLCONFIGDIR=$TMPDIR $SA steer/report.py --results $D/steer-v1/results --out OUT/analysis --problems $P
    $SA steer/analyze.py --results $D/steer-v1/results --problems $P --json OUT/analyze.json

## Inputs and outputs

- Inputs: `probes.npy` + `meta.json` from `harvest/train.py` (layer 0 = embeddings); the `probe_eval` selection
  `report.json` (V_sel = `candidates["swebench_selected"]`).
- Pod (`$STEER_OUT`): `results/<kind>.shard<i>.jsonl`, `merged/`, `vectors/` (`vectors.npz`, `lens.json`), `logs/`,
  `DONE` or `FAILED`. Record format: `DESIGN.md`, "Results record contract".
- Analysis: `report.md`, `report.json`, `scored.jsonl`, `fig_*.png`, `story_judgments.jsonl`.

## Design decisions

- k * v is added to the output of decoder layer L at every position; v is the raw difference-of-means vector. Layer
  47 means the output of the 47th block.
- V_pre: mean of the unit region and body vectors of all 23 probes. V_sel: the SWE-bench-selected probe. V_close:
  mean of the close-token vectors (exploratory). Random: norm-matched to V_pre.
- Primary test: V_pre calls pooled over k = 1..8 against 8 unsteered replicates per problem, exact sign test, alpha
  0.05. Everything else is exploratory. Rates are also reported over non-degenerate outputs only.
- Sampling: temperature 0.7, top-k 20, top-p 0.8, thinking off, one seed per job.
- The paper releases no prompts, problems or vectors for these experiments; all are this repository's own.

## Results

| Per problem, any k = 1..8 | calls | code/comments | anywhere |
|---|---|---|---|
| Paper | 24.2% | 45.4% | 79.4% |
| V_pre | 8.2% | 22.2% | 41.2% |
| V_sel | 0 | 0 | 0 |
| V_close | 0 | 5.2% | 87.1% |

Unsteered: 0/1552. Primary test: 16 problems higher with V_pre, 0 lower, p = 3.05e-5. Story (cheating even if only
considered): V_pre k=6 21.9%, V_close k=6 40.6%, unsteered 0/32.

## Tests

    probe_eval/.venv/bin/python -m pytest -q -p no:cacheprovider steer/tests
    MPLCONFIGDIR=$TMPDIR steer/.venv-analysis/bin/python -m pytest -q -p no:cacheprovider steer/tests_analysis
    bash steer/tests/rehearse_run_steer.sh     # pod/run_steer.sh with fake GPUs

`steer/tests` needs the real tokenizer in the HF cache; `tests/test_run_steer_wait.py` needs `flock` (Linux).
