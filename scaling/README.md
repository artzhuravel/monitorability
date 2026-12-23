# scaling

How many synthetic training pairs does a difference-of-means probe need? The probes are retrained on nested random
subsets of Goodfire's hack/no-hack pairs (whole tasks at a time, 1% to 100%, 10 draws), with one family varied at a
time, and at fixed budgets spread over 1 to 12 pair types (`harvest/subsets.py`). Each direction is scored with its
probe's best scoring rule (`probe_eval/scaling.py configs`) on the 521 held-out evaluation rollouts of `split-v2`
(`probe_eval/score.py`, one A100). The report gives AUROC against pairs per pair type, the gap to the full-data
probe, and power-law fits (`scaling.py analyze`).

## Run

```bash
scaling/prepare.sh                  # laptop: render, scoring rules, A100 time estimate, upload stage
scaling/launch.sh POD start         # check the stage, preflight, upload (~0.7 GB), start pod/run.sh in tmux
scaling/launch.sh POD status        # stages, failure, warnings, scoring tok/s and ETA
scaling/launch.sh POD logs
scaling/launch.sh POD pull          # once DONE: results, checked against the pod's manifest
```

`POD` is `root@1.2.3.4`, `root@1.2.3.4:22022` or the provider's whole `"ssh -p 22022 root@1.2.3.4"`. The pod
needs one 80 GB GPU (an A100: the reference check below is tight), NVIDIA driver >= 580 and 350 GB free in
`/workspace`. `start` resumes after a failure; `start --from STAGE` redoes a stage and the ones after it (the
scores are kept unless subsets produces other directions, float noise aside).
`probe_eval/.venv/bin/python -m pytest scaling/tests` runs the three scripts against stub tools, and
`probe_eval/tests/test_scaling_end_to_end.py` runs the pod's subsets, score, compact and analyze commands on CPU.

| Step | Where | Time | Output |
|---|---|---|---|
| `prepare.sh` | laptop | ~2 min render, ~15 min rules | `render-scaling-v1/`, `scaling-prep-v1/` (`configs.json`, `plan.txt`, `stage/`) |
| setup | pod | 0.3-0.5 h | venvs, model at the pinned revision, inputs checked against `inputs.sha256` |
| extract | pod | ~0.5 h | `/workspace/acts` (136 GB, as `harvest/pod/run.sh`), `acts.py check` |
| subsets | pod | minutes | `probes-scaling/`; stops if the f = 1 directions do not reproduce the original probes |
| score | pod | ~8.3 h (7-9.6) | `scores-scaling/` (~50 GB, stays on the pod); longest tree first, then all, verified |
| compact, analyze | pod | ~0.5 h | `compact/` (each direction's own layer, ~3 GB), `report/` |
| manifest | pod | minutes | `MANIFEST.sha256` over what `pull` brings back |

Everything goes into `~/data/monitorability/probe-eval/`: `pull` writes `scaling-v1/` with `probes-scaling/`
(`meta.json`, `synthetic.{json,csv}`, `probes.npy`), `compact/`, `report/` (`report.md`, `report.json`,
`directions.csv`), `logs/`, `MANIFEST.sha256`, and `pipeline/` (markers, not in the manifest). It says "SAFE TO
TERMINATE THE POD" only when every file matches. The analysis can be rerun on the laptop from `compact/`:

```bash
O=~/data/monitorability/probe-eval; S=$O/scaling-v1
probe_eval/.venv/bin/python probe_eval/scaling.py analyze --render $O/render-scaling-v1 --compact $S/compact \
    --probes-meta $S/probes-scaling/meta.json --synthetic $S/probes-scaling/synthetic.json --split $O/split-v2 \
    --out $S/report-local
```

## Cost

The estimate is `score.py --plan-shards 1` on the render: 56.9M tokens to run, 4.5e18 FLOPs. The RTX PRO 6000 run
reached 211 effective TFLOP/s (2,630 tok/s); `prepare.sh` assumes 150 on an A100 (`A100_TFLOPS`), so ~8.3 h of
scoring (1,900 tok/s) and ~10 h of pod time in all. `status` shows the measured rate once scoring starts.

## Settings

Environment variables for `launch.sh start`, passed to the pod: `CHUNK` (8192; 4096 if the longest tree runs out of
memory), `DELETE_ACTS=1` (drop the activations once subsets is ok), `SUBSETS_ARGS` (e.g. `"--draws 5"`), `N_BOOT`
(1000), `SEED` (0), `MIN_FREE_GB` (350). Local ones: `TAG` (v1, names the local folders), `FORCE=1` (pull over
another run), `A100_TFLOPS` (`prepare.sh`). Markers and logs on the pod are in `/workspace/scaling-pipeline/`,
outputs in `/workspace/scaling-out/`.
