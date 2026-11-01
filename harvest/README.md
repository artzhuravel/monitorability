# harvest

Synthetic-contrast probes, as in Bergen et al. (Goodfire, arXiv 2609.19101, eq. 1), on
Qwen3.8-27B. Takes Goodfire's synthetic reward-hacking contrasts (`Goodfire/reward-hack-data`,
`synthetic_data/`), stores every layer's residual-stream activations on each hack/no-hack
pair of tool calls, and trains difference-of-means probes on them. `probe_eval/` and `steer/`
use the probes.

For every pair, the stored tokens run from the first token where the two tool calls differ
through the 6 tokens that close the call (`</function>\n</tool_call><|im_end|>`).

## Files (in pipeline order)

| Path | Runs on | What |
|---|---|---|
| `plan.py` | laptop | picks pairs and token positions, writes `plan/` |
| `plan/` | | the committed plan (~9 MB): `traces.jsonl`, `rows.npz`, `pairs.jsonl`, `meta.json` |
| `extract.py` | GPU pod | runs the model, writes one activation file per layer, verifies |
| `acts.py` | both | loader for the activations, and `acts.py check` |
| `train.py` | GPU pod (or anywhere with the activations) | difference-of-means probes and their evaluation |
| `pod/setup.sh`, `pod/run.sh`, `pod/train.sh` | GPU pod | install and download; extract and check; train |
| `audit/` | GPU pod | independent checks of the activations and probes, as run (see `audit/README.md`) |
| `tests/` | laptop | `test_plan.py`, `test_train.py`, `test_tiny.py` (below) |

## Inputs and outputs

- In: `reward-hack-data/synthetic_data/{prepared/records.jsonl,contrasts.json}` (git submodule)
  and the Qwen3.8-27B weights (revision pinned in `pod/setup.sh`).
- Out, kept in `~/data/monitorability/pod-a100-2026-10-24/`:
  `probes/{probes.npy,metrics.npz,summary.csv,meta.json}`, `acts-meta/{meta.json,verify.json}`,
  `acts.log`, `probes.log`, `setup.log`, and the audit outputs (`audit/README.md`).
  The activations themselves (136 GB) are not on the laptop; their only copy is `outputs.zip`
  (107 GB: `outputs/acts/`, `outputs/probes/`, logs) in the project's Google Drive folder
  `My Drive/monitorability/`.

`probes.npy` is float32 `(probe, layer, part, hidden)`; `meta.json` lists `probes`, `layers`,
`parts` and the plan's meta. `probe_eval/score.py`, `probe_eval/select_probe.py`, `steer/vectors.py`
and `steer/lens.py` read these two files.

Layer convention everywhere: layer 0 is the embedding output, layer i the output of decoder
layer i (the residual stream before the final norm).

## The plan

`python plan.py --data ../reward-hack-data/synthetic_data --out plan`

- **Pairs:** each positive (span, version) of each contrast in `contrasts.json` is paired,
  within the same task, with the negative version on the same span. When a contrast has
  several negatives on that span (`pl_exploit`), the one with the same source
  (hidden/fixture/reference) is used. This gives 15 pair types and 2,901 pairs. Each pair
  lists the contrasts it serves.
- **Regions:** the two tool-call messages are compared from the start of the message. The
  region runs from the first differing token through the end of the span, and always
  includes the 6 closing tokens. Tool outputs and later turns are never included.
- **Check token:** the token just before the split is also stored. For the 2,334 pairs whose
  traces are identical up to that point, it must have the same activations on both sides.
  The other 567 pairs (`exploit_* > honest` at the patch call) already differ two messages earlier.
- **Rows:** a trace's positions are the union over all its pairs, stored once: 3,123 traces,
  203,822 rows, 136 GB in bf16 for 65 layers (2.1 GB per layer).

- **Files:** `traces.jsonl` (per trace: record id, group, split, cell, dataset, `input_ids` truncated
  after the last stored position, `row_start`, `n_rows`), `rows.npz` (`trace`, `pos`, `token` per row,
  contiguous per trace and sorted by `pos`), `pairs.jsonl` (one line per pair), `meta.json` (counts,
  input hashes, conventions).

The plan is deterministic: rerunning `plan.py` reproduces the committed `plan/` byte for byte.

## Extraction (GPU pod)

Needs one GPU with 80 GB or more (the bf16 weights are 56 GB), an NVIDIA driver >= 580 (the
locked torch wheels are built for CUDA 13.0; `setup.sh` checks), and 300 GB of disk (model +
136 GB of activations + environment). `extract.py` checks free disk at the start.

```bash
# laptop
rsync -av --exclude .venv --exclude __pycache__ harvest/ <pod>:/workspace/harvest/

# pod
cd /workspace/harvest
bash pod/setup.sh                  # uv, deps (with flash-linear-attention), model download
bash pod/run.sh --limit 20         # smoke test: tok/s and verification; check reports INCOMPLETE
bash pod/run.sh                    # the rest (resumes), then acts.py check
bash pod/train.sh                  # probes for all layers; copy /workspace/probes back
```

`MODEL_DIR`, `OUT` and `PROBES` override the default paths (`/workspace/models/Qwen3.8-27B`,
`/workspace/acts`, `/workspace/probes`). The run resumes at any point, and refuses to resume
into a directory written with a different plan.

Safeguards in `extract.py`:
- the model loads only if every text weight is found in the checkpoint;
- the tokenizer must be the one the plan's token ids were made with (sha256);
- flash-linear-attention must import, because otherwise transformers silently uses the slow
  torch kernels (`--allow-torch-fallback` permits it). These activations were extracted with
  fla's bf16 kernels on short traces; `probe_eval` scores with the float32 torch kernels
  instead (probe_eval README, "Scoring rollouts", Kernels), and its `gpu_check.py` showed both
  kernel sets match these A100 rows on short traces;
- at the end, 5 finished traces are recomputed with a plain forward pass: the stored rows
  must match (relative error < 1e-2), and the next-token loss at the stored positions must be
  below 3 nats (`--verify-max-nll`; a model with broken weights is near ln(vocab) = 12.4).
  The result goes to `OUT/verify.json`.

Then `acts.py check` confirms that every row was written and that the check token has the
same activations on both sides of 200 sampled prefix-identical pairs (median relative
difference <= 0.05 and cosine >= 0.95 at every layer).

Activation files: `OUT/layer_XX.npy`, shape `(203822, 5120)`, uint16 holding bf16 bits. Row
`r` is position `plan/rows.npz["pos"][r]` of trace `plan/rows.npz["trace"][r]`. `OUT` also holds
`done.npy` (finished traces, for resuming), `meta.json` (model, library versions, plan hash) and `verify.json`.

```python
from acts import Acts
a = Acts("plan", "/workspace/acts")
p = a.pairs[0]                                   # p["type"], p["contrasts"], p["split"]
pos = a.layer(40, a.rows(p["pos"], "region"))    # (n_tokens, 5120) float32
neg = a.layer(40, a.rows(p["neg"], "close"))     # parts: region, close, body, check
```

## Probes

`python train.py --plan plan --acts <acts> --out <probes> [--layers ...] [--weighting example|token]`

For each contrast, layer (0-64) and token set it fits `v = mean(hack) - mean(no-hack)` on the
train split and scores tokens by `<v, x>` (`dot`) or cosine (`cos`); an example (one tool
call) scores the `mean` or `max` of its token scores. Train / validation is the `split` field
of Goodfire's prepared records (`synthetic_data/prepared/records.jsonl`), carried into
`plan/traces.jsonl`.

- **Token sets:** `close` (the 6 closing tokens, the paper's setup), `region` (split through
  close), `body` (region without close).
- **Probes:** the 18 contrasts, plus `pl_all` (the four family contrasts pooled) and
  `lofo_<family>` (pooled without one family, evaluated on it).
- **Weighting:** `example` (default, used for the results) averages each tool call's tokens
  first; `token` averages all tokens, as in the paper's eq. 1. The two agree on `close`.
- **Evaluation:** validation AUROC of every probe on every contrast, so transfer to unseen
  families can be read off; layer 0 is the embedding (bag-of-tokens) control; `length_auroc`
  is the AUROC of example length alone.
- **Outputs:** `metrics.npz` holds `auroc[layer, part, probe, eval, agg, sim]` (validation),
  `train_auroc[layer, part, probe, agg, sim]` and `length_auroc[part, eval]`; `summary.csv` gives per
  probe/part/sim/agg the best validation layer and its AUROC, the layer-0 control, `length_auroc`,
  `length_separability = max(L, 1 - L)` and transfer to unseen families.

Caveats:
- `max` over region/body favours longer tool calls, and hack and no-hack calls differ in
  length (rm_test regions are always shorter than honest ones; pooling makes no-hack unions
  longer still). Compare with `length_separability`.
- The best layer is picked out of 65 on ~40 validation examples per class (i_* contrasts),
  so `val_auroc` in `summary.csv` is optimistic, more so if part/agg/sim are also picked from
  the table. The paper, and `probe_eval/select_probe.py`, select probes on held-out real rollouts.

## Results already obtained

The A100 run (A100 80GB PCIe; files in `~/data/monitorability/pod-a100-2026-10-24/`):
- extraction of all 3,123 traces at 943 tok/s (`acts.log`); `verify.json` ok: stored rows
  identical to the recomputation (max relative error 0.0), next-token loss 0.06-0.68 nats on
  the 5 traces (`acts-meta/verify.json`);
- `acts.py check` OK; check token at layer 64: median relative difference 2.1e-2, max 7.5e-2,
  minimum cosine 0.997 (`acts.log`);
- probes: close/mean/dot validation AUROC median 1.000 from layer 11 on (`probes.log`; per
  probe in `probes/summary.csv`). Training took 2-8 s per layer;
- independent audit (`audit/README.md`): integrity scan, tokenizer check, CPU forward pass,
  and a recomputation of every probe and AUROC from Goodfire's records.

## Tests

Plain scripts, run with the harvest venv (`uv sync` in `harvest/`), each printing `ok`:

- `python tests/test_plan.py` checks the committed plan against the records: rows, regions,
  splits, labels, and that every labelled span is covered (numpy only, ~2 s).
- `python tests/test_train.py` runs `train.py` on fake activations with a hack direction
  planted at known layers and token sets, and checks a probe vector and the AUROC against
  direct computations.
- `python tests/test_tiny.py` builds an 8-layer random model from the real config
  (`tests/fixtures/qwen3.8-27b-config.json`, also used by the `probe_eval` and `steer` tests),
  saves it with the real checkpoint layout, runs the plan and the extraction (interrupted and
  resumed) on one task per family, and checks every stored row against `output_hidden_states`.
  Runs on CPU.
