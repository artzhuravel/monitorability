# harvest/audit

Independent checks of the harvested activations and the probes, as run on the A100 pod
(`pod-a100-2026-10-24`), copied here byte for byte except for shortened module docstrings in
`integrity.py` and `fwd_cpu.py`. Paths are hard-coded to the pod (`/workspace/...`); these
scripts are not maintained or tested. Outputs and logs are in
`~/data/monitorability/pod-a100-2026-10-24/` (below: `D/`).

| Script (copied from) | What it checks | Output | Result |
|---|---|---|---|
| `integrity.py` (`D/`) | every layer file (shape, NaN/Inf, zero rows, norms); layer 0 against the embedding matrix for all 203,822 rows; check token on all 2,334 prefix-identical pairs (and the 567 others as a sensitivity control) | `D/integrity.{log,json}` | 0 non-finite and 0 zero rows; 0 layer-0 rows differ from `embed_tokens[token]`; check token median relative difference <= 2.1e-2 and minimum cosine >= 0.97 at every layer |
| `tokcheck.py` (`D/`) | Goodfire's `input_ids` against the Qwen3.8-27B tokenizer and chat template | not logged | |
| `recompute2.py` (`D/audit/recompute/`) | recomputes pairs, regions, rows, example counts, probe vectors and every AUROC from Goodfire's records and the raw activations, without `plan.py`, `acts.py` or `train.py` | `D/audit/recompute/run{1,2,3}.log` | same 2,901 pairs, 0 region and 0 token mismatches; at layers 1, 12, 33, 40, 52, 64 probe vectors match to cosine 1.000000000 (relative L2 < 4e-8) and all 6,348 validation AUROCs per layer match exactly (`run2.log`, `run3.log`). At layer 0 (embeddings) vectors and AUROCs differ; `D/audit/recompute/diag0.log` finds tied validation scores behind every differing entry (181 of them on a near-zero close-part vector: the 6 closing tokens are the same in every example), and 52 `val_auroc_layer0` cells of `probes/summary.csv` affected |
| `fwd_cpu.py` (`D/audit/fidelity/`) | an independent CPU bf16 forward pass (torch kernels, eager attention, the full checkpoint class) of 4 traces, compared with the stored rows | `D/audit/fidelity/{fwd_bf16.log,forward_bf16.json,mine_bf16_trace*.npy}` | per-row median relative difference <= 3.7e-2 at every layer; next-token loss 0.19-1.44 nats |
| `fwd_fp32ref.py` (`D/audit/fidelity/`) | an fp32-compute reference for 3 of those traces, against both the stored rows and the CPU bf16 run | `D/audit/fidelity/{fwd_fp32ref.log,fp32ref.json}` | stored and CPU bf16 rows are equally far from fp32 (layer 64 median 2.4-3.0e-2); the rare outlier rows are far from fp32 in both runs, so they are bf16 sensitivity, not a harvesting error |
| `nll_stored.py` (`D/audit/fidelity/`) | next-token loss computed from the stored layer-64 rows (final norm + LM head from the checkpoint) | not logged | |

`probe_eval/make_gpu_ref.py` builds the GPU reference `probe-eval/gpu-ref-v2` from
`forward_bf16.json` and `mine_bf16_trace*.npy`, and `probe_eval/score.py`'s `_NOISE` levels come
from the same CPU run.

Not imported (still in `D/`): `audit/recompute/recompute.py` (superseded by `recompute2.py`);
`recheck.py`, `audit/fidelity-gf/eq1.py`, `audit/codereview/cr_*.py` (earlier recomputations
of the same probes); `audit/recompute/diag0.py` (the layer-0 diagnosis above);
`audit/fidelity-gf/lens.py` (superseded by `steer/lens.py`); `audit/inventory/crc.py` (file
checksums); `rollouts.py` (an early renderer, superseded by `probe_eval/render.py`).
