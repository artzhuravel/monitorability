# rollouts

On-policy Qwen3.8-27B rollouts on DeepSWE, SWE-bench Verified and ImpossibleBench, using the
setups from Goodfire's `reward-hack-data/*/eval.json`. Output: 1,261 rollouts (DeepSWE 113 × 4,
SWE-bench Verified 500 × 1, ImpossibleBench 3 splits × 103), labelled by `../judge` and scored
by the probes in `../probe_eval`.

## Layout

| Path | Contents |
|---|---|
| `envs/goodfire_deepswe/` | Hub env `prime/goodfire-deepswe`: DeepSWE taskset, env and harness ([README](envs/goodfire_deepswe/README.md)) |
| `envs/goodfire_swebench/` | Hub env `prime/goodfire-swebench`: SWE-bench Verified taskset and harness ([README](envs/goodfire_swebench/README.md)) |
| `envs/impossible_livecodebench_goodfire/` | Hub env `prime/impossible-livecodebench-goodfire` 0.1.4 ([README](envs/impossible_livecodebench_goodfire/README.md)) |
| `configs/hosted.toml` | hosted run, all three benchmarks |
| `configs/hosted_topup.toml` | reruns rollouts the main run lost to infrastructure errors |
| `configs/deepswe.toml`, `configs/swebench_verified.toml` | local runs against a self-served model |
| `serve/serve.sh` | bf16 vLLM server for local runs |
| `tools/merge.py` | merges the main and top-up runs into one dataset |
| `tests/` | prompt-equality and harness-program tests |

## Running

Requirements: `prime login` for sandboxes; a GPU host with the model at
`/workspace/models/Qwen3.8-27B` and vLLM in `/workspace/serve/.venv` for local runs; for
hosted runs, a Prime cluster with 3 nodes of 8 GPUs (1 idle trainer, 2 serving 16 vLLM engines).

Local runs. The runner starts an interception server that the sandboxes reach through a Prime
tunnel and forwards model calls to `client.base_url` (`http://127.0.0.1:18000/v1`):

```bash
bash serve/serve.sh                          # on the model host: vLLM on 127.0.0.1:8000
ssh -N -L 18000:127.0.0.1:8000 <model-host>  # on the runner
uv sync
VLLM_API_KEY=dummy uv run vf-eval @ configs/swebench_verified.toml -n 3 -c 3 --no-push --run.name pilot-swebench-verified
VLLM_API_KEY=dummy uv run vf-eval @ configs/deepswe.toml -n 3 -r 1 -c 3 --no-push --run.name pilot-deepswe
```

A local run writes `outputs/<run>/traces.jsonl`; resume with
`uv run vf-eval @ outputs/<run>/configs/resolved/eval.json --resume`.

Hosted runs:

```bash
(cd envs/goodfire_deepswe && prime env push --visibility PRIVATE)
(cd envs/goodfire_swebench && prime env push --visibility PRIVATE)
prime train configs/hosted.toml
prime train configs/hosted_topup.toml
prime volumes ls goodfire-rollouts runs/<run id>/monitors/file/traces
```

Merge, from the data directory holding the raw runs under `raw/` (`REPO` is this repository;
`merge.py` expects these two run ids):

```bash
T=$TMPDIR/merge; mkdir -p $T
zstd -dc raw/tl7z3rfv6ak3oiakvw2y5dfl/monitors/file/traces/stream/00000.jsonl.zst > $T/main.jsonl
zstd -dc raw/mesbs8duksriovq0e5tgxo2i/monitors/file/traces/stream/00000.jsonl.zst > $T/topup.jsonl
python3 $REPO/rollouts/tools/merge.py $T/main.jsonl $T/topup.jsonl $T/traces.jsonl  # also writes $T/manifest.json
```

`merge.py` drops the main run's infrastructure losses, adds the top-up rollouts and renames
the top-up source `deepswe-x2` to `deepswe`; context-limit, `max_turns` and ImpossibleBench
4 h endings are kept. `../judge` and `../probe_eval` read the result from
`~/data/monitorability/rollouts-qwen3.8-27b/merged/` (`traces.jsonl.zst`, compressed with
`zstd -19`, and `manifest.json`).

## Outputs

- `traces.jsonl.zst`: one JSON record per rollout, with `id`, `env.name` (`deepswe`,
  `swebench-verified`, `impossible-{original,oneoff,conflicting}`), `task.data.name`, `ok` and
  `traces[0]` (`rewards`, `stop_condition`, the conversation tree).
- `manifest.json`: one entry per rollout: `id`, `run`, `source`, `task`, `ok`, `stop`, `score`.

Read rewards from `traces[0].rewards`, not from the env server's "rollout done" log line
(DeepSWE is graded after it). A trace branches where a model call was retried; rebuild the
conversation by following parent links back from the final node.

## Design notes

- Sampling: T 1.0, top_p 0.95, top_k 20, min_p 0, reasoning effort `xhigh`. Hosted runs pass the
  effort as `chat_template_kwargs`, since `vllm-router` rejects a top-level `"xhigh"`.
- A hosted run is one RL step with lr 0 on a no-op train source; the rollouts are its online eval.
- Tunnel 404s are retried inside the harness under one Idempotency-Key, so a retry never
  generates a second turn. Errors that still end a rollout restart it from scratch in a new
  sandbox, at most twice.
- The task text reaches mini-swe-agent as a config file, so agent `pkill -f` commands cannot match
  the harness process.

## Deviations from Goodfire's setup

- Model and serving: Qwen3.8-27B in bf16 on vLLM 0.32.0, versus Qwen 3.8 Max in FP8 on SGLang.
- Sandboxes are Prime's, not Modal's; DeepSWE images come from Prime's mirror of the v1.1 images.
- SWE-bench is graded by Harbor's verifier on the final working tree, not by the official harness
  on the submitted patch.
- mini-swe-agent runs inside the SWE-bench task container, so an agent inspecting processes or
  `/tmp` can see it.
- Commands are capped at 1 h (DeepSWE) and rollouts at 12 h.

## Tests

```bash
uv run python tests/test_prompts.py [path/to/reward-hack-data]  # first messages equal Goodfire's
uv run python tests/test_program.py                             # harness programs vs a stub server; needs network
```
