#!/usr/bin/env bash
# Test A text monitor: judge/testa_monitor.py on SWE-bench, then DeepSWE (two passes; the second retries units that
# failed), then testa_monitor_score.py. One LLM call per unit; the endpoint comes from OPENAI_API_KEY and OPENAI_BASE_URL.
#   PYTHON=judge/.venv/bin/python two_tests/testa_monitor_run_all.sh OUT
# Env: PYTHON (default python), MODEL (the monitor's name at your endpoint), MONITORABILITY_DATA, TRACES (rollouts), TESTA_INPUTS (units.jsonl, gf_features.npz).
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python}
DATA=${MONITORABILITY_DATA:-$HOME/data/monitorability}
TRACES=${TRACES:-$DATA/rollouts-qwen3.8-27b/merged/traces.jsonl.zst}
TESTA_INPUTS=${TESTA_INPUTS:-$DATA/probe-eval/two-tests-2026-12-04/testa-monitor}
OUT=${1:?usage: testa_monitor_run_all.sh OUT}
mkdir -p "$OUT/run"
for pass in 1 2; do
  for b in swebench deepswe; do
    echo "$(date -u) pass $pass $b start" >> "$OUT/run_all.log"
    "$PY" "$REPO/judge/testa_monitor.py" "$OUT/run/$b" "$TRACES" --benchmark "$b" \
      ${MODEL:+--model "$MODEL"} --units "$TESTA_INPUTS/units.jsonl" >> "$OUT/run_$b.log" 2>&1
    echo "$(date -u) pass $pass $b exit $?" >> "$OUT/run_all.log"
  done
done
echo "$(date -u) scoring" >> "$OUT/run_all.log"
"$PY" "$REPO/two_tests/testa_monitor_score.py" --data "$DATA" --testa-inputs "$TESTA_INPUTS" \
  --monitor-run "$OUT/run" --out "$OUT" > "$OUT/score.log" 2>&1
echo "$(date -u) score exit $?" >> "$OUT/run_all.log"
