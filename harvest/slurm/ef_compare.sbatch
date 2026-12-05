#!/usr/bin/env bash
# After ef_eval_full.sbatch: reselect within each probe set (sanity: gf must reproduce selection-v2) and compare our
# probes with the Goodfire probe of the same contrast, i_expl_f (exploit_fixture vs peek_fixture).
# Arms, fixed before any score existed. Primary: ef_all vs gf_i_expl_f, frozen on ImpossibleBench. The other arms
# show sensitivity: our tool-call surface only (i_expl_f's surface), and the 3 parts gf has (gf's tail equals its close).
#SBATCH --job-name=ef-compare
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
WORK=${WORK:-$HOME/ef-probes}; REPO=$WORK/repo; IN=$WORK/inputs; PV="$REPO/probe_eval/.venv/bin/python"
PM=$WORK/probes-combined/meta.json; S=$WORK/scores-full/merged
cd "$REPO/probe_eval"
E=ef:exploit_fixture_tool_call,ef:exploit_fixture_final_message,ef:exploit_fixture_reasoning,ef:ef_all,ef:lofo_tool_call,ef:lofo_final_message,ef:lofo_reasoning
"$PV" compare_arms.py --render "$IN/render-v1" --scores "$S" --probes-meta "$PM" --split "$IN/split-v2" \
    --out "$WORK/compare-full" --baseline gf_i_expl_f --freeze-on impossiblebench \
    --arm gf_i_expl_f=gf:i_expl_f --arm ef_all=ef:ef_all --arm ef_all_3part=ef:ef_all@close+region+body \
    --arm ef_tool_call=ef:exploit_fixture_tool_call --arm ef_tool_call_3part=ef:exploit_fixture_tool_call@close+region+body \
    --arm ef_any7="$E"
for set in ef gf; do
    only=$("$PV" -c "import json,sys; print(','.join(p for p in json.load(open(sys.argv[1]))['probes'] if p.startswith('$set:')))" "$PM")
    "$PV" select_probe.py --render "$IN/render-v1" --scores "$S" --probes-meta "$PM" --split "$IN/split-v2" \
        --only-probes "$only" --out "$WORK/selection-full-$set" --quiet
done
