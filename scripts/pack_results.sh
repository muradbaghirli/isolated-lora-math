#!/usr/bin/env bash
# On the login node: pack the small results (tables, plots, per-run metrics/configs/curves/logs, the
# post-evaluation outputs and the prompt check) of one results directory for download:
#   bash scripts/pack_results.sh                              results/ -> results_small.tar.gz
#   RESULTS=results_addition bash scripts/pack_results.sh     -> results_addition_small.tar.gz
# Predictions, adapters and the saved full model stay on the cluster
# (add --full to include predictions.jsonl too; that makes the archive ~10x bigger).
set -euo pipefail
cd "$(dirname "$0")/.."
RES="${RESULTS:-results}"
OUT="${RES}_small.tar.gz"
PATTERNS=(-name metrics.json -o -name config.json -o -name train_log.jsonl -o -name stdout.log)
if [[ "${1:-}" == "--full" ]]; then PATTERNS+=(-o -name predictions.jsonl); fi
{
    ls -d "$RES"/summary "$RES"/plots "$RES"/lr_choice.json "$RES"/alloc_blocks.json \
        "$RES"/dataset.txt 2>/dev/null || true
    find "$RES"/runs -path '*/adapter' -prune -o -type f \( "${PATTERNS[@]}" \) -print
    if [[ -d "$RES"/posteval ]]; then
        find "$RES"/posteval -maxdepth 1 -type f \( -name '*.json' -o -name '*.npz' \) -print
        find "$RES"/posteval/runs -path '*/model' -prune -o -type f \( "${PATTERNS[@]}" \) -print \
            2>/dev/null || true
    fi
    if [[ -d "$RES"/promptcheck ]]; then  # the prompt check, with its predictions (small)
        find "$RES"/promptcheck -maxdepth 1 -type f \( -name '*.json' -o -name '*.jsonl' \) -print
    fi
    ls logs/*.out 2>/dev/null || true
} > /tmp/lora_pack_list.$$
tar -czf "$OUT" -T /tmp/lora_pack_list.$$
rm -f /tmp/lora_pack_list.$$
echo "$OUT $(du -h "$OUT" | cut -f1)  md5 $(md5sum "$OUT" | cut -d' ' -f1)"
