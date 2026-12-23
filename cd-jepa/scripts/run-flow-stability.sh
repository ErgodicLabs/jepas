#!/usr/bin/env bash
set -euo pipefail

assets=${1:?Usage: bash cd-jepa/scripts/run-flow-stability.sh /path/to/existing/jepas [seed ...]}
shift
if (( $# == 0 )); then
    set -- 42 43 44
fi
processed="$assets/cd-jepa/data/processed_v3"
backbone="$assets/cd-jepa/runs/v3_scaled_infonce_ep2_3/best.pt"
context="$assets/cd-jepa/runs/v4_page_context/best.pt"
patches="$processed/page_context/panel_patches_p2.safetensors"
for file in "$backbone" "$context" "$patches" "$processed/eval/cloze_manga_val.parquet"; do
    if [[ ! -r "$file" ]]; then
        printf 'Missing or unreadable: %s\n' "$file" >&2
        exit 1
    fi
done

out=$(mktemp -d "$assets/cd-jepa/runs/v5_stability.XXXXXXXX")
printf 'Writing stability runs to %s\n' "$out"
for seed in "$@"; do
    for arm in masked unmasked; do
        flags=()
        if [[ "$arm" == unmasked ]]; then
            flags+=(--no-mask-duplicates)
        fi
        uv run cdjepa train-flow \
            --runs-dir "$out" --run-name "$seed-$arm" --seed "$seed" \
            --processed-dir "$processed" --backbone-checkpoint "$backbone" \
            --init-context-from "$context" --patch-cache "$patches" --patch-pool 2 \
            --compile --epochs 1 --batch-size 512 --queue-size 4096 \
            --lr-flow 5e-4 --lr-context 1.5e-4 --eval-steps 25 \
            --stability-probe-size 512 "${flags[@]}"
    done
done
