#!/usr/bin/env bash
# Run every program from the repository root and compare its last line with RESULT: PASS.
# About 27 minutes in all on a laptop.
cd "$(dirname "$0")" || exit 1
status=0
for f in \
    code/figures/boundary.py \
    code/model/fixed_lag.py \
    code/model/mean_age.py \
    code/three_goods/three_goods.py \
    code/all_goods/optimal_allocation.py \
    code/all_goods/long_cycles.py \
    code/all_goods/section71_table.py \
    code/global/global_paths.py \
    code/forward/equal_speeds.py \
    code/forward/mixed_modes.py \
    code/time_domain/time_domain_checks.py \
    code/lib/split_constants.py \
    code/appendix_a/thmA1_spiral.py \
    code/appendix_a/propA2_boxes.py \
    code/appendix_b/thmB1_constants.py \
    code/appendix_b/thmB1_inequality1.py \
    code/appendix_b/thmB1_inequality2.py \
    code/appendix_b/thmB1_gap.py \
    code/appendix_b/thmB2_corner.py \
    code/appendix_b/thmB2_cover.py \
    code/appendix_b/thmB2_scores.py \
    code/appendix_c/lemC1_shape.py \
    code/appendix_c/lemC2_C4_constants.py \
    code/appendix_c/propC5_bridge.py \
    code/appendix_c/propC6_ties.py \
    code/appendix_c/propC6_long.py \
    code/appendix_d/own_quotes.py \
    code/appendix_e/forward_expansion.py \
    code/appendix_e/crossing_index.py \
    code/appendix_e/index_switch.py \
    ; do
  out=$(python3 -I -B "$f" 2>&1 | tr -d '\r' | tail -n 1)
  echo "$f: $out"
  [ "$out" = "RESULT: PASS" ] || status=1
done
exit $status
