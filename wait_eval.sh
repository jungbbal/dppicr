#!/bin/bash
# evaluate every row as soon as its inputs exist; a row is done when results/eval_<tag>.json exists
source "$(dirname "$0")/env.sh"; cd "$DP_ROOT"
run() { tag=$1; shift; [ -f results/eval_$tag.json ] && return 0; echo "$(date +%H:%M) eval $tag"; python3 evaluate.py "$@" --tag $tag > logs/eval_$tag.log 2>&1; }
for round in $(seq 1 400); do
  left=0
  for s in 0 1 2; do
    if [ -f runs/dp_none_na_s$s.pt ]; then run none_s$s --policy runs/dp_none_na_s$s.pt; else left=1; fi
    if [ -f runs/bc_none_na_s$s.pt ]; then run bc_none_s$s --policy runs/bc_none_na_s$s.pt --conds id; else left=1; fi
    for inj in concat film; do
      if [ -f runs/dp_oracle_${inj}_s$s.pt ]; then run oracle_${inj}_s$s --policy runs/dp_oracle_${inj}_s$s.pt; else left=1; fi
      if [ -f runs/dp_picr_${inj}_s$s.pt ]; then
        run picr_${inj}_s$s --policy runs/dp_picr_${inj}_s$s.pt
        run picr_${inj}_stale_s$s --policy runs/dp_picr_${inj}_s$s.pt --conds jump --stale
      else left=1; fi
      if [ -f runs/dp_oracle_${inj}_s$s.pt ] && [ -f runs/rma_${inj}_s$s.pt ]; then
        run rma_${inj}_s$s --policy runs/dp_oracle_${inj}_s$s.pt --zsrc rma --adapter runs/rma_${inj}_s$s.pt
        run rma_${inj}_stale_s$s --policy runs/dp_oracle_${inj}_s$s.pt --zsrc rma --adapter runs/rma_${inj}_s$s.pt --conds jump --stale
      else left=1; fi
    done
  done
  [ $left -eq 0 ] && break; sleep 60
done; echo "$(date +%H:%M) all evaluations done"
