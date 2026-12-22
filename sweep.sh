#!/bin/bash
# usage: bash sweep.sh <phase>   phase A = none + oracle rows + bc;  B = picr rows (needs runs/picr_s*.pt);  R = rma adapters;  E = evaluation
source "$(dirname "$0")/env.sh"; cd "$DP_ROOT"
STEPS=${STEPS:-60000}; P=${P:-4}
phase=$1; list=logs/cmds_$phase.txt; : > $list
case $phase in
  A) for s in 0 1 2; do
       echo "python3 train_dp.py --z none --seed $s --steps $STEPS > logs/dp_none_s$s.log 2>&1" >> $list
       echo "python3 train_dp.py --z oracle --inject concat --seed $s --steps $STEPS > logs/dp_oracle_concat_s$s.log 2>&1" >> $list
       echo "python3 train_dp.py --z oracle --inject film --seed $s --steps $STEPS > logs/dp_oracle_film_s$s.log 2>&1" >> $list
       echo "python3 train_dp.py --arch bc --z none --seed $s --steps 15000 > logs/bc_none_s$s.log 2>&1" >> $list
     done ;;
  B) for s in 0 1 2; do
       echo "python3 train_dp.py --z picr --inject concat --seed $s --steps $STEPS > logs/dp_picr_concat_s$s.log 2>&1" >> $list
       echo "python3 train_dp.py --z picr --inject film --seed $s --steps $STEPS > logs/dp_picr_film_s$s.log 2>&1" >> $list
     done ;;
  R) for s in 0 1 2; do for inj in concat film; do
       echo "python3 train_rma.py --policy runs/dp_oracle_${inj}_s$s.pt --seed $s --tag ${inj}_s$s > logs/rma_${inj}_s$s.log 2>&1" >> $list
     done; done ;;
  E) for s in 0 1 2; do
       echo "python3 evaluate.py --policy runs/dp_none_na_s$s.pt --tag none_s$s > logs/eval_none_s$s.log 2>&1" >> $list
       echo "python3 evaluate.py --policy runs/bc_none_na_s$s.pt --conds id --tag bc_none_s$s > logs/eval_bc_s$s.log 2>&1" >> $list
       for inj in concat film; do
         echo "python3 evaluate.py --policy runs/dp_oracle_${inj}_s$s.pt --tag oracle_${inj}_s$s > logs/eval_oracle_${inj}_s$s.log 2>&1" >> $list
         echo "python3 evaluate.py --policy runs/dp_picr_${inj}_s$s.pt --tag picr_${inj}_s$s > logs/eval_picr_${inj}_s$s.log 2>&1" >> $list
         echo "python3 evaluate.py --policy runs/dp_picr_${inj}_s$s.pt --conds jump --stale --tag picr_${inj}_stale_s$s > logs/eval_picr_${inj}_stale_s$s.log 2>&1" >> $list
         echo "python3 evaluate.py --policy runs/dp_oracle_${inj}_s$s.pt --zsrc rma --adapter runs/rma_${inj}_s$s.pt --tag rma_${inj}_s$s > logs/eval_rma_${inj}_s$s.log 2>&1" >> $list
         echo "python3 evaluate.py --policy runs/dp_oracle_${inj}_s$s.pt --zsrc rma --adapter runs/rma_${inj}_s$s.pt --conds jump --stale --tag rma_${inj}_stale_s$s > logs/eval_rma_${inj}_stale_s$s.log 2>&1" >> $list
       done
     done ;;
esac
echo "phase $phase: $(wc -l < $list) jobs, $P at a time"
cat $list | xargs -P $P -I{} bash -c "{}"
echo "phase $phase done $(date)"
