#!/bin/bash
# train each RMA adapter as soon as its phase-1 (oracle) policy exists
source "$(dirname "$0")/env.sh"; cd "$DP_ROOT"
pending="concat_0 concat_1 concat_2 film_0 film_1 film_2"
while [ -n "$pending" ]; do
  rest=""
  for job in $pending; do inj=${job%_*}; s=${job#*_}
    if [ -f runs/dp_oracle_${inj}_s$s.pt ]; then
      echo "$(date +%H:%M) rma $inj s$s"; python3 train_rma.py --policy runs/dp_oracle_${inj}_s$s.pt --seed $s --tag ${inj}_s$s > logs/rma_${inj}_s$s.log 2>&1
    else rest="$rest $job"; fi
  done
  pending=$rest; [ -n "$pending" ] && sleep 60
done; echo "$(date +%H:%M) all adapters done"
