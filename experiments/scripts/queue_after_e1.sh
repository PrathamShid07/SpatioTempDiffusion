#!/bin/bash
# waits for the E1 waiter chain (pid given) and the gate-cache build, then runs EXP-3 (vg) and EXP-2 (v1) LOSO chains sequentially
cd /Users/ps07/Desktop/GenAi
while kill -0 $1 2>/dev/null; do sleep 20; done
until grep -q "done train" experiments/logs/c7_gate_cache.out; do sleep 20; done
export VG_RES_SCALE=$(.venv-model/bin/python experiments/scripts/vg_res_scale.py)
echo "VG_RES_SCALE=$VG_RES_SCALE" 
for f in study_area_05 study_area_08 study_area_07 study_area_06 study_area_04 study_area_03; do
  .venv-model/bin/python experiments/scripts/train_loso.py --variant vg --opt date=none --fold $f --steps 2000 --tag gate
done
for f in study_area_05 study_area_08 study_area_07 study_area_06 study_area_04 study_area_03; do
  .venv-model/bin/python experiments/scripts/train_loso.py --variant v1 --opt date=none --fold $f --steps 2000 --tag reltime
done
