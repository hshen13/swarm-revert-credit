#!/bin/bash
source "$(dirname "$0")/env.sh"
CUDA_VISIBLE_DEVICES='' "$python" -Bu "$job/install.py"
for ds in hotpot wiki; do
   choose "$ds"
   for a in S F-CS F-GS; do
      CUDA_VISIBLE_DEVICES='' "$python" -Bu -m swarm.clean_train check "$a" 1
   done
   CUDA_VISIBLE_DEVICES='' "$python" -Bu train/verify_train.py --out "$job/$ds/preflight.json" || test $? = 2
   CUDA_VISIBLE_DEVICES='' "$python" -Bu -c "import json;v=json.load(open('$job/$ds/preflight.json'));assert not v['errors'],v['errors']"
done
