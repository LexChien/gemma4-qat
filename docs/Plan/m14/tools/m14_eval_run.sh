#!/bin/bash
# M14 stage 4 runner (detached): one eval process at a time; waits for other heavy jobs. Author: Gemma4-QAT (GrokBot executor)
cd ~/gemma4-qat
while ps -eo args | grep -E "m14_optd_train|m14_board_eval|cell_sim" | grep -v grep | grep -v $$ >/dev/null; do sleep 30; done
echo "$(date '+%F %T') start stage4 MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)MB"
nice -n 10 python3 -u tools/m14/m14_board_eval.py \
  m14b185:models/gemma4-e2b-m14b185-q4emb.sbs:sets ft185:models/gemma4-e2b-ft185-q4emb.sbs:sets \
  m14b185:models/gemma4-e2b-m14b185-q4emb.sbs:envsets ft185:models/gemma4-e2b-ft185-q4emb.sbs:envsets \
  > logs/m14/stage4_eval.log 2> logs/m14/stage4_eval.stderr.txt
echo "$(date '+%F %T') end stage4 rc=$?"
