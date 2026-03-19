#!/usr/bin/bash

screen -dmS gpu0 bash -c "
  ulimit -n 60001 &&
  for i in {1..100}; do
    CUDA_VISIBLE_DEVICES=0 /opt/conda/bin/python /home/marc.hoeftmann/relative_value/run.py
  done
"