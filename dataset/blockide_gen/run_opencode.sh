#!/bin/bash
# Downloads, converts and deletes the OpenCodeInstruct shards one by one (needs pyarrow on PYTHONPATH).
cd "$(dirname "$0")"; RAW=../raw/hf; mkdir -p $RAW
for i in $(seq -w 0 49); do
  [ -s out/opencode/oci_$i.jsonl ] && continue
  f=$RAW/oci_$i.parquet
  curl -sfL --retry 5 -C - -o $f "https://huggingface.co/datasets/nvidia/OpenCodeInstruct/resolve/main/data/train-000$i-of-00050.parquet" || { echo "shard $i download failed"; continue; }
  python -W ignore convert_opencode.py $f && rm -f $f
done
wc -l out/opencode/*.jsonl | tail -1
