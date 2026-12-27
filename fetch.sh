#!/usr/bin/env bash
set -eu
mkdir -p data
download() {
  if [ ! -s "$2" ]; then
    curl -fsSL --retry 4 "$1" -o "$2.part"
    mv "$2.part" "$2"
  fi
}
for split in validation train test; do
  download "https://huggingface.co/api/datasets/dronefreak/HRSID/parquet/default/$split/0.parquet" "data/hr_$split.parquet"
done
