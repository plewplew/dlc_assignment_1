#!/usr/bin/env bash
# FALLBACK ONLY. The official archive (MachineLearningCSV.zip + .md5) is behind a registration
# form on the CIC-IDS2017 page, so it cannot be scripted. This downloads the same eight
# MachineLearningCVE CSVs from a public Hugging Face mirror (c01dsnap/CIC-IDS2017) into
# data/raw/MachineLearningCVE/ and checks them against the SHA-256 values in
# scripts/mirror_sha256.txt. Prefer the official zip; state the source in the report.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/MachineLearningCVE
cd data/raw/MachineLearningCVE
base="https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/main"
while read -r sha name; do
  for attempt in 1 2 3 4 5; do
    curl -sS -L --http1.1 -C - --retry 5 -o "$name" "$base/$name" && break || sleep 3
  done
done < ../../../scripts/mirror_sha256.txt
sha256sum -c ../../../scripts/mirror_sha256.txt
