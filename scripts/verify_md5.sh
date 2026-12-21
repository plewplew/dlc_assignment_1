#!/usr/bin/env bash
# Check data/raw/MachineLearningCSV.zip against the official MachineLearningCSV.md5.
# Usage: bash scripts/verify_md5.sh
set -euo pipefail
cd "$(dirname "$0")/../data/raw"
if [[ ! -f MachineLearningCSV.zip || ! -f MachineLearningCSV.md5 ]]; then
  echo "Put MachineLearningCSV.zip and MachineLearningCSV.md5 (official CIC-IDS2017 page,"
  echo "folder CIC-IDS-2017/CSVs) into data/raw/ first." >&2
  exit 1
fi
expected=$(grep -oE '[0-9a-fA-F]{32}' MachineLearningCSV.md5 | head -1 | tr 'A-F' 'a-f')
actual=$(md5sum MachineLearningCSV.zip | cut -d' ' -f1)
echo "expected: $expected"
echo "actual  : $actual"
if [[ "$expected" == "$actual" ]]; then echo "MD5 OK"; else echo "MD5 MISMATCH" >&2; exit 2; fi
# Per-CSV MD5 inside the archive, to compare with reports/results/raw_file_md5.csv
python3 - <<'PY'
import hashlib, zipfile
with zipfile.ZipFile("MachineLearningCSV.zip") as z:
    for n in sorted(z.namelist()):
        if n.endswith(".csv"):
            print(hashlib.md5(z.read(n)).hexdigest(), n)
PY
