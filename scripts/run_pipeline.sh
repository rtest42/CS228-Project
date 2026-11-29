#!/usr/bin/env bash
# Usage (from project root):  ./scripts/run_pipeline.sh
set -euo pipefail

CP="target/classes:target/dependency/*"
PKG="edu.sjsu.cs228.fingerprint"
run() { java -cp "$CP" "$PKG.$1" "${@:2}"; }

crop=(80 60 50 40 30 20 10)
blur=(0.5 1 1.5 2 2.5 3 3.5 4)
noise=(5 10 20 30 40 50 60 80)

# 1. Import clean dataset
run FingerprintImporter --dataset CASIA-FingerprintV5 --path "data/CASIA-FingerprintV5(BMP)" --dpi 512

# 2. Generate degraded copies
run DegradeCrop "${crop[@]}"
run DegradeRandom window "${crop[@]}"
run DegradeBlur "${blur[@]}"
run DegradeRandom noise "${noise[@]}"

degraded=()
for p in "${crop[@]}";  do degraded+=("CASIA-crop$p"); done
for p in "${crop[@]}";  do degraded+=("CASIA-rwin$p"); done
for s in "${blur[@]}";  do degraded+=("CASIA-blur$s"); done
for s in "${noise[@]}"; do degraded+=("CASIA-noise$s"); done

# 3. Import degraded sets
for n in "${degraded[@]}"; do
    run FingerprintImporter --dataset "$n" --path "data/$n" --dpi 512
done

# The importer arguments are `--dataset`, `--path`, `--dpi`, `--extensions` and `--pattern`.
# The evaluator takes the dataset name as its only argument and writes `results/<dataset>.csv`.

mkdir -p logs

# 4. Evaluate
for n in CASIA-FingerprintV5 "${degraded[@]}"; do
    run FingerprintEvaluator "$n" | tee "logs/$n.log"
done

# 5. Plot (argument 40 = threshold)
python3 plot.py 40
