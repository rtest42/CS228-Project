#!/usr/bin/env bash
# Usage (from project root): ./scripts/run_pipeline.sh

set -euo pipefail

CP="target/classes:target/dependency/*"
PKG="edu.sjsu.cs228.fingerprint"

# --------------------------------------------------
# Load experiment.properties
# --------------------------------------------------

CONFIG_FILE="src/main/resources/experiment.properties"

if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "Error: $CONFIG_FILE not found in project root." >&2
    exit 1
fi

declare -A config

while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line#"${line%%[![:space:]]*}"}"

    [[ -z "$line" || "$line" == \#* ]] && continue

    if [[ "$line" == *=* ]]; then
        key="${line%%=*}"
        value="${line#*=}"

        key="${key//[[:space:]]/}"
        value="${value//[[:space:]]/}"

        config["$key"]="$value"
    fi
done < "$CONFIG_FILE"

get_config() {
    local key="$1"

    if [[ -z "${config[$key]:-}" ]]; then
        echo "Error: Missing configuration property: $key" >&2
        exit 1
    fi

    printf '%s' "${config[$key]}"
}

# --------------------------------------------------
# Parse configuration
# --------------------------------------------------

dataset=$(get_config "dataset")
dataset_path=$(get_config "dataset.path")
dpi=$(get_config "dpi")

IFS=',' read -r -a crop <<< "$(get_config "crop.percents")"
IFS=',' read -r -a window <<< "$(get_config "window.percents")"
IFS=',' read -r -a blur <<< "$(get_config "blur.sigmas")"
IFS=',' read -r -a noise <<< "$(get_config "noise.sigmas")"

threshold=$(get_config "threshold")

# --------------------------------------------------
# Java execution helper
# --------------------------------------------------

run() {
    local cls="$1"
    shift

    echo ""
    echo "Running $cls $*"

    java -cp "$CP" "$PKG.$cls" "$@"
}

# --------------------------------------------------
# 1. Import clean dataset
# --------------------------------------------------

run FingerprintImporter \
    --dataset "$dataset" \
    --path "$dataset_path" \
    --dpi "$dpi"

# --------------------------------------------------
# 2. Generate degraded copies
# --------------------------------------------------

run DegradeCrop "${crop[@]}"
run DegradeRandom window "${window[@]}"
run DegradeBlur "${blur[@]}"
run DegradeRandom noise "${noise[@]}"

# --------------------------------------------------
# Build degraded dataset names
# --------------------------------------------------

degraded=()

for p in "${crop[@]}"; do
    degraded+=("CASIA-crop$p")
done

for p in "${window[@]}"; do
    degraded+=("CASIA-rwin$p")
done

for s in "${blur[@]}"; do
    degraded+=("CASIA-blur$s")
done

for s in "${noise[@]}"; do
    degraded+=("CASIA-noise$s")
done

# --------------------------------------------------
# 3. Import degraded datasets
# --------------------------------------------------

for n in "${degraded[@]}"; do
    run FingerprintImporter \
        --dataset "$n" \
        --path "data/$n" \
        --dpi "$dpi"
done

# --------------------------------------------------
# 4. Evaluate datasets
# --------------------------------------------------

mkdir -p logs

datasets=("$dataset" "${degraded[@]}")

for n in "${datasets[@]}"; do
    echo ""
    echo "Evaluating $n"

    run FingerprintEvaluator "$n" | tee "logs/$n.log"
done

# --------------------------------------------------
# 5. Generate plots
# --------------------------------------------------

echo ""
echo "Generating plots (threshold: $threshold)"

python3 plot.py "$threshold"

# --------------------------------------------------
# 6. Archive experiment configuration
# --------------------------------------------------

mkdir -p results

cp "$CONFIG_FILE" results/experiment.properties

echo ""
echo "Pipeline completed successfully!"
