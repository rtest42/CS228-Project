# Usage (from project root): .\scripts\run_pipeline.ps1

$ErrorActionPreference = "Stop"

$cp  = "target\classes;target\dependency\*"
$pkg = "edu.sjsu.cs228.fingerprint"

# --------------------------------------------------
# Load experiment.properties
# --------------------------------------------------

$config = @{}

if (!(Test-Path "src/main/resources/experiment.properties")) {
    throw "experiment.properties not found in resources."
}

Get-Content "src/main/resources/experiment.properties" | ForEach-Object {
    $line = $_.Trim()

    if ($line -and !$line.StartsWith("#")) {
        $parts = $line -split "=", 2

        if ($parts.Count -eq 2) {
            $config[$parts[0].Trim()] = $parts[1].Trim()
        }
    }
}

function Get-Config([string]$key) {
    if (!$config.ContainsKey($key) -or !$config[$key]) {
        throw "Missing configuration property: $key"
    }

    return $config[$key]
}

# --------------------------------------------------
# Parse configuration
# --------------------------------------------------

$dataset     = Get-Config "dataset"
$datasetPath = Get-Config "dataset.path"
$dpi         = Get-Config "dpi"

$crop   = (Get-Config "crop.percents").Split(",")
$window = (Get-Config "window.percents").Split(",")
$blur   = (Get-Config "blur.sigmas").Split(",")
$noise  = (Get-Config "noise.sigmas").Split(",")

$threshold = Get-Config "threshold"

# --------------------------------------------------
# Java execution helper
# --------------------------------------------------

function Run-Java($cls, [string[]]$jargs) {
    Write-Host "`nRunning $cls $($jargs -join ' ')"

    & java -cp $cp "$pkg.$cls" @jargs

    if ($LASTEXITCODE -ne 0) {
        throw "$cls failed: $($jargs -join ' ')"
    }
}

# --------------------------------------------------
# 1. Import clean dataset
# --------------------------------------------------

Run-Java FingerprintImporter @(
    "--dataset", $dataset,
    "--path", $datasetPath,
    "--dpi", $dpi
)

# --------------------------------------------------
# 2. Generate degraded copies
# --------------------------------------------------

Run-Java DegradeCrop $crop
Run-Java DegradeRandom (@("window") + $window)
Run-Java DegradeBlur $blur
Run-Java DegradeRandom (@("noise") + $noise)

# --------------------------------------------------
# Build degraded dataset names
# --------------------------------------------------

$degraded = @()

$degraded += $crop   | ForEach-Object { "CASIA-crop$_" }
$degraded += $window | ForEach-Object { "CASIA-rwin$_" }
$degraded += $blur   | ForEach-Object { "CASIA-blur$_" }
$degraded += $noise  | ForEach-Object { "CASIA-noise$_" }

# --------------------------------------------------
# 3. Import degraded datasets
# --------------------------------------------------

foreach ($n in $degraded) {
    Run-Java FingerprintImporter @(
        "--dataset", $n,
        "--path", "data\$n",
        "--dpi", $dpi
    )
}

# --------------------------------------------------
# 4. Evaluate datasets
# --------------------------------------------------

New-Item -ItemType Directory -Force "logs" | Out-Null

$datasets = @($dataset) + $degraded

foreach ($n in $datasets) {
    Write-Host "`nEvaluating $n"

    Run-Java FingerprintEvaluator @($n) |
        Tee-Object -FilePath "logs\$n.log"
}

# --------------------------------------------------
# 5. Generate plots
# --------------------------------------------------

Write-Host "`nGenerating plots (threshold: $threshold)"

python plot.py $threshold

if ($LASTEXITCODE -ne 0) {
    throw "Plot generation failed."
}

# --------------------------------------------------
# 6. Archive experiment configuration
# --------------------------------------------------

New-Item -ItemType Directory -Force "results" | Out-Null

Copy-Item "experiment.properties" `
    "results\experiment.properties" -Force

Write-Host "`nPipeline completed successfully!"
