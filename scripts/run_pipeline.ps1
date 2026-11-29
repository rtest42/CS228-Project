# Usage (from project root):  .\scripts\run_pipeline.ps1
$ErrorActionPreference = "Stop"
$cp  = "target\classes;target\dependency\*"
$pkg = "edu.sjsu.cs228.fingerprint"

function Run-Java($cls, [string[]]$jargs) {
    & java -cp $cp "$pkg.$cls" @jargs
    if ($LASTEXITCODE -ne 0) { throw "$cls failed: $jargs" }
}

$crop  = "80","60","50","40","30","20","10"
$blur  = "0.5","1","1.5","2","2.5","3","3.5","4"
$noise = "5","10","20","30","40","50","60","80"

# 1. Import clean dataset
Run-Java FingerprintImporter "--dataset","CASIA-FingerprintV5","--path","data\CASIA-FingerprintV5(BMP)","--dpi","512"

# 2. Generate degraded copies
Run-Java DegradeCrop   $crop
Run-Java DegradeRandom (@("window") + $crop)
Run-Java DegradeBlur   $blur
Run-Java DegradeRandom (@("noise") + $noise)

$degraded = @()
$degraded += $crop  | ForEach-Object { "CASIA-crop$_" }
$degraded += $crop  | ForEach-Object { "CASIA-rwin$_" }
$degraded += $blur  | ForEach-Object { "CASIA-blur$_" }
$degraded += $noise | ForEach-Object { "CASIA-noise$_" }

# 3. Import degraded sets
foreach ($n in $degraded) {
    Run-Java FingerprintImporter "--dataset",$n,"--path","data\$n","--dpi","512"
}

# The importer arguments are `--dataset`, `--path`, `--dpi`, `--extensions` and `--pattern`.
# The evaluator takes the dataset name as its only argument and writes `results/<dataset>.csv`.

New-Item -ItemType Directory -Force logs | Out-Null

# 4. Evaluate
foreach ($n in @("CASIA-FingerprintV5") + $degraded) {
    Run-Java FingerprintEvaluator $n | Tee-Object -FilePath "logs\$n.log"
}

# 5. Plot (argument 40 = threshold)
python plot.py 40
