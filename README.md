# CS228 Project - Fingerprint Matching Robustness under Image Degradation

## Overview

Measures how much a fingerprint image can be degraded before [SourceAFIS](https://sourceafis.machinezoo.com/) breaks down. The images in `CASIA-FingerprintV5` are degraded in four ways: centered crop, random window, Gaussian blur, and additive noise. These images are converted to templates and stored in [PostgreSQL](https://www.postgresql.org/) and matched exhaustively. For each degradation level, the project reports the confusion matrix, FMR (or FAR), FNMR (or FRR), and EER. 

## Disclaimer

### The dataset is not included

The CASIA-FingerprintV5 images and all degraded copies are **not** in this repository because the dataset license does not allow redistribution. Once the dataset is acquired, extract it so the folder layout is:

```
data/CASIA-FingerprintV5(BMP)/
    000/
        L/000_L0_0.bmp ... 000_L3_4.bmp
        R/000_R0_0.bmp ... 000_R3_4.bmp
    001/
    ...
    499/
```

Filenames follow `<subject>_<hand><finger>_<impression>.bmp`: 500 subjects × 2 hands × 4 fingers × 5 impressions = 20,000 images, 4,000 distinct fingers. Images are 8-bit grayscale, 328×356, captured with a URU4000 optical sensor. The importer uses 512 DPI, which is inferred from the sensor specification.

What *is* in this repository: the code, database schema, per-level score histograms, summary table, and plots. All CSV and PNG files are in [`results/`](/results).

## Requirements

- Java 25+
- Python 3 with `matplotlib` (for plots)
- PostgreSQL
- Maven

## Project layout

| File | Purpose |
|---|---|
| `FingerprintImporter` | Reads images, extracts SourceAFIS templates, and stores them in PostgreSQL |
| `FingerprintEvaluator` | Loads one dataset's templates, matches all pairs, writes a score histogram |
| `DegradeCrop` | Centered window kept, rest filled with background |
| `DegradeRandom` | `window` mode (random window) and `noise` mode (additive Gaussian noise) |
| `DegradeBlur` | Gaussian blur |
| `plot.py` | Reads `results/CASIA*.csv`, writes `summary.csv`, `curves.png`, `det.png` |
| `src/main/resources/database-init.sql` | PostgreSQL schema (no data) |
| `results/CASIA*.csv` | One score histogram per dataset (`score`, `genuine`, `impostor`) |
| `logs/CASIA*.log` | Logs confusion matrix at various thresholds (`40`, `30`, `60`) |

## Setup

### 1. Create the database

Adjust the parameters `-U` and `-d` in the following commands below as necessary:

```
psql -U postgres -c "CREATE DATABASE fingerprints;"
psql -U postgres -d fingerprints -f src/main/resources/database-init.sql
```

> The schema script starts with `DROP TABLE IF EXISTS ... CASCADE`. Running it again deletes all enrolled data.

### 2. Configure `.env`

Configure global environment variables or create a `.env` file in the project root, adjusting values as necessary:

```
DB_HOST=localhost
DB_PORT=5432
DB_NAME=fingerprints
DB_USER=postgres
DB_PASSWORD=<your_password>
```

### 3. Build and copy dependencies

```
mvn compile
mvn dependency:copy-dependencies
```

## Pipeline

All commands run from the project root. They assume you've done `mvn compile` and `mvn dependency:copy-dependencies`.

### Windows (PowerShell)

The script file is in [`scripts/run_pipeline.ps1/`](scripts/run_pipeline.ps1). Run:

```powershell
.\scripts\run_pipeline.ps1
```

### macOS / Linux (bash or zsh)

The script file is in [`scripts/run_pipeline.sh/`](scripts/run_pipeline.sh). Run:

```bash
chmod +x scripts/run_pipeline.sh
./scripts/run_pipeline.sh
```

## Demonstration (optional)

This project includes an optional browser-based demonstration for visualizing fingerprint degradation and evaluating fingerprint matching using SourceAFIS.

The demo allows users to:

- Select two fingerprint samples by subject, hand, finger, and impression.
- Preview the selected fingerprints at various degradation levels.
- Evaluate fingerprint matching scores across all available degradation levels.
- Compare matching scores for genuine, identical, or impostor fingerprints.

### Running the demonstration

#### Prerequisites

- Requirements listed above
- The baseline and degraded fingerprint datasets in `data/`

#### Start the demo server

Parameters include `--port` for the port number and `--data` for the data directory relative to the project root.

```
java -cp "target/classes:target/dependency/*" edu.sjsu.cs228.fingerprint.DemoServer --port 8080 --data data
```

#### Open the demo

Navigate to:

```
http://localhost:8080
```

#### API Endpoints

The demo server exposes four HTTP GET endpoints used by the browser interface. For additional implementation details, refer to [`DemoServer.java`](src/main/java/edu/sjsu/cs228/fingerprint/DemoServer.java) for the API endpoint definitions or [`index.html`](src/main/resources/public/index.html) for the frontend interface and API requests.

## Evaluation protocol

- **Subset:** subjects 000-099, 4,000 images, 800 distinct fingers.
- **All unordered pairs are matched:** C(4000, 2) = 7,998,000 pairs.
  - **Genuine:** same subject, same hand and finger, different impression: 800 × C(5,2) = **8,000**.
  - **Impostor:** everything else, including different fingers of the same person (L and R fingers of one person are independent biometrics): **7,990,000**.
- **Degraded vs. degraded:** both sides of every pair are degraded at the same level. This is not an enroll-clean, probe-degraded test.
- **Scores:** SourceAFIS similarity, floored to integer buckets (0-2000). A pair is a match if `score >= threshold`, so confusion matrices at integer thresholds are exact.
- **Baseline:** the clean 100-subject run, not the full 500-subject run. Running the full 500-subject run would take approximately 5<sup>2</sup> times as long for comparing pairs, which is noticeable for less powerful CPUs. Subjects 000-099 are harder than average (FNMR at threshold 40 is 31.5% on the subset vs. 26.9% on all 500 subjects). Compare degraded results against the subset baseline only.
- **Accuracy is not reported**; it would be about 99.9999% regardless. FMR, FNMR and EER are used instead.

Full 500-subject clean baseline (199,990,000 pairs; 40,000 genuine, 199,950,000 impostor): EER ≈ 7.08% at threshold 7; at threshold 40, FMR = 0.00102% and FNMR = 26.88%.

## Results (FNMR at threshold 40)

100 subjects and 8,000 genuine pairs, so Wilson 95% intervals are about ±1 percentage point. Clean baseline: **31.5%** FNMR with 102 false matches in 7,990,000 impostor pairs. For per-level false-match counts, Wilson intervals and EERs are reported in [`results/`](results).

| Level | Centered crop (area kept) | Random window (area kept) |
|---|---|---|
| 100% | 31.5% | 31.5% |
| 80% | 32.9% | 33.6% |
| 60% | 38.1% | 43.4% |
| 50% | 44.8% | 55.4% |
| 40% | 56.7% | 72.1% |
| 30% | 72.7% | 89.3% |
| 20% | 89.2% | 98.0% |
| 10% | 99.6% | 100% |

| Blur σ (px) | FNMR | Noise σ (gray levels) | FNMR |
|---|---|---|---|
| 0 | 31.5% | 0 | 31.5% |
| 0.5 | 30.8% | 5 | 31.6% |
| 1 | 32.1% | 10 | 32.4% |
| 1.5 | 37.7% | 20 | 34.3% |
| 2 | 51.3% | 30 | 38.3% |
| 2.5 | 75.4% | 40 | 42.9% |
| 3 | 94.7% | 50 | 50.5% |
| 3.5 | 99.5% | 60 | 58.0% |
| 4 | 100% | 80| 77.0%|

![FNMR and false matches vs. degradation](results/curves.png)
![DET curves](results/det.png)

### Observations

- Mild degradation is indistinguishable from the baseline within sampling error: crop or window down to about 80% area, blur σ ≤ 1, or noise σ ≤ 10.
- Blur has the sharpest failure: FNMR crosses 50% at about σ = 2 and reaches about 95% by σ = 3.
- A random window is harsher than a centered crop at the same area (about 10 points at 50% area) because impressions of the same finger overlap less.
- SourceAFIS is most tolerant of noise; FNMR only crosses 50% at about σ = 50.
- FMR falls as degradation increases in every experiment because fewer or less reliable minutiae produce fewer chance alignments. Counts below about 30 false matches are too small to compare precisely.

## Limitations

- Single subset (subjects 000-099), single seed per level, one threshold (40) for the headline numbers.
- Area kept is not the same as features kept; minutiae counts were not measured.
- A random window can land mostly on background, so that experiment mixes lost area with lost overlap.
- Noise and blur levels were chosen by hand; the noise sweep stops before total failure.
- DPI of 512 is inferred from the sensor spec.
- Results are specific to SourceAFIS and to this dataset.

## Acknowledgments and Attribution

This project uses the following third-party resources:

- [**SourceAFIS**](https://sourceafis.machinezoo.com/) — An open-source fingerprint recognition library used for fingerprint feature extraction, template generation, and matching. Copyright and licensing belong to the original authors. See the SourceAFIS website for licensing information.
- **CASIA-FingerprintV5** — Fingerprint images provided by the Chinese Academy of Sciences Institute of Automation (CASIA). The dataset is used exclusively for research and evaluation. The dataset is not included in this repository and is not redistributed. Please obtain the dataset from its original provider and comply with its applicable usage and licensing terms.
- [**PostgreSQL**](https://www.postgresql.org/) — Used to store fingerprint templates and matching-related data.
