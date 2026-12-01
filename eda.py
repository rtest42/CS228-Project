"""
Exploratory data analysis for CASIA-FingerprintV5 (BMP).

Scans a dataset folder, computes simple image statistics, runs sanity checks
on the expected structure, and writes figures and tables to results/eda/.
Nothing here is random, so the output is deterministic.

It also works on the degraded copies (CASIA-crop40, CASIA-blur2, ...), since
they keep the same folder layout and filenames. Comparing foreground fraction,
contrast and sharpness across levels gives a measured view of how much each
degradation removed.

Usage:
    python eda.py                                  # subjects 000-099, clean set
    python eda.py --subjects 0                     # all 500 subjects
    python eda.py --root data/CASIA-blur2          # a degraded set
"""

import argparse
import csv
import hashlib
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import comb
from pathlib import Path
from typing import Final, TypedDict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent
DEFAULT_ROOT: Final[Path] = PROJECT_ROOT / "data" / "CASIA-FingerprintV5(BMP)"
RESULTS_DIR: Final[Path] = PROJECT_ROOT / "results" / "eda"

# Inferred from the URU4000 sensor spec; the dataset documentation does not
# state a DPI, and I have not verified it against the BMP headers.
DPI: Final[int] = 512

# 000_L0_0.bmp -> subject 000, finger L0, impression 0
FILENAME: Final[re.Pattern[str]] = re.compile(
    r"(?P<subject>\d{3})_(?P<finger>[LR]\d)_(?P<impression>\d+)\.bmp$",
    re.IGNORECASE,
)
FINGERS_PER_SUBJECT: Final[int] = 8
IMPRESSIONS_PER_FINGER: Final[int] = 5
SUBJECTS_PER_COHORT: Final[int] = 100

# Pixel blocks whose standard deviation exceeds this are treated as
# fingerprint (ridges present) rather than flat background. These values are
# unverified on CASIA: check fig_foreground_check.png before trusting them.
BLOCK_SIZE: Final[int] = 16
FOREGROUND_STD: Final[float] = 20.0


class ImageRecord(TypedDict):
    path: Path
    subject: str
    finger: str
    impression: int


class ImageStats(TypedDict):
    image_path: str
    subject: str
    finger: str
    finger_id: str
    group: str       # finger position, e.g. "L0"
    hand: str        # "L" or "R"
    cohort: str      # subject block, e.g. "000-099"
    impression_id: int
    width: int
    height: int
    mean: float
    contrast: float
    sharpness: float
    foreground: float
    md5: str


def find_records(root: Path, max_subjects: int) -> list[ImageRecord]:
    """Find every CASIA-style BMP under root (subjects < max_subjects, 0 = all)."""
    records: list[ImageRecord] = []

    for path in sorted(root.rglob("*.bmp")):
        match = FILENAME.search(path.name)
        if match is None:
            continue
        if max_subjects and int(match["subject"]) >= max_subjects:
            continue
        records.append({
            "path": path,
            "subject": match["subject"],
            "finger": match["finger"].upper(),
            "impression": int(match["impression"]),
        })

    if not records:
        raise FileNotFoundError(f"No matching BMP files found under {root}")

    return records


def cohort_label(subject: str) -> str:
    start = int(subject) // SUBJECTS_PER_COHORT * SUBJECTS_PER_COHORT
    return f"{start:03d}-{start + SUBJECTS_PER_COHORT - 1:03d}"


def laplacian_variance(pixels: np.ndarray) -> float:
    """Variance of the 4-neighbour Laplacian; higher means sharper ridges."""
    laplacian = (
            -4.0 * pixels[1:-1, 1:-1]
            + pixels[:-2, 1:-1] + pixels[2:, 1:-1]
            + pixels[1:-1, :-2] + pixels[1:-1, 2:]
    )
    return float(laplacian.var())


def block_mask(pixels: np.ndarray) -> np.ndarray:
    """Boolean grid: True where a 16x16 block contains ridge texture."""
    height = pixels.shape[0] - pixels.shape[0] % BLOCK_SIZE
    width = pixels.shape[1] - pixels.shape[1] % BLOCK_SIZE
    blocks = pixels[:height, :width].reshape(
        height // BLOCK_SIZE, BLOCK_SIZE, width // BLOCK_SIZE, BLOCK_SIZE
    )
    return blocks.std(axis=(1, 3)) > FOREGROUND_STD


def compute_stats(record: ImageRecord) -> ImageStats:
    """Load one image at native resolution and summarize it."""
    path = record["path"]
    data = path.read_bytes()

    with Image.open(path) as image:
        width, height = image.size
        pixels = np.asarray(image.convert("L"), dtype=np.float64)

    finger = record["finger"]

    return {
        "image_path": path.relative_to(PROJECT_ROOT).as_posix()
        if path.is_relative_to(PROJECT_ROOT) else path.as_posix(),
        "subject": record["subject"],
        "finger": finger,
        "finger_id": f"{record['subject']}_{finger}",
        "group": finger,
        "hand": finger[0],
        "cohort": cohort_label(record["subject"]),
        "impression_id": record["impression"],
        "width": width,
        "height": height,
        "mean": float(pixels.mean()),
        "contrast": float(pixels.std()),
        "sharpness": laplacian_variance(pixels),
        "foreground": float(block_mask(pixels).mean()),
        "md5": hashlib.md5(data).hexdigest(),
    }


def sanity_checks(stats: list[ImageStats]) -> list[str]:
    """Return human-readable findings about the loaded data."""
    findings: list[str] = []

    subjects = {s["subject"] for s in stats}
    per_finger = Counter(s["finger_id"] for s in stats)
    per_subject = Counter(s["subject"] for s in stats)

    expected_fingers = len(subjects) * FINGERS_PER_SUBJECT
    expected_images = expected_fingers * IMPRESSIONS_PER_FINGER
    ok = len(per_finger) == expected_fingers and len(stats) == expected_images
    findings.append(
        f"{len(stats)} images, {len(subjects)} subjects, {len(per_finger)} fingers "
        f"(expected {expected_images} images, {expected_fingers} fingers: "
        f"{'OK' if ok else 'MISMATCH'})"
    )

    findings.append(
        f"Impressions per finger: {dict(Counter(per_finger.values()))} "
        f"(expected all {IMPRESSIONS_PER_FINGER})"
    )
    findings.append(
        f"Fingers per subject: "
        f"{dict(Counter(len({s['finger'] for s in stats if s['subject'] == sub}) for sub in subjects))} "
        f"(expected all {FINGERS_PER_SUBJECT})"
    )
    findings.append(
        f"Impression ids present: {sorted({s['impression_id'] for s in stats})} "
        f"(expected 0-{IMPRESSIONS_PER_FINGER - 1})"
    )

    by_hash: dict[str, list[str]] = defaultdict(list)
    for s in stats:
        by_hash[s["md5"]].append(s["image_path"])
    duplicates = [paths for paths in by_hash.values() if len(paths) > 1]
    findings.append(f"Byte-identical duplicate images: {len(duplicates)}")
    for paths in duplicates[:5]:
        findings.append(f"  duplicate: {', '.join(paths)}")

    sizes = Counter((s["width"], s["height"]) for s in stats)
    findings.append(f"Image sizes: {dict(sizes)} (nominal {DPI} dpi, inferred)")

    # Flag images whose foreground is unusually small for their finger position.
    for group in sorted({s["group"] for s in stats}):
        values = np.array([s["foreground"] for s in stats if s["group"] == group])
        q1, q3 = np.percentile(values, [25, 75])
        low = q1 - 1.5 * (q3 - q1)
        outliers = [s for s in stats if s["group"] == group and s["foreground"] < low]
        if outliers:
            names = ", ".join(Path(s["image_path"]).name for s in outliers[:6])
            findings.append(
                f"{group}: {len(outliers)} low-foreground outlier(s) "
                f"(< {low:.2f}): {names}"
            )

    findings.append(f"Subjects per image-count: {dict(Counter(per_subject.values()))}")
    return findings


def write_table(stats: list[ImageStats], key: str, output_path: Path) -> list[dict]:
    """Write per-group summary statistics (grouped by `key`) and return the rows."""
    rows: list[dict] = []

    for group in sorted({s[key] for s in stats}):
        subset = [s for s in stats if s[key] == group]
        size = Counter(f"{s['width']}x{s['height']}" for s in subset).most_common(1)[0][0]
        rows.append({
            key: group,
            "fingers": len({s["finger_id"] for s in subset}),
            "images": len(subset),
            "size": size,
            "mean_intensity": round(float(np.mean([s["mean"] for s in subset])), 1),
            "contrast": round(float(np.mean([s["contrast"] for s in subset])), 1),
            "sharpness": round(float(np.median([s["sharpness"] for s in subset])), 1),
            "foreground": round(float(np.mean([s["foreground"] for s in subset])), 3),
        })

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    return rows


def plot_samples(stats: list[ImageStats], output_path: Path) -> None:
    groups = sorted({s["group"] for s in stats})
    fig, axes = plt.subplots(2, 4, figsize=(12, 7.5))

    for axis in axes.flat:
        axis.set_axis_off()

    for axis, group in zip(axes.flat, groups):
        sample = next(s for s in stats
                      if s["group"] == group and s["impression_id"] == 0)
        with Image.open(PROJECT_ROOT / sample["image_path"]
                        if not Path(sample["image_path"]).is_absolute()
                        else sample["image_path"]) as image:
            axis.imshow(np.asarray(image.convert("L")), cmap="gray")
        axis.set_axis_on()
        axis.set_title(f"{group} (subject {sample['subject']})\n"
                       f"{sample['width']}x{sample['height']}", fontsize=9)
        axis.set_xlabel("x (pixels)", fontsize=8)
        axis.set_ylabel("y (pixels)", fontsize=8)
        axis.tick_params(labelsize=7)

    fig.suptitle("Sample impression 0 for each finger position")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_foreground_check(stats: list[ImageStats], output_path: Path) -> None:
    """Overlay the foreground block mask on four images to validate the thresholds."""
    step = max(1, len(stats) // 4)
    chosen = stats[::step][:4]
    fig, axes = plt.subplots(1, len(chosen), figsize=(4 * len(chosen), 4.2))
    axes = np.atleast_1d(axes)

    for axis, s in zip(axes, chosen):
        path = Path(s["image_path"])
        path = path if path.is_absolute() else PROJECT_ROOT / path
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("L"), dtype=np.float64)
        mask = block_mask(pixels)
        overlay = np.kron(mask, np.ones((BLOCK_SIZE, BLOCK_SIZE)))
        axis.imshow(pixels, cmap="gray")
        axis.imshow(np.ma.masked_where(overlay == 0, overlay), cmap="autumn",
                    alpha=0.3, extent=(0, overlay.shape[1], overlay.shape[0], 0))
        axis.set_title(f"{path.name}\nforeground {s['foreground']:.2f}", fontsize=8)
        axis.set_xlabel("x (pixels)", fontsize=8)
        axis.set_ylabel("y (pixels)", fontsize=8)
        axis.tick_params(labelsize=7)

    fig.suptitle(f"Foreground check: blocks with std > {FOREGROUND_STD:g} "
                 f"({BLOCK_SIZE}x{BLOCK_SIZE}) highlighted")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_boxplots(stats: list[ImageStats], key: str, title: str,
                  output_path: Path) -> None:
    groups = sorted({s[key] for s in stats})
    metrics = [
        ("mean", "Mean intensity (0-255)"),
        ("contrast", "Contrast: pixel std (0-255)"),
        ("sharpness", "Sharpness: Laplacian variance (log)"),
        ("foreground", "Foreground fraction (ridge blocks)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    for axis, (metric, label) in zip(axes.flat, metrics):
        axis.boxplot([[s[metric] for s in stats if s[key] == g] for g in groups])
        axis.set_xticks(range(1, len(groups) + 1), groups, rotation=45,
                        ha="right", fontsize=8)
        axis.set_xlabel(title)
        axis.set_ylabel(label)
        axis.set_title(f"{label.split(':')[0].split(' (')[0]} by {title.lower()}")
        if metric == "sharpness":
            axis.set_yscale("log")

    fig.suptitle(f"Image quality statistics by {title.lower()} ({len(stats):,} images)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_histograms(stats: list[ImageStats], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for hand, name in (("L", "Left hand"), ("R", "Right hand")):
        subset = [s for s in stats if s["hand"] == hand]
        axes[0].hist([s["foreground"] for s in subset], bins=20, range=(0, 1),
                     alpha=0.5, label=name)
        axes[1].hist([s["contrast"] for s in subset], bins=20, alpha=0.5,
                     label=name)

    axes[0].set_title("Distribution of foreground fraction")
    axes[0].set_xlabel("Fraction of 16x16 blocks containing ridges")
    axes[0].set_ylabel("Number of images")
    axes[1].set_title("Distribution of image contrast")
    axes[1].set_xlabel("Pixel standard deviation (0-255)")
    axes[1].set_ylabel("Number of images")

    for axis in axes:
        axis.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_correlation(stats: list[ImageStats], output_path: Path) -> None:
    keys = ["mean", "contrast", "sharpness", "foreground"]
    matrix = np.array([[float(s[k]) for k in keys] for s in stats])
    corr = np.corrcoef(matrix, rowvar=False)

    fig, axis = plt.subplots(figsize=(6.5, 5.5))
    image = axis.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(keys)), keys, rotation=45, ha="right")
    axis.set_yticks(range(len(keys)), keys)

    for i in range(len(keys)):
        for j in range(len(keys)):
            axis.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                      fontsize=8)

    axis.set_title(f"Pearson correlation between image statistics "
                   f"({len(stats):,} images)")
    axis.set_xlabel("Image statistic")
    axis.set_ylabel("Image statistic")
    fig.colorbar(image, ax=axis, label="Correlation coefficient")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def class_balance(stats: list[ImageStats]) -> dict[str, int]:
    """Pair counts for exhaustive all-pairs matching, split by pair type."""
    per_finger = Counter(s["finger_id"] for s in stats)
    per_subject = Counter(s["subject"] for s in stats)

    total = comb(len(stats), 2)
    genuine = sum(comb(n, 2) for n in per_finger.values())
    within_subject = sum(comb(n, 2) for n in per_subject.values())

    return {
        "Genuine (same finger)": genuine,
        "Impostor, same subject\n(different finger)": within_subject - genuine,
        "Impostor, different subject": total - within_subject,
    }


def plot_class_balance(counts: dict[str, int], stats: list[ImageStats],
                       output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8),
                             gridspec_kw={"width_ratios": [1, 1.3]})

    per_group = Counter(s["group"] for s in stats)
    groups = sorted(per_group)
    axes[0].bar(groups, [per_group[g] for g in groups])
    axes[0].set_title("Images per finger position")
    axes[0].set_xlabel("Finger position")
    axes[0].set_ylabel("Number of images")

    names = list(counts)
    values = [counts[n] for n in names]
    axes[1].bar(names, values, color=["tab:green", "tab:orange", "tab:red"])
    for i, value in enumerate(values):
        axes[1].text(i, value, f"{value:,}", ha="center", va="bottom", fontsize=8)
    axes[1].set_yscale("log")
    axes[1].set_title("Pairs in exhaustive all-pairs matching (log scale)")
    axes[1].set_xlabel("Pair type")
    axes[1].set_ylabel("Number of pairs")
    axes[1].tick_params(axis="x", labelsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def slug(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text).strip("_")


def print_table(rows: list[dict]) -> None:
    header = list(rows[0])
    print(" | ".join(header))
    for row in rows:
        print(" | ".join(str(row[h]) for h in header))


def main() -> None:
    parser = argparse.ArgumentParser(description="CASIA-FingerprintV5 EDA.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="dataset folder (default: %(default)s)")
    parser.add_argument("--subjects", type=int, default=100,
                        help="use subjects 000..N-1; 0 = all (default: %(default)s)")
    args = parser.parse_args()

    root = args.root.resolve()
    suffix = "all" if args.subjects == 0 else f"first{args.subjects}"
    output_dir = RESULTS_DIR / f"{slug(root.name)}_{suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)

    records = find_records(root, args.subjects)
    print(f"Analysing {len(records)} images from {root}")

    with ProcessPoolExecutor() as pool:
        stats = list(pool.map(compute_stats, records, chunksize=64))

    with open(output_dir / "image_stats.csv", "w", newline="",
              encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)

    print("\nSanity checks")
    print("-" * 40)
    findings = sanity_checks(stats)
    for line in findings:
        print(line)
    (output_dir / "sanity_checks.txt").write_text("\n".join(findings) + "\n",
                                                  encoding="utf-8")

    print("\nPer finger-position summary")
    print("-" * 40)
    print_table(write_table(stats, "group", output_dir / "summary_by_finger.csv"))

    cohorts = {s["cohort"] for s in stats}
    if len(cohorts) > 1:
        print("\nPer subject-block summary")
        print("-" * 40)
        print_table(write_table(stats, "cohort", output_dir / "summary_by_cohort.csv"))
        plot_boxplots(stats, "cohort", "Subject block",
                      output_dir / "fig_quality_by_cohort.png")

    counts = class_balance(stats)
    print("\nPair counts (exhaustive all-pairs)")
    print("-" * 40)
    genuine = counts["Genuine (same finger)"]
    for name, value in counts.items():
        label = name.replace("\n", " ")
        print(f"{label}: {value:,} (1:{value / genuine:.0f} vs. genuine)")
    print(f"Total pairs: {sum(counts.values()):,}")

    plot_samples(stats, output_dir / "fig_samples.png")
    plot_foreground_check(stats, output_dir / "fig_foreground_check.png")
    plot_boxplots(stats, "group", "Finger position",
                  output_dir / "fig_quality_by_finger.png")
    plot_histograms(stats, output_dir / "fig_histograms.png")
    plot_correlation(stats, output_dir / "fig_correlation.png")
    plot_class_balance(counts, stats, output_dir / "fig_class_balance.png")

    print(f"\nFigures and tables written to {output_dir}")


if __name__ == "__main__":
    main()
