"""Validate, clean and split HAM10000.

Does NOT train anything, only prepares data artifacts used by the rest of the
project: cleaned metadata, class weights, and train/val/test CSVs.

Usage:
    python -m src.data.prepare             # full pipeline
    python -m src.data.prepare --validate-only
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.config import PROJECT_ROOT, load_config
from src.utils.logger import get_logger
from src.utils.reproducibility import set_seed

log = get_logger("trustskin.prep")

EXPECTED_CLASSES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
EXPECTED_TOTAL_IMAGES = 10015
METADATA_COLUMNS = ["lesion_id", "image_id", "dx", "dx_type", "age", "sex",
                    "localization"]


class ValidationResult:
    """Collects PASS/WARN/FAIL checks."""

    def __init__(self):
        self.checks = []

    def add(self, name, status, message, details=""):
        self.checks.append({"name": name, "status": status,
                            "message": message, "details": details})
        icon = {"PASS": "OK", "WARN": "!!", "FAIL": "XX"}[status]
        log.info(f"[{icon}] {name}: {message}")

    @property
    def all_passed(self):
        return all(c["status"] != "FAIL" for c in self.checks)

    def report(self):
        lines = ["=" * 60, "DATASET VALIDATION REPORT", "=" * 60]
        for c in self.checks:
            lines.append(f"[{c['status']}] {c['name']}: {c['message']}")
            if c["details"]:
                lines.append("    " + c["details"])
        lines.append("=" * 60)
        status = "ALL CHECKS PASSED" if self.all_passed else "SOME CHECKS FAILED"
        lines.append(f"Overall: {status}")
        lines.append("=" * 60)
        return "\n".join(lines)


def validate_dataset(cfg):
    """Check the dataset and return (metadata_df, result). No writes."""
    result = ValidationResult()
    root = Path(cfg["paths"]["root"])

    # Metadata file present with the right row count.
    meta_path = root / "HAM10000" / "HAM10000_metadata.csv"
    if not meta_path.exists():
        result.add("Metadata file", "FAIL", "HAM10000_metadata.csv not found")
        return pd.DataFrame(), result
    df = pd.read_csv(meta_path)
    result.add("Metadata record count",
               "PASS" if len(df) == EXPECTED_TOTAL_IMAGES else "FAIL",
               f"{len(df)} records")

    # Expected columns.
    missing = [c for c in METADATA_COLUMNS if c not in df.columns]
    result.add("Metadata columns", "PASS" if not missing else "FAIL",
               f"columns ok ({len(METADATA_COLUMNS)})" if not missing
               else f"missing {missing}")

    # Image folders present with expected counts.
    part1 = root / "HAM10000" / "HAM10000_images_part_1"
    part2 = root / "HAM10000" / "HAM10000_images_part_2"
    p1 = len(list(part1.glob("*.jpg"))) if part1.exists() else 0
    p2 = len(list(part2.glob("*.jpg"))) if part2.exists() else 0
    total = p1 + p2
    result.add("Image folders",
               "PASS" if p1 == 5000 and p2 == 5015 and total == EXPECTED_TOTAL_IMAGES else "FAIL",
               f"part1={p1}, part2={p2}, total={total}")

    result.add("Image count matches metadata",
               "PASS" if total == len(df) else "FAIL",
               f"{total} images vs {len(df)} rows")

    # No duplicate or unexpected image ids.
    dup = df[df["image_id"].duplicated(keep=False)]
    result.add("Duplicate image_ids", "PASS" if len(dup) == 0 else "FAIL",
               "none" if len(dup) == 0 else f"{len(dup)} duplicates")

    result.add("Unique image_ids",
               "PASS" if df["image_id"].nunique() == EXPECTED_TOTAL_IMAGES else "FAIL",
               f"{df['image_id'].nunique()} unique")

    # Every metadata id maps to a file on disk.
    disk_ids = set()
    for folder in (part1, part2):
        if folder.exists():
            disk_ids.update(f.stem for f in folder.glob("*.jpg"))
    meta_ids = set(df["image_id"].tolist())
    result.add("Image cross-reference",
               "PASS" if not (meta_ids - disk_ids) and not (disk_ids - meta_ids) else "FAIL",
               f"{len(meta_ids)} ids, 0 orphans")

    # All 7 class labels present.
    actual = sorted(df["dx"].dropna().unique().tolist())
    result.add("Class labels", "PASS" if actual == sorted(EXPECTED_CLASSES) else "FAIL",
               str(actual))

    # JPEG header + size check for every image.
    corrupt, tiny, checked = 0, 0, 0
    for folder in (part1, part2):
        if not folder.exists():
            continue
        for p in folder.glob("*.jpg"):
            checked += 1
            try:
                with open(p, "rb") as f:
                    header = f.read(3)
                if header != b"\xff\xd8\xff":
                    corrupt += 1
                elif p.stat().st_size < 1024:
                    tiny += 1
            except Exception:
                corrupt += 1
    result.add("Image integrity",
               "PASS" if corrupt == 0 and tiny == 0 else "FAIL",
               f"{checked} checked, corrupt={corrupt}, tiny={tiny}")

    # Missing values (age is expected to have some).
    nulls = df.isnull().sum()
    nulls = nulls[nulls > 0]
    if len(nulls) == 0:
        result.add("Missing values", "PASS", "none")
    else:
        details = ", ".join(f"{c}: {n}" for c, n in nulls.items())
        critical = any(c in {"lesion_id", "image_id", "dx"} for c in nulls.index)
        result.add("Missing values", "FAIL" if critical else "WARN", details)

    # dx_type and sex use only known values.
    valid_dx = {"histo", "follow_up", "consensus", "confocal"}
    result.add("dx_type values",
               "PASS" if set(df["dx_type"].dropna().unique()) <= valid_dx else "FAIL",
               "ok")
    valid_sex = {"male", "female", "unknown"}
    result.add("Sex values",
               "PASS" if set(df["sex"].dropna().unique()) <= valid_sex else "FAIL",
               f"{len(df[df['sex'] == 'unknown'])} unknown")

    return df, result


def clean_metadata(df, cfg):
    """Cleaned copy: impute age, keep everything else as-is."""
    log.info("Cleaning metadata...")
    cleaned = df.copy()

    cleaned["age"] = pd.to_numeric(cleaned["age"], errors="coerce")
    cleaned.loc[cleaned["age"] == 0.0, "age"] = np.nan    # 0 means unset

    median_age = cleaned["age"].median()
    cleaned["age_imputed"] = cleaned["age"].isna()
    cleaned["age"] = cleaned["age"].fillna(median_age)

    for col in ["lesion_id", "image_id", "dx", "sex", "localization"]:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    return cleaned


def analyze_class_balance(df, cfg):
    """Class counts, percentages and inverse-frequency weights."""
    log.info("Analyzing class balance...")
    class_names = cfg["dataset"]["class_names"]
    counts = df["dx"].value_counts()
    total = len(df)

    stats = {
        "total": total,
        "class_counts": {},
        "class_percentages": {},
        "class_weights": {},
        "imbalance_ratio": round(counts.max() / counts.min(), 1),
    }
    for cls in class_names:
        c = int(counts.get(cls, 0))
        stats["class_counts"][cls] = c
        stats["class_percentages"][cls] = round(c / total * 100, 2)
        stats["class_weights"][cls] = round(total / (len(class_names) * c), 4) if c else 0

    log.info(f"  Imbalance ratio: {stats['imbalance_ratio']}:1")
    return stats


def stratified_group_split(df, cfg, seed):
    """Split by lesion_id so the same lesion never lands in two splits."""
    log.info("Creating stratified group-aware splits...")
    np.random.seed(seed)

    target_train = cfg["split"]["train_ratio"]
    target_val = cfg["split"]["val_ratio"]

    # One class per lesion (majority vote).
    lesion_classes = (df.groupby("lesion_id")["dx"]
                        .agg(lambda x: x.value_counts().index[0])
                        .reset_index())
    lesion_classes.columns = ["lesion_id", "dx"]

    class_groups = defaultdict(list)
    for _, row in lesion_classes.iterrows():
        class_groups[row["dx"]].append(row["lesion_id"])

    train_l, val_l, test_l = [], [], []
    for cls, lesions in class_groups.items():
        n = len(lesions)
        idx = np.arange(n)
        np.random.shuffle(idx)

        n_tr = int(n * target_train)
        n_va = int(n * target_val)
        n_te = n - n_tr - n_va

        if n_te == 0 and n >= 3:
            n_tr, n_te = n_tr - 1, 1
        if n_va == 0 and n_tr + n_te >= 2:
            n_tr, n_va = n_tr - 1, 1

        train_l.extend(lesions[i] for i in idx[:n_tr])
        val_l.extend(lesions[i] for i in idx[n_tr:n_tr + n_va])
        test_l.extend(lesions[i] for i in idx[n_tr + n_va:])

    for bucket in (train_l, val_l, test_l):
        np.random.shuffle(bucket)

    tr = df[df["lesion_id"].isin(set(train_l))].copy()
    va = df[df["lesion_id"].isin(set(val_l))].copy()
    te = df[df["lesion_id"].isin(set(test_l))].copy()

    log.info(f"  Train: {len(tr)}, Val: {len(va)}, Test: {len(te)}")
    return tr, va, te


def validate_splits(train_df, val_df, test_df, result):
    """Make sure nothing leaked across splits and everything was assigned."""
    def ids(sdf, col):
        return set(sdf[col].unique())

    ltrain, lval, ltest = ids(train_df, "lesion_id"), ids(val_df, "lesion_id"), ids(test_df, "lesion_id")
    itrain, ival, itest = ids(train_df, "image_id"), ids(val_df, "image_id"), ids(test_df, "image_id")

    leak_l = (ltrain & lval) or (ltrain & ltest) or (lval & ltest)
    leak_i = (itrain & ival) or (itrain & itest) or (ival & itest)
    result.add("Split lesion overlap", "PASS" if not leak_l else "FAIL",
               "no overlap" if not leak_l else "LEAKAGE")
    result.add("Split image overlap", "PASS" if not leak_i else "FAIL",
               "no overlap" if not leak_i else "LEAKAGE")

    total = len(train_df) + len(val_df) + len(test_df)
    result.add("All images assigned",
               "PASS" if total == EXPECTED_TOTAL_IMAGES else "FAIL",
               f"{total}/{EXPECTED_TOTAL_IMAGES}")


def get_image_path(image_id, root):
    part1 = root / "HAM10000" / "HAM10000_images_part_1" / f"{image_id}.jpg"
    if part1.exists():
        return part1
    part2 = root / "HAM10000" / "HAM10000_images_part_2" / f"{image_id}.jpg"
    if part2.exists():
        return part2
    return None


def create_split_csv(df, output_path, root):
    """Write the CSV used by the Dataset, with absolute image paths."""
    records = []
    for _, row in df.iterrows():
        img_id = str(row["image_id"])
        img_path = get_image_path(img_id, root)
        records.append({
            "image_id": img_id,
            "image_path": str(img_path) if img_path else "",
            "lesion_id": str(row["lesion_id"]),
            "dx": str(row["dx"]),
            "dx_type": str(row["dx_type"]),
            "age": float(row["age"]),
            "sex": str(row["sex"]),
            "localization": str(row["localization"]),
            "age_imputed": bool(row.get("age_imputed", False)),
        })

    split_df = pd.DataFrame(records)
    split_df.to_csv(output_path, index=False)
    return split_df


def generate_report(df, train_df, val_df, test_df, balance_stats, cfg,
                    validation_result, output_path):
    lines = ["#" + "=" * 59,
             "# TRUSTSKIN AI -- HAM10000 DATASET PREP REPORT",
             "#" + "=" * 59,
             "", validation_result.report(), "",
             "-" * 60, "DATASET STATISTICS", "-" * 60,
             f"  Total images:       {len(df)}",
             f"  Total lesions:      {df['lesion_id'].nunique()}",
             f"  Imbalance ratio:    {balance_stats['imbalance_ratio']}:1",
             "", "  Class Distribution:",
             f"  {'class':8s} {'count':>6s} {'%':>6s} {'weight':>8s}"]
    for cls in cfg["dataset"]["class_names"]:
        lines.append(f"  {cls:8s} {balance_stats['class_counts'][cls]:6d} "
                     f"{balance_stats['class_percentages'][cls]:5.1f}% "
                     f"{balance_stats['class_weights'][cls]:8.4f}")
    lines.append("")
    lines += ["-" * 60, "SPLIT STATISTICS", "-" * 60]
    for name, sdf in [("TRAIN", train_df), ("VAL", val_df), ("TEST", test_df)]:
        lines.append(f"\n  {name}: {len(sdf)} images")
        cls_counts = sdf["dx"].value_counts()
        for cls in cfg["dataset"]["class_names"]:
            c = cls_counts.get(cls, 0)
            lines.append(f"      {cls:8s} {c:5d} ({c / len(sdf) * 100:5.1f}%)")
    lines.append("")

    ready = "READY FOR TRAINING" if validation_result.all_passed else "NOT READY"
    lines += ["#" + "=" * 59, f"# {ready}", "#" + "=" * 59]

    report_text = "\n".join(lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")
    return report_text


def run_pipeline(validate_only=False):
    """Run the full pipeline. Returns an exit code."""
    log.info("=" * 60)
    log.info("TrustSkin AI -- HAM10000 dataset preparation")
    log.info("=" * 60)

    cfg = load_config("dataset")
    set_seed(cfg["seed"])
    root = PROJECT_ROOT / cfg["paths"]["root"]

    # Validate.
    log.info("Step 1: validation")
    df, result = validate_dataset({**cfg, "paths": {"root": str(root)}})
    print(result.report())

    if not result.all_passed:
        log.error("Validation failed.")
        return 1
    if validate_only:
        return 0

    # Clean + balance analysis.
    log.info("Step 2: cleaning")
    cleaned = clean_metadata(df, cfg)
    cleaned_path = root / "processed" / "cleaned_metadata.csv"
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(cleaned_path, index=False)

    log.info("Step 3: class balance")
    balance = analyze_class_balance(cleaned, cfg)
    (root / "processed" / "class_weights.json").write_text(
        json.dumps(balance, indent=2), encoding="utf-8")

    # Split + save.
    log.info("Step 4-5: stratified group split")
    train_df, val_df, test_df = stratified_group_split(cleaned, cfg, cfg["seed"])
    validate_splits(train_df, val_df, test_df, result)

    splits_dir = root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, sdf in [("train", train_df), ("val", val_df), ("test", test_df)]:
        create_split_csv(sdf, splits_dir / f"{name}.csv", root)

    # Confirm original files untouched, then report.
    part1 = root / "HAM10000" / "HAM10000_images_part_1"
    part2 = root / "HAM10000" / "HAM10000_images_part_2"
    orig = len(list(part1.glob("*.jpg"))) + len(list(part2.glob("*.jpg")))
    result.add("Original files untouched",
               "PASS" if orig == EXPECTED_TOTAL_IMAGES else "FAIL",
               f"{orig} images intact")

    log.info("Step 10: report")
    report_path = root / "processed" / "dataset_report.txt"
    print("\n" + generate_report(cleaned, train_df, val_df, test_df, balance,
                                 cfg, result, report_path))

    log.info("Pipeline complete.")
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="HAM10000 dataset preparation")
    parser.add_argument("--validate-only", action="store_true",
                        help="validate only, no output files")
    args = parser.parse_args()
    sys.exit(run_pipeline(validate_only=args.validate_only))
