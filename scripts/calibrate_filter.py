"""Calibrate filter threshold on human listening audit data."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description="Evaluate keep rule against human listening audit")
    p.add_argument("--audit-csv", required=True, help="CSV containing hyp, text, keys, cer, and human_verdict")
    p.add_argument("--cer-limit", type=float, default=0.20)
    args = p.parse_args()

    tp, fp, tn, fn = 0, 0, 0, 0
    with open(args.audit_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            human_ok = str(row.get("human_verdict", "")).strip().upper() in ("PASS", "GOOD", "OK", "1")
            cer = float(row.get("cer", 0.0))
            all_keys = str(row.get("all_keys", "False")).strip().lower() == "true"

            pred_ok = all_keys or (cer <= args.cer_limit)
            if pred_ok and human_ok:
                tp += 1
            elif pred_ok and not human_ok:
                fp += 1
            elif not pred_ok and not human_ok:
                tn += 1
            else:
                fn += 1

    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total else 0.0
    print(f"Calibration on {total} samples with CER limit={args.cer_limit}:")
    print(f"Accuracy: {acc * 100:.2f}% | True Pos: {tp}, False Pos: {fp}, True Neg: {tn}, False Neg: {fn}")


if __name__ == "__main__":
    main()
