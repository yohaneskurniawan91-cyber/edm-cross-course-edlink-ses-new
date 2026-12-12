"""
Master deterministic execution entrypoint for:
'Within-Program Cross-Course Generalizability in Multi-Source Learning Analytics'
(Kurniawan & Payong, 2026).

Usage:
    python src/run_all.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import load_and_harmonize_dataset, RANDOM_STATE
from importlib import import_module

s01 = import_module("01_descriptive_and_correlations")
s02 = import_module("02_hierarchical_cv_benchmarks")
s03 = import_module("03_loco_cv_ablations_and_calibration")
s04 = import_module("04_xai_stratification_and_ols")
s05 = import_module("05_privacy_k_anonymity_audit")


def main():
    t0 = time.time()
    print("=" * 76)
    print(f"CROSS-COURSE MULTI-SOURCE LEARNING ANALYTICS PIPELINE (random_state={RANDOM_STATE})")
    print("=" * 76)

    df = load_and_harmonize_dataset("data/dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv")
    print(f"[0/5] Loaded dataset: N = {len(df)} unique students across {df['class_id'].nunique()} classes.")

    s01.run_descriptive_summary(df)
    s02.run_hierarchical_cv(df)
    s03.run_loco_cv_suite(df)
    s04.run_xai_and_observational_models(df)
    s05.run_k_anonymity_audit(df)

    elapsed = time.time() - t0
    print("=" * 76)
    print(f"ALL PIPELINE STAGES COMPLETED SUCCESSFULLY IN {elapsed:.2f}s")
    print("=" * 76)


if __name__ == "__main__":
    main()
