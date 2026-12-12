"""
Shared utilities for leakage-free preprocessing, Bayesian prior-odds calibration,
Murphy 10-bin Brier decomposition, and course-stratified paired bootstrap testing.
"""

import hashlib
import os
import numpy as np
import pandas as pd

EXPECTED_DATASET_SHA256 = "9cdfd09d2b41f0ec2b687c5ad31d197817e3203056da5458575ad15dd316d712"
RANDOM_STATE = 42

FORMATIVE_RAW = ["mid_exam_score", "assignment_avg", "quiz_avg"]
FORMATIVE_Z = ["mid_exam_z", "assignment_z", "quiz_z"]
SES_FEATURES = [
    "student_engagement_score",
    "ses_interaction_pct",
    "ses_feedback_pct",
    "ses_attendance_pct",
]
TEMPORAL_FEATURES = [
    "access_interval_std_days",
    "avg_hours_before_deadline",
    "on_time_submission_ratio",
]
VOLUME_FEATURES = ["lms_login_freq", "lms_total_clicks"]
ALL_BEHAVIORAL_FEATURES = SES_FEATURES + TEMPORAL_FEATURES + VOLUME_FEATURES
FULL_12_FEATURES = FORMATIVE_Z + ALL_BEHAVIORAL_FEATURES


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_harmonize_dataset(csv_path: str = "data/dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv") -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Please place 'dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv' "
            f"(expected SHA-256: {EXPECTED_DATASET_SHA256}) in the data/ directory."
        )
    digest = sha256_file(csv_path)
    if digest != EXPECTED_DATASET_SHA256:
        print(f"[WARNING] Dataset SHA-256 mismatch! Got {digest}, expected {EXPECTED_DATASET_SHA256}.")

    df = pd.read_csv(csv_path)
    alias_map = {
        "uts_score": "mid_exam_score",
        "tugas_avg": "assignment_avg",
        "uas_score": "final_exam_score",
        "nilai_akhir": "final_grade",
        "kode_mk": "course_id",
        "nama_mk": "course_name",
        "kelas": "class_id",
    }
    df = df.rename(columns={k: v for k, v in alias_map.items() if k in df.columns and v not in df.columns})

    if "final_grade" not in df.columns:
        df["final_grade"] = (
            0.20 * df["assignment_avg"]
            + 0.15 * df["quiz_avg"]
            + 0.30 * df["mid_exam_score"]
            + 0.35 * df["final_exam_score"]
        )
    if "final_exam_risk" not in df.columns:
        df["final_exam_risk"] = (df["final_exam_score"] < 65.0).astype(int)
    if "weighted_grade_risk" not in df.columns:
        df["weighted_grade_risk"] = (df["final_grade"] < 65.0).astype(int)

    return df


def fold_standardize_formative(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    mode: str = "within_course_loco",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Leakage-free fold-wise Z-score standardization of formative assessments.
    - 'within_course_in_sample': uses training-fold course mean/SD applied to matching test course (5-Fold / GroupKFold).
    - 'within_course_loco': standardizes each training course internally, and standardizes unseen target course
      using solely target course pre-final formative mean/SD (without exposing target Final Exam labels).
    - 'source_only_pooled': standardizes both training and unseen target using a single pooled mean/SD computed
      strictly across source training observations.
    """
    tr = train_df.copy()
    te = test_df.copy()

    if mode == "within_course_in_sample":
        for col, zcol in zip(FORMATIVE_RAW, FORMATIVE_Z):
            stats = tr.groupby("course_id")[col].agg(["mean", "std"])
            tr[zcol] = (tr[col] - tr["course_id"].map(stats["mean"])) / tr["course_id"].map(stats["std"]).replace(0, 1.0)
            te[zcol] = (te[col] - te["course_id"].map(stats["mean"])) / te["course_id"].map(stats["std"]).replace(0, 1.0)
    elif mode == "within_course_loco":
        for col, zcol in zip(FORMATIVE_RAW, FORMATIVE_Z):
            stats = tr.groupby("course_id")[col].agg(["mean", "std"])
            tr[zcol] = (tr[col] - tr["course_id"].map(stats["mean"])) / tr["course_id"].map(stats["std"]).replace(0, 1.0)
            te_mean = te[col].mean()
            te_std = te[col].std(ddof=1) if te[col].std(ddof=1) > 0 else 1.0
            te[zcol] = (te[col] - te_mean) / te_std
    elif mode == "source_only_pooled":
        for col, zcol in zip(FORMATIVE_RAW, FORMATIVE_Z):
            mu = tr[col].mean()
            sd = tr[col].std(ddof=1) if tr[col].std(ddof=1) > 0 else 1.0
            tr[zcol] = (tr[col] - mu) / sd
            te[zcol] = (te[col] - mu) / sd
    else:
        raise ValueError(f"Unknown normalization mode: {mode}")

    return tr, te


def bayes_prior_odds_recalibrate(probs: np.ndarray, source_prior: float, target_prior: float, eps: float = 1e-6) -> np.ndarray:
    """
    Target-label-free Bayesian prior-odds recalibration (Saerens et al., 2002):
    P_cal(y=1|x) = [P_src(y=1|x) * (pi_tgt / pi_src)] /
                   [P_src(y=1|x) * (pi_tgt / pi_src) + (1 - P_src(y=1|x)) * ((1 - pi_tgt) / (1 - pi_src))]
    """
    p = np.clip(probs, eps, 1.0 - eps)
    pi_s = np.clip(source_prior, eps, 1.0 - eps)
    pi_t = np.clip(target_prior, eps, 1.0 - eps)
    num = p * (pi_t / pi_s)
    den = num + (1.0 - p) * ((1.0 - pi_t) / (1.0 - pi_s))
    return num / den


def murphy_brier_decomposition(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict:
    """
    10-bin Murphy (1973) Brier score decomposition:
    Brier = Reliability - Resolution + Uncertainty + Within-Bin residual.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    N = len(y_true)
    o_bar = np.mean(y_true)
    uncertainty = o_bar * (1.0 - o_bar)
    brier = np.mean((y_prob - y_true) ** 2)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)

    reliability = 0.0
    resolution = 0.0
    within_bin = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        nk = np.sum(mask)
        if nk > 0:
            fk = np.mean(y_prob[mask])
            ok = np.mean(y_true[mask])
            reliability += (nk / N) * ((fk - ok) ** 2)
            resolution += (nk / N) * ((ok - o_bar) ** 2)
            within_bin += np.sum((y_prob[mask] - fk) ** 2 - (y_true[mask] - ok) ** 2) / N

    return {
        "brier": float(brier),
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
        "within_bin": float(within_bin),
    }


def course_stratified_paired_bootstrap(
    y_true: np.ndarray,
    courses: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    metric_fn,
    n_boot: int = 2000,
    seed: int = RANDOM_STATE,
) -> dict:
    """
    2,000-iteration course-stratified paired bootstrap comparing model A minus model B.
    """
    rng = np.random.default_rng(seed)
    unique_courses = np.unique(courses)
    course_indices = {c: np.where(courses == c)[0] for c in unique_courses}

    point_diff = float(metric_fn(y_true, score_a) - metric_fn(y_true, score_b))
    boot_diffs = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        sampled_idx = np.concatenate([
            rng.choice(idxs, size=len(idxs), replace=True) for idxs in course_indices.values()
        ])
        boot_diffs[b] = metric_fn(y_true[sampled_idx], score_a[sampled_idx]) - metric_fn(
            y_true[sampled_idx], score_b[sampled_idx]
        )

    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
    p_le = np.mean(boot_diffs <= 0.0)
    p_ge = np.mean(boot_diffs >= 0.0)
    p_val = max(2.0 * min(p_le, p_ge), 1.0 / n_boot)
    se_mc = np.sqrt(p_val * (1.0 - p_val) / n_boot)

    return {
        "point_diff": point_diff,
        "boot_mean": float(np.mean(boot_diffs)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(min(p_val, 1.0)),
        "se_mc": float(se_mc),
    }
