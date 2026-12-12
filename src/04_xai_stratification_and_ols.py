"""
Step 4: Out-of-Fold Explainable AI (Domain Block Permutation Importance),
3x3 Edlink SES x Access Regularity Stratification, Pairwise Welch's t-Tests with Holm Correction,
and HC3 Covariate-Controlled OLS Regression Models with VIF Diagnostics (Tables 9-12 & Fig. 6).
"""

import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import ttest_ind
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from utils import FORMATIVE_Z, FULL_12_FEATURES, RANDOM_STATE, SES_FEATURES, TEMPORAL_FEATURES, VOLUME_FEATURES, fold_standardize_formative, load_and_harmonize_dataset


def run_xai_and_observational_models(df: pd.DataFrame, out_dir: str = "results/tables") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    df = df.copy()
    course_dummies = pd.get_dummies(df["course_id"], prefix="course", dtype=float)
    df_enc = pd.concat([df, course_dummies], axis=1)
    course_cols = ["course_MK_2", "course_MK_3"]
    feature_cols = FULL_12_FEATURES + course_cols

    # 1. Simultaneous Domain Block Out-of-Fold Permutation Importance (5-Fold CV, 30 repeats)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    domain_blocks = {
        "Formative_Assessments": FORMATIVE_Z,
        "Temporal_LMS_Dynamics": TEMPORAL_FEATURES,
        "Edlink_SES_Domain": SES_FEATURES,
        "Curricular_Context": course_cols,
        "Raw_Clicks_Logins": VOLUME_FEATURES,
    }

    rng = np.random.default_rng(RANDOM_STATE)
    block_drops = {k: [] for k in domain_blocks}

    for tr_idx, te_idx in skf.split(df_enc, df_enc["final_exam_risk"]):
        tr_df, te_df = fold_standardize_formative(df_enc.iloc[tr_idx], df_enc.iloc[te_idx], mode="within_course_in_sample")
        X_tr, y_tr = tr_df[feature_cols].values, tr_df["final_exam_score"].values
        X_te_df, y_te = te_df[feature_cols].copy(), te_df["final_exam_score"].values

        reg = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE)
        reg.fit(X_tr, y_tr)
        base_r2 = r2_score(y_te, reg.predict(X_te_df.values))

        for dom_name, cols in domain_blocks.items():
            for _ in range(30):
                X_perm = X_te_df.copy()
                perm_idx = rng.permutation(len(X_perm))
                X_perm[cols] = X_perm[cols].values[perm_idx]
                perm_r2 = r2_score(y_te, reg.predict(X_perm.values))
                block_drops[dom_name].append(base_r2 - perm_r2)

    perm_rows = [
        {
            "domain": k,
            "oof_delta_r2_mean": round(float(np.mean(v)), 4),
            "oof_delta_r2_sd": round(float(np.std(v, ddof=1)), 4),
        }
        for k, v in block_drops.items()
    ]
    perm_df = pd.DataFrame(perm_rows).sort_values("oof_delta_r2_mean", ascending=False)

    # 2. 3x3 SES x Access Regularity Stratification & Welch + Holm Contrasts
    def ses_tier(val):
        if val <= 52.0:
            return "Low_SES_le_52.0"
        if val < 60.0:
            return "Moderate_SES_52.1_59.9"
        return "Active_SES_ge_60.0"

    def reg_tier(val):
        if val <= 2.5:
            return "Regular_le_2.5d"
        if val <= 3.5:
            return "Moderate_2.5_3.5d"
        return "Irregular_gt_3.5d"

    df["ses_stratum"] = df["student_engagement_score"].apply(ses_tier)
    df["reg_stratum"] = df["access_interval_std_days"].apply(reg_tier)

    contrast_rows = []
    raw_pvals = []
    for s_tier in ["Active_SES_ge_60.0", "Moderate_SES_52.1_59.9", "Low_SES_le_52.0"]:
        sub = df[df["ses_stratum"] == s_tier]
        for r1, r2_lbl in [
            ("Regular_le_2.5d", "Moderate_2.5_3.5d"),
            ("Moderate_2.5_3.5d", "Irregular_gt_3.5d"),
            ("Regular_le_2.5d", "Irregular_gt_3.5d"),
        ]:
            g1 = sub[sub["reg_stratum"] == r1]["final_exam_score"].values
            g2 = sub[sub["reg_stratum"] == r2_lbl]["final_exam_score"].values
            if len(g1) >= 2 and len(g2) >= 2:
                _, p_raw = ttest_ind(g1, g2, equal_var=False)
                raw_pvals.append(p_raw)
                contrast_rows.append({
                    "ses_stratum": s_tier,
                    "contrast": f"{r1} vs {r2_lbl}",
                    "n1": len(g1),
                    "n2": len(g2),
                    "mean_diff": round(float(np.mean(g1) - np.mean(g2)), 2),
                    "raw_p": float(p_raw),
                })

    if raw_pvals:
        _, p_holm, _, _ = multipletests(raw_pvals, method="holm")
        for row, ph in zip(contrast_rows, p_holm):
            row["holm_p"] = round(float(ph), 4)
            row["raw_p"] = round(row["raw_p"], 4)

    contrasts_df = pd.DataFrame(contrast_rows)

    # 3. HC3 Covariate-Controlled OLS Regression Models (Model 1 vs Model 2) + VIF
    df_ols, _ = fold_standardize_formative(df_enc, df_enc, mode="within_course_in_sample")
    df_ols["formative_mean_z"] = df_ols[FORMATIVE_Z].mean(axis=1)

    m1_cols = [
        "student_engagement_score",
        "access_interval_std_days",
        "avg_hours_before_deadline",
        "on_time_submission_ratio",
        "lms_total_clicks",
        "lms_login_freq",
        "course_MK_2",
        "course_MK_3",
    ]
    m2_cols = ["formative_mean_z"] + m1_cols

    ols_rows = []
    for m_name, cols in [("Model1_Without_Formative", m1_cols), ("Model2_With_Formative", m2_cols)]:
        X_ols = sm.add_constant(df_ols[cols])
        fit = sm.OLS(df_ols["final_exam_score"], X_ols).fit(cov_type="HC3")
        for idx_c, col_name in enumerate(X_ols.columns):
            vif_val = np.nan if col_name == "const" else variance_inflation_factor(X_ols.values, idx_c)
            ols_rows.append({
                "model": m_name,
                "predictor": col_name,
                "beta": round(float(fit.params[col_name]), 4),
                "se_hc3": round(float(fit.bse[col_name]), 4),
                "z_stat": round(float(fit.tvalues[col_name]), 2),
                "p_value": round(float(fit.pvalues[col_name]), 4),
                "vif": round(float(vif_val), 2) if not np.isnan(vif_val) else np.nan,
                "adj_r2": round(float(fit.rsquared_adj), 4),
            })

    ols_df = pd.DataFrame(ols_rows)
    perm_df.to_csv(os.path.join(out_dir, "generated_table09_permutation_importance.csv"), index=False)
    contrasts_df.to_csv(os.path.join(out_dir, "generated_table11_welch_holm.csv"), index=False)
    ols_df.to_csv(os.path.join(out_dir, "generated_table12_ols_hc3.csv"), index=False)
    print("[Step 4] Out-of-fold permutation importance, Welch-Holm contrasts, and HC3 OLS saved.")
    return {"perm": perm_df, "contrasts": contrasts_df, "ols": ols_df}


if __name__ == "__main__":
    data = load_and_harmonize_dataset()
    run_xai_and_observational_models(data)
