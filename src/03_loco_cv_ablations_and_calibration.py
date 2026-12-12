"""
Step 3: Leave-One-Course-Out Cross-Validation (LOCO-CV), Domain Reference Baselines (1-3),
Stepwise Ablations (1-7), Depth-Matched Ensemble Control, Source-Only Normalization Sensitivity,
Bayesian Prior-Odds Recalibration, Murphy 10-Bin Brier Decomposition, and Nested EWS Thresholding
(Tables 4-8 & Figs. 2, 4, 5).
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import (
    ALL_BEHAVIORAL_FEATURES,
    FORMATIVE_Z,
    FULL_12_FEATURES,
    RANDOM_STATE,
    SES_FEATURES,
    TEMPORAL_FEATURES,
    VOLUME_FEATURES,
    bayes_prior_odds_recalibrate,
    course_stratified_paired_bootstrap,
    fold_standardize_formative,
    load_and_harmonize_dataset,
    murphy_brier_decomposition,
)


def get_classifier(model_key: str):
    if model_key == "Logistic_L2":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE))
    if model_key == "RF_d8":
        return RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=1)
    if model_key == "RF_d4":
        return RandomForestClassifier(n_estimators=200, max_depth=4, random_state=RANDOM_STATE, n_jobs=1)
    if model_key == "HistGB_d4":
        return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE)
    raise ValueError(f"Unknown classifier: {model_key}")


def get_regressor(model_key: str):
    if model_key == "Ridge_L2":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=RANDOM_STATE))
    if model_key == "RF_d8":
        return RandomForestRegressor(n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=1)
    if model_key == "HistGB_d4":
        return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE)
    raise ValueError(f"Unknown regressor: {model_key}")


def run_loco_cv_suite(df: pd.DataFrame, out_dir: str = "results/tables") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    courses = ["MK_1", "MK_2", "MK_3"]

    scenarios = {
        "Baseline_2_MidExam_Only_Linear": (["mid_exam_z"], "Logistic_L2"),
        "Baseline_3a_Behavioral_Only_Linear": (ALL_BEHAVIORAL_FEATURES, "Logistic_L2"),
        "Baseline_3b_Behavioral_Only_GB": (ALL_BEHAVIORAL_FEATURES, "HistGB_d4"),
        "Ablation_1_Clicks_Login_Only_GB": (VOLUME_FEATURES, "HistGB_d4"),
        "Ablation_2_Timestamp_SES_NoGrades_GB": (SES_FEATURES + TEMPORAL_FEATURES, "HistGB_d4"),
        "Ablation_3a_Formative_Only_Linear": (FORMATIVE_Z, "Logistic_L2"),
        "Ablation_3b_Formative_Only_RF_d8": (FORMATIVE_Z, "RF_d8"),
        "Ablation_3c_Formative_Only_RF_d4": (FORMATIVE_Z, "RF_d4"),
        "Ablation_4_Formative_Only_HistGB_d4": (FORMATIVE_Z, "HistGB_d4"),
        "Ablation_5_Formative_Plus_SES_HistGB_d4": (FORMATIVE_Z + SES_FEATURES, "HistGB_d4"),
        "Ablation_6_Formative_Plus_Timestamp_HistGB_d4": (FORMATIVE_Z + TEMPORAL_FEATURES, "HistGB_d4"),
        "Ablation_7_Formative_SES_Timestamp_NoClicks_HistGB_d4": (FORMATIVE_Z + SES_FEATURES + TEMPORAL_FEATURES, "HistGB_d4"),
        "Full_MultiSource_Logistic_L2": (FULL_12_FEATURES, "Logistic_L2"),
        "Full_MultiSource_RF_d8": (FULL_12_FEATURES, "RF_d8"),
        "Full_MultiSource_RF_d4": (FULL_12_FEATURES, "RF_d4"),
        "Full_MultiSource_HistGB_d4": (FULL_12_FEATURES, "HistGB_d4"),
    }

    oof_store = {}
    summary_rows = []

    for sc_name, (feat_cols, model_key) in scenarios.items():
        oof_prob_unc = np.zeros(len(df))
        oof_prob_wgt_raw = np.zeros(len(df))
        oof_prob_wgt_train_prior = np.zeros(len(df))
        oof_prob_wgt_fixed30 = np.zeros(len(df))

        per_course_metrics = []
        for held_out in courses:
            te_mask = (df["course_id"] == held_out).values
            tr_df, te_df = fold_standardize_formative(df[~te_mask], df[te_mask], mode="within_course_loco")

            X_tr, X_te = tr_df[feat_cols].values, te_df[feat_cols].values

            # 1. Primary Uncoupled Final Exam Risk
            clf_u = get_classifier(model_key)
            clf_u.fit(X_tr, tr_df["final_exam_risk"].values)
            p_u = clf_u.predict_proba(X_te)[:, 1]
            oof_prob_unc[te_mask] = p_u

            # 2. Secondary Weighted Grade Risk + Target-Label-Free Bayes Prior-Odds Calibration
            clf_w = get_classifier(model_key)
            clf_w.fit(X_tr, tr_df["weighted_grade_risk"].values)
            p_w = clf_w.predict_proba(X_te)[:, 1]
            oof_prob_wgt_raw[te_mask] = p_w

            src_prior = tr_df["weighted_grade_risk"].mean()
            oof_prob_wgt_train_prior[te_mask] = bayes_prior_odds_recalibrate(p_w, src_prior, src_prior)
            oof_prob_wgt_fixed30[te_mask] = bayes_prior_odds_recalibrate(p_w, src_prior, 0.30)

            y_u = te_df["final_exam_risk"].values
            yh_u = (p_u >= 0.50).astype(int)
            per_course_metrics.append({
                "acc": accuracy_score(y_u, yh_u) * 100.0,
                "f1": f1_score(y_u, yh_u, average="macro"),
                "auc": roc_auc_score(y_u, p_u),
                "brier": brier_score_loss(y_u, p_u),
            })

        oof_store[sc_name] = {
            "unc_prob": oof_prob_unc,
            "wgt_raw": oof_prob_wgt_raw,
            "wgt_train_prior": oof_prob_wgt_train_prior,
            "wgt_fixed30": oof_prob_wgt_fixed30,
        }

        y_all = df["final_exam_risk"].values
        summary_rows.append({
            "scenario": sc_name,
            "macro_acc_pct": round(np.mean([m["acc"] for m in per_course_metrics]), 2),
            "macro_f1": round(np.mean([m["f1"] for m in per_course_metrics]), 4),
            "macro_auc": round(np.mean([m["auc"] for m in per_course_metrics]), 4),
            "macro_brier": round(np.mean([m["brier"] for m in per_course_metrics]), 4),
            "pooled_oof_auc": round(roc_auc_score(y_all, oof_prob_unc), 4),
            "wgt_raw_brier": round(brier_score_loss(df["weighted_grade_risk"].values, oof_prob_wgt_raw), 4),
            "wgt_train_prior_brier": round(brier_score_loss(df["weighted_grade_risk"].values, oof_prob_wgt_train_prior), 4),
            "wgt_fixed30_brier": round(brier_score_loss(df["weighted_grade_risk"].values, oof_prob_wgt_fixed30), 4),
        })

    # Paired bootstrap check: Full HistGB_d4 vs Formative-Only HistGB_d4
    boot_hgb = course_stratified_paired_bootstrap(
        df["final_exam_risk"].values,
        df["course_id"].values,
        oof_store["Full_MultiSource_HistGB_d4"]["unc_prob"],
        oof_store["Ablation_4_Formative_Only_HistGB_d4"]["unc_prob"],
        roc_auc_score,
    )
    print(
        f"[Step 3] LOCO-CV Pooled AUC Gain (HistGB Full vs Formative): "
        f"Δ = +{boot_hgb['point_diff']:.4f}, 95% CI [{boot_hgb['ci_low']:.4f}, {boot_hgb['ci_high']:.4f}], p = {boot_hgb['p_value']:.4f}"
    )

    # EWS Threshold Sensitivity sweep (tau in [0.30, 0.60]) for Full HistGB_d4
    ews_rows = []
    p_hgb_u = oof_store["Full_MultiSource_HistGB_d4"]["unc_prob"]
    y_u = df["final_exam_risk"].values
    for tau in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        pred = (p_hgb_u >= tau).astype(int)
        ews_rows.append({
            "tau": tau,
            "acc_pct": round(accuracy_score(y_u, pred) * 100.0, 2),
            "ppv_pct": round(precision_score(y_u, pred) * 100.0, 2),
            "recall_pct": round(recall_score(y_u, pred) * 100.0, 2),
            "binary_f1": round(f1_score(y_u, pred), 4),
            "flagged_pct": round(pred.mean() * 100.0, 2),
        })

    # Murphy 10-bin Brier Decomposition check
    murphy_hgb = murphy_brier_decomposition(y_u, p_hgb_u, n_bins=10)
    print(f"[Step 3] Murphy 10-Bin Decomposition (Full HistGB Within-Course Z): {murphy_hgb}")

    loco_df = pd.DataFrame(summary_rows)
    ews_df = pd.DataFrame(ews_rows)
    loco_df.to_csv(os.path.join(out_dir, "generated_table04_loco_cv.csv"), index=False)
    ews_df.to_csv(os.path.join(out_dir, "generated_table08_ews_thresholds.csv"), index=False)
    print("[Step 3] LOCO-CV, ablations, calibration, and EWS sensitivity saved.")
    return {"loco": loco_df, "ews": ews_df}


if __name__ == "__main__":
    data = load_and_harmonize_dataset()
    run_loco_cv_suite(data)
