"""
Step 2: Hierarchical Within-Program Validation (Stratified 5-Fold CV & Canonical 10-Class GroupKFold)
and Exact Two-Sided Wilcoxon Signed-Rank Tests (Table 3 & Fig. 3).
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, mean_squared_error, r2_score, roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import FORMATIVE_Z, FULL_12_FEATURES, RANDOM_STATE, fold_standardize_formative, load_and_harmonize_dataset


def build_models():
    return {
        "Logistic_Ridge": (
            make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
            make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=RANDOM_STATE)),
        ),
        "Random_Forest_d8": (
            RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=1),
            RandomForestRegressor(n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=1),
        ),
        "HistGradientBoosting_d4": (
            HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE),
            HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE),
        ),
    }


def run_hierarchical_cv(df: pd.DataFrame, out_dir: str = "results/tables") -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    df = df.sort_values(["class_id", "student_id"]).reset_index(drop=True)
    course_dummies = pd.get_dummies(df["course_id"], prefix="course", dtype=float)
    df_enc = pd.concat([df, course_dummies], axis=1)
    course_cols = list(course_dummies.columns)

    schemes = {
        "Stratified_5Fold": StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(df_enc, df_enc["final_exam_risk"]),
        "GroupKFold_10Class": GroupKFold(n_splits=10).split(df_enc, df_enc["final_exam_risk"], groups=df_enc["class_id"]),
    }

    records = []
    class_correct_counts = {"GroupKFold_10Class": {}}

    for scheme_name, splitter in schemes.items():
        splits = list(splitter)
        for feat_label, base_cols in [("Formative_Only", FORMATIVE_Z), ("Full_MultiSource", FULL_12_FEATURES)]:
            feature_cols = base_cols + course_cols
            for model_name, (clf_proto, reg_proto) in build_models().items():
                oof_prob_unc = np.zeros(len(df_enc))
                oof_prob_wgt = np.zeros(len(df_enc))
                oof_pred_reg = np.zeros(len(df_enc))

                for tr_idx, te_idx in splits:
                    tr_df, te_df = fold_standardize_formative(
                        df_enc.iloc[tr_idx], df_enc.iloc[te_idx], mode="within_course_in_sample"
                    )
                    X_tr, X_te = tr_df[feature_cols].values, te_df[feature_cols].values

                    # Uncoupled Final Exam Risk
                    clf_u = build_models()[model_name][0]
                    clf_u.fit(X_tr, tr_df["final_exam_risk"].values)
                    oof_prob_unc[te_idx] = clf_u.predict_proba(X_te)[:, 1]

                    # Weighted Final Grade Risk
                    clf_w = build_models()[model_name][0]
                    clf_w.fit(X_tr, tr_df["weighted_grade_risk"].values)
                    oof_prob_wgt[te_idx] = clf_w.predict_proba(X_te)[:, 1]

                    # Continuous Final Exam Score
                    reg = build_models()[model_name][1]
                    reg.fit(X_tr, tr_df["final_exam_score"].values)
                    oof_pred_reg[te_idx] = reg.predict(X_te)

                for tgt_name, y_bin, p_bin in [
                    ("Uncoupled_Final_Exam_Risk", df_enc["final_exam_risk"].values, oof_prob_unc),
                    ("Weighted_Grade_Risk", df_enc["weighted_grade_risk"].values, oof_prob_wgt),
                ]:
                    y_hat = (p_bin >= 0.50).astype(int)
                    records.append({
                        "scheme": scheme_name,
                        "feature_set": feat_label,
                        "target": tgt_name,
                        "model": model_name,
                        "acc_pct": round(accuracy_score(y_bin, y_hat) * 100.0, 2),
                        "macro_f1": round(f1_score(y_bin, y_hat, average="macro"), 4),
                        "auc_roc": round(roc_auc_score(y_bin, p_bin), 4),
                        "pr_auc": round(average_precision_score(y_bin, p_bin), 4),
                        "brier": round(brier_score_loss(y_bin, p_bin), 4),
                    })
                    if scheme_name == "GroupKFold_10Class" and feat_label == "Full_MultiSource" and tgt_name == "Weighted_Grade_Risk":
                        df_tmp = pd.DataFrame({"class_id": df_enc["class_id"], "correct": (y_bin == y_hat).astype(int)})
                        class_correct_counts["GroupKFold_10Class"][model_name] = df_tmp.groupby("class_id")["correct"].sum().sort_index().values

                rmse = np.sqrt(mean_squared_error(df_enc["final_exam_score"].values, oof_pred_reg))
                r2 = r2_score(df_enc["final_exam_score"].values, oof_pred_reg) * 100.0
                records.append({
                    "scheme": scheme_name,
                    "feature_set": feat_label,
                    "target": "Final_Exam_Score_Reg",
                    "model": model_name,
                    "acc_pct": round(rmse, 2),
                    "macro_f1": round(r2, 2),
                    "auc_roc": np.nan,
                    "pr_auc": np.nan,
                    "brier": np.nan,
                })

    if "HistGradientBoosting_d4" in class_correct_counts["GroupKFold_10Class"]:
        c_hgb = class_correct_counts["GroupKFold_10Class"]["HistGradientBoosting_d4"]
        c_rf = class_correct_counts["GroupKFold_10Class"]["Random_Forest_d8"]
        stat, p_w = wilcoxon(c_hgb, c_rf, zero_method="wilcox", alternative="two-sided")
        print(f"[Step 2] Canonical 10-Class GroupKFold Wilcoxon (HistGB vs RF): W = {stat:.1f}, p = {p_w:.4f}")

    out_df = pd.DataFrame(records)
    out_df.to_csv(os.path.join(out_dir, "generated_table03_hierarchical_cv.csv"), index=False)
    print("[Step 2] Hierarchical CV benchmarks saved.")
    return out_df


if __name__ == "__main__":
    data = load_and_harmonize_dataset()
    run_hierarchical_cv(data)
