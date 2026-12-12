"""
Step 1: Descriptive Cohort Overview (Table 1) and Multi-Source Correlation Analysis (Fig. 1).
"""

import os
import pandas as pd
from utils import load_and_harmonize_dataset


def run_descriptive_summary(df: pd.DataFrame, out_dir: str = "results/tables") -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    df = df.copy()
    df["pre_final_65"] = (
        0.20 * df["assignment_avg"] + 0.15 * df["quiz_avg"] + 0.30 * df["mid_exam_score"]
    )
    df["pre_final_100"] = df["pre_final_65"] / 0.65

    rows = []
    for cid, grp in df.groupby("course_id", sort=True):
        rows.append({
            "course_id": cid,
            "course_name": grp["course_name"].iloc[0],
            "sks_total": int(grp.groupby("class_id")["sks"].first().sum()),
            "n_classes": int(grp["class_id"].nunique()),
            "n_students": int(len(grp)),
            "pre_final_mean_65": round(grp["pre_final_65"].mean(), 2),
            "pre_final_sd_65": round(grp["pre_final_65"].std(ddof=1), 2),
            "pre_final_mean_100": round(grp["pre_final_100"].mean(), 2),
            "ses_mean": round(grp["student_engagement_score"].mean(), 2),
            "ses_sd": round(grp["student_engagement_score"].std(ddof=1), 2),
            "active_ses_pct": round((grp["student_engagement_score"] >= 60.0).mean() * 100.0, 2),
            "weighted_grade_risk_pct": round(grp["weighted_grade_risk"].mean() * 100.0, 2),
            "uncoupled_exam_risk_pct": round(grp["final_exam_risk"].mean() * 100.0, 2),
        })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(os.path.join(out_dir, "generated_table01_descriptive.csv"), index=False)
    print("[Step 1] Descriptive cohort summary saved.")
    return summary_df


if __name__ == "__main__":
    data = load_and_harmonize_dataset()
    run_descriptive_summary(data)
