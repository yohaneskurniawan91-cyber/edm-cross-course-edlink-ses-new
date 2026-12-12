"""
Step 5: Quasi-Identifier k-Anonymity Audit (30 cells: course_id x class_id x ses_stratum)
for UU PDP (Law No. 27 of 2022) Compliance (Table 13).
"""

import os
import pandas as pd
from utils import load_and_harmonize_dataset


def run_k_anonymity_audit(df: pd.DataFrame, out_dir: str = "results/tables") -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    df = df.copy()

    def ses_tier(val):
        if val <= 52.0:
            return "Low_SES_le_52.0"
        if val < 60.0:
            return "Moderate_SES_52.1_59.9"
        return "Active_SES_ge_60.0"

    df["ses_stratum"] = df["student_engagement_score"].apply(ses_tier)

    pivot = (
        df.pivot_table(
            index=["course_id", "course_name", "class_id"],
            columns="ses_stratum",
            values="student_id",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
    )
    tier_cols = ["Low_SES_le_52.0", "Moderate_SES_52.1_59.9", "Active_SES_ge_60.0"]
    pivot["class_total"] = pivot[tier_cols].sum(axis=1)
    min_k = int(pivot[tier_cols].min().min())
    assert min_k >= 5, f"k-anonymity violation: min cell count {min_k} < 5"

    pivot.to_csv(os.path.join(out_dir, "generated_table13_k_anonymity.csv"), index=False)
    print(f"[Step 5] 30-cell quasi-identifier k-anonymity verified: min k = {min_k} >= 5 (N = {int(pivot['class_total'].sum())}).")
    return pivot


if __name__ == "__main__":
    data = load_and_harmonize_dataset()
    run_k_anonymity_audit(data)
