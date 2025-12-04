import os
import pandas as pd

from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

# Paths
REFERENCE_DATA = "data/processed/test.csv"
CURRENT_DATA = "logs/predictions.csv"
OUTPUT_REPORT = "monitoring_report.html"

# Columns from creditcard dataset
FEATURE_COLS = [
    "Time",
    "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9",
    "V10", "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19",
    "V20", "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28",
    "Amount",
]


def generate_report():
    # 1. Check if logs exist
    if not os.path.exists(CURRENT_DATA):
        print("⚠ No prediction logs yet. Call the /predict API a few times first.")
        return

    # 2. Load reference and current data
    ref_raw = pd.read_csv(REFERENCE_DATA)
    cur_raw = pd.read_csv(CURRENT_DATA)

    # 3. Drop label from reference if present
    if "Class" in ref_raw.columns:
        ref_raw = ref_raw.drop(columns=["Class"])

    # 4. Keep only common feature columns in both datasets
    missing_in_cur = [c for c in FEATURE_COLS if c not in cur_raw.columns]
    if missing_in_cur:
        print("❌ Some feature columns are missing in logs/predictions.csv:", missing_in_cur)
        print("   Make sure you log all input features in app.py.")
        return

    ref = ref_raw[FEATURE_COLS]
    cur = cur_raw[FEATURE_COLS]

    # 5. Define schema: all features are numerical
    schema = DataDefinition(
        numerical_columns=FEATURE_COLS,
    )

    # 6. Wrap into Evidently Datasets
    ref_ds = Dataset.from_pandas(ref, data_definition=schema)
    cur_ds = Dataset.from_pandas(cur, data_definition=schema)

    # 7. Build Report with Data Drift + Data Summary
    report = Report([
        DataDriftPreset(),
        DataSummaryPreset(),
    ])

    # NOTE: docs use: report.run(current, reference)
    eval_result = report.run(cur_ds, ref_ds)

    # 8. Save HTML report
    eval_result.save_html(OUTPUT_REPORT)

    print(f"📊 SUCCESS — Monitoring report generated: {OUTPUT_REPORT}")


if __name__ == "__main__":
    generate_report()
