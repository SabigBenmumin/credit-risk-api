
import csv
from pathlib import Path

FIELDS = [
    "date_time",
    "version",
    "model_name",
    "cv_roc_auc_mean",
    "cv_roc_auc_std",
    "cv_recall_mean",
    "cv_recall_std",
    "selected",
    "test_roc_auc",
    "threshold",
    "precision_class1",
    "recall_class1",
    "f1_class1",
    "accuracy",
    "macro_f1",
]


def training_record(records: list[dict], filepath: str | Path) -> bool:
    filepath = Path(filepath)

    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)

        file_exists = filepath.exists() and filepath.stat().st_size > 0

        with filepath.open(
            mode="a",
            newline="",
            encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)

            if not file_exists:
                writer.writeheader()

            writer.writerows(records)

        return True

    except (OSError, csv.Error) as e:
        print(f"Error recording experiment: {e}")
        return False
