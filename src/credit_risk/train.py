from credit_risk import (data, features, record_run)
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, precision_recall_curve
import joblib
from datetime import datetime
import numpy as np
import hashlib
import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "default of credit card clients.xls"

RANDOM_STATE = 33
LR_MAX_ITER = 1000
CLASSWEIGHT = 'balanced'
HGB_MAX_ITER = 150
HGB_LEARNING_RATE = 0.05
TRAIN_DATETIME = datetime.now()

pay_cols = [f'PAY_{n}' for n in [0,2,3,4,5,6]]
payamt_cols = [f'PAY_AMT{n}' for n in range(1,7)]
billamt_cols = [f'BILL_AMT{n}' for n in range(1,7)]



engineered_num_cols = [
    "numofdelay",
    "utilization 6 m avg",
    "statement amt avg",
    "previous payment avg",
]
cat_cols = ['SEX', 'EDUCATION', 'MARRIAGE'] + pay_cols
num_cols = ['LIMIT_BAL', 'AGE'] + payamt_cols + billamt_cols + engineered_num_cols

categorical_mask = (
    [False] * len(num_cols)
    + [True] * len(cat_cols)
)

def create_fingerprint(data_path: Path) -> str:

    # Hash ของ Dataset
    dataset_hash = hashlib.sha256(
        data_path.read_bytes()
    ).hexdigest()

    # Configuration ของการทดลอง
    config = {
        "dataset_hash": dataset_hash,
        "pipeline_version": 1,
        "random_state": RANDOM_STATE,
        "test_size": 0.2,
        "cv_splits": 5,
        "cv_scoring": ["roc_auc", "recall"],
        "class_weight": CLASSWEIGHT,
        "lr_max_iter": LR_MAX_ITER,
        "hgb_max_iter": HGB_MAX_ITER,
        "hgb_learning_rate": HGB_LEARNING_RATE,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
    }

    config_json = json.dumps(
        config,
        sort_keys=True
    )

    return hashlib.sha256(
        config_json.encode()
    ).hexdigest()

def is_same_experiment(
    latest_model_path: Path,
    current_fingerprint: str
) -> bool:

    if not latest_model_path.exists():
        return False

    latest_model = joblib.load(latest_model_path)

    return (
        latest_model.get("fingerprint")
        == current_fingerprint
    )

def create_preprocessor(num_cols: list[str], cat_cols: list[str]):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            num_cols
        ),
        (
            "categorical",
            categorical_pipeline,
            cat_cols
        )
    ])

def get_next_version(version_path: Path) -> int:
    version_path.parent.mkdir(parents=True, exist_ok=True)

    if version_path.exists():
        content = version_path.read_text().strip()
        current_version = int(content) if content else 0
    else:
        current_version = 0

    next_version = current_version + 1

    version_path.write_text(str(next_version))

    return next_version

def create_hgb_preprocessor(num_cols, cat_cols):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
        ),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, num_cols),
        ("categorical", categorical_pipeline, cat_cols),
    ])

def create_transformers():
    cleaner = FunctionTransformer(
        data.clean,
        validate=False,
    )

    feature_engineer = FunctionTransformer(
        features.feature_engineer,
        kw_args={
            "limit_label":"LIMIT_BAL",
            "pay_cols": pay_cols,
            "payamt_cols": payamt_cols,
            "billamt_cols": billamt_cols
        },
        validate=False,
    )
    return cleaner, feature_engineer

def create_pipelines() -> dict[str, Pipeline]:

    def common_steps():
        cleaner, feature_engineer = create_transformers()

        return [
            ("cleaning", cleaner),
            ("feature_engineering", feature_engineer),
        ]

    pipelines = {
        "LogisticRegression": Pipeline([
            *common_steps(),

            (
                "prep",
                create_preprocessor(
                    num_cols=num_cols,
                    cat_cols=cat_cols,
                )
            ),

            (
                "clf",
                LogisticRegression(
                    max_iter=LR_MAX_ITER,
                    class_weight=CLASSWEIGHT,
                    random_state=RANDOM_STATE,
                )
            ),
        ]),

        "HistGradientBoosting": Pipeline([
            *common_steps(),

            (
                "prep",
                create_hgb_preprocessor(
                    num_cols=num_cols,
                    cat_cols=cat_cols,
                )
            ),

            (
                "clf",
                HistGradientBoostingClassifier(
                    categorical_features=categorical_mask,
                    class_weight=CLASSWEIGHT,
                    max_iter=HGB_MAX_ITER,
                    learning_rate=HGB_LEARNING_RATE,
                    random_state=RANDOM_STATE,
                )
            ),
        ]),
    }

    return pipelines

def train_andsave(best=False):
    print(f"best model: {best_model_name} ============")
    best_pipeline.fit(x_train, y_train)

    y_prob = best_pipeline.predict_proba(x_test)[:, 1]
    y_pred = best_pipeline.predict(x_test)
    test_auc = roc_auc_score(y_test, y_prob)

    print(f"test ROC-AUC score: {test_auc:.4f}\n")
    print("classification report on test set:")
    report = classification_report(y_test, y_pred, output_dict=True)
    print(report)
    record_run.trainig_record([
        TRAIN_DATETIME,
        f"{best_model_name}_V{version_number}",
        LR_MAX_ITER if name == "LogisticRegression" else HGB_MAX_ITER,
        HGB_LEARNING_RATE if name == "HistGradientBoosting" else "-",
        CLASSWEIGHT,
        report["1"]["precision"],
        report["1"]["recall"],
        report["1"]["f1-score"],
        report["accuracy"],
        report["macro avg"]["f1-score"],
        f"{mean_auc} ± {std_auc}"
    ], PROJECT_ROOT / "reports" / "runs.csv")

    output_dir = PROJECT_ROOT / "models" / f"v_{version_number}"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"best_model{best_model_name.lower()}_v{version_number}.joblib"

    artifact = {
        "model_name" : best_model_name+"_"+version_number,
        "pipeline": best_pipeline,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "test_roc_auc": test_auc,
        "report": classification_report(y_test, y_pred, output_dict=True),
    }
    joblib.dump(artifact, model_path)
    print(f"model saved: {model_path}")
    eval_path = output_dir / f"eval_{best_model_name.lower()}_v{version_number}.npz"
    np.savez(
        eval_path,
        confusion_matrix=confusion_matrix(y_test, y_pred),
        y_test=np.asarray(y_test),
        y_proba=np.asarray(y_prob)
    )
    print(f"eval data saved: {eval_path}")


if __name__ == "__main__":

    version_number = str(get_next_version(PROJECT_ROOT / "models" / "version.txt"))

    fingerprint = create_fingerprint(DATA_PATH)

    latest_model_path = (
        PROJECT_ROOT / "models" / f"v_{int(version_number)-1}" / "latest_model.joblib"
    )

    if is_same_experiment(
        latest_model_path,
        fingerprint
    ):
        print("Same experiment detected.")
        print("Training skipped. No new version created.")
        raise SystemExit(0)

    print("New experiment detected. Starting training...")

    # read file
    print(PROJECT_ROOT)
    print(DATA_PATH)
    df = data.load_data(DATA_PATH, header_idx=1)
    print(df.columns)


    # separate
    x = df.drop(columns=['default payment next month'])
    y = df['default payment next month']

    # split data
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE
    )

    pipelines = create_pipelines()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    scoring = {
        "roc_auc": "roc_auc",
        "recall": "recall"
    }

    cv_results = {}

    best_cv_score = -1.0
    best_model_name = None
    best_pipeline = None
    lost_cv_score = -1.0
    loss_model_name = None
    loss_pipeline = None

    for name, pipeline in pipelines.items():

        scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False
        )



        mean_auc = scores["test_roc_auc"].mean()
        std_auc = scores["test_roc_auc"].std()

        mean_recall = scores["test_recall"].mean()
        std_recall = scores["test_recall"].std()

        cv_results[name] = {
            "pipeline": pipeline,
            "mean_auc": mean_auc,
            "std_auc": std_auc,
            "mean_reacll": mean_recall,
            "std_recall": std_recall
        }

        print(
            f"{name:22s} | "
            f"ROC-AUC: {mean_auc:.4f} ± {std_auc:.4f} | "
            f"Recall: {mean_recall:.4f} ± {std_recall:.4f}"
        )

        if mean_auc > best_cv_score:
            lost_cv_score = best_cv_score
            loss_model_name = best_model_name
            loss_pipeline = pipeline
            best_cv_score = mean_auc
            best_model_name = name
            best_pipeline = pipeline


    print(f"best model: {best_model_name} ============")
    #-------------------------------------------------------------------------
    proba_cv = cross_val_predict(best_pipeline, x_train, y_train, cv=cv, method="predict_proba")[:, 1]

    p, r, th = precision_recall_curve(y_train, proba_cv)
    best_th = th[r[:-1] >= 0.95][-1] # recall >= 95%
    #-------------------------------------------------------------------------

    best_pipeline.fit(x_train, y_train)

    y_prob = best_pipeline.predict_proba(x_test)[:, 1]
    y_pred = (y_prob >= best_th).astype(int)
    test_auc = roc_auc_score(y_test, y_prob)

    print(f"test ROC-AUC score: {test_auc:.4f}\n")
    print("classification report on test set:")
    report = classification_report(y_test, y_pred, output_dict=True)
    print(report)
    record_run.trainig_record([
        TRAIN_DATETIME,
        f"{best_model_name}_V{version_number}",
        LR_MAX_ITER if name == "LogisticRegression" else HGB_MAX_ITER,
        HGB_LEARNING_RATE if name == "HistGradientBoosting" else "-",
        CLASSWEIGHT,
        report["1"]["precision"],
        report["1"]["recall"],
        report["1"]["f1-score"],
        report["accuracy"],
        report["macro avg"]["f1-score"],
        f"{mean_auc} ± {std_auc}"
    ], PROJECT_ROOT / "reports" / "runs.csv")

    output_dir = PROJECT_ROOT / "models" / f"v_{version_number}"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"model-v{version_number}.joblib"

    artifact = {
        "model_name" : best_model_name+"_"+version_number,
        "pipeline": best_pipeline,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "test_roc_auc": test_auc,
        "report": classification_report(y_test, y_pred, output_dict=True),
        "threshold": best_th
    }
    joblib.dump(artifact, model_path)
    print(f"model saved: {model_path}")
    eval_path = output_dir / f"eval_v{version_number}.npz"
    np.savez(
        eval_path,
        confusion_matrix=confusion_matrix(y_test, y_pred),
        y_test=np.asarray(y_test),
        y_proba=np.asarray(y_prob)
    )
    print(f"eval data saved: {eval_path}")