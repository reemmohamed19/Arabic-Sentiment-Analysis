
"""
Evaluate AraBERT and BiLSTM on the shared HARD test set.
Member 6: Evaluation, Integration and Reporting.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARABERT_PREDICTIONS = (
    PROJECT_ROOT / "results" / "arabert"
    / "arabert_test_predictions.csv"
)

BILSTM_PREDICTIONS = (
    PROJECT_ROOT / "results" / "baseline"
    / "baseline_test_predictions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "evaluation"

LABEL_IDS = [0, 1]
LABEL_NAMES = ["Negative", "Positive"]


# ==========================================
# 2. LOAD PREDICTIONS
# ==========================================

def load_predictions(file_path, true_column, predicted_column):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {file_path}"
        )

    data = pd.read_csv(file_path)

    required_columns = {true_column, predicted_column}
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns in {file_path.name}: "
            f"{missing_columns}"
        )

    if data.empty:
        raise ValueError(
            f"{file_path.name} is empty."
        )

    # Validate labels
    y_true = pd.to_numeric(
        data[true_column], errors="coerce"
    )

    y_pred = pd.to_numeric(
        data[predicted_column], errors="coerce"
    )

    if y_true.isna().any() or y_pred.isna().any():
        raise ValueError(
            f"Missing or invalid labels in {file_path.name}."
        )

    if not np.all(y_true == y_true.astype(int)):
        raise ValueError("True labels must be integers.")

    if not np.all(y_pred == y_pred.astype(int)):
        raise ValueError("Predicted labels must be integers.")

    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    allowed_labels = set(LABEL_IDS)

    found_labels = set(y_true.unique()) | set(y_pred.unique())

    if not found_labels.issubset(allowed_labels):
        raise ValueError(
            f"Expected labels {allowed_labels}, "
            f"but found {found_labels}."
        )

    return y_true, y_pred, data


# ==========================================
# 3. VALIDATE PREDICTION DATA
# ==========================================

def validate_prediction_data(data, model_name):

    if data.empty:
        raise ValueError(
            f"{model_name}: Empty predictions file."
        )

    if data.isnull().any().any():
        raise ValueError(
            f"{model_name}: Missing values found."
        )

    if data.duplicated().any():
        raise ValueError(
            f"{model_name}: Duplicate prediction rows found."
        )

    print(
        f"{model_name}: "
        f"{len(data):,} predictions loaded successfully."
    )


# ==========================================
# 4. CHECK TEST SET CONSISTENCY
# ==========================================

def validate_test_sets(
    arabert_true,
    bilstm_true,
    arabert_data,
    bilstm_data
):

    if len(arabert_true) != len(bilstm_true):
        raise ValueError(
            "Different test set sizes between models."
        )

    if not arabert_true.reset_index(drop=True).equals(
        bilstm_true.reset_index(drop=True)
    ):
        raise ValueError(
            "True labels do not match between models."
        )

    # Note:
    # Matching labels and row counts do not prove
    # that both files contain identical review samples.
    # Sample IDs are required for that verification.

    if (
        "sample_id" in arabert_data.columns
        and "sample_id" in bilstm_data.columns
    ):

        if arabert_data["sample_id"].duplicated().any():
            raise ValueError("Duplicate AraBERT sample IDs.")

        if bilstm_data["sample_id"].duplicated().any():
            raise ValueError("Duplicate BiLSTM sample IDs.")

        arabert_ids = (
            arabert_data["sample_id"].reset_index(drop=True)
        )

        bilstm_ids = (
            bilstm_data["sample_id"].reset_index(drop=True)
        )

        if not arabert_ids.equals(bilstm_ids):
            raise ValueError(
                "Test sample IDs or their order do not match."
            )

        print("Test sample IDs verified successfully.")

    else:
        print(
            "WARNING: sample_id is not available in both files. "
            "Identical test reviews cannot be fully verified."
        )

    print("Test set size and true labels are consistent.")


# ==========================================
# 5. CALCULATE EVALUATION METRICS
# ==========================================

def calculate_metrics(y_true, y_pred):

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=LABEL_IDS,
            average=None,
            zero_division=0
        )
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=LABEL_IDS,
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABEL_IDS
    )

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=LABEL_IDS,
            average="macro",
            zero_division=0
        )
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_precision": float(macro_precision),

        "macro_recall": float(macro_recall),

        "macro_f1": float(macro_f1),

        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1_score": float(f1[i]),
                "support": int(support[i])
            }
            for i, name in enumerate(LABEL_NAMES)
        },

        "classification_report": report,

        "confusion_matrix": matrix.tolist(),

        "test_samples": int(len(y_true))
    }


# ==========================================
# 6. SAVE CONFUSION MATRIX
# ==========================================

def save_confusion_matrix(matrix, model_name):

    display = ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(matrix),
        display_labels=LABEL_NAMES
    )

    display.plot(
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    plt.title(
        f"{model_name} - Confusion Matrix"
    )

    plt.tight_layout()

    file_name = (
        model_name.lower().replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        OUTPUT_DIR / file_name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# 7. CREATE MODEL COMPARISON
# ==========================================

def create_comparison(results):

    comparison_rows = []

    for model_name, metrics in results.items():

        row = {
            "Model": model_name,
            "Test Samples": metrics["test_samples"],
            "Accuracy": metrics["accuracy"],
            "Macro Precision": metrics["macro_precision"],
            "Macro Recall": metrics["macro_recall"],
            "Macro F1": metrics["macro_f1"]
        }

        for class_name, class_metrics in metrics["per_class"].items():

            for metric_name, value in class_metrics.items():

                if metric_name == "support":
                    continue

                row[f"{class_name} {metric_name}"] = value

        comparison_rows.append(row)

    return pd.DataFrame(comparison_rows)


# ==========================================
# 8. MAIN EVALUATION FUNCTION
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load AraBERT predictions
    arabert_true, arabert_pred, arabert_data = load_predictions(
        ARABERT_PREDICTIONS,
        "label",
        "pred"
    )

    # Load BiLSTM predictions
    bilstm_true, bilstm_pred, bilstm_data = load_predictions(
        BILSTM_PREDICTIONS,
        "true_label",
        "predicted_label"
    )

    # Validate prediction files
    validate_prediction_data(
        arabert_data, "AraBERT"
    )

    validate_prediction_data(
        bilstm_data, "BiLSTM"
    )

    # Validate shared test set
    validate_test_sets(
        arabert_true,
        bilstm_true,
        arabert_data,
        bilstm_data
    )

    # Calculate metrics
    results = {
        "AraBERT": calculate_metrics(
            arabert_true,
            arabert_pred
        ),

        "BiLSTM": calculate_metrics(
            bilstm_true,
            bilstm_pred
        )
    }

    # Save detailed evaluation results
    with open(
        OUTPUT_DIR / "evaluation_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Create model comparison
    comparison = create_comparison(results)

    comparison.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    # Save confusion matrices
    for model_name, metrics in results.items():

        save_confusion_matrix(
            metrics["confusion_matrix"],
            model_name
        )

    # Display results
    print("\n========== EVALUATION COMPLETED ==========")

    print(
        f"\nTest samples per model: "
        f"{len(arabert_true):,}"
    )

    print("\n========== MODEL COMPARISON ==========")

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n========== OUTPUT FILES ==========")

    print(f"Saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
