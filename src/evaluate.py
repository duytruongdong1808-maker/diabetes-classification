from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    roc_curve,
)

from load_data import download_dataset, load_dataset
from preprocess import impute_grouped_median, replace_zeros_with_nan, split_and_scale
from train import get_models, train_models


DATASET_URL = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv'


def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'report': classification_report(y_test, y_pred, output_dict=True),
        'cm': confusion_matrix(y_test, y_pred),
        'y_proba': y_proba,
        'y_pred': y_pred,
    }


def plot_confusion_matrix(cm, model_name: str, outputs_dir: Path) -> None:
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    safe_name = model_name.lower().replace(' ', '_')

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'{model_name} Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(outputs_dir / f'cm_{safe_name}.png', dpi=150)
    plt.close()


def plot_roc_curves(results: dict, y_test, outputs_dir: Path) -> None:
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    for model_name, result in results.items():
        fpr, tpr, _ = roc_curve(y_test, result['y_proba'])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})')

    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Chance')
    plt.title('ROC Curve Comparison')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(outputs_dir / 'roc_comparison.png', dpi=150)
    plt.close()


def build_comparison_table(results: dict) -> pd.DataFrame:
    rows = []
    for model_name, result in results.items():
        weighted_avg = result['report']['weighted avg']
        rows.append(
            {
                'Model': model_name,
                'Accuracy': result['accuracy'],
                'Precision': weighted_avg['precision'],
                'Recall': weighted_avg['recall'],
                'F1': weighted_avg['f1-score'],
            }
        )
    return pd.DataFrame(rows, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1'])


def plot_accuracy_bar(table: pd.DataFrame, outputs_dir: Path) -> None:
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    sns.barplot(data=table, x='Model', y='Accuracy', hue='Model', palette='viridis', legend=False)
    plt.ylim(0, 1)
    plt.title('Model Accuracy Comparison')
    plt.xlabel('Model')
    plt.ylabel('Accuracy')
    plt.xticks(rotation=20, ha='right')
    plt.tight_layout()
    plt.savefig(outputs_dir / 'accuracy_comparison.png', dpi=150)
    plt.close()


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / 'data' / 'diabetes.csv'
    outputs_dir = project_root / 'outputs'

    download_dataset(DATASET_URL, data_path)
    df = load_dataset(data_path)
    df = replace_zeros_with_nan(df, ['Glucose', 'BloodPressure', 'SkinfoldThickness', 'Insulin', 'BMI'])
    df = impute_grouped_median(df)
    X_train, X_test, y_train, y_test, _ = split_and_scale(df)

    models = get_models()
    fitted_models = train_models(models, X_train, y_train)

    results = {}
    for model_name, model in fitted_models.items():
        results[model_name] = evaluate_model(model, X_test, y_test)
        plot_confusion_matrix(results[model_name]['cm'], model_name, outputs_dir)

    plot_roc_curves(results, y_test, outputs_dir)
    comparison_table = build_comparison_table(results)
    comparison_table.to_csv(outputs_dir / 'comparison_table.csv', index=False, encoding='utf-8')
    plot_accuracy_bar(comparison_table, outputs_dir)

    print(comparison_table.to_string(index=False))


if __name__ == '__main__':
    main()
