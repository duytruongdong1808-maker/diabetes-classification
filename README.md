# Diabetes Classification

Binary classification of diabetes using the Pima Indians Diabetes Dataset, comparing Logistic Regression, KNN, Decision Tree, and SVM.

## Project Structure

```
diabetes_classification/
├── data/
│   └── diabetes.csv          # 768 samples, 9 columns
├── notebooks/
│   └── diabetes_eda.ipynb    # Exploratory data analysis
├── src/
│   ├── load_data.py          # Download and load dataset
│   ├── preprocess.py         # Clean, impute, scale, split
│   ├── train.py              # Define and train 4 models
│   └── evaluate.py           # Evaluate, plot, compare
├── outputs/                  # Generated plots and CSV
└── requirements.txt
```

## Dataset

**Source:** Pima Indians Diabetes Dataset (768 samples, binary target)

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skinfold thickness (mm) |
| Insulin | 2-hour serum insulin |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age in years |
| Outcome | 0 = no diabetes, 1 = diabetes |

## Setup

```bash
# Clone the repository
git clone https://github.com/duytruongdong1808-maker/diabetes-classification.git
cd diabetes-classification

# Install dependencies
python -m pip install --user -r requirements.txt
```

## Usage

**Download dataset:**
```bash
cd src
python load_data.py
```

**Run full pipeline (train + evaluate all 4 models):**
```bash
cd src
python evaluate.py
```

> Note: run commands from inside the `src/` folder.

**Open EDA notebook:**
```bash
jupyter notebook notebooks/diabetes_eda.ipynb
```

## Model Results

| Model | Accuracy | F1 Score |
|---|---|---|
| Logistic Regression | 70.8% | 70.6% |
| KNN (k=5) | 81.2% | 81.1% |
| Decision Tree | 81.2% | 81.0% |
| **SVM (RBF kernel)** | **83.8%** | **84.0%** |

**Best model: SVM with RBF kernel.** The RBF kernel maps features into a higher-dimensional space, capturing non-linear relationships between Glucose, BMI, Age, and the diabetes outcome that linear models cannot separate.

## Outputs

After running `evaluate.py`, the `outputs/` folder will contain:
- `cm_<model>.png` — Confusion matrix heatmap for each model
- `roc_comparison.png` — ROC curves for all 4 models on one plot
- `accuracy_comparison.png` — Bar chart comparing accuracy
- `comparison_table.csv` — Full metrics table

## License

MIT
