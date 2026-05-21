from pathlib import Path
from io import StringIO

import pandas as pd
import requests


COLUMNS = [
    'Pregnancies',
    'Glucose',
    'BloodPressure',
    'SkinfoldThickness',
    'Insulin',
    'BMI',
    'DiabetesPedigree',
    'Age',
    'Outcome',
]

LEGACY_COLUMN_MAP = {
    'SkinThickness': 'SkinfoldThickness',
    'DiabetesPedigreeFunction': 'DiabetesPedigree',
}


def _read_with_expected_columns(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    df = df.rename(columns=LEGACY_COLUMN_MAP)
    if list(df.columns) == COLUMNS:
        return df

    if hasattr(source, 'seek'):
        source.seek(0)
    return pd.read_csv(source, names=COLUMNS, header=None, encoding='utf-8')


def download_dataset(url: str, dest: Path) -> Path:
    dest = Path(dest)
    if dest.exists():
        df = load_dataset(dest)
        df.to_csv(dest, index=False, encoding='utf-8')
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    df = _read_with_expected_columns(StringIO(response.text))
    df.to_csv(dest, index=False, encoding='utf-8')
    return dest


def load_dataset(csv_path: Path) -> pd.DataFrame:
    return _read_with_expected_columns(Path(csv_path))


if __name__ == '__main__':
    dataset_url = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv'
    project_root = Path(__file__).resolve().parents[1]
    download_dataset(dataset_url, project_root / 'data' / 'diabetes.csv')
