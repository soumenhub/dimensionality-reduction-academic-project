"""Export classic Digits 64-dimensional benchmark dataset for Dimensionality Reduction Academic Project."""

from pathlib import Path
import pandas as pd
from sklearn.datasets import load_digits


def generate_digits_csv() -> pd.DataFrame:
    digits = load_digits()
    cols = [f"pixel_{i}" for i in range(digits.data.shape[1])]
    df = pd.DataFrame(digits.data, columns=cols)
    df["digit"] = digits.target
    return df


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "digits_high_dimensional.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_digits_csv()
    df.to_csv(out_path, index=False)
    print(f"Saved Digits dataset {df.shape} to {out_path}")


if __name__ == "__main__":
    main()
