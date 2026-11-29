
import pandas as pd
from pathlib import Path

# Get the project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# CSV files location
DATA_DIR = BASE_DIR / "pack"

files = [
    DATA_DIR / "trips.csv",
    DATA_DIR / "zones.csv",
    DATA_DIR / "drivers.csv",
    DATA_DIR / "customers.csv"
]

for file in files:
    df = pd.read_csv(file)

    print("\n" + "=" * 50)
    print("FILE:", file.name)
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("Duplicates:", df.duplicated().sum())
    print("=" * 50)
