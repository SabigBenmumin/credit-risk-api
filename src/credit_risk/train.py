from credit_risk import data
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "preprocessing default of credit card clients with header.xlsx"

if __name__ == "__main__":
    print(DATA_PATH)
    og_df = data.load_data(DATA_PATH)
    print(og_df)