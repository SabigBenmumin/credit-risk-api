from credit_risk import data
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "default of credit card clients.xls"

if __name__ == "__main__":
    print(PROJECT_ROOT)
    print(DATA_PATH)
    og_df = data.load_data(DATA_PATH, header_idx=1)
    print(og_df)