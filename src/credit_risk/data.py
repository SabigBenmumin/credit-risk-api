import pandas as pd
from pathlib import Path

def clean_edu(sr:pd.Series)->pd.Series:
    return sr.replace([0 ,5 ,6] ,4)

def clean_married(sr:pd.Series)->pd.Series:
    return sr.replace(0 ,3)

def load_data(path, header_idx=0)->pd.DataFrame:
    """
    header_idx: index of header, use 0 for preprocessed or need to use first header | use 1 for raw file and header has two layer and header label is second layer
    """
    df = pd.read_excel(path, header=header_idx)
    return df

def save_df(df: pd.DataFrame, file_path:str | Path)->bool:
    if file_path:
        path = str(file_path)
        if path.endswith('.xlsx'):
            df.to_excel(file_path, index=False)
        elif path.endswith('.csv'):
            df.to_csv(file_path, index=False, encoding='utf-8-sig')
        return True
    return False

# __all__ = ['save_df']