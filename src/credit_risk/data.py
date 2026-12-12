import pandas as pd
from pathlib import Path
from typing import overload
import numpy as np


@overload
def clean_edu(df: pd.DataFrame, sr:None=None)->pd.DataFrame: ...
def clean_edu(df: None = None, sr: pd.Series = ...)->pd.Series: ...

def clean_edu(df:pd.DataFrame | None = None, sr:pd.Series | None = None)->pd.Series|pd.DataFrame:
    """
    clean education column in a dataframe or a standalone series.
    \nthis function and use for df and return as df | \nbut if input as series then this function will return as sereis
    """
    if df is not None:
        if df.empty:
            raise ValueError("input DataFrame is empty")
        df = df.copy()
        df['EDUCATION'] = df['EDUCATION'].replace([0 ,5 ,6], 4)
        return df
    elif sr is not None:
        if sr.empty:
            raise ValueError("input Series is empty")
        return sr.replace([0 ,5 ,6] ,4)

    raise ValueError("Either 'df' or 'sr' must be provided.")


@overload
def clean_married(df:pd.DataFrame, sr:None = None)->pd.DataFrame: ...
def clean_married(df:None = None, sr:pd.Series = ...)->pd.Series: ...

def clean_married(df:pd.DataFrame | None = None, sr:pd.Series | None = None,)->pd.Series|pd.DataFrame:
    """
    clean marriage column in a dataframe or a standalone series.
    this function and use for df and return as df | \nbut if input as series then this function will return as sereis
    """
    if df is not None:
        if df.empty:
            raise ValueError("input DataFrame is empty")
        df = df.copy()
        df['MARRIAGE'] = df['MARRIAGE'].replace(0, 3)
        return df
    elif sr is not None:
        if sr.empty:
            raise ValueError("input Series is empty")
        return sr.replace(0 ,3)
    raise ValueError("Either 'df' or 'sr' must be provided.")

def clean(df:pd.DataFrame)->pd.DataFrame:
    if df is not None:
        df = df.copy()
        df = clean_edu(df)
        df = clean_married(df)
        return df
    raise ValueError("parameter has empty")

def load_data(path, header_idx=0)->pd.DataFrame:
    """
    header_idx: index of header, use 0 for preprocessed or need to use first header | use 1 for raw file and header has two layer and header label is second layer
    """
    path = Path(path)
    if path.suffix == '.csv':
        df = pd.read_csv(path, header=header_idx)
    elif path.suffix == '.xls':
        df = pd.read_excel(path, header=header_idx, engine='xlrd')
    else:
        df = pd.read_excel(path, header=header_idx, engine='openpyxl')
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

def load_eval(path: str | Path)->tuple:
    """
    output: (confusion matrix, y_test, y_proba)
    """
    data = np.load(path)
    return data["confusion_matrix"], data["y_test"], data["y_proba"]