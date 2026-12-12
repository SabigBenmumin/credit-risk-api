import pandas as pd

def feature_corr(df:pd.DataFrame ,features: list)->pd.DataFrame:
    """
    features: list of columns header / columns name on data frame
    """
    return df[features].corr()

def utilization_multi_month(bills:pd.DataFrame, limit:pd.Series)->pd.Series:
    """
    bills: bills or statement amount for multiple month that 1 month is 1 cols
    """
    return bills.mean(axis=1) / limit

def numofdelay(paymentstatus_frame:pd.DataFrame | pd.Series)->pd.Series:
    return paymentstatus_frame.ge(1).sum(axis=1)

def payment_amount_avg(paymentamount_frame:pd.DataFrame)->pd.Series:
    return paymentamount_frame.mean(axis=1)

def statement_amount_avg(statement_frame:pd.DataFrame)->pd.Series:
    return statement_frame.mean(axis=1)

def feature_engineer(df:pd.DataFrame, limit_label:str='LIMIT_BAL', pay_cols:list | None = None, payamt_cols:list | None = None, 
    billamt_cols:list | None = None, )->pd.DataFrame:
    df = df.copy()

    if pay_cols is not None:
        df['numofdelay'] = numofdelay(df[pay_cols])
    if billamt_cols is not None:
        df[f'utilization {len(billamt_cols)} m avg'] = utilization_multi_month(bills=df[billamt_cols], limit=df[limit_label])
        df['statement amt avg'] = statement_amount_avg(df[billamt_cols])
    if payamt_cols is not None:
        df['previous payment avg'] = payment_amount_avg(df[payamt_cols])
    return df