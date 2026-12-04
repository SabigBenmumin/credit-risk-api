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