import pandas as pd
import pytest
from credit_risk.features import (
    numofdelay,
    payment_amount_avg,
    statement_amount_avg,
    utilization_multi_month,
)
from credit_risk.data import load_data
from pathlib import Path

@pytest.fixture
def sample_df() -> pd.DataFrame:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    print(PROJECT_ROOT)
    df = load_data(PROJECT_ROOT / "data" / "for test" / "preprocessing default of credit card clients for test.xlsx")
    gt_df = load_data(PROJECT_ROOT / 'data' / 'for test' / 'preprocessing default of credit card clients with header.xlsx')
    return df,gt_df

def test_utilization_multi_month(sample_df):
    df, gt_df = sample_df
    bills = df[[f'BILL_AMT{col}' for col in range(1, 7)]]
    limit = df['LIMIT_BAL']

    df['utilization 6m avg'] = utilization_multi_month(bills, limit)
    expected = gt_df['utilization 6m avg']

    pd.testing.assert_series_equal(df['utilization 6m avg'], expected)


def test_numofdelay(sample_df):
    df, gt_df = sample_df
    payment_status = df[[f'PAY_{col}' for col in [0,2,3,4,5,6]]]

    df['numofdelay'] = numofdelay(payment_status)
    expected = gt_df['numofdelay']

    pd.testing.assert_series_equal(df['numofdelay'], expected)


def test_payment_and_statement_avg(sample_df):
    df, gt_df = sample_df
    df['previous payment avg'] = payment_amount_avg(df[[f'PAY_AMT{col}' for col in range(1, 7)]])
    df['statement amount avg'] = statement_amount_avg(df[[f'BILL_AMT{col}' for col in range(1, 7)]])

    pd.testing.assert_series_equal(df['previous payment avg'], gt_df['previous payment avg'])
    pd.testing.assert_series_equal(df['statement amount avg'], gt_df['statement amount avg'])