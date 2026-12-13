"""Đọc kết quả đánh giá (results/*.csv) và tính thống kê."""
import glob
import os

import numpy as np
import pandas as pd


def load_results(results_dir):
    files = glob.glob(os.path.join(results_dir, "*.csv"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def agg(df, scen, method, col="cost"):
    s = df[(df.eval_scenario == scen) & (df.method == method)][col]
    return (s.mean(), s.std(ddof=1) if len(s) > 1 else 0.0, len(s)) if len(s) else (np.nan, np.nan, 0)


def welch_pvalue(df, scen, a, b):
    """p-value kiểm định Welch t-test giữa hai phương pháp (NaN nếu < 2 seed hoặc thiếu scipy)."""
    try:
        from scipy.stats import ttest_ind
    except ImportError:
        return np.nan
    x = df[(df.eval_scenario == scen) & (df.method == a)].cost
    y = df[(df.eval_scenario == scen) & (df.method == b)].cost
    if len(x) < 2 or len(y) < 2:
        return np.nan
    return ttest_ind(x, y, equal_var=False).pvalue
