"""Đọc kết quả đánh giá (results/*.csv) và tính thống kê."""
import glob
import os

import numpy as np
import pandas as pd


def load_results(results_dir):
    # Chỉ đọc kết quả thí nghiệm (main.csv, sweep.csv, ...). Bỏ các bảng
    # analysis_*.csv do run_analysis.py ghi ra cùng thư mục: bảng phân rã chi phí
    # chứa lại toàn bộ dòng của main.csv, nếu đọc vào sẽ nhân đôi dữ liệu.
    files = [f for f in glob.glob(os.path.join(results_dir, "*.csv"))
             if not os.path.basename(f).startswith("analysis_")]
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


# Một lượt đánh giá được xác định bởi run đã huấn luyện và kịch bản đánh giá. Các nhóm
# ablation/etacap đánh giá lại đúng các run MATD3 của nhóm main (cùng thư mục, cùng seed),
# nên khi gộp nhiều file kết quả, cùng một lượt đánh giá có thể xuất hiện 2–3 lần.
_RUN_KEY = ["train_scenario", "eval_scenario", "method", "seed"]


def _select(df, scen, method):
    """Các dòng của (kịch bản, phương pháp), mỗi lượt đánh giá chỉ giữ một dòng."""
    sub = df[(df.eval_scenario == scen) & (df.method == method)]
    return sub.drop_duplicates(subset=[k for k in _RUN_KEY if k in sub.columns])


def agg(df, scen, method, col="cost"):
    s = _select(df, scen, method)[col]
    return (s.mean(), s.std(ddof=1) if len(s) > 1 else 0.0, len(s)) if len(s) else (np.nan, np.nan, 0)


def welch_pvalue(df, scen, a, b):
    """p-value kiểm định Welch t-test giữa hai phương pháp (NaN nếu < 2 seed hoặc thiếu scipy)."""
    try:
        from scipy.stats import ttest_ind
    except ImportError:
        return np.nan
    x = _select(df, scen, a).cost
    y = _select(df, scen, b).cost
    if len(x) < 2 or len(y) < 2:
        return np.nan
    return ttest_ind(x, y, equal_var=False).pvalue
