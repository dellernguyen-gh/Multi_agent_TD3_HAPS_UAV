"""Vẽ hình và lập bảng kết quả."""
from .data import agg, load_results, welch_pvalue
from .figures import fig3, fig4, fig5
from .tables import tables

__all__ = ["fig3", "fig4", "fig5", "tables", "load_results", "agg", "welch_pvalue"]
