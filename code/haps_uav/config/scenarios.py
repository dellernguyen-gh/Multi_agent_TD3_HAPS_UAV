"""Cú pháp kịch bản: chuỗi dạng "tên[:khóa=giá_trị,...]" -> EnvConfig."""
from __future__ import annotations

import dataclasses
from typing import Dict

from .params import EnvConfig

# ---------------------------------------------------------------------------
# Kịch bản (scenario): chuỗi dạng "tên[:khóa=giá_trị,...]"
#   nominal                    – tải danh định, M=3, K=20, 1000 m
#   hard                       – tải khó
#   hard:D=0.8                 – tải khó nhưng kích thước nhiệm vụ 0.8 Mb (Hình 4a)
#   hard:c=1000                – tải khó nhưng mật độ chu kỳ 1000 (Hình 4b)
#   nominal:M=5,K=40,L=1291    – 5 UAV, 40 thiết bị (Hình 4c)
#   nominal:channel=los        – biến thể kênh (Bảng 3)
#   nominal:B_h=3e6            – HAPS bị giới hạn 3 MHz (Bảng 3)
# Có thể ghi đè bất kỳ trường nào của EnvConfig.
# ---------------------------------------------------------------------------
_SHORT = {"D": ("D_fixed", 1e6), "c": ("c_fixed", 1.0), "Tmax": ("Tmax_fixed", 1.0)}


def _cast(field_type, raw: str):
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    try:
        v = float(raw)
        return int(v) if v.is_integer() and ("int" in str(field_type)) else v
    except ValueError:
        return raw


def parse_overrides(text: str) -> Dict:
    out = {}
    if not text:
        return out
    types = {f.name: f.type for f in dataclasses.fields(EnvConfig)}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=", 1)
        k = k.strip()
        if k in _SHORT:                         # D tính theo Mb
            name, scale = _SHORT[k]
            out[name] = float(v) * scale
        elif k in types:
            out[k] = _cast(types[k], v.strip())
        else:
            raise KeyError(f"Không có tham số môi trường '{k}'")
    return out


def make_env_config(scenario: str = "nominal", **extra) -> EnvConfig:
    base, _, over = scenario.partition(":")
    if base not in ("nominal", "hard"):
        raise ValueError(f"Kịch bản gốc phải là 'nominal' hoặc 'hard', nhận '{base}'")
    kw = {"load": base}
    kw.update(parse_overrides(over))
    kw.update(extra)
    return EnvConfig(**kw)


def scenario_slug(scenario: str) -> str:
    """Tên an toàn cho thư mục."""
    return scenario.replace(":", "__").replace(",", "_").replace("=", "-")
