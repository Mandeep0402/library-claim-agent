from __future__ import annotations

from dataclasses import dataclass

from .http import get_json


@dataclass
class Rate:
    rate: float
    date: str
    url: str


def rate(src: str, dst: str) -> Rate:
    if src == dst:
        return Rate(1.0, "", "")
    data, _, url = get_json("https://api.frankfurter.app/latest", {"from": src, "to": dst}, label="fx")
    return Rate(float(data["rates"][dst]), data.get("date", ""), url)
