from __future__ import annotations

import numpy as np

from ..geometry import pick_plane, pixel_ray
from ..store import SweepStore

BOOK_KINDS = {"exclude_shelf", "first_edition", "signed", "rare"}
ITEM_KINDS = {"is_print", "is_original", "exclude_item"}


def _gaze_point(store: SweepStore, t_ms: int) -> np.ndarray | None:
    times = store.frame_times()
    if not times:
        return None
    t = min(times, key=lambda x: abs(x - t_ms))
    meta = store.frame_meta(t)
    hit = pick_plane(meta, meta.width / 2, meta.height / 2, None)
    if hit:
        return hit[1]
    o, d = pixel_ray(meta, meta.width / 2, meta.height / 2)
    return o + 1.5 * d


def _nearest(point: np.ndarray, things: list[dict], key: str, max_m: float) -> dict | None:
    best, bd = None, max_m
    for th in things:
        if th.get(key) is None:
            continue
        d = float(np.linalg.norm(np.array(th[key]) - point))
        if d < bd:
            best, bd = th, d
    return best


def resolve(store: SweepStore, books: list[dict], items: list[dict]) -> dict:
    res = {"excluded_books": set(), "book_flags": {}, "item_flags": {}, "excluded_items": set(), "log": []}
    for c in store.corrections():
        kind, p = c.get("kind"), _gaze_point(store, c.get("t_ms", 0))
        entry = {**c, "applied_to": None}
        if p is not None and kind in BOOK_KINDS:
            b = _nearest(p, books, "world_center", 0.8)
            if b:
                if kind == "exclude_shelf":
                    shelf = b["shelf"]
                    res["excluded_books"] |= {x["id"] for x in books if x["shelf"] == shelf}
                    entry["applied_to"] = f"shelf {shelf}"
                else:
                    res["book_flags"].setdefault(b["id"], []).append(f"policyholder said: {c.get('text') or kind}")
                    entry["applied_to"] = b["id"]
        elif p is not None and kind in ITEM_KINDS:
            it = _nearest(p, items, "world_center", 1.5)
            if it:
                if kind == "exclude_item":
                    res["excluded_items"].add(it["id"])
                else:
                    res["item_flags"][it["id"]] = kind
                entry["applied_to"] = it["id"]
        res["log"].append(entry)
    return res
