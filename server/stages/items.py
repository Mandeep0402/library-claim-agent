from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import config
from ..store import SweepStore
from .pricing import market_listings, price_with_fallback, range_from

ART = {"art", "portrait", "framed_print"}
GROUP = {"portrait": "art", "framed_print": "art"}


def _group(cat: str) -> str:
    return GROUP.get(cat, cat)


def detect(store: SweepStore) -> list[dict]:
    dets = []
    for fd in store.all_detections():
        for it in fd["items"]:
            if it.get("plane"):
                dets.append({**it, "t_ms": fd["t_ms"], "frame_ref": fd["frame_ref"]})
    clusters: list[list[dict]] = []
    for d in dets:
        c = np.array(d["plane"]["center"])
        size = max(d["plane"]["half_w"], d["plane"]["half_h"])
        for cl in clusters:
            ref = cl[0]
            if _group(ref["category"]) != _group(d["category"]):
                continue
            rc = np.mean([m["plane"]["center"] for m in cl], axis=0)
            if np.linalg.norm(rc - c) < max(0.4, size, ref["plane"]["half_w"]):
                cl.append(d)
                break
        else:
            clusters.append([d])

    out = []
    counts: Counter = Counter()
    for cl in sorted(clusters, key=lambda cl: min(m["t_ms"] for m in cl)):
        cat = Counter(m["category"] for m in cl).most_common(1)[0][0]
        counts[cat] += 1
        best = max([m for m in cl if not m.get("partial")] or cl, key=lambda m: (m["box_px"][2] - m["box_px"][0]) * (m["box_px"][3] - m["box_px"][1]))
        brands = [m["brand_model"] for m in cl if m.get("brand_model")]
        whole = [m for m in cl if not m.get("partial")] or cl
        best_obl = min(m.get("obliquity_deg") or 0 for m in whole)
        frontal = [m for m in whole if (m.get("obliquity_deg") or 0) <= best_obl + 10]
        w = float(np.median([m["plane"]["half_w"] for m in frontal]) * 200)
        h = float(np.median([m["plane"]["half_h"] for m in frontal]) * 200)
        out.append({
            "id": f"I-{cat}-{counts[cat]:02d}",
            "category": cat,
            "description": best.get("description", ""),
            "material": best.get("material", ""),
            "brand_model": Counter(brands).most_common(1)[0][0] if brands else "",
            "frame_ref": best["frame_ref"],
            "frame_refs": sorted({m["frame_ref"] for m in cl}),
            "dimensions_cm": {"w": round(w, 1), "h": round(h, 1), "d": None},
            "world_center": np.mean([m["plane"]["center"] for m in cl], axis=0).tolist(),
            "frames_seen": len({m["t_ms"] for m in cl}),
            "confidence": round(min(0.95, 0.5 + 0.1 * len({m["t_ms"] for m in cl})), 2),
        })
    store.write("items.json", out)
    return out


def price(store: SweepStore, country: str, workers: int = 6) -> list[dict]:
    items = store.read("items.json")
    applied = store.read("corrections_applied.json", {})
    flags, excluded = applied.get("item_flags", {}), set(applied.get("excluded_items", []))
    currency = config.COUNTRIES[country][0]

    def work(it):
        res = {"id": it["id"], "status": "unpriced", "replacement_cost": {}, "note": ""}
        if it["id"] in excluded:
            res["note"] = "excluded by policyholder"
            return res
        is_art = it["category"] in ART
        if is_art and flags.get(it["id"]) != "is_print":
            res["status"] = "needs_appraisal"
            res["note"] = "art defaults to appraisal unless the policyholder says it is a print"
            return res
        try:
            if it["brand_model"]:
                p = price_with_fallback(it["brand_model"], country, used=False)
                if p:
                    res["status"] = "priced"
                    res["replacement_cost"] = {"low": p["amount"], "high": p["amount"], **{k: p[k] for k in ("source", "url", "retrieved_at", "currency", "converted", "listings_used")}}
                    return res
            q = " ".join(x for x in (it["material"], "framed print" if is_art else it["category"].replace("_", " "), it["description"]) if x)[:120]
            r = range_from([l for l in market_listings(q, country) if not l.used], currency)
            if r:
                res["status"] = "range"
                res["replacement_cost"] = {**r, "converted": False}
            else:
                res["note"] = "fewer than 3 local listings found"
        except Exception as e:
            res["note"] = f"pricing failed: {str(e)[:150]}"
        return res

    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(work, items))
    store.write("items_price.json", out)
    return out
