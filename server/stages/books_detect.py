from __future__ import annotations

import io
import string

import numpy as np
from PIL import Image

from ..geometry import PlaneBox, overlap_iou
from ..store import SweepStore

ROW_GAP_M = 0.12
HEIGHT_RANGE_CM = (8, 50)
THICK_RANGE_CM = (0.3, 12)


def _pb(d: dict) -> PlaneBox:
    return PlaneBox(np.array(d["center"]), np.array(d["right"]), np.array(d["up"]), np.array(d["normal"]), d["half_w"], d["half_h"])


def _same(a: PlaneBox, b: PlaneBox) -> bool:
    if abs((b.center - a.center) @ a.normal) > 0.15 or a.normal @ b.normal < 0.7:
        return False
    dc = b.center - a.center
    return abs(dc @ a.right) < 0.5 * min(a.width_m, b.width_m) and abs(dc @ a.up) < 0.5 * min(a.height_m, b.height_m)


def _cluster(dets: list[dict]) -> list[list[dict]]:
    full = sorted((d for d in dets if not d["partial"]), key=lambda d: d.get("obliquity_deg") or 0)
    clusters: list[list[dict]] = []
    reps: list[PlaneBox] = []
    for d in full:
        pb = _pb(d["plane"])
        hits = [i for i, r in enumerate(reps) if _same(r, pb)]
        if hits:
            i = min(hits, key=lambda i: np.linalg.norm(reps[i].center - pb.center))
            clusters[i].append(d)
        else:
            clusters.append([d])
            reps.append(pb)
    loose: list[list[dict]] = []
    loose_reps: list[PlaneBox] = []
    for d in (d for d in dets if d["partial"]):
        pb = _pb(d["plane"])
        scores = [overlap_iou(r, pb, of_smaller=True) for r in reps]
        if scores and max(scores) >= 0.5:
            clusters[int(np.argmax(scores))].append(d)
            continue
        if any(s >= 0.1 for s in scores):
            continue
        for i, r in enumerate(loose_reps):
            if overlap_iou(r, pb, of_smaller=True) >= 0.5:
                loose[i].append(d)
                break
        else:
            loose.append([d])
            loose_reps.append(pb)
    return clusters + loose


def _crop(store: SweepStore, det: dict, book_id: str) -> None:
    img = Image.open(io.BytesIO(store.frame_jpeg(det["t_ms"]))).convert("RGB")
    x0, y0, x1, y1 = det["box_px"]
    pw, ph = 0.08 * (x1 - x0), 0.04 * (y1 - y0)
    box = (max(0, x0 - pw), max(0, y0 - ph), min(img.width, x1 + pw), min(img.height, y1 + ph))
    img.crop(tuple(int(v) for v in box)).save(store.dir / "crops" / f"{book_id}.jpg", quality=92)


def run(store: SweepStore) -> list[dict]:
    dets = []
    for fd in store.all_detections():
        for s in fd["spines"]:
            if s.get("plane"):
                dets.append({**s, "t_ms": fd["t_ms"], "frame_ref": fd["frame_ref"]})
    clusters = _cluster(dets)

    books = []
    for members in clusters:
        complete = [m for m in members if not m["partial"]] or members
        best_obl = min(m.get("obliquity_deg") or 0 for m in complete)
        frontal = [m for m in complete if (m.get("obliquity_deg") or 0) <= best_obl + 10]
        sides = np.array([[m["plane"]["half_w"], m["plane"]["half_h"]] for m in frontal]) * 2
        w, h = np.median(sides[:, 0]), np.median(sides[:, 1])
        upright = h >= w
        best = max(frontal, key=lambda m: (m["box_px"][2] - m["box_px"][0]) * (m["box_px"][3] - m["box_px"][1]))
        center = np.mean([m["plane"]["center"] for m in members], axis=0)
        books.append({
            "center": center.tolist(),
            "normal": best["plane"]["normal"],
            "right": best["plane"]["right"],
            "half_w": float(w / 2),
            "half_h": float(h / 2),
            "orientation": "upright" if upright else "flat",
            "spine_height_cm": round(float(max(w, h)) * 100, 1),
            "spine_thickness_cm": round(float(min(w, h)) * 100, 1),
            "measured_complete": any(not m["partial"] for m in members),
            "frames_seen": len({m["t_ms"] for m in members}),
            "first_seen": min(m["t_ms"] for m in members),
            "best": best,
            "frame_refs": sorted({m["frame_ref"] for m in members}),
        })

    units: list[dict] = []
    for b in sorted(books, key=lambda b: b["first_seen"]):
        c, n = np.array(b["center"]), np.array(b["normal"])
        for u in units:
            if n @ u["normal"] > 0.9 and abs((c - u["anchor"]) @ u["normal"]) < 0.25 and abs((c - u["anchor"]) @ u["right"]) < u["reach"] + 0.6:
                u["books"].append(b)
                u["reach"] = max(u["reach"], abs((c - u["anchor"]) @ u["right"]))
                break
        else:
            units.append({"normal": n, "right": np.array(b["right"]), "anchor": c, "reach": 0.0, "books": [b]})

    out, shelf_runs = [], {}
    for ui, u in enumerate(units):
        letter = string.ascii_uppercase[ui % 26]
        bottoms = sorted(u["books"], key=lambda b: -(b["center"][1] - b["half_h"]))
        rows: list[list[dict]] = []
        for b in bottoms:
            y = b["center"][1] - b["half_h"]
            if rows and abs((rows[-1][-1]["center"][1] - rows[-1][-1]["half_h"]) - y) < ROW_GAP_M:
                rows[-1].append(b)
            else:
                rows.append([b])
        for ri, row in enumerate(rows, start=1):
            shelf = f"{letter}-{ri}"
            row.sort(key=lambda b: np.array(b["center"]) @ u["right"])
            intervals = sorted(((np.array(b["center"]) @ u["right"]) - b["half_w"], (np.array(b["center"]) @ u["right"]) + b["half_w"]) for b in row)
            run_m, cur = 0.0, None
            for a, z in intervals:
                if cur is None or a > cur[1]:
                    if cur:
                        run_m += cur[1] - cur[0]
                    cur = [a, z]
                else:
                    cur[1] = max(cur[1], z)
            if cur:
                run_m += cur[1] - cur[0]
            shelf_runs[shelf] = round(run_m, 3)
            for pos, b in enumerate(row, start=1):
                bid = f"B-{shelf}-{pos:02d}"
                _crop(store, b["best"], bid)
                flags = []
                if not b["measured_complete"]:
                    flags.append("spine only partly in view in every frame; dimensions unreliable")
                if not (HEIGHT_RANGE_CM[0] <= b["spine_height_cm"] <= HEIGHT_RANGE_CM[1]) or not (THICK_RANGE_CM[0] <= b["spine_thickness_cm"] <= THICK_RANGE_CM[1]):
                    flags.append("measured size outside normal book formats")
                out.append({
                    "id": bid,
                    "shelf": shelf,
                    "position": pos,
                    "frame_ref": b["best"]["frame_ref"],
                    "frame_refs": b["frame_refs"],
                    "box_px": b["best"]["box_px"],
                    "orientation": b["orientation"],
                    "spine_height_cm": b["spine_height_cm"] if b["measured_complete"] else None,
                    "spine_thickness_cm": b["spine_thickness_cm"] if b["measured_complete"] else None,
                    "frames_seen": b["frames_seen"],
                    "world_center": b["center"],
                    "measure_flags": flags,
                })
    result = {"books": out, "shelf_run_m": shelf_runs, "detections_used": len(dets)}
    store.write("books_detect.json", result)
    return out
