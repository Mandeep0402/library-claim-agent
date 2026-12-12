from __future__ import annotations

import numpy as np

from ..geometry import box_on_plane, camera_position, pick_plane, pixel_ray, ray_plane
from ..schema import FrameMeta, Plane
from ..sources.vision import Vision, box_to_px
from ..store import SweepStore

WALL_MOUNTED = {"art", "portrait", "framed_print", "curtains", "shelving"}
MIN_MOVE_M = 0.15
MIN_TURN_DEG = 10
MIN_BLUR = 60.0


def is_novel(meta: FrameMeta, last: FrameMeta | None) -> bool:
    if meta.blur_score is not None and meta.blur_score < MIN_BLUR:
        return False
    if meta.tracking != "normal":
        return False
    if last is None:
        return True
    a, b = np.array(meta.camera_transform), np.array(last.camera_transform)
    moved = np.linalg.norm(a[:3, 3] - b[:3, 3])
    fa, fb = -a[:3, 2], -b[:3, 2]
    turn = np.degrees(np.arccos(np.clip(fa @ fb, -1, 1)))
    return moved >= MIN_MOVE_M or turn >= MIN_TURN_DEG


def _pb_dict(pb, plane_id: str) -> dict:
    return {
        "plane_id": plane_id,
        "center": pb.center.tolist(),
        "right": pb.right.tolist(),
        "up": pb.up.tolist(),
        "normal": pb.normal.tolist(),
        "half_w": pb.half_w,
        "half_h": pb.half_h,
    }


def _obliquity(meta: FrameMeta, center, normal) -> float | None:
    if center is None:
        return None
    ray = np.asarray(center) - camera_position(meta)
    return round(float(np.degrees(np.arccos(np.clip(-(ray / np.linalg.norm(ray)) @ np.asarray(normal), -1, 1)))), 1)


def _at_edge(px, meta: FrameMeta) -> bool:
    x0, y0, x1, y1 = px
    m = 0.005
    return x0 <= m * meta.width or y0 <= m * meta.height or x1 >= (1 - m) * meta.width or y1 >= (1 - m) * meta.height


def _item_box(meta: FrameMeta, px, category: str):
    x0, y0, x1, y1 = px
    if category in WALL_MOUNTED:
        hit = pick_plane(meta, (x0 + x1) / 2, (y0 + y1) / 2, "vertical")
        if hit:
            pb = box_on_plane(meta, px, hit[0])
            return (_pb_dict(pb, hit[0].id) if pb else None)
    o, d = pixel_ray(meta, (x0 + x1) / 2, y1 - 0.02 * (y1 - y0))
    best = None
    for p in meta.planes if y1 < 0.995 * meta.height else []:
        if p.alignment != "horizontal":
            continue
        h = ray_plane(o, d, p)
        if h and (best is None or h[0] < best[0]):
            best = h
    if best is None:
        hit = pick_plane(meta, (x0 + x1) / 2, (y0 + y1) / 2, None)
        if not hit:
            return None
        anchor = hit[1]
    else:
        anchor = best[1]
    cam = camera_position(meta)
    n = cam - anchor
    n[1] = 0
    n = n / (np.linalg.norm(n) + 1e-9)
    upright = Plane(id="upright", alignment="vertical", center=anchor.tolist(), normal=n.tolist())
    pb = box_on_plane(meta, px, upright)
    return _pb_dict(pb, "upright") if pb else None


def detect_frame(store: SweepStore, t_ms: int, vision: Vision) -> dict:
    meta = store.frame_meta(t_ms)
    raw = vision.detect(store.frame_jpeg(t_ms))
    out = {"t_ms": t_ms, "frame_ref": f"frames/{t_ms}.jpg", "spines": [], "items": []}
    for s in raw["spines"]:
        try:
            px = box_to_px(s["box_2d"], meta.width, meta.height)
        except (KeyError, ValueError, TypeError):
            continue
        hit = pick_plane(meta, (px[0] + px[2]) / 2, (px[1] + px[3]) / 2, "vertical")
        pb = box_on_plane(meta, px, hit[0]) if hit else None
        out["spines"].append({
            "box_px": px,
            "obliquity_deg": _obliquity(meta, pb.center if pb else None, pb.normal if pb else None),
            "orientation": s.get("orientation", "upright"),
            "partial": bool(s.get("partial", False)),
            "plane": _pb_dict(pb, hit[0].id) if pb else None,
        })
    for it in raw["items"]:
        try:
            px = box_to_px(it["box_2d"], meta.width, meta.height)
        except (KeyError, ValueError, TypeError):
            continue
        cat = it.get("category", "other")
        plane = _item_box(meta, px, cat)
        out["items"].append({
            "box_px": px,
            "partial": _at_edge(px, meta),
            "obliquity_deg": _obliquity(meta, plane["center"], plane["normal"]) if plane else None,
            "category": cat,
            "description": it.get("description", ""),
            "material": it.get("material", ""),
            "brand_model": it.get("brand_model", ""),
            "plane": plane,
        })
    store.write(f"detections/{t_ms}.json", out)
    return out


def detect_pending(store: SweepStore, vision: Vision) -> list[dict]:
    done = {d["t_ms"] for d in store.all_detections()}
    skipped = set(store.read("detect_skipped.json", []))
    last = None
    results = []
    for t in store.frame_times():
        meta = store.frame_meta(t)
        if t in done:
            last = meta
            continue
        if t in skipped:
            continue
        if is_novel(meta, last):
            results.append(detect_frame(store, t, vision))
            last = meta
        else:
            skipped.add(t)
    store.write("detect_skipped.json", sorted(skipped))
    return results
