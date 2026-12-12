from __future__ import annotations

import math

import numpy as np

from ..geometry import camera_position, min_area_rect, perimeter, shoelace
from ..schema import Plane
from ..store import SweepStore

FT2 = 10.7639


def _latest_planes(store: SweepStore) -> tuple[list[Plane], np.ndarray]:
    planes: dict[str, Plane] = {}
    cams = []
    for t in store.frame_times():
        meta = store.frame_meta(t)
        cams.append(camera_position(meta))
        for p in meta.planes:
            planes[p.id] = p
    return list(planes.values()), np.array(cams)


def _area(p: Plane) -> float:
    if len(p.boundary) < 3:
        return 0.0
    return shoelace([(b[0], b[2]) for b in p.boundary]) if p.alignment == "horizontal" else 0.0


def _wall_lines(walls: list[Plane], inside: np.ndarray) -> list[dict]:
    lines = []
    for w in walls:
        n = np.array([w.normal[0], w.normal[2]], dtype=float)
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        c = np.array([w.center[0], w.center[2]])
        if n @ (inside - c) < 0:
            n = -n
        t = np.array([-n[1], n[0]])
        pts = [np.array([b[0], b[2]]) for b in w.boundary] or [c]
        s = [float((p - c) @ t) for p in pts]
        lines.append({"n": n, "t": t, "off": float(n @ c), "a": float((c @ t) + min(s)), "b": float((c @ t) + max(s)), "ids": [w.id]})
    merged: list[dict] = []
    for ln in sorted(lines, key=lambda l: -(l["b"] - l["a"])):
        for m in merged:
            if m["n"] @ ln["n"] > math.cos(math.radians(12)) and abs(m["off"] - ln["off"]) < 0.25:
                m["a"], m["b"] = min(m["a"], ln["a"]), max(m["b"], ln["b"])
                m["ids"] += ln["ids"]
                break
        else:
            merged.append(dict(ln))
    keep = []
    for ln in merged:
        shadowed = False
        for o in merged:
            if o is ln or o["n"] @ ln["n"] < math.cos(math.radians(12)) or o["off"] >= ln["off"]:
                continue
            ov = min(ln["b"], o["b"]) - max(ln["a"], o["a"])
            if ov > 0.5 * (ln["b"] - ln["a"]):
                shadowed = True
        if not shadowed:
            keep.append(ln)
    return keep


def _intersect(l1: dict, l2: dict):
    a = np.array([l1["n"], l2["n"]])
    if abs(np.linalg.det(a)) < 0.2:
        return None
    return np.linalg.solve(a, np.array([l1["off"], l2["off"]]))


def _polygon(lines: list[dict], inside: np.ndarray):
    if len(lines) < 4:
        return None
    lines = sorted(lines, key=lambda l: math.atan2(*(((l["a"] + l["b"]) / 2 * l["t"] + l["off"] * l["n"]) - inside)[::-1]))
    corners = []
    for i in range(len(lines)):
        p = _intersect(lines[i - 1], lines[i])
        if p is None:
            return None
        corners.append((float(p[0]), float(p[1])))
    return corners


def run(store: SweepStore, shelving_cm: list[dict] | None = None) -> dict:
    planes, cams = _latest_planes(store)
    notes = []
    floors = [p for p in planes if p.alignment == "horizontal" and p.classification == "floor"]
    ceilings = [p for p in planes if p.alignment == "horizontal" and p.classification == "ceiling"]
    walls = [p for p in planes if p.alignment == "vertical" and p.classification == "wall"]
    horizontal = [p for p in planes if p.alignment == "horizontal"]
    floor_y = max(floors, key=_area).center[1] if floors else (min(p.center[1] for p in horizontal) if horizontal else None)
    ceil_y = max(ceilings, key=_area).center[1] if ceilings else None
    height = round(ceil_y - floor_y, 3) if floor_y is not None and ceil_y is not None else None
    if height is None:
        notes.append("ceiling plane not detected, height and wall area left blank")

    inside = cams[:, [0, 2]].mean(axis=0) if len(cams) else np.zeros(2)
    lines = _wall_lines(walls, inside)
    poly = _polygon(lines, inside)
    confidence = 0.8
    if poly and shoelace(poly) > 1:
        rect, long_side, short_side = min_area_rect(poly)
        shape = "rectangle" if len(poly) == 4 and abs(shoelace(poly) - long_side * short_side) < 0.05 * shoelace(poly) else f"polygon, {len(poly)} corners"
    else:
        pts = [(b[0], b[2]) for w in walls for b in w.boundary]
        if len(pts) < 3:
            res = {"room": {"scale_method": "ARKit world tracking", "confidence": 0, "notes": notes + ["not enough walls detected"]}}
            store.write("room.json", res)
            return res
        poly, long_side, short_side = min_area_rect(pts)
        shape = "rectangle (fitted to partial walls)"
        confidence = 0.5
        notes.append(f"only {len(lines)} distinct walls seen, room closed with the smallest fitting rectangle")
    if height is None:
        confidence = min(confidence, 0.3)

    floor_area = shoelace(poly)
    per = perimeter(poly)
    wall_area = per * height if height else None
    shelved = None
    if shelving_cm:
        shelved = sum((s["w"] or 0) * (s["h"] or 0) for s in shelving_cm) / 10000
    room = {
        "length_m": round(long_side, 2), "width_m": round(short_side, 2), "height_m": height,
        "floor_area_m2": round(floor_area, 2), "wall_area_m2": round(wall_area, 2) if wall_area else None,
        "shelved_wall_area_m2": round(shelved, 2) if shelved is not None else None,
        "floor_area_ft2": round(floor_area * FT2, 1), "wall_area_ft2": round(wall_area * FT2, 1) if wall_area else None,
        "shelved_wall_area_ft2": round(shelved * FT2, 1) if shelved is not None else None,
        "scale_method": "ARKit visual-inertial world tracking (metric), floor/wall/ceiling plane anchors",
        "confidence": confidence, "shape": shape,
        "notes": notes + ["wall area is gross: perimeter x height, door and window openings not subtracted"],
    }
    res = {"room": room, "polygon_xz": poly, "walls_used": [l["ids"] for l in lines]}
    store.write("room.json", res)
    return res
