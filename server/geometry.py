from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .schema import FrameMeta, Plane

UP = np.array([0.0, 1.0, 0.0])


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def camera_position(meta: FrameMeta) -> np.ndarray:
    return np.array(meta.camera_transform, dtype=float)[:3, 3]


def pixel_ray(meta: FrameMeta, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy = meta.intrinsics
    d_cam = np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
    m = np.array(meta.camera_transform, dtype=float)
    return m[:3, 3], _unit(m[:3, :3] @ d_cam)


def ray_plane(origin: np.ndarray, direction: np.ndarray, plane: Plane) -> tuple[float, np.ndarray] | None:
    n = np.array(plane.normal, dtype=float)
    denom = float(n @ direction)
    if abs(denom) < 1e-6:
        return None
    t = float(n @ (np.array(plane.center) - origin)) / denom
    if t <= 0.05:
        return None
    return t, origin + t * direction


def plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = _unit(np.asarray(normal, dtype=float))
    if abs(n @ UP) > 0.9:
        right = _unit(np.cross(np.array([0.0, 0.0, 1.0]), n))
    else:
        right = _unit(np.cross(UP, n))
    return right, _unit(np.cross(n, right))


def facing_normal(plane: Plane, viewer: np.ndarray) -> np.ndarray:
    n = _unit(np.array(plane.normal, dtype=float))
    return n if n @ (viewer - np.array(plane.center)) >= 0 else -n


def _point_in_polygon(pt: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def within_plane(point: np.ndarray, plane: Plane, margin: float = 0.3) -> bool:
    if len(plane.boundary) < 3:
        return True
    c = np.array(plane.center)
    r, u = plane_basis(np.array(plane.normal))
    poly = [((np.array(b) - c) @ r, (np.array(b) - c) @ u) for b in plane.boundary]
    p = ((point - c) @ r, (point - c) @ u)
    if _point_in_polygon(p, poly):
        return True
    for i in range(len(poly)):
        a, b = np.array(poly[i - 1]), np.array(poly[i])
        ab = b - a
        t = np.clip(((np.array(p) - a) @ ab) / (ab @ ab + 1e-12), 0, 1)
        if np.linalg.norm(np.array(p) - (a + t * ab)) <= margin:
            return True
    return False


def pick_plane(meta: FrameMeta, u: float, v: float, alignment: str | None = "vertical") -> tuple[Plane, np.ndarray] | None:
    origin, d = pixel_ray(meta, u, v)
    best_in, best_any = None, None
    for p in meta.planes:
        if alignment and p.alignment != alignment:
            continue
        hit = ray_plane(origin, d, p)
        if not hit:
            continue
        t, pt = hit
        if within_plane(pt, p) and (best_in is None or t < best_in[0]):
            best_in = (t, p, pt)
        if best_any is None or t < best_any[0]:
            best_any = (t, p, pt)
    best = best_in or best_any
    return (best[1], best[2]) if best else None


@dataclass
class PlaneBox:

    center: np.ndarray
    right: np.ndarray
    up: np.ndarray
    normal: np.ndarray
    half_w: float
    half_h: float

    @property
    def width_m(self) -> float:
        return 2 * self.half_w

    @property
    def height_m(self) -> float:
        return 2 * self.half_h


def box_on_plane(meta: FrameMeta, box_px: tuple[float, float, float, float], plane: Plane) -> PlaneBox | None:
    x0, y0, x1, y1 = box_px
    viewer = camera_position(meta)
    n = facing_normal(plane, viewer)
    right, up = plane_basis(n)
    pts = []
    for u, v in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), ((x0 + x1) / 2, (y0 + y1) / 2)):
        o, d = pixel_ray(meta, u, v)
        hit = ray_plane(o, d, plane)
        if not hit:
            return None
        pts.append(hit[1])
    corners = np.array(pts[:4])
    c = pts[4]
    rs = (corners - c) @ right
    us = (corners - c) @ up
    rc, uc = (rs.max() + rs.min()) / 2, (us.max() + us.min()) / 2
    center = c + rc * right + uc * up
    return PlaneBox(center, right, up, n, (rs.max() - rs.min()) / 2, (us.max() - us.min()) / 2)


def overlap_iou(a: PlaneBox, b: PlaneBox, max_normal_gap: float = 0.15, of_smaller: bool = False) -> float:
    if abs((b.center - a.center) @ a.normal) > max_normal_gap or a.normal @ b.normal < 0.7:
        return 0.0
    db = b.center - a.center
    br, bu = db @ a.right, db @ a.up
    bw = abs(b.half_w * (b.right @ a.right)) + abs(b.half_h * (b.up @ a.right))
    bh = abs(b.half_w * (b.right @ a.up)) + abs(b.half_h * (b.up @ a.up))
    ix = max(0.0, min(a.half_w, br + bw) - max(-a.half_w, br - bw))
    iy = max(0.0, min(a.half_h, bu + bh) - max(-a.half_h, bu - bh))
    inter = ix * iy
    if of_smaller:
        small = min(4 * a.half_w * a.half_h, 4 * bw * bh)
        return inter / small if small > 0 else 0.0
    union = 4 * a.half_w * a.half_h + 4 * bw * bh - inter
    return inter / union if union > 0 else 0.0


def shoelace(poly: list[tuple[float, float]]) -> float:
    s = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i - 1]
        x2, y2 = poly[i]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def perimeter(poly: list[tuple[float, float]]) -> float:
    return sum(math.dist(poly[i - 1], poly[i]) for i in range(len(poly)))


def convex_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def min_area_rect(points: list[tuple[float, float]]) -> tuple[list[tuple[float, float]], float, float]:
    hull = convex_hull(points)
    best = None
    for i in range(len(hull)):
        ex, ey = hull[i][0] - hull[i - 1][0], hull[i][1] - hull[i - 1][1]
        ang = math.atan2(ey, ex)
        c, s = math.cos(ang), math.sin(ang)
        rot = [(x * c + y * s, -x * s + y * c) for x, y in hull]
        xs, ys = [p[0] for p in rot], [p[1] for p in rot]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if best is None or area < best[0]:
            best = (area, ang, min(xs), max(xs), min(ys), max(ys))
    _, ang, x0, x1, y0, y1 = best
    c, s = math.cos(ang), math.sin(ang)
    corners = [(x * c - y * s, x * s + y * c) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    a, b = x1 - x0, y1 - y0
    return corners, max(a, b), min(a, b)
