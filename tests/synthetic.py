from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from server.schema import FrameMeta, Plane
from server.sources import catalog, shopping

W, H, F = 1920, 1440, 1400.0
ROOM = (4.0, 3.0, 2.7)


@dataclass
class Box3D:
    center: np.ndarray
    right: np.ndarray
    up: np.ndarray
    w: float
    h: float
    kind: str
    idx: int = 0
    category: str = ""
    orientation: str = "upright"

    def corners(self):
        r, u = self.right * self.w / 2, self.up * self.h / 2
        c = self.center
        return [c - r + u, c + r + u, c + r - u, c - r - u]


def _wall(pid, center, normal, right, w, h):
    c, r, u = np.array(center), np.array(right), np.array([0, 1.0, 0])
    b = [c - r * w / 2 - u * h / 2, c + r * w / 2 - u * h / 2, c + r * w / 2 + u * h / 2, c - r * w / 2 + u * h / 2]
    return Plane(id=pid, classification="wall" if pid.startswith("wall") else "none", alignment="vertical",
                 center=list(c), normal=list(normal), boundary=[list(x) for x in b])


def _flat(pid, y, cls):
    L, Wd, _ = ROOM
    b = [[-L / 2, y, -Wd / 2], [L / 2, y, -Wd / 2], [L / 2, y, Wd / 2], [-L / 2, y, Wd / 2]]
    return Plane(id=pid, classification=cls, alignment="horizontal", center=[0, y, 0], normal=[0, 1, 0], boundary=b)


def scene():
    L, Wd, Hh = ROOM
    planes = [
        _wall("wall-back", [0, Hh / 2, -Wd / 2], [0, 0, 1], [1, 0, 0], L, Hh),
        _wall("wall-front", [0, Hh / 2, Wd / 2], [0, 0, -1], [-1, 0, 0], L, Hh),
        _wall("wall-left", [-L / 2, Hh / 2, 0], [1, 0, 0], [0, 0, -1], Wd, Hh),
        _wall("wall-right", [L / 2, Hh / 2, 0], [-1, 0, 0], [0, 0, 1], Wd, Hh),
        _wall("shelf-a", [-0.9, 0.8, -1.2], [0, 0, 1], [1, 0, 0], 1.2, 1.6),
        _wall("shelf-b", [-1.7, 0.8, 0.0], [1, 0, 0], [0, 0, -1], 1.6, 1.6),
        _flat("floor", 0.0, "floor"),
        _flat("ceiling", Hh, "ceiling"),
    ]
    rng = np.random.default_rng(7)
    books, idx = [], 0
    units = [(np.array([-1.5, 0, -1.2]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), 1.2),
             (np.array([-1.7, 0, 0.75]), np.array([0, 0, -1.0]), np.array([1.0, 0, 0]), 1.5)]
    for start, right, normal, span in units:
        for row_y in (0.4, 0.8, 1.2):
            x = 0.02
            while x < span - 0.25:
                if idx % 17 == 5:
                    t, h = 0.21, 0.03
                    for k in range(3):
                        c = start + right * (x + t / 2) + np.array([0, row_y + h / 2 + k * h, 0])
                        books.append(Box3D(c, right, np.array([0, 1.0, 0]), t, h, "book", idx, orientation="flat"))
                        idx += 1
                    x += t + 0.01
                    continue
                t = float(rng.uniform(0.015, 0.045))
                h = float(rng.uniform(0.18, 0.26))
                c = start + right * (x + t / 2) + np.array([0, row_y + h / 2, 0])
                books.append(Box3D(c, right, np.array([0, 1.0, 0]), t, h, "book", idx))
                idx += 1
                x += t + 0.002
    items = [
        Box3D(np.array([-0.9, 0.8, -1.2]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 1.2, 1.6, "item", category="shelving"),
        Box3D(np.array([-1.7, 0.8, 0.0]), np.array([0, 0, -1.0]), np.array([0, 1.0, 0]), 1.6, 1.6, "item", category="shelving"),
        Box3D(np.array([1.2, 0.75, -1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 0.4, 1.5, "item", category="lamp"),
        Box3D(np.array([1.99, 1.5, 0.0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), 0.6, 0.4, "item", category="portrait"),
    ]
    return planes, books, items


def pose(pos, yaw_deg):
    a = math.radians(yaw_deg)
    m = np.eye(4)
    m[:3, :3] = [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    m[:3, 3] = pos
    return m


def project(m, p):
    q = np.linalg.inv(m) @ np.append(p, 1.0)
    if q[2] >= -0.05:
        return None
    return F * q[0] / -q[2] + W / 2, H / 2 - F * q[1] / -q[2]


def views():
    out = []
    for i, x in enumerate((-1.2, -0.9, -0.6)):
        out.append(pose([x, 1.0, 0.4], 0))
    for z in (-0.3, 0.0, 0.3):
        out.append(pose([0.0, 1.0, z], 90))
    out.append(pose([-0.5, 1.4, 0.0], -90))
    out.append(pose([0.6, 1.2, 0.5], -30))
    return out


def unreadable(idx):
    return idx % 9 == 4


def color(idx):
    return ((idx % 25) * 10, (idx // 25) * 10 + 20, 200)


def decode(rgb):
    r, g, _ = rgb
    return int(round(r / 10)) + 25 * int(round((g - 20) / 10))


class FakeVision:
    def __init__(self):
        self.frames: dict[bytes, list] = {}
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    def render(self, m, books, items):
        img = Image.new("RGB", (W, H), (240, 240, 240))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 3, 3], fill=(len(self.frames), 0, 0))
        dets = []
        for b in books + items:
            pts = [project(m, c) for c in b.corners()]
            if any(p is None for p in pts):
                continue
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            if x1 < 0 or y1 < 0 or x0 > W or y0 > H:
                continue
            partial = x0 < 0 or y0 < 0 or x1 > W or y1 > H
            cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if b.kind == "book":
                d.rectangle([cx0, cy0, cx1, cy1], fill=color(b.idx))
            box = [cy0 / H * 1000, cx0 / W * 1000, cy1 / H * 1000, cx1 / W * 1000]
            dets.append((b, box, partial))
        buf = io.BytesIO()
        img.save(buf, "PNG")
        data = buf.getvalue()
        self.frames[data] = dets
        return data

    def detect(self, jpeg):
        spines, items = [], []
        for b, box, partial in self.frames[jpeg]:
            if b.kind == "book":
                spines.append({"box_2d": box, "orientation": b.orientation, "partial": partial})
            else:
                items.append({"box_2d": box, "category": b.category, "description": f"test {b.category}",
                              "material": "wood", "brand_model": "Philips Hue Go" if b.category == "lamp" else ""})
        return {"spines": spines, "items": items}

    def read_spine(self, crops):
        img = Image.open(io.BytesIO(crops[0])).convert("RGB")
        idx = decode(img.getpixel((img.width // 2, img.height // 2)))
        if unreadable(idx):
            return {"readable": False}
        return {"readable": True, "visible_text": f"Test Book Number {idx} Author{idx}", "title_text": f"Test Book Number {idx}",
                "author_text": f"Author{idx}", "publisher_text": "", "looks_antiquarian": False, "signed_or_limited_text": False}


def fake_sources(monkeypatch):
    def gb(q, country, limit=5):
        m = __import__("re").search(r"Number (\d+)", q)
        if not m:
            return []
        i = m.group(1)
        return [catalog.Candidate(f"Test Book Number {i}", [f"Author{i}"], ["Pub"], ["9780000000000"], 2010, "Google Books", f"https://books.example/{i}"),
                catalog.Candidate(f"Another Volume {i}", ["Someone Else"], [], [], 2001, "Google Books", "")]

    def ol(q, limit=5):
        return []

    def search(q, country):
        if "Test Book Number" in q:
            n = int(__import__("re").search(r"Number (\d+)", q).group(1))
            if n % 11 == 3:
                return []
            base = 300 + n * 5 if country == "IN" else 4 + n * 0.1
            cur = {"IN": "INR", "GB": "GBP", "US": "USD"}[country]
            title = q.replace(" book", "").rsplit(" ", 1)[0]
            return [shopping.Listing(title, base, cur, "Shop A", "https://a.example", False, "2026-12-12T00:00:00+00:00", "https://q.example"),
                    shopping.Listing(title, base * 1.1, cur, "Shop B", "https://b.example", False, "2026-12-12T00:00:00+00:00", "https://q.example"),
                    shopping.Listing(title + " used", base * 0.5, cur, "Shop C", "https://c.example", True, "2026-12-12T00:00:00+00:00", "https://q.example")]
        return [shopping.Listing(q, p, "INR", "Shop", f"https://s.example/{p}", False, "2026-12-12T00:00:00+00:00", "https://q.example") for p in (4000, 5000, 6500, 9000)]

    monkeypatch.setattr(catalog, "google_books", gb)
    monkeypatch.setattr(catalog, "open_library", ol)
    monkeypatch.setattr(shopping, "search", search)
    from server.sources import fx

    monkeypatch.setattr(fx, "rate", lambda a, b: fx.Rate(1.0 if a == b else 100.0, "2026-12-11", "https://fx.example"))


def build_sweep(store):
    planes, books, items = scene()
    vision = FakeVision()
    for i, m in enumerate(views()):
        data = vision.render(m, books, items)
        meta = FrameMeta(t_ms=1000 * (i + 1), width=W, height=H, intrinsics=[F, F, W / 2, H / 2],
                         camera_transform=m.tolist(), planes=planes)
        store.save_frame(meta, data)
    store.write("sweep.json", {"id": store.id, "country": "IN", "currency": "INR", "device": "synthetic",
                               "captured_at": "2026-12-12T10:00:00+00:00", "duration_s": 120})
    return vision, books, items
