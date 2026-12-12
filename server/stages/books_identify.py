from __future__ import annotations

import io
import re
from concurrent.futures import ThreadPoolExecutor

from PIL import Image
from rapidfuzz import fuzz

from .. import config
from ..sources import catalog
from ..sources.vision import Vision
from ..store import SweepStore


def _norm(s: str) -> str:
    s = re.sub(r"[^\w\s]", " ", (s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def _rotations(path) -> list[bytes]:
    img = Image.open(path).convert("RGB")
    angles = (90, 270) if img.height >= img.width else (0, 180)
    out = []
    for a in angles:
        buf = io.BytesIO()
        img.rotate(a, expand=True).save(buf, "JPEG", quality=92)
        out.append(buf.getvalue())
    return out


def score(read: dict, cand: catalog.Candidate) -> float:
    title_q = _norm(read.get("title_text") or read.get("visible_text", ""))
    if not title_q or not cand.title:
        return 0.0
    t = fuzz.token_set_ratio(title_q, _norm(cand.title)) / 100
    t = min(t, fuzz.partial_ratio(_norm(cand.title), _norm(read.get("visible_text", "")) or title_q) / 100)
    author_q = _norm(read.get("author_text", ""))
    if author_q and cand.authors:
        a = max(fuzz.partial_ratio(author_q, _norm(x)) for x in cand.authors) / 100
        return round(0.7 * t + 0.3 * a, 3)
    penalty = 0.8 if len(_norm(cand.title).split()) <= 2 else 0.9
    return round(t * penalty, 3)


def identify_one(read: dict, country: str) -> dict:
    res = {"status": "unidentified", "id_confidence": 0.0, "title": "", "author": "", "edition": "", "isbn": "",
           "publisher": "", "match_source": "", "match_url": "", "appraisal_reasons": [], "year": None}
    if not read.get("readable"):
        res["reason"] = "spine text not legible"
        return res
    q = " ".join(x for x in (read.get("title_text"), read.get("author_text")) if x) or read.get("visible_text", "")
    cands: list[catalog.Candidate] = []
    for fn in (lambda: catalog.google_books(q, config.COUNTRIES[country][2]), lambda: catalog.open_library(q)):
        try:
            cands += fn()
        except Exception as e:
            res.setdefault("source_errors", []).append(str(e)[:200])
    if not cands:
        res["reason"] = "no catalogue match for the text read"
        return res
    scored = sorted(((score(read, c), c) for c in cands), key=lambda x: -x[0])
    s, best = scored[0]
    res["id_confidence"] = s
    res["candidates_checked"] = len(cands)
    if s < config.ID_THRESHOLD:
        res["reason"] = f"best catalogue match '{best.title}' scored {s:.2f} (< {config.ID_THRESHOLD})"
        return res
    res.update(status="identified", title=best.title, author=", ".join(best.authors[:3]),
               match_source=best.source, match_url=best.url)
    pub = _norm(read.get("publisher_text", ""))
    if pub:
        for _, c in scored:
            if c.source == "Google Books" and c.publishers and fuzz.partial_ratio(pub, _norm(c.publishers[0])) >= 85 and score(read, c) >= config.ID_THRESHOLD:
                res.update(edition=f"{c.publishers[0]}{', ' + str(c.year) if c.year else ''}",
                           isbn=c.isbns[0] if c.isbns else "", publisher=c.publishers[0], year=c.year)
                break
    if read.get("looks_antiquarian"):
        res["appraisal_reasons"].append("binding looks antiquarian")
    if read.get("signed_or_limited_text"):
        res["appraisal_reasons"].append("spine text mentions signed / limited / first edition")
    if res["year"] and res["year"] < 1950:
        res["appraisal_reasons"].append(f"edition published {res['year']}")
    return res


def run(store: SweepStore, vision: Vision, country: str, workers: int = 8) -> list[dict]:
    books = store.read("books_detect.json")["books"]

    def work(b):
        try:
            read = vision.read_spine(_rotations(store.dir / "crops" / f"{b['id']}.jpg"))
        except Exception as e:
            read = {"readable": False, "error": str(e)[:200]}
        r = identify_one(read, country)
        return {"id": b["id"], "read": read, **r}

    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(work, books))
    store.write("books_identify.json", out)
    return out
