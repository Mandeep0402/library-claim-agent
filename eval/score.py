from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from rapidfuzz import fuzz


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (s or "").lower())).strip()


def same_title(a: str, b: str) -> bool:
    return fuzz.token_set_ratio(norm(a), norm(b)) >= 85


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def pct(a, b):
    return abs(a - b) / b * 100 if b else None


def find_book(packet, title="", shelf="", position=""):
    if title:
        for b in packet["books"]:
            if b["title"] and same_title(b["title"], title):
                return b
    if shelf and position:
        for b in packet["books"]:
            if b["shelf"] == shelf and str(b["position"]) == str(position):
                return b
    return None


def score(packet: dict, gt: Path) -> list[dict]:
    res = []

    books = rows(gt / "books.csv")
    if books:
        true_n = len(books)
        got = packet["totals"]["book_count"]
        e = pct(got, true_n)
        res.append({"measure": "Book count", "bar": "within 5%", "value": f"{got} vs {true_n} ({e:.1f}% off)", "pass": e <= 5})

        legible = [b for b in books if b.get("legible", "y").lower().startswith("y")]
        ident = [b for b in packet["books"] if b["status"] == "identified"]
        used, correct = set(), 0
        for g in legible:
            for b in ident:
                if b["id"] not in used and same_title(b["title"], g["title"]):
                    used.add(b["id"])
                    correct += 1
                    break
        wrong = [b for b in ident if b["id"] not in used and not any(same_title(b["title"], g["title"]) for g in books)]
        rate = correct / len(legible) * 100 if legible else 0
        wrong_rate = len(wrong) / max(1, got) * 100
        res.append({"measure": "Title identification", "bar": ">=70% correct, <=3% confidently wrong",
                    "value": f"{correct}/{len(legible)} = {rate:.1f}% correct, {len(wrong)} wrong = {wrong_rate:.1f}%",
                    "pass": rate >= 70 and wrong_rate <= 3, "wrong": [{"id": b["id"], "title": b["title"]} for b in wrong]})

    spines = rows(gt / "spines.csv")
    if spines:
        errs, missing = [], 0
        for s in spines:
            b = find_book(packet, s.get("title", ""), s.get("shelf", ""), s.get("position", ""))
            if not b or b["spine_height_cm"] is None:
                missing += 1
                continue
            errs.append(pct(b["spine_height_cm"], float(s["height_cm"])))
            errs.append(pct(b["spine_thickness_cm"], float(s["thickness_cm"])))
        mean = sum(errs) / len(errs) if errs else 100
        res.append({"measure": "Spine dimensions", "bar": "within 15%",
                    "value": f"mean error {mean:.1f}% on {len(errs) // 2} spines, {missing} not matched", "pass": mean <= 15 and missing == 0})

    prices = rows(gt / "prices.csv")
    if prices:
        errs, missing = [], 0
        for p in prices:
            b = find_book(packet, p["title"])
            amt = b and b["replacement_cost"]["amount"]
            if not amt:
                missing += 1
                continue
            errs.append(pct(amt, float(p["replacement_price"])))
        mean = sum(errs) / len(errs) if errs else 100
        res.append({"measure": "Book prices", "bar": "within 25%",
                    "value": f"mean error {mean:.1f}% on {len(errs)} books, {missing} unpriced", "pass": mean <= 25})

    items = rows(gt / "items.csv")
    if items:
        pool = [i["category"] for i in packet["items"]]
        found = 0
        for g in items:
            cats = {c.strip() for c in g["category"].split("|")}
            for i, c in enumerate(pool):
                if c in cats:
                    pool.pop(i)
                    found += 1
                    break
        r = found / len(items) * 100
        res.append({"measure": "Non-book items", "bar": ">=80% found, right category", "value": f"{found}/{len(items)} = {r:.1f}%", "pass": r >= 80})

    room = {r["key"]: float(r["value"]) for r in rows(gt / "room.csv") if r.get("value")}
    for key, label, bar in (("floor_area_m2", "Floor area", 10), ("wall_area_m2", "Wall area", 15)):
        if key in room:
            got = packet["room"].get(key)
            if got is None:
                res.append({"measure": label, "bar": f"within {bar}%", "value": "not measured", "pass": False})
            else:
                e = pct(got, room[key])
                res.append({"measure": label, "bar": f"within {bar}%", "value": f"{got} vs {room[key]} m2 ({e:.1f}% off)", "pass": e <= bar})

    t = packet.get("stage_timings_s", {}).get("post_sweep_total")
    if t is not None:
        res.append({"measure": "Time to packet", "bar": "< 5 min", "value": f"{t:.0f} s", "pass": t < 300})
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("packet")
    ap.add_argument("--gt", default="ground_truth")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    packet = json.loads(Path(a.packet).read_text())
    res = score(packet, Path(a.gt))
    lines = ["| Measure | Pass bar | Result | Pass |", "|---|---|---|---|"]
    lines += [f"| {r['measure']} | {r['bar']} | {r['value']} | {'yes' if r['pass'] else 'NO'} |" for r in res]
    print("\n".join(lines))
    out = Path(a.out or Path(a.packet).with_name("results.md"))
    out.write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
