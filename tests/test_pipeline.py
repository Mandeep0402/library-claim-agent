import json

import numpy as np
import pytest

from server import config
from server.geometry import min_area_rect, shoelace
from server.pipeline import run_all
from server.schema import ClaimPacket
from server.store import SweepStore
from tests import synthetic


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    synthetic.fake_sources(monkeypatch)
    store = SweepStore("test", root=tmp_path)
    vision, books, items = synthetic.build_sweep(store)
    return store, vision, books, items


def test_full_sweep(sweep):
    store, vision, books, items = sweep
    res = run_all(store, vision, second_country="GB")
    p = ClaimPacket.model_validate(store.read("claim_packet.json"))

    assert p.totals.book_count == len(books)

    by_title = {b.title: b for b in p.books if b.title}
    errs = []
    for b in books:
        got = by_title.get(f"Test Book Number {b.idx}")
        if synthetic.unreadable(b.idx):
            assert got is None
            continue
        assert got is not None, b.idx
        errs.append(abs(got.spine_height_cm - b.w * 100 if b.orientation == "flat" else got.spine_height_cm - b.h * 100))
    assert np.mean(errs) < 1.0

    unread = [b for b in p.books if b.status == "unidentified"]
    assert unread and all(b.title == "" for b in unread)
    assert all(b.replacement_cost.amount is None for b in unread)

    priced = [b for b in p.books if b.replacement_cost.amount is not None]
    assert priced and all(b.replacement_cost.url and b.replacement_cost.retrieved_at for b in priced)
    assert p.totals.books_replacement_cost == pytest.approx(sum(b.replacement_cost.amount for b in priced), abs=0.05)
    assert p.totals.excluded_from_totals >= len(unread)
    assert any("no replacement price" in q.reason for q in p.review_queue)

    assert p.room.floor_area_m2 == pytest.approx(12.0, rel=0.02)
    assert p.room.wall_area_m2 == pytest.approx(14 * 2.7, rel=0.02)
    assert p.room.height_m == pytest.approx(2.7, abs=0.01)
    assert p.room.shelved_wall_area_m2 == pytest.approx(1.2 * 1.6 + 1.6 * 1.6, rel=0.1)

    cats = sorted(i.category for i in p.items)
    assert cats == ["lamp", "portrait", "shelving", "shelving"]
    portrait = next(i for i in p.items if i.category == "portrait")
    assert portrait.status == "needs_appraisal" and portrait.replacement_cost.low is None
    lamp = next(i for i in p.items if i.category == "lamp")
    assert lamp.status == "priced" and lamp.replacement_cost.url

    gb = store.read("books_price_GB.json")
    assert len(gb) == 10 and all(r["currency"] == "GBP" for r in gb)
    assert (store.dir / "report.html").exists()
    for b in p.books:
        assert (store.dir / b.frame_ref).exists()
    assert res["timings"]["post_sweep_total"] < 300


def test_correction_flags_book(sweep):
    store, vision, books, items = sweep
    store.add_correction({"t_ms": 5000, "kind": "first_edition", "text": "that is a first edition"})
    store.add_correction({"t_ms": 7000, "kind": "is_print", "text": "it is a print"})
    run_all(store, vision)
    p = store.read("claim_packet.json")
    flagged = [b for b in p["books"] if b["status"] == "needs_appraisal"]
    assert len(flagged) == 1 and flagged[0]["replacement_cost"]["amount"] is None
    portrait = next(i for i in p["items"] if i["category"] == "portrait")
    assert portrait["status"] in ("range", "priced")


def test_exclude_shelf(sweep):
    store, vision, books, items = sweep
    store.add_correction({"t_ms": 5000, "kind": "exclude_shelf", "text": "skip that shelf, not mine"})
    run_all(store, vision)
    p = store.read("claim_packet.json")
    assert p["totals"]["book_count"] < len(books)


def test_geometry_helpers():
    sq = [(0, 0), (4, 0), (4, 3), (0, 3)]
    assert shoelace(sq) == 12
    _, a, b = min_area_rect([(0, 0), (4, 0), (4, 3), (0, 3), (2, 1)])
    assert (round(a, 6), round(b, 6)) == (4, 3)


def test_eval_script(sweep, tmp_path):
    from eval.score import score

    store, vision, books, items = sweep
    run_all(store, vision)
    packet = store.read("claim_packet.json")
    gt = tmp_path / "gt"
    gt.mkdir()
    (gt / "books.csv").write_text("shelf,position,title,author,legible\n" + "".join(
        f",,Test Book Number {b.idx},Author{b.idx},{'n' if synthetic.unreadable(b.idx) else 'y'}\n" for b in books))
    (gt / "room.csv").write_text("key,value\nfloor_area_m2,12\nwall_area_m2,37.8\n")
    res = {r["measure"]: r for r in score(packet, gt)}
    assert res["Book count"]["pass"] and res["Title identification"]["pass"] and res["Floor area"]["pass"]
