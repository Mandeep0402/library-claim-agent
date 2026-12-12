from __future__ import annotations

from .schema import Book, ClaimPacket, Item, ItemPrice, Price, ReviewLine, Room, Sweep, Totals, UsedPrice
from .store import SweepStore


def _price(p: dict | None, cls):
    if not p:
        return cls()
    keep = set(cls.model_fields)
    return cls(**{k: v for k, v in p.items() if k in keep})


def build_books(store: SweepStore) -> list[Book]:
    det = {b["id"]: b for b in store.read("books_detect.json")["books"]}
    ident = {b["id"]: b for b in store.read("books_identify.json")}
    price = {b["id"]: b for b in store.read("books_price.json", [])}
    excluded = set(store.read("corrections_applied.json", {}).get("excluded_books", []))
    out = []
    for bid, d in det.items():
        if bid in excluded:
            continue
        i, p = ident.get(bid, {}), price.get(bid, {})
        status = p.get("status") or i.get("status", "unidentified")
        used = p.get("used")
        if used:
            used = {**used, "condition_assumed": "used, as listed (median of used listings)"}
        out.append(Book(
            id=bid, shelf=d["shelf"], position=d["position"], frame_ref=d["frame_ref"], frame_refs=d["frame_refs"],
            status=status, title=i.get("title", ""), author=i.get("author", ""), edition=i.get("edition", ""),
            isbn=i.get("isbn", ""), publisher=i.get("publisher", ""),
            spine_height_cm=d["spine_height_cm"], spine_thickness_cm=d["spine_thickness_cm"],
            id_confidence=i.get("id_confidence", 0), orientation=d["orientation"],
            spine_text=(i.get("read") or {}).get("visible_text", ""),
            match_source=i.get("match_source", ""), match_url=i.get("match_url", ""),
            appraisal_reasons=p.get("appraisal_reasons", i.get("appraisal_reasons", [])),
            replacement_cost=_price(p.get("replacement") if status == "identified" else None, Price),
            used_value=_price(used if status == "identified" else None, UsedPrice),
        ))
    return out


def build_items(store: SweepStore) -> list[Item]:
    prices = {p["id"]: p for p in store.read("items_price.json", [])}
    excluded = set(store.read("corrections_applied.json", {}).get("excluded_items", []))
    out = []
    for it in store.read("items.json", []):
        if it["id"] in excluded:
            continue
        p = prices.get(it["id"], {})
        out.append(Item(
            id=it["id"], category=it["category"], description=it["description"], brand_model=it["brand_model"],
            material=it["material"], frame_ref=it["frame_ref"], frame_refs=it["frame_refs"],
            dimensions_cm=it["dimensions_cm"], status=p.get("status", "unpriced"),
            replacement_cost=_price(p.get("replacement_cost"), ItemPrice), confidence=it["confidence"],
        ))
    return out


def totals(books: list[Book], items: list[Item], shelf_runs: dict[str, float]) -> Totals:
    priced = [b for b in books if b.status == "identified" and b.replacement_cost.amount is not None]
    return Totals(
        book_count=len(books),
        books_identified=sum(b.status == "identified" for b in books),
        books_unidentified=sum(b.status == "unidentified" for b in books),
        books_needs_appraisal=sum(b.status == "needs_appraisal" for b in books),
        shelf_run_m=round(sum(shelf_runs.values()), 2),
        books_replacement_cost=round(sum(b.replacement_cost.amount for b in priced), 2),
        books_used_value=round(sum(b.used_value.amount for b in books if b.used_value.amount is not None), 2),
        items_replacement_cost_low=round(sum(i.replacement_cost.low for i in items if i.replacement_cost.low is not None), 2),
        items_replacement_cost_high=round(sum(i.replacement_cost.high for i in items if i.replacement_cost.high is not None), 2),
        excluded_from_totals=len(books) - len(priced) + sum(i.replacement_cost.low is None for i in items),
        items_needs_appraisal=sum(i.status == "needs_appraisal" for i in items),
    )


def review_queue(books: list[Book], items: list[Item], room: Room, store: SweepStore) -> list[ReviewLine]:
    det = {b["id"]: b for b in store.read("books_detect.json")["books"]}
    ident = {b["id"]: b for b in store.read("books_identify.json")}
    q = []
    for b in books:
        if b.status == "unidentified":
            q.append(ReviewLine(ref_id=b.id, reason=ident.get(b.id, {}).get("reason", "not identified")))
        if b.status == "needs_appraisal":
            q.append(ReviewLine(ref_id=b.id, reason="needs human appraisal: " + "; ".join(b.appraisal_reasons)))
        if b.status == "identified" and b.replacement_cost.amount is None:
            q.append(ReviewLine(ref_id=b.id, reason="no replacement price found in any market, excluded from totals"))
        if b.replacement_cost.converted:
            q.append(ReviewLine(ref_id=b.id, reason=f"no local listing, price converted from {b.replacement_cost.original_currency}"))
        for f in det.get(b.id, {}).get("measure_flags", []):
            q.append(ReviewLine(ref_id=b.id, reason=f))
    for i in items:
        if i.status == "needs_appraisal":
            q.append(ReviewLine(ref_id=i.id, reason="art or portrait, needs appraisal unless confirmed as a print"))
        elif i.status == "unpriced":
            q.append(ReviewLine(ref_id=i.id, reason="no sourced price found"))
        elif i.status == "range":
            q.append(ReviewLine(ref_id=i.id, reason="brand/model not visible, priced as a category range"))
    if room.confidence < 0.6:
        q.append(ReviewLine(ref_id="room", reason="; ".join(room.notes) or "low confidence room geometry"))
    return q


def build(store: SweepStore, timings: dict | None = None, cost: dict | None = None) -> ClaimPacket:
    meta = store.read("sweep.json")
    books, items = build_books(store), build_items(store)
    room = Room(**store.read("room.json", {}).get("room", {}))
    runs = store.read("books_detect.json")["shelf_run_m"]
    excluded = set(store.read("corrections_applied.json", {}).get("excluded_books", []))
    det = store.read("books_detect.json")["books"]
    runs = {s: r for s, r in runs.items() if not any(b["shelf"] == s and b["id"] in excluded for b in det)}
    packet = ClaimPacket(
        sweep=Sweep(**{k: meta[k] for k in ("id", "captured_at", "device", "duration_s", "country", "currency") if k in meta}),
        room=room, books=books, items=items, totals=totals(books, items, runs),
        review_queue=review_queue(books, items, room, store),
        stage_timings_s=timings or {}, cost_estimate_usd=cost or {},
        corrections=store.read("corrections_applied.json", {}).get("log", []),
    )
    store.write("claim_packet.json", packet.model_dump(mode="json"))
    return packet
