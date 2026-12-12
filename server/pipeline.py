from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from jinja2 import Environment, FileSystemLoader

from . import config
from .packet import build
from .sources import http
from .sources.vision import Vision
from .stages import books_detect, books_identify, books_price, corrections, detect, items, room
from .store import SweepStore

GEMINI_USD_PER_M = {"input": 0.30, "output": 2.50}
SERPAPI_USD_PER_CALL = 0.015


def render_report(store: SweepStore) -> str:
    from .schema import ClaimPacket

    p = ClaimPacket.model_validate(store.read("claim_packet.json"))
    env = Environment(loader=FileSystemLoader(config.ROOT / "server" / "templates"), autoescape=True)
    html = env.get_template("report.html").render(p=p, t=p.totals, r=p.room, cur=p.sweep.currency)
    (store.dir / "report.html").write_text(html)
    return html


def run_all(store: SweepStore, vision: Vision, second_country: str | None = None, progress=None) -> dict:
    country = store.read("sweep.json")["country"]
    timings: dict[str, float] = {}
    say = progress or (lambda msg: None)

    def timed(name, fn, *a, **kw):
        t0 = time.perf_counter()
        r = fn(*a, **kw)
        timings[name] = round(time.perf_counter() - t0, 2)
        return r

    t_start = time.perf_counter()
    say("detecting")
    timed("detect_remaining_frames", detect.detect_pending, store, vision)

    def books_chain():
        timed("books_detect", books_detect.run, store)
        timed("books_identify", books_identify.run, store, vision, country)

    say("identifying")
    with ThreadPoolExecutor(2) as ex:
        fb = ex.submit(books_chain)
        fi = ex.submit(timed, "items_detect", items.detect, store)
        fb.result()
        fi.result()

    applied = corrections.resolve(store, store.read("books_detect.json")["books"], store.read("items.json"))
    store.write("corrections_applied.json", {k: sorted(v) if isinstance(v, set) else v for k, v in applied.items()})

    say("pricing and measuring")
    shelving = [i["dimensions_cm"] for i in store.read("items.json") if i["category"] == "shelving"]
    with ThreadPoolExecutor(4) as ex:
        jobs = [
            ex.submit(timed, "books_price", books_price.run, store, country),
            ex.submit(timed, "items_price", items.price, store, country),
            ex.submit(timed, "room", room.run, store, shelving),
        ]
        if second_country:
            jobs.append(ex.submit(timed, f"books_price_{second_country}", books_price.locale_comparison, store, second_country))
        for j in jobs:
            j.result()

    usage = getattr(vision, "usage", {"input_tokens": 0, "output_tokens": 0})
    cost = {
        "gemini": round(usage["input_tokens"] / 1e6 * GEMINI_USD_PER_M["input"] + usage["output_tokens"] / 1e6 * GEMINI_USD_PER_M["output"], 4),
        "serpapi": round(http.CALLS.get("serpapi", 0) * SERPAPI_USD_PER_CALL, 4),
    }
    cost["total"] = round(sum(cost.values()), 4)
    timings["post_sweep_total"] = round(time.perf_counter() - t_start, 2)
    say("writing packet")
    packet = build(store, timings, cost)
    render_report(store)
    return {"totals": packet.totals.model_dump(), "timings": timings, "cost": cost}
