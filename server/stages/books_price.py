from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .. import config
from ..store import SweepStore
from .pricing import price_book, threshold


def run(store: SweepStore, country: str, ids: list[str] | None = None, out_name: str = "books_price.json", workers: int = 8) -> list[dict]:
    idents = store.read("books_identify.json")
    flags = store.read("corrections_applied.json", {}).get("book_flags", {})
    excluded = set(store.read("corrections_applied.json", {}).get("excluded_books", []))
    currency = config.COUNTRIES[country][0]
    limit = threshold(currency)

    def work(b):
        res = {"id": b["id"], "country": country, "currency": currency, "status": b["status"], "appraisal_reasons": list(b.get("appraisal_reasons", [])) + flags.get(b["id"], [])}
        if b["id"] in excluded or b["status"] != "identified":
            return res
        if res["appraisal_reasons"]:
            res["status"] = "needs_appraisal"
            return res
        p = price_book(b["title"], b["author"], country)
        top = max((x["max_listing"] for x in (p["replacement"], p["used"]) if x), default=0)
        if top > limit:
            res["status"] = "needs_appraisal"
            res["appraisal_reasons"].append(f"a listing at {top:.0f} {currency} is above the {limit:.0f} {currency} appraisal threshold")
            return res
        res.update(replacement=p["replacement"], used=p["used"], error=p["error"])
        return res

    rows = [b for b in idents if ids is None or b["id"] in ids]
    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(work, rows))
    store.write(out_name, out)
    return out


def locale_comparison(store: SweepStore, second_country: str, n: int = 10) -> list[dict]:
    ids = [b["id"] for b in store.read("books_identify.json") if b["status"] == "identified"][:n]
    return run(store, second_country, ids=ids, out_name=f"books_price_{second_country}.json")
