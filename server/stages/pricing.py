from __future__ import annotations

import statistics

from rapidfuzz import fuzz

from .. import config
from ..sources import fx, shopping


def _closest(listings, value):
    return min(listings, key=lambda l: abs(l.price - value))


def _convert(amount, src, dst):
    r = fx.rate(src, dst)
    return round(amount * r.rate, 2), r


def market_listings(query: str, country: str, match: str | None = None):
    found = shopping.search(query, country)
    if match:
        found = [l for l in found if fuzz.token_set_ratio(match.lower(), l.title.lower()) >= 80]
    return found


def summarise(listings, currency: str, used: bool) -> dict | None:
    pool = [l for l in listings if l.used == used]
    if not pool:
        return None
    med = statistics.median(l.price for l in pool)
    pick = _closest(pool, med)
    return {
        "amount": round(med, 2),
        "source": f"Google Shopping: {pick.seller}" + (f" (median of {len(pool)})" if len(pool) > 1 else ""),
        "url": pick.url,
        "retrieved_at": pick.retrieved_at,
        "currency": currency,
        "listings_used": len(pool),
        "max_listing": max(l.price for l in pool),
    }


def price_with_fallback(query: str, country: str, used: bool, match: str | None = None) -> dict | None:
    currency = config.COUNTRIES[country][0]
    local = summarise(market_listings(query, country, match), currency, used)
    if local:
        return {**local, "converted": False}
    fb = config.FALLBACK_COUNTRY
    if fb == country:
        return None
    fb_cur = config.COUNTRIES[fb][0]
    other = summarise(market_listings(query, fb, match), fb_cur, used)
    if not other:
        return None
    amount, r = _convert(other["amount"], fb_cur, currency)
    return {
        **other,
        "amount": amount,
        "currency": currency,
        "converted": True,
        "original_amount": other["amount"],
        "original_currency": fb_cur,
        "fx_rate": r.rate,
        "fx_source": f"ECB via Frankfurter {r.date} {r.url}",
        "max_listing": round(other["max_listing"] * r.rate, 2),
    }


def threshold(currency: str) -> float:
    if currency in config.APPRAISAL_THRESHOLD:
        return config.APPRAISAL_THRESHOLD[currency]
    return config.FALLBACK_APPRAISAL_THRESHOLD_USD * fx.rate("USD", currency).rate


def price_book(title: str, author: str, country: str) -> dict:
    last = author.split(",")[0].split()[-1] if author else ""
    q = f"{title} {last} book".strip()
    out = {"replacement": None, "used": None, "error": ""}
    try:
        out["replacement"] = price_with_fallback(q, country, used=False, match=title)
        out["used"] = price_with_fallback(q, country, used=True, match=title)
    except Exception as e:
        out["error"] = str(e)[:200]
    return out


def range_from(listings, currency: str) -> dict | None:
    if len(listings) < 3:
        return None
    ps = sorted(l.price for l in listings)
    q = statistics.quantiles(ps, n=4)
    return {"low": round(q[0], 2), "high": round(q[2], 2), "currency": currency, "listings_used": len(ps),
            "url": listings[0].query_url, "retrieved_at": listings[0].retrieved_at,
            "source": f"Google Shopping, interquartile range of {len(ps)} listings"}
