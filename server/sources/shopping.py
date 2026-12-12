from __future__ import annotations

from dataclasses import dataclass

from .. import config
from .http import get_json

USED_WORDS = ("used", "pre-owned", "preowned", "second hand", "second-hand", "refurbished")


@dataclass
class Listing:
    title: str
    price: float
    currency: str
    seller: str
    url: str
    used: bool
    retrieved_at: str
    query_url: str


def search(query: str, country: str) -> list[Listing]:
    if not config.SERPAPI_KEY:
        raise RuntimeError("SERPAPI_KEY is not set")
    currency, gl, _ = config.COUNTRIES[country]
    data, retrieved_at, query_url = get_json(
        "https://serpapi.com/search.json",
        {"engine": "google_shopping", "q": query, "gl": gl, "hl": "en", "api_key": config.SERPAPI_KEY},
        label="serpapi",
    )
    out = []
    for r in data.get("shopping_results", []) or []:
        price = r.get("extracted_price")
        if not isinstance(price, (int, float)) or price <= 0:
            continue
        cond = " ".join(str(r.get(k, "")) for k in ("second_hand_condition", "condition", "extensions", "title")).lower()
        out.append(
            Listing(
                title=r.get("title", ""),
                price=float(price),
                currency=currency,
                seller=r.get("source", ""),
                url=r.get("product_link") or r.get("link") or query_url,
                used=any(w in cond for w in USED_WORDS),
                retrieved_at=retrieved_at,
                query_url=query_url,
            )
        )
    return out
