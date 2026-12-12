from __future__ import annotations

from dataclasses import dataclass, field

from .. import config
from .http import get_json


@dataclass
class Candidate:
    title: str
    authors: list[str]
    publishers: list[str] = field(default_factory=list)
    isbns: list[str] = field(default_factory=list)
    year: int | None = None
    source: str = ""
    url: str = ""


def open_library(query: str, limit: int = 5) -> list[Candidate]:
    data, _, _ = get_json(
        "https://openlibrary.org/search.json",
        {"q": query, "limit": limit, "fields": "key,title,author_name,publisher,isbn,first_publish_year"},
        label="openlibrary",
    )
    out = []
    for d in data.get("docs", []):
        out.append(
            Candidate(
                title=d.get("title", ""),
                authors=d.get("author_name", []) or [],
                publishers=(d.get("publisher") or [])[:20],
                isbns=[i for i in (d.get("isbn") or []) if len(i) == 13][:20],
                year=d.get("first_publish_year"),
                source="Open Library",
                url=f"https://openlibrary.org{d.get('key', '')}",
            )
        )
    return out


def google_books(query: str, country: str, limit: int = 5) -> list[Candidate]:
    data, _, _ = get_json(
        "https://www.googleapis.com/books/v1/volumes",
        {"q": query, "maxResults": limit, "country": country, "key": config.GOOGLE_BOOKS_API_KEY, "printType": "books"},
        label="googlebooks",
    )
    out = []
    for item in data.get("items", []) or []:
        v = item.get("volumeInfo", {})
        isbns = [i["identifier"] for i in v.get("industryIdentifiers", []) if i.get("type") == "ISBN_13"]
        year = None
        if (v.get("publishedDate") or "")[:4].isdigit():
            year = int(v["publishedDate"][:4])
        out.append(
            Candidate(
                title=v.get("title", "") + (f": {v['subtitle']}" if v.get("subtitle") else ""),
                authors=v.get("authors", []) or [],
                publishers=[v["publisher"]] if v.get("publisher") else [],
                isbns=isbns,
                year=year,
                source="Google Books",
                url=v.get("infoLink", ""),
            )
        )
    return out
