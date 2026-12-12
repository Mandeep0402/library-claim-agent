from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import httpx

from .. import config

_client = httpx.Client(timeout=20, headers={"User-Agent": "library-claim-agent/0.1"}, follow_redirects=True)
CALLS: dict[str, int] = {}


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def get_json(url: str, params: dict | None = None, label: str = "http", redact: tuple[str, ...] = ("api_key", "key")) -> tuple[dict, str, str]:
    params = {k: v for k, v in (params or {}).items() if v not in (None, "")}
    public = {k: v for k, v in params.items() if k not in redact}
    public_url = str(httpx.URL(url, params=public))
    key = hashlib.sha256(public_url.encode()).hexdigest()[:24]
    path = config.CACHE_DIR / f"{label}-{key}.json"
    if path.exists():
        rec = json.loads(path.read_text())
        return rec["data"], rec["retrieved_at"], public_url
    r = _client.get(url, params=params)
    r.raise_for_status()
    data = r.json()
    CALLS[label] = CALLS.get(label, 0) + 1
    rec = {"url": public_url, "retrieved_at": now_iso(), "data": data}
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))
    return data, rec["retrieved_at"], public_url
