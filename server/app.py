from __future__ import annotations

import asyncio
import json
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config
from .pipeline import run_all
from .schema import FrameMeta
from .stages import books_detect, detect
from .store import SweepStore

app = FastAPI(title="Library claim agent")
config.SWEEPS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/files", StaticFiles(directory=config.SWEEPS_DIR), name="files")

_vision = None
_locks: dict[str, threading.Lock] = {}
_sockets: dict[str, set[WebSocket]] = {}
_status: dict[str, dict] = {}


def vision():
    global _vision
    if _vision is None:
        from .sources.vision import GeminiVision

        _vision = GeminiVision()
    return _vision


def set_vision(v) -> None:
    global _vision
    _vision = v


def _store(sweep_id: str) -> SweepStore:
    s = SweepStore(sweep_id)
    if not (s.dir / "sweep.json").exists():
        raise HTTPException(404, "unknown sweep")
    return s


async def _push(sweep_id: str, msg: dict) -> None:
    for ws in list(_sockets.get(sweep_id, ())):
        try:
            await ws.send_text(json.dumps(msg))
        except Exception:
            _sockets[sweep_id].discard(ws)


def live_inventory(store: SweepStore) -> dict:
    dets = store.all_detections()
    spines = [{**s, "t_ms": d["t_ms"], "frame_ref": d["frame_ref"]} for d in dets for s in d["spines"] if s.get("plane")]
    n_books = len(books_detect._cluster(spines)) if spines else 0
    from .stages import items as items_stage

    its = items_stage.detect(store) if dets else []
    last = dets[-1] if dets else None
    return {
        "type": "inventory",
        "books_seen": n_books,
        "items": [{"id": i["id"], "category": i["category"], "description": i["description"]} for i in its],
        "item_counts": dict(Counter(i["category"] for i in its)),
        "frames_processed": len(dets),
        "last_frame_spines": len(last["spines"]) if last else 0,
        "last_frame_unplaced_spines": sum(1 for s in last["spines"] if not s.get("plane")) if last else 0,
    }


class NewSweep(BaseModel):
    country: str = "IN"
    device: str = ""


@app.post("/sweeps")
def create_sweep(body: NewSweep):
    country = body.country.upper()
    if country not in config.COUNTRIES:
        raise HTTPException(400, f"unsupported country, use one of {sorted(config.COUNTRIES)}")
    sid = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    s = SweepStore(sid)
    meta = {"id": sid, "country": country, "currency": config.COUNTRIES[country][0], "device": body.device,
            "captured_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(), "duration_s": 0}
    s.write("sweep.json", meta)
    return meta


@app.post("/sweeps/{sweep_id}/frames")
async def upload_frame(sweep_id: str, meta: str = Form(...), image: UploadFile = File(...)):
    s = _store(sweep_id)
    fm = FrameMeta.model_validate_json(meta)
    ref = s.save_frame(fm, await image.read())
    lock = _locks.setdefault(sweep_id, threading.Lock())
    if not lock.locked() and not _status.get(sweep_id, {}).get("ended"):
        asyncio.create_task(_live_detect(sweep_id, lock))
    return {"frame_ref": ref}


async def _live_detect(sweep_id: str, lock: threading.Lock) -> None:
    if not lock.acquire(blocking=False):
        return
    try:
        s = SweepStore(sweep_id)
        loop = asyncio.get_running_loop()
        new = await loop.run_in_executor(None, detect.detect_pending, s, vision())
        if new:
            inv = await loop.run_in_executor(None, live_inventory, s)
            await _push(sweep_id, inv)
    except Exception as e:
        await _push(sweep_id, {"type": "error", "message": str(e)[:300]})
    finally:
        lock.release()


class Correction(BaseModel):
    t_ms: int
    kind: str
    text: str = ""


@app.post("/sweeps/{sweep_id}/corrections")
def add_correction(sweep_id: str, c: Correction):
    _store(sweep_id).add_correction(c.model_dump())
    return {"ok": True}


class EndSweep(BaseModel):
    duration_s: float
    second_country: str | None = "GB"


def _finish(sweep_id: str, second_country: str | None, loop) -> None:
    s = SweepStore(sweep_id)
    lock = _locks.setdefault(sweep_id, threading.Lock())

    def progress(msg):
        _status[sweep_id] = {"ended": True, "stage": msg}
        asyncio.run_coroutine_threadsafe(_push(sweep_id, {"type": "status", "stage": msg}), loop)

    with lock:
        try:
            res = run_all(s, vision(), second_country, progress)
            _status[sweep_id] = {"ended": True, "stage": "done", **res}
            msg = {"type": "done", **res, "report": f"/files/{sweep_id}/report.html"}
        except Exception as e:
            _status[sweep_id] = {"ended": True, "stage": "failed", "error": str(e)[:500]}
            msg = {"type": "error", "message": str(e)[:300]}
    asyncio.run_coroutine_threadsafe(_push(sweep_id, msg), loop)


@app.post("/sweeps/{sweep_id}/end")
async def end_sweep(sweep_id: str, body: EndSweep):
    s = _store(sweep_id)
    meta = s.read("sweep.json")
    meta["duration_s"] = body.duration_s
    s.write("sweep.json", meta)
    _status[sweep_id] = {"ended": True, "stage": "queued"}
    loop = asyncio.get_running_loop()
    threading.Thread(target=_finish, args=(sweep_id, body.second_country, loop), daemon=True).start()
    return {"ok": True}


@app.get("/sweeps/{sweep_id}/status")
def status(sweep_id: str):
    _store(sweep_id)
    return _status.get(sweep_id, {"ended": False})


@app.get("/sweeps/{sweep_id}/packet")
def packet(sweep_id: str):
    p = _store(sweep_id).read("claim_packet.json")
    if p is None:
        raise HTTPException(404, "packet not ready")
    return p


@app.get("/sweeps/{sweep_id}/summary")
def summary(sweep_id: str):
    p = _store(sweep_id).read("claim_packet.json")
    if p is None:
        raise HTTPException(404, "packet not ready")
    t, r, cur = p["totals"], p["room"], p["sweep"]["currency"]
    parts = [
        f"I found {t['book_count']} books, {t['books_identified']} identified and {t['books_unidentified']} I could not read.",
        f"Replacement cost for the priced books is {cur} {t['books_replacement_cost']:,.0f}, used value {cur} {t['books_used_value']:,.0f}.",
        f"Other contents come to {cur} {t['items_replacement_cost_low']:,.0f} to {t['items_replacement_cost_high']:,.0f}.",
    ]
    if r.get("floor_area_m2"):
        parts.append(f"The floor is about {r['floor_area_m2']} square metres.")
    parts.append(f"{len(p['review_queue'])} lines need a human check.")
    return {"text": " ".join(parts)}


@app.get("/sweeps/{sweep_id}/report", response_class=HTMLResponse)
def report(sweep_id: str):
    p = _store(sweep_id).dir / "report.html"
    if not p.exists():
        raise HTTPException(404, "report not ready")
    return HTMLResponse(p.read_text().replace('href="frames/', f'href="/files/{sweep_id}/frames/').replace('href="crops/', f'href="/files/{sweep_id}/crops/'))


@app.websocket("/sweeps/{sweep_id}/ws")
async def ws(websocket: WebSocket, sweep_id: str):
    await websocket.accept()
    _sockets.setdefault(sweep_id, set()).add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        _sockets[sweep_id].discard(websocket)
