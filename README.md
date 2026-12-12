# Library contents claim agent (prototype)

Backend for an agent that inventories a home library from one camera sweep and produces a priced contents claim packet (`claim_packet.json` + `report.html`).

## Status

This is a prototype of the processing pipeline, not the full submission.

Done:
- Pipeline stages: spine detection and merging across frames, metric spine measurement, spine reading, catalogue matching, pricing with sources, non-book items, room area, claim packet, review queue, HTML report.
- API the capture client would call (frame upload, voice corrections, end of sweep, live inventory over WebSocket).
- Eval script that scores a packet against ground truth CSVs for every pass bar.
- Tests on a synthetic room (simulated camera, fake vision, catalogue and price sources). Runs with no API keys.

Not done:
- Live voice agent and capture client. The plan was a phone page or app using Gemini Live that streams frames and camera pose to this backend.
- Run against the real Gemini and SerpAPI services. The clients are written but untested with live keys.
- Real sweep, ground truth, demo video and failure log.

So no accuracy numbers are claimed here. The synthetic results below only show that the logic is consistent.

## Run it

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run python -m server.cli demo
```

`demo` builds a 4 x 3 m synthetic room with two shelving units (178 books, some flat and stacked, some unreadable), runs the full pipeline and writes `sweeps/synthetic-demo/report.html`.

Synthetic run: book count 178/178, spine height error under 1 cm, unreadable spines left blank, floor 12.0 m² (true 12.0), wall 37.8 m² (true 37.8), shelved wall area 9% low because shelf bottoms are cut off in the simulated frames.

With keys in `.env` (see `.env.example`):

```bash
uv run uvicorn server.app:app --host 0.0.0.0 --port 8000
uv run python -m server.cli run <sweep_id>
uv run python eval/score.py sweeps/<sweep_id>/claim_packet.json --gt ground_truth
```

## Layout

| Stage | File | Output |
|---|---|---|
| Per-frame detection (during sweep) | `server/stages/detect.py` | `detections/<t>.json` |
| Spine merge, measure, shelves | `server/stages/books_detect.py` | `books_detect.json`, `crops/` |
| Spine reading + catalogue match | `server/stages/books_identify.py` | `books_identify.json` |
| Voice corrections | `server/stages/corrections.py` | `corrections_applied.json` |
| Book prices | `server/stages/books_price.py` | `books_price.json`, `books_price_GB.json` |
| Other contents | `server/stages/items.py` | `items.json`, `items_price.json` |
| Room geometry | `server/stages/room.py` | `room.json` |
| Packet + report | `server/packet.py`, `server/pipeline.py` | `claim_packet.json`, `report.html` |

Each stage reads and writes files in `sweeps/<id>/`, so any stage can be re-run on its own. See `docs/architecture.md` for how scale, identification and pricing work.

## API

| Method | Path | Body |
|---|---|---|
| POST | `/sweeps` | `{"country": "IN", "device": "..."}` |
| POST | `/sweeps/{id}/frames` | multipart: `image` (JPEG), `meta` (JSON below) |
| POST | `/sweeps/{id}/corrections` | `{"t_ms": 51200, "kind": "first_edition", "text": "..."}` |
| POST | `/sweeps/{id}/end` | `{"duration_s": 150, "second_country": "GB"}` |
| GET | `/sweeps/{id}/summary`, `/packet`, `/report`, `/status` | |
| WS | `/sweeps/{id}/ws` | server pushes `inventory`, `status`, `done` |

Correction kinds: `exclude_shelf`, `first_edition`, `signed`, `rare`, `is_print`, `is_original`, `exclude_item`.

Frame meta (camera pose and planes from phone AR tracking, e.g. ARKit):

```json
{
  "t_ms": 51200, "width": 1920, "height": 1440,
  "intrinsics": [1400, 1400, 960, 720],
  "camera_transform": [[1,0,0,0],[0,1,0,1.2],[0,0,1,0],[0,0,0,1]],
  "planes": [{"id": "p1", "classification": "wall", "alignment": "vertical",
              "center": [0, 1.35, -1.5], "normal": [0, 0, 1], "boundary": [[-2, 0, -1.5], [2, 0, -1.5], [2, 2.7, -1.5], [-2, 2.7, -1.5]]}],
  "tracking": "normal", "blur_score": 140.2
}
```

## Ground truth format

CSV files in `ground_truth/`: `books.csv` (every book, `legible` y/n), `spines.csv` (matched by title or `shelf,position`), `prices.csv`, `items.csv` (`category` can list alternatives with `|`), `room.csv` (`key,value`). Shelf names follow the packet: unit letter in sweep order, row 1 at the top, position from the left.

## Models and services

Gemini 2.5 Flash (detection), Gemini 2.5 Pro (spine reading), Open Library, Google Books, SerpAPI Google Shopping, Frankfurter (ECB rates). Gemini Live was the plan for the voice agent.
