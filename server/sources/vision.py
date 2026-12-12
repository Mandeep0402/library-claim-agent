from __future__ import annotations

import json
import time
from typing import Protocol

from .. import config

ITEM_CATEGORIES = [
    "shelving", "seating", "table", "desk", "lamp", "electronics", "appliance",
    "art", "portrait", "framed_print", "rug", "curtains", "decor", "plant", "storage", "other",
]

DETECT_PROMPT = f"""You are inventorying a home library for an insurance claim.
Return JSON with two lists for THIS image:
"spines": every book spine visible, including books lying flat or stacked. One entry per book.
  Each: {{"box_2d": [ymin, xmin, ymax, xmax] normalised 0-1000, "orientation": "upright"|"flat", "partial": true if cut off by the image edge or hidden}}
"items": every object that is NOT a book (shelving units, furniture, lamps, appliances, art, rugs, electronics, decor).
  Each: {{"box_2d": [...], "category": one of {ITEM_CATEGORIES}, "description": short visual description,
          "material": visible material or "", "brand_model": brand/model ONLY if text or a logo is legible in the image, else ""}}
Do not include walls, floor, ceiling, doors or windows. Do not guess brands. Return only JSON."""

READ_PROMPT = """These images are the SAME book spine shown in two rotations.
Copy the text that is actually printed and legible on the spine. Do not use your knowledge of books
to fill in or correct words you cannot see. If nothing is legible, set "readable" to false.
Return JSON: {"readable": bool, "visible_text": all legible text verbatim,
"title_text": text that appears to be the title or "", "author_text": "", "publisher_text": "",
"looks_antiquarian": true only if the binding visibly looks old/leather/gilt/rare, "signed_or_limited_text": true only if words like signed/limited/first edition are printed}"""


class Vision(Protocol):
    def detect(self, jpeg: bytes) -> dict: ...
    def read_spine(self, crops: list[bytes]) -> dict: ...


class GeminiVision:
    def __init__(self) -> None:
        from google import genai

        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set")
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def _call(self, model: str, prompt: str, images: list[bytes]) -> dict:
        from google.genai import types

        parts = [types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in images] + [prompt]
        cfg = types.GenerateContentConfig(response_mime_type="application/json", temperature=0)
        for attempt in range(3):
            try:
                resp = self.client.models.generate_content(model=model, contents=parts, config=cfg)
                um = resp.usage_metadata
                self.usage["calls"] += 1
                self.usage["input_tokens"] += (um.prompt_token_count or 0) if um else 0
                self.usage["output_tokens"] += (um.candidates_token_count or 0) if um else 0
                return json.loads(resp.text)
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return {}

    def detect(self, jpeg: bytes) -> dict:
        out = self._call(config.GEMINI_VISION_MODEL, DETECT_PROMPT, [jpeg])
        return {"spines": out.get("spines", []) or [], "items": out.get("items", []) or []}

    def read_spine(self, crops: list[bytes]) -> dict:
        return self._call(config.GEMINI_READ_MODEL, READ_PROMPT, crops)


def box_to_px(box_2d: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    ymin, xmin, ymax, xmax = box_2d
    return xmin / 1000 * width, ymin / 1000 * height, xmax / 1000 * width, ymax / 1000 * height
