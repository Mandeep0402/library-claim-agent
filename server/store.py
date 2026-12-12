from __future__ import annotations

import json
from pathlib import Path

from . import config
from .schema import FrameMeta


class SweepStore:
    def __init__(self, sweep_id: str, root: Path | None = None) -> None:
        self.id = sweep_id
        self.dir = (root or config.SWEEPS_DIR) / sweep_id
        for sub in ("frames", "detections", "crops"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)

    def read(self, name: str, default=None):
        p = self.dir / name
        return json.loads(p.read_text()) if p.exists() else default

    def write(self, name: str, data) -> None:
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, default=str))
        tmp.replace(p)

    def save_frame(self, meta: FrameMeta, jpeg: bytes) -> str:
        (self.dir / "frames" / f"{meta.t_ms}.jpg").write_bytes(jpeg)
        (self.dir / "frames" / f"{meta.t_ms}.json").write_text(meta.model_dump_json())
        return f"frames/{meta.t_ms}.jpg"

    def frame_times(self) -> list[int]:
        return sorted(int(p.stem) for p in (self.dir / "frames").glob("*.json"))

    def frame_meta(self, t_ms: int) -> FrameMeta:
        return FrameMeta.model_validate_json((self.dir / "frames" / f"{t_ms}.json").read_text())

    def frame_jpeg(self, t_ms: int) -> bytes:
        return (self.dir / "frames" / f"{t_ms}.jpg").read_bytes()

    def detection(self, t_ms: int):
        return self.read(f"detections/{t_ms}.json")

    def all_detections(self) -> list[dict]:
        out = []
        for p in sorted((self.dir / "detections").glob("*.json"), key=lambda p: int(p.stem)):
            out.append(json.loads(p.read_text()))
        return out

    def corrections(self) -> list[dict]:
        return self.read("corrections.json", [])

    def add_correction(self, c: dict) -> None:
        cs = self.corrections()
        cs.append(c)
        self.write("corrections.json", cs)
