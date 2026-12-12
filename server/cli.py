from __future__ import annotations

import argparse
import json

from . import config
from .pipeline import render_report, run_all
from .store import SweepStore


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m server.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the post-sweep pipeline on a saved sweep")
    r.add_argument("sweep_id")
    r.add_argument("--second-country", default="GB")
    sub.add_parser("report").add_argument("sweep_id")
    d = sub.add_parser("demo", help="offline run on a synthetic room, no API keys needed")
    d.add_argument("--sweep-id", default="synthetic-demo")
    a = ap.parse_args()

    if a.cmd == "run":
        from .sources.vision import GeminiVision

        print(json.dumps(run_all(SweepStore(a.sweep_id), GeminiVision(), a.second_country, print), indent=2))
    elif a.cmd == "report":
        render_report(SweepStore(a.sweep_id))
        print(config.SWEEPS_DIR / a.sweep_id / "report.html")
    elif a.cmd == "demo":
        import pytest

        from tests import synthetic

        mp = pytest.MonkeyPatch()
        synthetic.fake_sources(mp)
        mp.setattr(config, "CACHE_DIR", config.ROOT / ".cache" / "demo")
        store = SweepStore(a.sweep_id)
        vision, _, _ = synthetic.build_sweep(store)
        print(json.dumps(run_all(store, vision, "GB"), indent=2))
        print(store.dir / "report.html")


if __name__ == "__main__":
    main()
