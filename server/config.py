from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash")
GEMINI_READ_MODEL = os.getenv("GEMINI_READ_MODEL", "gemini-2.5-pro")
SERPAPI_KEY = os.getenv("SERPAPI_KEY", "")
GOOGLE_BOOKS_API_KEY = os.getenv("GOOGLE_BOOKS_API_KEY", "")

SWEEPS_DIR = Path(os.getenv("SWEEPS_DIR", ROOT / "sweeps"))
CACHE_DIR = Path(os.getenv("CACHE_DIR", ROOT / ".cache"))

ID_THRESHOLD = float(os.getenv("ID_THRESHOLD", "0.85"))
APPRAISAL_THRESHOLD = {"INR": 5000, "GBP": 50, "USD": 60, "EUR": 60}
FALLBACK_APPRAISAL_THRESHOLD_USD = 60

COUNTRIES = {
    "IN": ("INR", "in", "IN"),
    "GB": ("GBP", "uk", "GB"),
    "US": ("USD", "us", "US"),
    "DE": ("EUR", "de", "DE"),
}
FALLBACK_COUNTRY = "US"
