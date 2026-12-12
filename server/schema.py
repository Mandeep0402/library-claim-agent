from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Plane(BaseModel):

    id: str
    classification: str = "none"
    alignment: Literal["horizontal", "vertical"]
    center: list[float]
    normal: list[float]
    boundary: list[list[float]] = Field(default_factory=list)


class FrameMeta(BaseModel):

    t_ms: int
    width: int
    height: int
    intrinsics: list[float]
    camera_transform: list[list[float]]
    planes: list[Plane] = Field(default_factory=list)
    tracking: str = "normal"
    blur_score: Optional[float] = None


class Sweep(BaseModel):
    id: str
    captured_at: str
    device: str = ""
    duration_s: float = 0
    country: str
    currency: str


class Room(BaseModel):
    length_m: Optional[float] = None
    width_m: Optional[float] = None
    height_m: Optional[float] = None
    floor_area_m2: Optional[float] = None
    wall_area_m2: Optional[float] = None
    shelved_wall_area_m2: Optional[float] = None
    scale_method: str = ""
    confidence: float = 0
    floor_area_ft2: Optional[float] = None
    wall_area_ft2: Optional[float] = None
    shelved_wall_area_ft2: Optional[float] = None
    shape: str = ""
    notes: list[str] = Field(default_factory=list)


class Price(BaseModel):
    amount: Optional[float] = None
    source: str = ""
    url: str = ""
    retrieved_at: str = ""
    converted: bool = False
    currency: str = ""
    original_amount: Optional[float] = None
    original_currency: str = ""
    fx_rate: Optional[float] = None
    fx_source: str = ""
    listings_used: int = 0


class UsedPrice(Price):
    condition_assumed: str = ""


class Book(BaseModel):
    id: str
    shelf: str = ""
    position: int = 0
    frame_ref: str = ""
    status: Literal["identified", "unidentified", "needs_appraisal"] = "unidentified"
    title: str = ""
    author: str = ""
    edition: str = ""
    isbn: str = ""
    spine_height_cm: Optional[float] = None
    spine_thickness_cm: Optional[float] = None
    id_confidence: float = 0
    replacement_cost: Price = Field(default_factory=Price)
    used_value: UsedPrice = Field(default_factory=UsedPrice)
    spine_text: str = ""
    publisher: str = ""
    orientation: str = ""
    match_source: str = ""
    match_url: str = ""
    appraisal_reasons: list[str] = Field(default_factory=list)
    frame_refs: list[str] = Field(default_factory=list)


class Dimensions(BaseModel):
    w: Optional[float] = None
    h: Optional[float] = None
    d: Optional[float] = None


class ItemPrice(BaseModel):
    low: Optional[float] = None
    high: Optional[float] = None
    source: str = ""
    url: str = ""
    retrieved_at: str = ""
    currency: str = ""
    converted: bool = False
    listings_used: int = 0


class Item(BaseModel):
    id: str
    category: str
    description: str = ""
    brand_model: str = ""
    frame_ref: str = ""
    dimensions_cm: Dimensions = Field(default_factory=Dimensions)
    status: Literal["priced", "range", "needs_appraisal", "unpriced"] = "unpriced"
    replacement_cost: ItemPrice = Field(default_factory=ItemPrice)
    confidence: float = 0
    material: str = ""
    frame_refs: list[str] = Field(default_factory=list)


class Totals(BaseModel):
    book_count: int = 0
    books_identified: int = 0
    books_unidentified: int = 0
    shelf_run_m: float = 0
    books_replacement_cost: float = 0
    books_used_value: float = 0
    items_replacement_cost_low: float = 0
    items_replacement_cost_high: float = 0
    excluded_from_totals: int = 0
    books_needs_appraisal: int = 0
    items_needs_appraisal: int = 0


class ReviewLine(BaseModel):
    ref_id: str
    reason: str


class ClaimPacket(BaseModel):
    sweep: Sweep
    room: Room
    books: list[Book]
    items: list[Item]
    totals: Totals
    review_queue: list[ReviewLine]
    stage_timings_s: dict[str, float] = Field(default_factory=dict)
    cost_estimate_usd: dict[str, float] = Field(default_factory=dict)
    corrections: list[dict] = Field(default_factory=list)
