# Architecture

```
phone (camera + mic + AR tracking)
  |  frames + pose + planes          voice <-> Gemini Live (not built)
  v
FastAPI  /sweeps/{id}/frames  ---->  detect.py (per new frame, Gemini Flash)
  |                                    boxes projected onto AR planes -> metres
  |  live inventory over WebSocket <-- quick merge of detections so far
  |
  |  /end
  v
  books_detect ----> books_identify ----+
  items.detect --------------------------+--> corrections --> books_price  --+
                                                         --> items.price  --+--> packet.py --> claim_packet.json
                                                         --> room         --+                  report.html
```

## Which model does what

| Task | Done by |
|---|---|
| Find spines and objects in a frame | Gemini 2.5 Flash, boxes + category only |
| Read a spine | Gemini 2.5 Pro, copies visible text only, can answer "not readable" |
| Decide which book it is | Code: fuzzy match against Open Library and Google Books |
| Sizes, positions, room area | Code: geometry on AR pose and planes |
| Prices | Code: retailer listings from SerpAPI, ECB rates for conversion |
| Totals, review queue | Code |

No model output is ever used as a price, a size or a total.

## Metric scale

The phone's AR tracking (ARKit on iPhone) gives camera pose and detected planes in metres. Each spine box is cast onto the shelf-front plane it sits on, which gives height and thickness in cm. Boxes from steep viewing angles are inflated by perspective, so sizes come from the most head-on views only. The same projection gives each book a 3D position, which is how the same book seen in several frames is counted once.

Room: wall planes are merged and intersected into a floor outline. Floor area is the outline's area. Wall area is perimeter times ceiling height (openings not subtracted). Shelved wall area is the sum of shelving unit fronts. If the ceiling or a wall is never seen, the value is left blank or fitted with lower confidence and sent to the review queue.

Without AR tracking, a printed A4 sheet on each shelf would be the fallback scale reference.

## Identification

`id_confidence` is the catalogue match score between the spine text and the record, not the model's own confidence. Titles of one or two words without a readable author are capped below the threshold (0.85), because they are too easy to match wrongly. Below the threshold the book stays unidentified, with its size, crop and the raw text kept.

## Prices

- Replacement cost: median of new listings for that title in the claim country; the listing closest to the median is the cited source.
- Used value: same, over used listings.
- No local listing: US listings converted at the ECB rate, marked `converted`.
- No listing at all: blank, excluded from totals, sent to review.
- Not priced, sent to appraisal: any listing above the threshold (INR 5,000 / GBP 50), spine text saying signed or limited, an old or antiquarian look, or the policyholder saying so. Art is not priced unless the policyholder says it is a print.
- Every response is cached with its retrieval time, so each price can be traced to a URL and date.

Locale is a setting (`country` on the sweep); the same books can be priced for a second country (`books_price_GB.json`).
