# catf-pulp-paper-data
Extract biogenic and capturable CO2 data from CATF pulp &amp; paper map
import asyncio
import json
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from playwright.async_api import async_playwright

URL = "https://www.catf.us/decarbonization-opportunities-us-pulp-paper/"

# Heuristics to identify the "right" dataset response among many XHR calls
KEYWORDS = [
    "feature", "features", "geojson", "arcgis", "FeatureServer", "MapServer",
    "facility", "mill", "plant", "company", "biogenic", "capturable", "emissions", "co2"
]

# Candidate field name patterns we’ll try across datasets
FIELD_CANDIDATES = {
    "company": [r"company", r"owner", r"parent", r"operator"],
    "plant": [r"facility", r"plant", r"mill", r"site", r"name"],
    "state": [r"state", r"st"],
    "city": [r"city", r"town", r"municipality"],
    "lat": [r"lat", r"latitude", r"y"],
    "lon": [r"lon", r"lng", r"long", r"longitude", r"x"],
    "total_co2": [r"total.*co2", r"co2.*total", r"total.*emissions", r"emissions.*total"],
    "biogenic_co2": [r"biogenic.*co2", r"co2.*biogenic", r"biogenic.*emissions"],
    "biogenic_share": [r"biogenic.*share", r"biogenic.*percent", r"percent.*biogenic", r"share.*biogenic"],
    "capturable_co2": [r"capturable.*co2", r"co2.*capturable", r"capturable.*emissions", r"capture.*potential"],
}

def _norm_key(k: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", k.lower())

def _find_field(attrs: Dict[str, Any], patterns: List[str]) -> Optional[str]:
    """Find the first key in attrs matching any regex pattern (normalized)."""
    keys = list(attrs.keys())
    norm_map = {_norm_key(k): k for k in keys}
    for pat in patterns:
        rx = re.compile(pat.replace(" ", ""), re.IGNORECASE)
        for nk, orig in norm_map.items():
            if rx.search(nk):
                return orig
    return None

def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return float(v)
        s = str(v).strip().replace(",", "")
        if s == "":
            return None
        return float(s)
    except Exception:
        return None

def _extract_features(obj: Any) -> Optional[List[Dict[str, Any]]]:
    """
    Try to interpret obj as GeoJSON/ArcGIS features:
      - GeoJSON: { "features": [ { "properties": ..., "geometry": ... }, ... ] }
      - ArcGIS:  { "features": [ { "attributes": ..., "geometry": ... }, ... ] }
    """
    if not isinstance(obj, dict):
        return None
    feats = obj.get("features")
    if isinstance(feats, list) and len(feats) > 0 and isinstance(feats[0], dict):
        return feats
    return None

def _score_candidate(obj: Any, raw_text: str) -> int:
    """
    Score a response candidate by presence of keywords and expected structure.
    Higher score => more likely the facility dataset.
    """
    score = 0
    text = raw_text.lower()
    for kw in KEYWORDS:
        if kw.lower() in text:
            score += 1

    feats = _extract_features(obj)
    if feats:
        score += 20
        # bonus if attributes/properties mention biogenic/capturable
        sample = feats[0]
        attrs = sample.get("attributes") or sample.get("properties") or {}
        if isinstance(attrs, dict):
            joined = " ".join([_norm_key(k) for k in attrs.keys()])
            if "biogenic" in joined:
                score += 10
            if "captur" in joined:
                score += 10
            if "co2" in joined or "emission" in joined:
                score += 5
    return score

def _get_lat_lon(feature: Dict[str, Any], attrs: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    # Many GIS APIs provide geometry like {"x": lon, "y": lat} or GeoJSON coords [lon, lat]
    geom = feature.get("geometry")
    lat = lon = None

    if isinstance(geom, dict):
        # ArcGIS style
        lon = _safe_float(geom.get("x"))
        lat = _safe_float(geom.get("y"))
        if lat is not None and lon is not None:
            return lat, lon

        # Some provide "coordinates" in geometry dict
        coords = geom.get("coordinates")
        if isinstance(coords, (list, tuple)) and len(coords) >= 2:
            lon = _safe_float(coords[0])
            lat = _safe_float(coords[1])
            if lat is not None and lon is not None:
                return lat, lon

    # GeoJSON style: feature["geometry"]["coordinates"] often
    if isinstance(geom, dict) and isinstance(geom.get("coordinates"), (list, tuple)):
        coords = geom["coordinates"]
        if len(coords) >= 2:
            lon = _safe_float(coords[0])
            lat = _safe_float(coords[1])
            if lat is not None and lon is not None:
                return lat, lon

    # Fallback to attrs if present
    lat_key = _find_field(attrs, FIELD_CANDIDATES["lat"])
    lon_key = _find_field(attrs, FIELD_CANDIDATES["lon"])
    if lat_key and lon_key:
        lat = _safe_float(attrs.get(lat_key))
        lon = _safe_float(attrs.get(lon_key))
    return lat, lon

def _extract_rows_from_features(features: List[Dict[str, Any]]) -> pd.DataFrame:
    # Inspect first feature to map field names
    sample = features[0]
    sample_attrs = sample.get("attributes") or sample.get("properties") or {}
    if not isinstance(sample_attrs, dict):
        raise ValueError("Features found but no attributes/properties dict detected.")

    field_map = {}
    for out_field, patterns in FIELD_CANDIDATES.items():
        field_map[out_field] = _find_field(sample_attrs, patterns)

    rows: List[Dict[str, Any]] = []

    for f in features:
        attrs = f.get("attributes") or f.get("properties") or {}
        if not isinstance(attrs, dict):
            continue

        lat, lon = _get_lat_lon(f, attrs)

        # Pull values
        company = attrs.get(field_map["company"]) if field_map["company"] else None
        plant = attrs.get(field_map["plant"]) if field_map["plant"] else None
        state = attrs.get(field_map["state"]) if field_map["state"] else None
        city = attrs.get(field_map["city"]) if field_map["city"] else None

        total = _safe_float(attrs.get(field_map["total_co2"])) if field_map["total_co2"] else None
        bio = _safe_float(attrs.get(field_map["biogenic_co2"])) if field_map["biogenic_co2"] else None
        bio_share = _safe_float(attrs.get(field_map["biogenic_share"])) if field_map["biogenic_share"] else None
        cap = _safe_float(attrs.get(field_map["capturable_co2"])) if field_map["capturable_co2"] else None

        # If biogenic CO2 not directly provided but share + total exists:
        if bio is None and total is not None and bio_share is not None:
            # share might be 0-1 or 0-100
            if bio_share > 1.0:
                bio = total * (bio_share / 100.0)
            else:
                bio = total * bio_share

        # If "capturable" not provided, some datasets treat total as capturable.
        # We keep it blank unless obvious.
        rows.append({
            "company": company,
            "plant": plant,
            "city": city,
            "state": state,
            "latitude": lat,
            "longitude": lon,
            "total_co2_tpy": total,
            "biogenic_co2_tpy": bio,
            "biogenic_share": bio_share,
            "capturable_co2_tpy": cap,
        })

    df = pd.DataFrame(rows)
    # Basic cleanup
    df = df.dropna(subset=["plant"], how="all")
    return df

async def main() -> None:
    responses: List[Tuple[str, str]] = []  # (url, text)

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()

        async def handle_response(resp):
            try:
                ct = (resp.headers.get("content-type") or "").lower()
                # Prefer JSON-ish responses
                if "application/json" in ct or "geo+json" in ct or "text/plain" in ct or "application/octet-stream" in ct:
                    txt = await resp.text()
                    # Only keep moderately sized payloads to avoid memory blowups
                    if 2000 < len(txt) < 50_000_000:
                        # Keep only if it "looks like" it may contain features or CO2 data
                        low = txt.lower()
                        if any(k.lower() in low for k in ["features", "feature", "geojson", "co2", "emission", "biogenic", "captur", "facility", "mill", "plant"]):
                            responses.append((resp.url, txt))
            except Exception:
                pass

        page.on("response", handle_response)

        await page.goto(URL, wait_until="domcontentloaded")
        # Give the app time to load the map data
        await page.wait_for_timeout(12000)

        # Try to trigger additional data fetches by interacting (harmless)
        try:
            await page.mouse.wheel(0, 800)
            await page.wait_for_timeout(3000)
        except Exception:
            pass

        await browser.close()

    # Parse candidates, pick best-scoring feature dataset
    best = None
    best_score = -1
    best_url = None

    for url, txt in responses:
        try:
            obj = json.loads(txt)
        except Exception:
            continue
        score = _score_candidate(obj, txt)
        feats = _extract_features(obj)
        if feats and score > best_score:
            best = obj
            best_score = score
            best_url = url

    if not best:
        raise RuntimeError(
            "Could not find a JSON/GeoJSON dataset in network responses. "
            "The site may have changed or blocked automated browsing. "
            "Tip: run headful (headless=False) and increase wait time."
        )

    feats = _extract_features(best)
    if not feats:
        raise RuntimeError("Best candidate did not include a 'features' list.")

    df = _extract_rows_from_features(feats)

    # Save outputs
    out_csv = "catf_pulp_paper_facilities.csv"
    df.to_csv(out_csv, index=False)

    print(f"✅ Extracted {len(df):,} rows")
    print(f"✅ Saved: {out_csv}")
    print(f"✅ Source endpoint (auto-detected): {best_url}")

if __name__ == "__main__":
    asyncio.run(main())
# CATF Pulp & Paper Map Data Extractor

This script extracts facility-level data (location, plant, biogenic CO2, capturable CO2 where available)
from CATF's U.S. pulp & paper decarbonization opportunities interactive map.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate   # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
python -m playwright install chromium
python scrape_catf_pulp_paper.py

---

## Notes (important)
- The script **does not hardcode** a CATF data URL. It **listens to network responses** and automatically selects the response that looks like the facility dataset.
- If CATF changes the map implementation, you may need to:
  - Increase wait time (`wait_for_timeout`)
  - Run with `headless=False` for debugging
  - Or adjust keyword/field detection patterns

---

If you want, paste one row of your downloaded CSV (or just the column headers) and I can adjust the script so it **specifically outputs exactly**: `Company, Plant, State, Lat, Lon, Biogenic_CO2, Capturable_CO2` (and compute “capturable” if CATF only supplies totals + shares).
::contentReference[oaicite:0]{index=0}
