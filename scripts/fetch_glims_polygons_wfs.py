"""Download the outline polygons of given submissions from the public feature service of the glacier database.

The Earth Engine copy of the database used by fetch_glims_polygons.py ends at a
fixed date; later submissions are read here from the feature service of the
database itself. The files have the same layout: one GeoJSON file per
submission with the outlines of glacier boundaries and of internal rock.

Usage:  python fetch_glims_polygons_wfs.py OUT_DIR SUBMISSION_ID [SUBMISSION_ID ...]
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

SERVICE = "https://www.glims.org/geoserver/GLIMS/ows"
LAYER = "GLIMS:GLIMS_Glacier_Outlines"
KEEP = ["anlys_id", "glac_id", "subm_id", "line_type", "src_date", "db_area", "glac_name"]
PAGE = 1000


def request(params: dict) -> dict:
    url = SERVICE + "?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=300
            ) as r:
                return json.loads(r.read())
        except Exception as err:  # transient errors of the service
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))
            print("retry", err, flush=True)
    raise RuntimeError("unreachable")


def fetch(subm_id: int, out_dir: Path) -> int:
    base = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeName": LAYER,
        "outputFormat": "application/json",
        "srsName": "EPSG:4326",
        "sortBy": "anlys_id,line_type",
        "CQL_FILTER": f"subm_id={subm_id} AND line_type IN ('glac_bound','intrnl_rock')",
    }
    feats: list[dict] = []
    total = None
    while total is None or len(feats) < total:
        page = request({**base, "count": PAGE, "startIndex": len(feats)})
        total = page["numberMatched"]
        if not page["features"]:
            break
        for f in page["features"]:
            feats.append(
                {"type": "Feature", "geometry": f["geometry"], "properties": {k: f["properties"].get(k) for k in KEEP}}
            )
    assert len(feats) == total, (subm_id, len(feats), total)
    (out_dir / f"glims_subm_{subm_id}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return len(feats)


def main(out_dir: Path, ids: list[int]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for sid in ids:
        if (out_dir / f"glims_subm_{sid}.geojson").exists():
            print(sid, "present", flush=True)
            continue
        print(sid, fetch(sid, out_dir), "polygons", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), [int(v) for v in sys.argv[2:]])
