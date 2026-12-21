"""Download the outline polygons of given submissions from the Earth Engine copy of the glacier database.

The polygons are written unsimplified, one GeoJSON file per submission, with the
attributes that the overlay needs. Outlines of glacier boundaries and of
internal rock are kept; other line types are left out.

Usage:  python fetch_glims_polygons.py OUT_DIR SUBMISSION_ID [SUBMISSION_ID ...]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import ee

ASSET = "GLIMS/20230607"
KEEP = ["anlys_id", "glac_id", "subm_id", "rc_id", "line_type", "src_date", "db_area", "area", "glac_name"]
LINE_TYPES = ["glac_bound", "intrnl_rock"]
PAGE = 2000


def fetch(subm_id: int, out_dir: Path) -> int:
    fc = (
        ee.FeatureCollection(ASSET)
        .filter(ee.Filter.eq("subm_id", subm_id))
        .filter(ee.Filter.inList("line_type", LINE_TYPES))
        .select(KEEP)
    )
    n = fc.size().getInfo()
    feats: list[dict] = []
    token = None
    while True:
        for attempt in range(5):
            try:
                page = ee.data.computeFeatures({"expression": fc, "pageSize": PAGE, "pageToken": token})
                break
            except ee.EEException as err:  # transient errors of the service
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
                print("retry", subm_id, err, flush=True)
        feats.extend(page["features"])
        token = page.get("nextPageToken")
        if not token:
            break
    assert len(feats) == n, (subm_id, len(feats), n)
    out = out_dir / f"glims_subm_{subm_id}.geojson"
    out.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return n


def main(out_dir: Path, ids: list[int]) -> None:
    ee.Initialize(opt_url="https://earthengine-highvolume.googleapis.com")
    out_dir.mkdir(parents=True, exist_ok=True)
    for sid in ids:
        if (out_dir / f"glims_subm_{sid}.geojson").exists():
            print(sid, "present", flush=True)
            continue
        print(sid, fetch(sid, out_dir), "polygons", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), [int(v) for v in sys.argv[2:]])
