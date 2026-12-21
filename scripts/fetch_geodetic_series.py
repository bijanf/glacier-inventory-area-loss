"""Fetch the per-glacier series of cumulative elevation change of the geodetic product and reduce them to half-year values.

The archive of the product (https://doi.org/10.6096/13) prepares one file per
first-order region on request (Alaska with Western Canada, and the three
regions of High Mountain Asia, come as joint files). Each file holds, for every
glacier, the cumulative elevation change at monthly steps from January 2000.
The script requests a region, waits until the file is ready, downloads it,
checks its length, and writes the elevation change of every glacier at the
first of January and the first of July of each year (halfyear_dh_NN.csv).

Usage:  python fetch_geodetic_series.py OUT_DIR REGION [REGION ...]     (regions as two digits, for example 08)
"""

from __future__ import annotations

import io
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SERVICE = "https://api.sedoo.fr/sedoo-glaciers-rest/data/v1_0"
UA = {"User-Agent": "python-urllib"}
GRID = np.arange(2000.0, 2020.01, 0.5)  # decimal years: January and July of every year


def get(url, timeout=1800):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def fetch(reg: str, out: Path) -> Path:
    tar = out / f"time_series_{reg}.tar"
    if tar.exists() and tar.stat().st_size > 1e5:
        return tar
    rid = get(f"{SERVICE}/prepareglaciertimeserie/{reg}", 300).decode().strip()
    for _ in range(360):
        if get(f"{SERVICE}/check?requestid={rid}", 120).decode().strip() == "DONE":
            break
        time.sleep(10)
    else:
        raise RuntimeError(f"region {reg}: not ready")
    tmp = tar.with_suffix(".part")
    with (
        urllib.request.urlopen(urllib.request.Request(f"{SERVICE}/download/{rid}", headers=UA), timeout=120) as r,
        open(tmp, "wb") as f,
    ):  # a read that stalls for 120 s fails
        expected = int(r.headers.get("content-length") or 0)
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    if expected and tmp.stat().st_size != expected:
        size = tmp.stat().st_size
        tmp.unlink()
        raise RuntimeError(f"region {reg}: transfer ended at {size} of {expected} bytes")
    tmp.rename(tar)
    return tar


def reduce(tar: Path, out: Path, reg: str) -> int:
    dst = out / f"halfyear_dh_{reg}.csv"
    if dst.exists():
        return -1
    with tarfile.open(tar) as t:
        members = [m for m in t.getmembers() if m.isfile()]
        frames = []
        for m in members:
            raw = t.extractfile(m).read()
            if m.name.endswith(".zip"):
                z = zipfile.ZipFile(io.BytesIO(raw))
                srcs = [(n, z.open(n)) for n in z.namelist() if n.endswith(".csv")]
            elif m.name.endswith(".csv"):
                srcs = [(m.name, io.BytesIO(raw))]
            else:
                continue
            for name, fh in srcs:
                if "cumul" not in name:
                    continue
                for chunk in pd.read_csv(
                    fh, usecols=["rgiid", "time", "area", "dh", "err_dh", "perc_area_meas"], chunksize=2_000_000
                ):
                    frames.append(chunk)
    d = pd.concat(frames, ignore_index=True)
    tt = pd.to_datetime(d["time"])
    d["t"] = tt.dt.year + (tt.dt.dayofyear - 1) / 365.25
    rows = []
    for rid, g in d.groupby("rgiid", sort=False):
        g = g.sort_values("t")
        dh = np.interp(GRID, g["t"].to_numpy(), g["dh"].to_numpy())
        er = np.interp(GRID, g["t"].to_numpy(), g["err_dh"].to_numpy())
        rows.append([rid, g["area"].iloc[0], g["perc_area_meas"].iloc[0], *np.round(dh, 4), *np.round(er, 4)])
    cols = ["rgiid", "area", "perc_area_meas"] + [f"dh_{y:.1f}" for y in GRID] + [f"err_{y:.1f}" for y in GRID]
    pd.DataFrame(rows, columns=cols).to_csv(dst, index=False)
    return len(rows)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for reg in sys.argv[2:]:
        t0 = time.time()
        for attempt in range(4):
            try:
                tar = fetch(reg, out)
                n = reduce(tar, out, reg)
                print(
                    f"region {reg}: {tar.stat().st_size / 1e6:.0f} MB, {n} glaciers reduced, {time.time() - t0:.0f} s",
                    flush=True,
                )
                break
            except (
                Exception
            ) as e:  # a stalled or broken transfer is requested again; after four attempts go on with the next region
                print(f"region {reg}: attempt {attempt + 1} failed, {type(e).__name__}: {str(e)[:120]}", flush=True)
                for f in list(out.glob(f"time_series_{reg}.part")) + list(out.glob(f"time_series_{reg}.tar")):
                    f.unlink()
                time.sleep(20)
        time.sleep(3)
