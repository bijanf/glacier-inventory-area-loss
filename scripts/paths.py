"""Root folders of the analysis.

GLACIER_WORK holds data_external/ (downloaded inputs) and evidence/ (tables written by the
scripts); it defaults to the repository root. GLACIER_HUGONNET holds the per-glacier rates
and the RGI 6.2 attribute table of the geodetic product; it defaults to
GLACIER_WORK/data_external/hugonnet.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("GLACIER_WORK", REPO))
HUGONNET = Path(os.environ.get("GLACIER_HUGONNET", WORK / "data_external" / "hugonnet"))
PAIRS = REPO / "pairs"
