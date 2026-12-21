# glacier-inventory-area-loss

[![CI](https://github.com/bijanf/glacier-inventory-area-loss/actions/workflows/ci.yml/badge.svg)](https://github.com/bijanf/glacier-inventory-area-loss/actions/workflows/ci.yml)
[![Lint](https://github.com/bijanf/glacier-inventory-area-loss/actions/workflows/lint.yml/badge.svg)](https://github.com/bijanf/glacier-inventory-area-loss/actions/workflows/lint.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://github.com/bijanf/glacier-inventory-area-loss/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)

Code for the study "How far glacier inventories differ, and what ice loss implies for glacier area loss" (Rostami et al.). Dated glacier outlines are overlaid on fixed glacier units; the mapped area change is compared with the area change that the geodetic volume change implies through volume-area scaling, and with the difference between two mappings of the same glaciers.

## Requirements

See `environment.yml`. The download of outlines from the Earth Engine copy of GLIMS needs an Earth Engine account.

## Input data

Inputs are not included. Set `GLACIER_WORK` to the folder that holds the inputs in `data_external/` and receives the tables in `evidence/` (default: this folder). Set `GLACIER_HUGONNET` to the folder with the per-glacier rates of Hugonnet et al. (2021) and the RGI 6.0 attribute table `rgi62_stats.csv` distributed with them (default: `data_external/hugonnet`).

- GLIMS outlines, https://doi.org/10.7265/N5V98602: `scripts/fetch_glims_polygons.py` and `scripts/fetch_glims_polygons_wfs.py`, into `data_external/polygons/glims/`
- Randolph Glacier Inventory 6.0, https://doi.org/10.7265/N5-RGI-60: into `data_external/polygons/rgi62/`
- Elevation change of Hugonnet et al. (2021), https://doi.org/10.6096/13: per-glacier rates into `GLACIER_HUGONNET`; per-glacier series with `scripts/fetch_geodetic_series.py` into `data_external/hugonnet_pergla_series/`; regional rate files into `data_external/hugonnet_regional_series/`
- Regional inventories published outside GLIMS (sources listed in the Supplementary Information of the paper): `scripts/convert_inventory_layout.py`, into `data_external/polygons/glims/`
- Copernicus DEM GLO-30, https://doi.org/10.5270/ESA-c5d3d65, for the example of one massif

## Running

1. Unit tables of all pairs of outlines: `scripts/build_unit_tables.sh` (about two hours on four cores).
2. Second mappings and screens: `scripts/replicate_overlay.py`, `scripts/calibrate_two_team.py`, `scripts/rule_u_kamchatka.py`, `scripts/wchina_screen.py`, `scripts/rule_u_more.py`, `scripts/copy_rule_reference_pairs.py`, `scripts/svalbard_surge.py`.
3. Samples and comparisons, written to `evidence/final/`. Run from the `GLACIER_WORK` folder; when that is not this folder, call each script by its full path:
   - `python scripts/evaluate_frozen_samples.py evidence data_external/hugonnet_pergla_series data_external/hugonnet_regional_series evidence/final/mapping_comparisons.csv evidence/final`
   - `python scripts/make_mapping_comparisons.py`
   - `python scripts/infer_global_area_change.py $GLACIER_HUGONNET evidence/final/samples.csv evidence/final data_external/hugonnet_regional_series`
   - `python scripts/make_paired_comparison.py evidence data_external/hugonnet_pergla_series evidence/final $GLACIER_HUGONNET`

   On a first run, `evaluate_frozen_samples.py` writes `samples.csv` and then needs the table of `make_mapping_comparisons.py`: run it again after that script.
4. Figures: `scripts/make_figure_concept.py`, `scripts/make_figure_massif.py`, `scripts/make_figures_frozen_samples.py` (arguments in the first lines of each script).

## Outputs

The tables of step 3 and the numbers of the massif example (`massif_example.json`, from `make_figure_massif.py`) are in `evidence/final/`. The unit tables of steps 1 and 2 are archived with the data deposit of the paper.

## Tests

Unit tests cover the volume-area scaling and the overlay of outlines on units. They run on each push, together with the style checks.

```bash
pip install numpy pandas geopandas pytest ruff==0.15.8
pytest
ruff check . && ruff format --check .
```

## Licence

MIT, see `LICENSE`.
