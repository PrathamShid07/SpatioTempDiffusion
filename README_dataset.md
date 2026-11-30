# SpatioTempDiff Sentinel-2 dataset - reproduce

```bash
cd /Users/ps07/Desktop/GenAi
python3 -m venv .venv-extract
./.venv-extract/bin/pip install pystac-client planetary-computer odc-stac rasterio numpy pyyaml matplotlib pillow xarray dask pyproj scipy pytest
./.venv-extract/bin/python -m pytest -q tests                                                  # unit tests
./.venv-extract/bin/python extract_sentinel2.py discover --root data/planetary_computer          # scene inventory
./.venv-extract/bin/python extract_sentinel2.py extract  --root data/planetary_computer --resume # (pilot: --root data/planetary_computer_pilot --areas study_area_01 --pilot-scenes 8)
./.venv-extract/bin/python build_dataset.py process --root data/planetary_computer              # stacks, masks, previews
./.venv-extract/bin/python build_dataset.py patches --root data/planetary_computer              # targets, splits, manifests
./.venv-extract/bin/python validate_dataset.py --root data/planetary_computer                   # integrity + leakage checks
```
(`discover` needs an empty root; `extract --resume` then continues in it. Config: config/extraction.yaml.)

Encoding: optical_dn.npy is uint16 DN, nodata 0; reflectance = (DN-1000)/10000; model input
x = 2*clip(refl,0,0.4)/0.4 - 1 (see s2lib.py, processed/*/time_series/normalization.json).
Mask bits (masks/quality_mask.npy): clear=1 cloud=2 shadow=4 snow_ice=8 invalid=16 uncertain=32 clear_eroded=64.
Sample = (patch, target_index) with context_indices into the same area's time axis; target date is never in its context.
