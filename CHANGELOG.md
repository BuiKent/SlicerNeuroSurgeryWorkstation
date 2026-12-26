# Changelog

All notable changes to **3D Slicer Brain Tumor Surgery Workstation** are documented in this file.

## [1.0.2] - 2026-12-26

### Added
- **Zenodo Archival Release & Permanent DOI**: archived on Zenodo with permanent Concept DOI [`10.5281/zenodo.25658378`](https://doi.org/10.5281/zenodo.25658378) (`v1.0.2` snapshot DOI: [`10.5281/zenodo.25658379`](https://doi.org/10.5281/zenodo.25658379)), DOI badges in `README.md` / `README.vi.md`, and `doi:` metadata in `CITATION.cff`.

## [1.0.1] - 2026-12-26

### Added
- **Open Skull 3D Look (`Mở vòm sọ` / `Open skull`)**: one-click Sinovation-style axial cranial-vault cut in **Pictures & 3D Video** (`scene_media.capped_skull_cut`, `make_open_skull_actor`, `open_skull_camera`) using `vtkClipClosedSurface` for a solid capped bone rim, live Z-height slider adjustment and `Flip`, violet tumor contrast against red intracranial arteries, and uncut `DEC`-colored motor (`CST_L`/`CST_R`) + peritumoral DTI bundles rising out of the opened skull base.
- **Extended CT Facial/Orbital Bone Depth**: `00_segment_tumor_vessels_skull.py` now preserves CT skull geometry (`>= 300 HU`) down to `MNI Z >= -105 mm` so orbital rims and upper facial landmarks remain visible in open-skull views.

### Changed
- Repository renamed `SlicerNeuroSurgeryWorkstation` (ExtensionsIndex asks for Slicer + extension name; GitHub redirects the old URL) and `LICENSE` renamed `LICENSE.txt`.

### Fixed
- Slicer ExtensionsIndex catalog entry: `NeuroSurgeryWorkstation.s4ext` replaced by `NeuroSurgeryWorkstation.json` (the index accepts only JSON entries against `slicer-extension-catalog-entry-schema-v1.0.1`); dependencies and category match `CMakeLists.txt`.
- CI privacy check rewritten as `.github/scripts/check_hygiene.py` with generic rules (user-profile paths, access tokens, any email outside the published contacts). The 1.0.0 workflow spelled out the personal strings it was meant to guard and skipped its own file.

## [1.0.0] - 2026-12-25

### Added
- **9-Step Guided Module (`TramUNao`)**: floating collapsible wizard (`340 px`, toggle `N`) and standard Slicer dock mode covering DICOM role detection, BRAINSFit rigid registration, `HD-BET` background/on-demand skull stripping, local offline `MONAIAuto3DSeg` BraTS tumor segmentation (glioma, meningioma, metastasis), RANO-style `D1`/`D2` measurements and longitudinal two-exam comparison, multi-sequence anatomy & vessels, `SlicerDMRI` + `UKFTractography` 2-Tensor + 12 HCP842 white-matter tracts with 2D slice slab projection and 3 mm interactive fiber eraser, virtual craniotomy & Dixi D08 SEEG planning, and `.mrb`/STL/DICOM export.
- **Dedicated 3D Surgical Viewer (`02_slicer_pro_views_and_tract_dock.py`)**:
  - Build-by-part controls, quick surgical presets, SSAO and directional lighting.
  - **Pictures & 3D Video (`scene_media.py`)**: Glass head Fresnel rim shader, FreeSurfer-style real brain cortex grown outward from white matter with sulcal shading and midline sagittal cut, Tracts + tumor with live min/P5 distances, PNG snapshots and 360° H.264 MP4 turntable videos.
  - **3D Surgery (`surgery_3d.py`)**: four carvable layers (Scalp, Skull, Cortex, White matter), stepped layer opening (`0..4`), left-mouse carving pen (`3 / 5 / 8 / 12 mm`) with undo/clear.
  - **Operating-Room Stage & Positioning**: 5 surgical positions (`Supine`, `Prone`, `Left/Right lateral`, `Sitting`) with turn/flex/tilt angles, `0–30°` head-of-bed elevation on a level hydraulic pedestal and OR floor, 8 classic neurosurgical approach presets, `Suggest pose` geometric starting alignment, draped body, skin-matched flexible neck, 3-pin Mayfield skull clamp, and `Full body` 3/4 view.
  - **Custom Surgical Corridor**: two-point Slicer markups path (`Draw`, `Ø 5 / 10 / 15 / 20 mm`, `Path view`, `Clear`) with lossless AABB-accelerated clearance reporting against arteries, veins, ventricles, and world-transformed DTI fiber bundles, red/yellow/green corridor coloring, and stepped opening aligned to the drawn path.
- **Live Bilingual UI (`ui_text.py` / `ui_text_en.py`)**: instant `EN` / `VI` toggle without restarting Slicer, following Slicer's locale by default.
- **Cross-Platform Installers & Slicer Extension Packaging**: auto-detecting Windows `.bat` installers (Core 12 / Full ~45 extensions), macOS/Linux `install_workstation.sh`, `CMakeLists.txt`, `TramUNao/CMakeLists.txt`, `NeuroSurgeryWorkstation.s4ext`, and custom `128×128` module/extension icons.
- **Open-Source Infrastructure**: MIT `LICENSE`, `THIRD_PARTY_LICENSES.md`, `CITATION.cff`, GitHub Actions CI (`ci.yml`), privacy-guarded issue templates, `CONTRIBUTING.md`, public `MRHead` documentation screenshots and animated demo GIF.
