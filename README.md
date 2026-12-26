# 3D Slicer Brain Tumor Surgery Workstation

**English** | [Tiếng Việt](README.vi.md)

[![CI](https://github.com/BuiKent/SlicerNeuroSurgeryWorkstation/actions/workflows/ci.yml/badge.svg)](https://github.com/BuiKent/SlicerNeuroSurgeryWorkstation/actions/workflows/ci.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25658378-blue.svg)](https://doi.org/10.5281/zenodo.25658378)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE.txt)
[![3D Slicer 5.x](https://img.shields.io/badge/3D%20Slicer-5.x-blue.svg)](https://download.slicer.org)
[![Languages: EN | VI](https://img.shields.io/badge/UI-English%20%7C%20Ti%E1%BA%BFng%20Vi%E1%BB%87t-orange.svg)](#language-switching-english--vietnamese)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg)](#installation)

A bilingual (English / Vietnamese) neurosurgical planning workstation built on **3D Slicer** (tested on 3D Slicer 5.12.4). It pairs a 9-step floating workflow module (**Brain Tumor Station** / `TramUNao`) with a minimal dark-background 3D surgical viewer (`Neuro3DFloatingPanel`) for brain tumors, vessels, white-matter tracts, craniotomy windows, SEEG trajectories, layer-by-layer 3D carving, and turntable media export.

Slicer extension name: **`NeuroSurgeryWorkstation`** (module `TramUNao`, shown as *Brain Tumor Station*).

> **Research & Educational Use Notice**
> This software is provided for research, surgical education, and visualization. It is not a certified medical device (not FDA-cleared or CE-marked) and must not be used as the sole basis for clinical diagnosis or treatment decisions. All automated segmentations, measurements, and tract distances require slice-by-slice verification by a qualified clinician.

## Demo & Screenshots

Rendered from Slicer's public sample dataset `MRHead` (with a synthetic demo target and vessels for visualization); no patient data is shown.

<p align="center">
  <img src="assets/screenshots/demo.gif" alt="Animated demo: real brain cortex, glass head, operating table with 15-degree bed elevation, stepped 4-layer opening, and custom surgical corridor" width="760" />
</p>

| Real brain (cortex grown from white matter) | Operating position (`bed up 15°`, 3-pin Mayfield) |
|:---:|:---:|
| <img src="assets/screenshots/real_brain.png" alt="3D cortex surface rebuilt from a T1 MRI" width="420" /> | <img src="assets/screenshots/operating_table.png" alt="Supine operating position with 15-degree bed elevation, opened surgical window, and 3-pin Mayfield head clamp" width="420" /> |

| Stepped 4-layer opening & custom surgical corridor | 3D Station floating panel (English / Vietnamese) |
|:---:|:---:|
| <img src="assets/screenshots/corridor.png" alt="Stepped opening through scalp, skull, cortex, and white matter with custom surgical corridor showing vessel clearance" width="460" /> | <img src="assets/screenshots/panel_en.png" alt="The 3D Station panel in English" width="245" /> |

---

## Features

### 1. Brain Tumor Station (`TramUNao` — 9-Step Guided Module)
Available as a collapsible floating menu (`340 px`, toggle with `N`) or a standard Slicer dock panel, with a live **`EN` / `VI`** toggle button:

1. **Load case and identify sequences**: Imports DICOM/files and automatically guesses clinical sequence roles (`T1 contrast`, `T1 pre-contrast`, `T2`, `FLAIR`, `DWI`, `ADC`, `DTI`, `SWI/SWAN`, `TOF-MRA`, `Perfusion`, `CT`, `CTA`).
2. **Preprocessing**: Rigidly aligns all assigned sequences onto the reference `T1 contrast` image (BRAINSFit), hardens transforms, and runs optional N4 bias correction.
3. **Tumor segmentation**: Runs local offline AI segmentation (`MONAIAuto3DSeg` BraTS models for glioma, meningioma, or metastasis) after background/on-demand `HD-BET` skull stripping on a 1 mm working grid, followed by manual touch-up in Segment Editor.
4. **Measurement & longitudinal comparison**: Computes volume (ml), largest axial diameter (`D1`), perpendicular diameter (`D2`, RANO-style), `D1 × D2`, and 3D diameter; draws `D1`/`D2` lines on the measured slice; supports two-exam comparison (e.g., pre-op vs. post-op enhancing volume change).
5. **Vessels and anatomy**: Multi-sequence segmentation of tumor, edema, hemorrhage/necrosis, ventricles, arteries (TOF-MRA), veins/sinuses (T1+C / SWAN), deep-sulcal cortex, and skull (CT or MRI).
6. **DTI diffusion and tracts**: `SlicerDMRI` + dual-pass `UKFTractography` (2-tensor + FreeWater), MNI152 non-linear registration, 12 HCP842 white-matter bundles with tumor/edema distance metrics, 2D slice slab fiber projection, and interactive 3 mm fiber eraser with undo.
7. **Surgical plan**: Synchronized scalp (`R + 6.5 mm`) and skull (`R = 0..50 mm`) virtual craniotomy with bone flap, optimized SEEG Dixi D08 trajectories (3.5 mm contact pitch, 7-zone labeling), 5 mm safety corridor, Probe's Eye oblique slices, `+8 mm` resection shell, and 3D STL export.
8. **3D display**: Opens the dedicated dark 3D Viewer (`Neuro3DFloatingPanel`) with build-by-part controls.
9. **Export results**: Saves a portable `.mrb` scene bundle, exports STL meshes, DICOM, or screenshots/videos.

### 2. Dedicated 3D Surgical Viewer (`02_slicer_pro_views_and_tract_dock.py`)
- **Build by part**: Opens immediately with whatever the scene already contains; build Tumor AI, Vessels/Cortex/Skull, DTI Tracts, or Surgical Plan/SEEG independently.
- **Quick views**: Surgical window, Tumor + tracts, Gyri, Lesion core, 3D slices, SEEG check.
- **Pictures & 3D Video**:
  - **Glass head**: VTK Fresnel rim shader for translucent glowing scalp and cortex.
  - **Real brain**: FreeSurfer-style pial surface grown outward from white matter with sulcal-depth shading and midline sagittal cut.
  - **Tracts + tumor**: All bundles with live-computed nearest-tract distance captions (min and P5 in mm).
  - **Open skull**: Sinovation-style solid-rimmed axial skull-base cut (`vtkClipClosedSurface` with live Z-height slider and `Flip`) revealing uncut DEC-colored motor and peritumoral DTI fiber bundles, red intracranial vessels, and a violet tumor against the opened cranial floor.
  - Saves PNG snapshots and 360° H.264 turntable MP4 videos (requires `ffmpeg`).
- **3D Surgery (`surgery_3d.py`)**:
  - Four carvable layers (Scalp, Skull, Cortex, White matter), step-wise layer opening slider (0 to 4), and left-mouse carving pen (`3 / 5 / 8 / 12 mm`) with undo/clear.
  - Neurosurgical positioning (`Supine`, `Prone`, `Left/Right lateral`, `Sitting` with turn/flex/tilt angles and `0–30°` head-of-bed elevation), 8 classic approach presets (Right/Left Pterional, Supraorbital, Interhemispheric/Parasagittal, Right/Left Retrosigmoid Park-bench, Midline Suboccipital Prone, Posterior Fossa Sitting), and a one-click **`Suggest pose`** starting point (turns the tumor-to-skin axis towards vertical within safe neck limits; suits convexity tumors, while pterional or gravity-assisted interhemispheric positioning still needs manual adjustment).
  - Full operating-room stage (`OR table`, `Full body`): draped torso and limbs, flexible skin-matched neck, 3-pin Mayfield skull clamp (single torque pin + dual-pin swivel rocker), tilting tabletop on a level hydraulic pedestal, and OR floor platform.
  - **Custom surgical corridor** (`Corridor`: `Draw`, `Ø 5 / 10 / 15 / 20 mm`, `Path view`, `Clear`): place the entry and target with Slicer's markups in the 3D view or on any slice, drag either point, and the panel recomputes the clearance from the corridor to arteries, veins, ventricles and every DTI bundle (closest first, with the depth along the path). Red means the structure reaches into the corridor, yellow means within 3 mm; these are geometric distances on the segmented surfaces, not a safety grade. The stepped layer opening follows the drawn path, and `Path view` looks straight down it.

---

## Requirements

- **3D Slicer** (tested on **5.12.4**; compatible with recent Slicer 5.x builds).
- **Disk space & RAM**: 16 GB RAM recommended (32 GB for UKF tractography + AI models); PyTorch + MONAI models + HD-BET weights require several GB on first run.
- **Optional GPU**: NVIDIA CUDA GPU speeds up HD-BET and MONAI inference; CPU works out of the box (HD-BET ~6–9 min, MONAI ~1–2 min on a 1 mm grid).
- **Optional `ffmpeg`**: Required only for MP4 turntable video recording. Configure in Slicer's **Screen Capture** module, place on your `PATH`, or set `SLICER_FFMPEG`.

---

## Installation

### Windows

1. Install **3D Slicer** from <https://download.slicer.org>.
2. Download or clone this repository into any local folder.
3. Double-click **`cai_dat_slicerrc.bat`**:
   - Backs up any existing `%USERPROFILE%\.slicerrc.py` to `.bak`.
   - Installs `slicerrc.py` and saves this workstation path to `%USERPROFILE%\.slicer_tram3d_dir`.
   - Automatically detects installed 3D Slicer versions under `%LOCALAPPDATA%\slicer.org\` or `%ProgramFiles%\` (or set `SLICER_EXE`).
4. Install Slicer extensions and PyTorch:
   - **Core package (recommended, 12 extensions)**: double-click **`cai_extension.bat`**
   - **Full package (~45 extensions, adds extra AI/atlas/radiomics tools)**: run `cai_extension.bat --full` in a terminal.
   - *(Optional)* To force CPU-only PyTorch, set `SLICER_TORCH_BACKEND=cpu` before running `cai_extension.bat`.
5. *(Optional — Vietnamese UI for 3D Slicer core menus)*: double-click **`cai_tieng_viet.bat`** (requires `LanguagePacks`, included in the Core package).
6. Launch **3D Slicer**. The workstation toolbar appears at the top and **Brain Tumor Station** opens automatically.

### macOS / Linux

1. Install **3D Slicer** from <https://download.slicer.org>.
2. Run the startup installer:
   ```bash
   chmod +x install_workstation.sh
   ./install_workstation.sh
   ```
3. Install extensions (run twice so PyTorch installs after `PyTorchUtils` loads on restart):
   ```bash
   SLICER_INSTALL_PROFILE=core /path/to/Slicer --no-splash --no-main-window --python-script "$(pwd)/cai_dat/install_extensions.py"
   SLICER_INSTALL_PROFILE=core /path/to/Slicer --no-splash --no-main-window --python-script "$(pwd)/cai_dat/install_extensions.py"
   ```
   Use `SLICER_INSTALL_PROFILE=full` to install all ~45 extensions.

### Language Switching (English / Vietnamese)

- By default, the panels follow 3D Slicer's interface language (`vi_VN` → Vietnamese; any other locale → English).
- Click the **`EN`** / **`VI`** button in the top-right header of either panel to switch live without restarting Slicer.
- Override via environment variable: `TRAM3D_LANG=en` or `TRAM3D_LANG=vi`.

### Atlases for DTI Bundle Parcellation (Step 6)

- **MNI152NLin2009aAsym**: downloaded automatically from TemplateFlow into `SLICER_MNI_DIR` on first run.
- **HCP842 80-Bundle Atlas**: placed in `<SLICER_OUTPUT_DIR>/hcp842_atlas/Atlas_80_Bundles/bundles` (or `~/.dipy/bundle_atlas_hcp842/Atlas_80_Bundles/bundles`, or set `SLICER_HCP_DIR`). If `dipy` is installed in Slicer's Python, Step 6 downloads it automatically via `dipy.data.fetch_bundle_atlas_hcp842()`.

---

## Startup Behavior & Environment Variables

When installed via `slicerrc.py`, 3D Slicer automatically:
1. Registers the `TramUNao` scripted module and mounts the quick-launch toolbar (`Brain Tumor Station` / `3D Viewer`).
2. Disables `DICOMDiffusionVolumePlugin` (using Slicer's QSettings array format) so structural GE/Siemens MRI series are not misclassified as DWI.
3. Opens **Brain Tumor Station** automatically on startup.

| Variable | Purpose | Default |
|---|---|---|
| `SLICER_TRACTO_DIR` | Workstation root folder | Read from `~/.slicer_tram3d_dir` |
| `SLICER_AUTO_OPEN_TRAM_U_NAO` | Set `0` to keep the toolbar only without auto-opening the module on startup | `1` |
| `TRAM3D_LANG` | Force panel language (`en` or `vi`) | Follows Slicer UI language |
| `SLICER_OUTPUT_DIR` | Output directory for reports, caches, STL, and `.mrb` | `~/SlicerBrainTumor3D_out` |
| `SLICER_MEDIA_DIR` | Directory for saved PNG snapshots and MP4 videos | `<SLICER_OUTPUT_DIR>/3D_media` |
| `SLICER_MNI_DIR` | Directory for MNI152NLin2009aAsym template files | `<SLICER_OUTPUT_DIR>/mni_icbm2009a` |
| `SLICER_HCP_DIR` | Directory containing HCP842 `.trk` bundle files | `<SLICER_OUTPUT_DIR>/hcp842_atlas/Atlas_80_Bundles/bundles` |
| `SLICER_FFMPEG` | Explicit path to `ffmpeg` executable | Screen Capture setting → `PATH` |
| `SLICER_VIEWER_AUTOBUILD` | Set `1` to run all pipelines automatically when opening the 3D Viewer | `0` |
| `SLICER_INSTALL_PROFILE` | Extension installer profile (`core` or `full`) | `core` |
| `SLICER_TORCH_BACKEND` | Force PyTorch backend (e.g., `cpu`) | Auto-detect (CUDA if available, else CPU) |

---

## Running Tests

Pure-Python unit tests (no Slicer required):
```bash
python -m unittest discover -s tests -t tests -v
python -m unittest discover -s viet_hoa -p "test_*.py" -v
```

Full unit tests including VTK off-screen rendering tests (using Slicer's Python):
```bash
"<SlicerDir>/bin/PythonSlicer" -m unittest discover -s tests -t tests -v
```

Headless Slicer module self-test (`TramUNaoTest`, drives real buttons on synthetic data off screen):
```bash
"<SlicerDir>/Slicer" --no-splash --no-main-window --ignore-slicerrc --python-script cai_dat/kiem_tram_u_nao.py ./out_test
```

---

## Repository Layout

```text
.
├── TramUNao/                       # 9-step Slicer scripted module + TramUNaoLib + Resources + CMakeLists
│   ├── TramUNao.py
│   ├── CMakeLists.txt
│   ├── Resources/Icons/TramUNao.png
│   └── TramUNaoLib/                # ai_tumor, hd_bet_mask, measurements, scene_media, series_roles, surgery_3d, ui_text
├── CMakeLists.txt                  # Slicer Extension CMake packaging
├── NeuroSurgeryWorkstation.json    # Catalog entry for Slicer/ExtensionsIndex (JSON schema v1.0.1)
├── NeuroSurgeryWorkstation.png     # 128x128 Slicer extension icon
├── 00_segment_tumor_vessels_skull.py
├── 01_tractography_pipeline.py
├── 02_slicer_pro_views_and_tract_dock.py
├── 03_surgical_planning_suite.py
├── slicerrc.py                     # Startup hook & quick-launch toolbar
├── cai_dat/                        # Headless extension installer, Vietnamese pack installer, self-test runner
├── cai_dat_slicerrc.bat            # Windows startup installer
├── cai_extension.bat               # Windows extension installer (core / --full)
├── cai_tieng_viet.bat              # Optional Windows Vietnamese UI installer for Slicer core
├── install_workstation.sh          # macOS / Linux startup installer
├── assets/donate/                  # PayPal and VietQR support QR codes
├── assets/screenshots/             # Public MRHead demo GIF and screenshots
├── .github/                        # CI workflow and privacy-guarded issue / PR templates
├── CHANGELOG.md                    # Release history
├── CITATION.cff                    # Citation metadata
├── CONTRIBUTING.md                 # Contribution and patient-privacy guidelines
├── viet_hoa/                       # Vietnamese translation toolkit for 3D Slicer core UI
├── tests/                          # Unit tests
├── QUY_TAC_VA_CAI_DAT.md           # Technical notes & Slicer engineering conventions (Vietnamese)
├── LICENSE.txt                     # MIT License
└── THIRD_PARTY_LICENSES.md         # Third-party attributions & licenses
```

---

## Contributing, Bugs and Privacy

- Bug reports and feature requests: [GitHub Issues](https://github.com/BuiKent/SlicerNeuroSurgeryWorkstation/issues). Please include your Slicer version, operating system and the Python console output.
- **Never attach patient data** (DICOM, screenshots with names or faces, 3D head reconstructions of real patients) to an issue. Reproduce the problem on Slicer's public sample data (`Sample Data` module, e.g. `MRBrainTumor1`) instead.
- Pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) and run the tests above before opening one.

---

## Citation

If you use this workstation in research or teaching, please cite it via [CITATION.cff](CITATION.cff) (GitHub shows a **Cite this repository** button on the right) or the permanent Zenodo Concept DOI (**[10.5281/zenodo.25658378](https://doi.org/10.5281/zenodo.25658378)**, which always resolves to the latest release; `v1.0.2` snapshot: [10.5281/zenodo.25658379](https://doi.org/10.5281/zenodo.25658379)):

> Bui, S. V. (2026). *3D Slicer Brain Tumor Surgery Workstation* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25658378

```bibtex
@software{bui_2026_slicer_neurosurgery_workstation,
  author    = {Bui, Son Van},
  title     = {{3D Slicer Brain Tumor Surgery Workstation}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25658378},
  url       = {https://doi.org/10.5281/zenodo.25658378}
}
```

---

## Support the Project

If this workstation helps your research or neurosurgical training, you can support ongoing development:

| PayPal | Vietnam bank transfer (VietQR, Vietcombank) |
|:---:|:---:|
| <img src="assets/donate/paypal.png" alt="PayPal donation QR code" width="200" /> | <img src="assets/donate/vietqr.png" alt="VietQR bank transfer QR code" width="200" /> |
| [Donate with PayPal](https://www.paypal.com/donate/?business=drson.hmu%40gmail.com&no_recurring=0&currency_code=USD) (drson.hmu@gmail.com) | Scan with any Vietnamese banking app |

---

## Author, Contact and License

Created by **Son Van Bui, MD, MSc** (Department of Neurosurgery and Spine Surgery, Hanoi Medical University Hospital, Vietnam).

- Contact: **superkent.bui@gmail.com**
- Licensed under the **MIT License**: see [LICENSE](LICENSE.txt) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
