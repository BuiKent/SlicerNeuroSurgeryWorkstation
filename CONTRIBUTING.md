# Contributing

Thank you for your interest in improving **3D Slicer Brain Tumor Surgery Workstation**.

## Privacy First

Never commit or attach real patient data — no DICOM files, patient names or IDs, study UIDs, hospital server addresses, or 2D/3D screenshots of real patients (even scalp reconstructions can reveal identity). Reproduce bugs and capture documentation visuals using 3D Slicer's public **Sample Data** (`MRHead`, `MRBrainTumor1`).

## Development Guidelines

- **Code & comments**: English.
- **UI translations**: Vietnamese text in code acts as the canonical lookup key, with English translations in `TramUNao/TramUNaoLib/ui_text_en.py`. Keep MRML node and segment names unchanged so saved `.mrb` scenes remain compatible across languages.
- **Keep core geometry testable**: Put pure math, VTK off-screen builders, and parsing logic in `TramUNao/TramUNaoLib/` with unit tests under `tests/`.
- **Clinical framing**: This is a research and educational tool, not a certified medical device. Avoid claiming clinical safety grades or diagnostic accuracy in UI strings or docs.

## Running Tests Before Opening a PR

1. Pure-Python tests:
   ```bash
   python -m unittest discover -s tests -t tests -v
   python -m unittest discover -s viet_hoa -p "test_*.py" -v
   ```
2. Full VTK off-screen tests (using Slicer's Python):
   ```bash
   "<SlicerDir>/bin/PythonSlicer" -m unittest discover -s tests -t tests -v
   ```
3. Headless Slicer module self-test (`TramUNaoTest`):
   ```bash
   "<SlicerDir>/Slicer" --no-splash --no-main-window --ignore-slicerrc --python-script cai_dat/kiem_tram_u_nao.py ./out_test
   ```
