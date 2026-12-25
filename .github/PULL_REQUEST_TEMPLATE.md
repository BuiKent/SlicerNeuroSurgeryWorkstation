## Summary

Describe what this pull request changes and why.

## Checklist

- [ ] No patient data (DICOM, names, IDs, or real-patient 2D/3D images) is included anywhere in code, tests, logs, or screenshots.
- [ ] All user-visible strings have both Vietnamese keys and English translations in `TramUNao/TramUNaoLib/ui_text_en.py`.
- [ ] Pure-Python tests pass (`python -m unittest discover -s tests -t tests` and `python -m unittest discover -s viet_hoa -p "test_*.py"`).
- [ ] If VTK / 3D Slicer code changed, `PythonSlicer -m unittest discover -s tests -t tests` passes cleanly.
