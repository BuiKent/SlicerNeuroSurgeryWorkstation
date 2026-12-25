# Third-Party Components and Licenses

The original workstation code in this repository is licensed under the MIT License (see `LICENSE`).
This repository also bundles or integrates with the following upstream open-source projects and datasets, which remain under their own licenses:

## Bundled Upstream Files

1. **3D Slicer Vietnamese translation template (`viet_hoa/goc/Slicer_vi_upstream.ts`)**
   - Source: 3D Slicer / SlicerLanguageTranslations (<https://github.com/Slicer/SlicerLanguageTranslations>)
   - License: 3D Slicer Contribution and Software License Agreement (BSD-style) (<https://github.com/Slicer/Slicer/blob/main/License.txt>)
   - Note: `viet_hoa/ban_dich/` and `viet_hoa/dau_ra/Slicer_vi.ts` derive from this upstream `.ts` file.

## Runtime Extensions and External Resources (Downloaded Separately)

These components are not redistributed in this repository; users install or download them from their respective upstream sources when setting up 3D Slicer:

1. **3D Slicer** — BSD-style license (<https://www.slicer.org/>)
2. **MONAIAuto3DSeg & BraTS models** — Apache 2.0 / respective model terms (<https://github.com/lassoan/SlicerMONAIAuto3DSeg>)
3. **HD-BET (`HDBrainExtraction`)** — Apache 2.0 (<https://github.com/MIC-DKFZ/HD-BET>)
4. **SlicerDMRI & UKFTractography** — 3D Slicer / BSD-style license (<https://dmri.slicer.org/>)
5. **SlicerVMTK, SlicerIGT, SegmentEditorExtraEffects, SurfaceWrapSolidify, MarkupsToModel, ModelToModelDistance, LanguagePacks** — 3D Slicer ecosystem licenses (BSD-style / Apache 2.0 / MIT per extension)
6. **MNI152NLin2009aAsym template** — downloaded on demand from TemplateFlow (<https://www.templateflow.org/>)
7. **HCP842 80-Bundle White Matter Atlas** — CC BY 4.0, distributed via DIPY (`dipy.data.fetch_bundle_atlas_hcp842`) (<https://dipy.org/>)

## UI Inspiration

- The minimal floating 3D surgical viewport concept was inspired by **3-YMF DICOM WIZARD** by Dr. Dmitry Okishev.
