cmake_minimum_required(VERSION 3.16.3...3.22.1 FATAL_ERROR)

project(NeuroSurgeryWorkstation)

#-----------------------------------------------------------------------------
# Extension meta-information
set(EXTENSION_HOMEPAGE "https://github.com/BuiKent/Slicer-NeuroSurgery-Workstation")
set(EXTENSION_CATEGORY "Neurosurgery")
set(EXTENSION_CONTRIBUTORS "Son Van Bui (Hanoi Medical University Hospital)")
set(EXTENSION_DESCRIPTION "Bilingual (EN/VI) brain tumor surgery planning workstation: 9-step workflow, AI tumor segmentation, RANO measurements, DTI tracts, 3D layer carving, operating positions, and custom surgical corridors. Research and education use only.")
set(EXTENSION_ICONURL "https://raw.githubusercontent.com/BuiKent/Slicer-NeuroSurgery-Workstation/main/NeuroSurgeryWorkstation.png")
set(EXTENSION_SCREENSHOTURLS "https://raw.githubusercontent.com/BuiKent/Slicer-NeuroSurgery-Workstation/main/assets/screenshots/real_brain.png https://raw.githubusercontent.com/BuiKent/Slicer-NeuroSurgery-Workstation/main/assets/screenshots/operating_table.png https://raw.githubusercontent.com/BuiKent/Slicer-NeuroSurgery-Workstation/main/assets/screenshots/corridor.png https://raw.githubusercontent.com/BuiKent/Slicer-NeuroSurgery-Workstation/main/assets/screenshots/panel_en.png")
set(EXTENSION_DEPENDS "SlicerDMRI UKFTractography MONAIAuto3DSeg HDBrainExtraction SegmentEditorExtraEffects SurfaceWrapSolidify SlicerVMTK SlicerIGT MarkupsToModel ModelToModelDistance PyTorch")

#-----------------------------------------------------------------------------
# Extension dependencies
find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

#-----------------------------------------------------------------------------
# Extension modules
add_subdirectory(TramUNao)

#-----------------------------------------------------------------------------
include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})
