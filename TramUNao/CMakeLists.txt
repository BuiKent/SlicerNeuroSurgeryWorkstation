#-----------------------------------------------------------------------------
set(MODULE_NAME TramUNao)

#-----------------------------------------------------------------------------
set(MODULE_PYTHON_SCRIPTS
  ${MODULE_NAME}.py
  ${MODULE_NAME}Lib/__init__.py
  ${MODULE_NAME}Lib/ai_tumor.py
  ${MODULE_NAME}Lib/hd_bet_mask.py
  ${MODULE_NAME}Lib/measurements.py
  ${MODULE_NAME}Lib/scene_media.py
  ${MODULE_NAME}Lib/series_roles.py
  ${MODULE_NAME}Lib/surgery_3d.py
  ${MODULE_NAME}Lib/ui_text.py
  ${MODULE_NAME}Lib/ui_text_en.py
  )

set(MODULE_PYTHON_RESOURCES
  Resources/Icons/${MODULE_NAME}.png
  )

#-----------------------------------------------------------------------------
slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES ${MODULE_PYTHON_RESOURCES}
  WITH_GENERIC_TESTS
  )

#-----------------------------------------------------------------------------
# Install the 00_..03_ pipeline and 3D viewer scripts alongside the scripted module
set(WORKSTATION_PIPELINE_SCRIPTS
  "${CMAKE_SOURCE_DIR}/00_segment_tumor_vessels_skull.py"
  "${CMAKE_SOURCE_DIR}/01_tractography_pipeline.py"
  "${CMAKE_SOURCE_DIR}/02_slicer_pro_views_and_tract_dock.py"
  "${CMAKE_SOURCE_DIR}/03_surgical_planning_suite.py"
  )

file(COPY ${WORKSTATION_PIPELINE_SCRIPTS}
  DESTINATION "${CMAKE_BINARY_DIR}/${Slicer_QTSCRIPTEDMODULES_LIB_DIR}/TramUNaoScripts"
  )

install(FILES ${WORKSTATION_PIPELINE_SCRIPTS}
  DESTINATION "${Slicer_INSTALL_QTSCRIPTEDMODULES_LIB_DIR}/TramUNaoScripts"
  COMPONENT Runtime
  )
