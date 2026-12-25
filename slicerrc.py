r"""
3D Slicer Startup Configuration (.slicerrc.py)
Automatically disables DICOMDiffusionVolumePlugin hijack on structural GE/Siemens MRI series,
adds a quick-launch toolbar, and mounts the dedicated 3D Neurosurgical Viewer (Neuro3DFloatingPanel).

Workstation directory, first found wins:
    1. the SLICER_TRACTO_DIR environment variable;
    2. the path written by cai_dat_slicerrc.bat to ~/.slicer_tram3d_dir;
    3. the folder of this file, when Slicer runs it from the workstation itself.
"""

import os
import sys
import qt
import slicer


DIR_MARKER = os.path.join(os.path.expanduser("~"), ".slicer_tram3d_dir")


def _workstation_dir():
    """Where the 00_..03_ scripts and TramUNao live (see the module docstring)."""
    env = os.environ.get("SLICER_TRACTO_DIR", "").strip()
    if env:
        return env
    try:
        with open(DIR_MARKER, encoding="utf-8-sig") as fh:
            stored = fh.read().strip().strip('"').rstrip("\\/")
        if stored and os.path.isdir(stored):
            return stored
    except OSError:
        pass
    here = globals().get("__file__")
    if here:
        folder = os.path.dirname(os.path.abspath(here))
        if os.path.isfile(os.path.join(folder, "02_slicer_pro_views_and_tract_dock.py")):
            return folder
    return ""


TRACTO_DIR = _workstation_dir()
DEFAULT_OUT_DIR = os.path.join(os.path.expanduser("~"), "SlicerBrainTumor3D_out")

if TRACTO_DIR:
    os.environ.setdefault("SLICER_TRACTO_DIR", TRACTO_DIR)
else:
    print("Tram 3D: workstation folder unknown; run cai_dat_slicerrc.bat or set SLICER_TRACTO_DIR")
os.environ.setdefault("SLICER_OUTPUT_DIR", DEFAULT_OUT_DIR)
os.environ.setdefault("SLICER_TRACT_CACHE", os.path.join(os.environ["SLICER_OUTPUT_DIR"], "tracto_cache"))
os.environ.setdefault("SLICER_MNI_DIR", os.path.join(os.environ["SLICER_OUTPUT_DIR"], "mni_icbm2009a"))


def _ui_text():
    """Return TramUNaoLib.ui_text if the module folder is present; None otherwise."""
    if not TRAM_U_NAO_DIR or not os.path.isdir(os.path.join(TRAM_U_NAO_DIR, "TramUNaoLib")):
        return None
    if TRAM_U_NAO_DIR not in sys.path:
        sys.path.insert(0, TRAM_U_NAO_DIR)
    try:
        from TramUNaoLib import ui_text
        return ui_text
    except Exception:
        return None


def _tr(text):
    lib = _ui_text()
    return lib.tr(text) if lib is not None else text


def _set_module_panel_visible(visible):
    mw = slicer.util.mainWindow()
    if mw is None:
        return
    for d in mw.findChildren("QDockWidget"):
        if d.objectName == "PanelDockWidget":
            d.setVisible(bool(visible))
            break


def _launch_neuro_workstation():
    mw = slicer.util.mainWindow()
    if mw:
        mw.showMaximized()
        for d in mw.findChildren("QDockWidget"):
            if "DICOM" in (d.objectName or "") or "DICOM" in (d.windowTitle or ""):
                d.hide()
        if mw.statusBar():
            mw.statusBar().showMessage(_tr("Đang mở Viewer 3D..."))
    slicer.app.processEvents()

    if slicer.util.selectedModule() == "DICOM":
        slicer.util.selectModule("Data")

    script_02 = os.path.join(os.environ.get("SLICER_TRACTO_DIR", TRACTO_DIR), "02_slicer_pro_views_and_tract_dock.py")
    if os.path.exists(script_02):
        exec(open(script_02, encoding="utf-8").read(), {"__name__": "__main__", "__file__": script_02})
    try:
        slicer.util.setPythonConsoleVisible(False)
    except Exception:
        pass
    _set_module_panel_visible(False)
    try:
        if mw and mw.statusBar():
            mw.statusBar().showMessage(_tr("Đã sẵn sàng: Trạm Phẫu thuật 3D — U não, Mạch máu, Mở sọ, SEEG & Bó sợi HCP842"), 10000)
    except Exception:
        pass


TRAM_U_NAO_DIR = os.path.join(os.environ.get("SLICER_TRACTO_DIR", TRACTO_DIR), "TramUNao")


def _ensure_tram_u_nao_module():
    """Make the TramUNao dock available: now (dynamic load) and on later starts (revision settings)."""
    module_file = os.path.join(TRAM_U_NAO_DIR, "TramUNao.py")
    if not os.path.isfile(module_file):
        return False
    # Slicer 5.x reads Modules/AdditionalPaths from revisionUserSettings() (Slicer-<rev>.ini),
    # NOT from the shared Slicer.ini (slicer.app.settings()).
    rev_settings = slicer.app.revisionUserSettings()
    stored = rev_settings.value("Modules/AdditionalPaths")
    if isinstance(stored, str):
        stored = [stored]
    paths = [p for p in (stored or []) if p]
    target_norm = os.path.normcase(os.path.abspath(TRAM_U_NAO_DIR))
    if not any(os.path.normcase(os.path.abspath(p)) == target_norm for p in paths):
        rev_settings.setValue("Modules/AdditionalPaths", paths + [TRAM_U_NAO_DIR])
        rev_settings.sync()
    # Clean up stale Modules/AdditionalPaths previously written to shared Slicer.ini
    shared = slicer.app.settings()
    if shared.contains("Modules/AdditionalPaths"):
        shared_vals = shared.value("Modules/AdditionalPaths")
        if isinstance(shared_vals, str):
            shared_vals = [shared_vals]
        rem = [p for p in (shared_vals or []) if p and os.path.normcase(os.path.abspath(p)) != target_norm]
        if rem:
            shared.setValue("Modules/AdditionalPaths", rem)
        else:
            shared.remove("Modules/AdditionalPaths")
        shared.sync()
    if slicer.app.moduleManager().module("TramUNao") is None:
        factory = slicer.app.moduleManager().factoryManager()
        factory.registerModule(qt.QFileInfo(module_file))
        factory.loadModules(["TramUNao"])
    return slicer.app.moduleManager().module("TramUNao") is not None


def _restore_standard_slicer_chrome_and_layout(mw=None):
    """Recover standard Slicer toolbars and 4-up layout if a prior session quit from dedicated 3D mode."""
    if mw is None:
        mw = slicer.util.mainWindow()
    if mw is not None:
        try:
            if mw.menuBar():
                mw.menuBar().setVisible(True)
            if mw.statusBar():
                mw.statusBar().setVisible(True)
        except Exception:
            pass
        std_names = (
            "MainToolBar",
            "ModuleSelectorToolBar",
            "ModuleToolBar",
            "ViewToolBar",
            "MouseModeToolBar",
            "CaptureToolBar",
            "ViewersToolBar",
            "DialogToolBar",
        )
        std_bars = [tb for tb in mw.findChildren("QToolBar") if tb.objectName in std_names]
        if std_bars and not any(tb.visible for tb in std_bars):
            for tb in std_bars:
                tb.setVisible(True)
    try:
        lm = slicer.app.layoutManager()
        has_3d_tumor = slicer.mrmlScene.GetFirstNodeByName("U não 3D") is not None
        if lm is not None and not has_3d_tumor:
            if lm.layout in (
                slicer.vtkMRMLLayoutNode.SlicerLayoutOneUp3DView,
                slicer.vtkMRMLLayoutNode.SlicerLayoutUserView,
            ):
                lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    except Exception:
        pass


def _open_tram_u_nao():
    if not _ensure_tram_u_nao_module():
        return
    panel = getattr(slicer, "_tumor3dPanel", None)
    if panel is not None and hasattr(panel, "_apply_dedicated_chrome"):
        panel._apply_dedicated_chrome(False)
    _restore_standard_slicer_chrome_and_layout()
    slicer.util.selectModule("TramUNao")
    try:
        widget = slicer.util.getModuleWidget("TramUNao")
        if widget is not None:
            if widget.floating_preference():
                widget.open_floating()
            else:
                _set_module_panel_visible(True)
    except Exception:
        _set_module_panel_visible(True)


def _mount_quick_launcher_bar():
    mw = slicer.util.mainWindow()
    if mw is None:
        return
    _restore_standard_slicer_chrome_and_layout(mw)
    try:
        _ensure_tram_u_nao_module()
        # The plain key "DICOM/disabledPlugins/<name>" this file used to write is ignored by
        # Slicer (it reads a QSettings array); TramUNao writes the array form.
        import TramUNao
        TramUNao.disable_dicom_plugin("DICOMDiffusionVolumePlugin")
    except Exception as exc:
        print(f"TramUNao module not loaded: {exc}")

    toolbar = None
    for tb in mw.findChildren("QToolBar"):
        if tb.objectName == "NeuroQuickLaunchToolBar":
            tb.show()
            toolbar = tb
            break

    if toolbar is None:
        tb = qt.QToolBar("Trạm Phẫu thuật U não 3D", mw)
        tb.setObjectName("NeuroQuickLaunchToolBar")
        tb.setStyleSheet(
            "QToolBar { spacing: 6px; padding: 3px; }"
            "QPushButton { font-size: 13px; font-weight: 700; padding: 5px 12px; border-radius: 4px; background-color: #1e5aa8; color: #ffffff; }"
            "QPushButton:hover { background-color: #2b72cc; }"
        )

        btn_dock = qt.QPushButton("Trạm U Não")
        btn_dock.clicked.connect(lambda *_a: _open_tram_u_nao())
        tb.addWidget(btn_dock)

        # Opens the 3D viewer with what the case already has; tumour, vessels, tracts and
        # plan are built one by one from its "Dựng từng phần" box (2026-12-13).
        btn_run = qt.QPushButton("Viewer 3D")
        btn_run.clicked.connect(lambda *_a: _launch_neuro_workstation())
        tb.addWidget(btn_run)

        mw.addToolBar(qt.Qt.TopToolBarArea, tb)
        toolbar = tb

    lib = _ui_text()
    if lib is not None and toolbar is not None:
        lib.register_root(toolbar)

    if os.environ.get("SLICER_AUTO_OPEN_TRAM_U_NAO", "1") == "1":
        qt.QTimer.singleShot(400, _open_tram_u_nao)


if slicer.app.layoutManager() is not None and slicer.util.mainWindow() is not None:
    qt.QTimer.singleShot(1500, _mount_quick_launcher_bar)
