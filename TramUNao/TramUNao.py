"""
Trạm U Não: one dock that walks a brain-tumour case through 3D Slicer.

Nine steps, in clinical order: load the case and tag each series, preprocess
(registration, bias correction, skull stripping), segment the tumour, measure it,
vessels and anatomy, DTI, surgical planning, 3D display, export.

Every step either does the work itself (registration, measurements, STL export)
or opens the right Slicer / extension module with the case already selected.
The older case scripts 00_..03_ in the parent folder are offered as-is.

UI text is Vietnamese (doctors read it); code and comments are English.
"""

import logging
import os
import sys
import traceback

import ctk
import qt
import slicer
import vtk
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
    ScriptedLoadableModuleWidget,
)
from slicer.util import VTKObservationMixin

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from TramUNaoLib import ai_tumor  # noqa: E402
from TramUNaoLib import measurements  # noqa: E402
from TramUNaoLib import series_roles  # noqa: E402
from TramUNaoLib import ui_text  # noqa: E402
from TramUNaoLib.ui_text import tr  # noqa: E402

ROLE_ATTRIBUTE = "TramUNao.Role"
# Set on a series once it is rigidly registered (and hardened) onto the reference: its ID.
REGISTERED_ATTRIBUTE = "TramUNao.RegisteredTo"
# Hidden working copies the AI step makes (resampled, skull-stripped); removed afterwards.
AI_WORK_ATTRIBUTE = "TramUNao.AiWork"
# A brain mask smaller than this is a failed skull strip (adult brain about 1,100-1,600 ml).
MIN_BRAIN_ML = 400.0
# On the HD-BET brain mask kept in the scene: the ID of the T1C it was computed from.
# HD-BET is 6-9 of the 9-14 minutes of an AI run, so a mask is computed once per T1C.
BRAIN_MASK_ATTRIBUTE = "TramUNao.BrainMaskFor"
# Seconds without scene changes before the background skull strip starts after loading.
PREFETCH_DELAY_MS = 3000
# On the ruler lines that show where D1 / D2 were measured (replaced at each measurement).
DIAMETER_LINE_ATTRIBUTE = "TramUNao.DiameterLine"
def _resolve_workstation_dir():
    """Find the folder holding scripts 00_..03_ in both git-clone and Slicer-Extension layouts."""
    candidates = [
        os.environ.get("SLICER_TRACTO_DIR", "").strip(),
        os.path.dirname(_HERE),
        os.path.join(_HERE, "TramUNaoScripts"),
        _HERE,
    ]
    for folder in candidates:
        if folder and os.path.isfile(os.path.join(folder, "02_slicer_pro_views_and_tract_dock.py")):
            return folder
    return os.environ.get("SLICER_TRACTO_DIR") or os.path.dirname(_HERE)


WORKSTATION_DIR = _resolve_workstation_dir()

# Standard tumour compartments: (name, RGB). Colours follow the existing 3D scenes.
TUMOR_SEGMENTS = [
    ("U ngấm thuốc", (0.86, 0.18, 0.16)),
    ("Hoại tử", (0.95, 0.84, 0.25)),
    ("Phù quanh u", (0.42, 0.78, 0.45)),
    ("Xuất huyết", (0.96, 0.55, 0.15)),
]

# Module names to try, first available wins (extensions differ between versions).
MODULE_CANDIDATES = {
    "skull_strip": ["HDBrainExtractionTool", "SwissSkullStripper", "SkullStripper"],
    "monai": ["MONAIAuto3DSeg"],
    "nninteractive": ["SlicerNNInteractive", "NNInteractive"],
    "sam": ["SegmentWithSAM"],
    "segment_statistics": ["SegmentStatistics"],
    "radiomics": ["SlicerRadiomics"],
    "change": ["ChangeTracker"],
    "vesselness": ["VesselnessFiltering"],
    "vessel_levelset": ["LevelSetSegmentation"],
    "totalsegmentator": ["TotalSegmentator"],
    "aal3": ["AAL3BrainLabeling", "AAL3"],
    "dti_estimation": ["DWIToDTIEstimation"],
    "tract_seeding": ["TractographyInteractiveSeeding"],
    "ukf": ["UKFTractography"],
    "model_distance": ["ModelToModelDistance"],
    "stereotaxia": ["Stereotaxia"],
    "seeg": ["SEEGContactDetector"],
    "screen_capture": ["ScreenCapture"],
    "registration_elastix": ["Elastix"],
    "registration_ants": ["antsRegistration", "ANTsRegistration", "ANTsPyRegistration"],
    "anonymize": ["SlicerBatchAnonymize", "BatchAnonymize"],
}

LEGACY_SCRIPTS = {
    "00": ("00_segment_tumor_vessels_skull.py", "Phân đoạn đa xung (u, phù, mạch, vỏ não, xương sọ)"),
    "01": ("01_tractography_pipeline.py", "Chuỗi bó sợi DTI (UKF 2-tensor, 12 bó HCP842)"),
    "02": ("02_slicer_pro_views_and_tract_dock.py", "Viewer 3D chuyên biệt và bảng bó sợi"),
    "03": ("03_surgical_planning_suite.py", "Bộ kế hoạch mổ (mở sọ, SEEG, ống an toàn)"),
}

FLOATING_SETTING = "TramUNao/FloatingMenu"

# Slicer's own default; scripts 00/02/03 use 0.52 for skull and cortex, 0.25 for small vessels.
SURFACE_SMOOTHING = "0.5"
# Voxel size of the grid the AI works on (work_grid); see smooth_upsampled for its staircase.
AI_GRID_MM = 1.0
# Marks the segmentations this module draws smoothed, so it never rebuilds surfaces of
# large imported ones (TotalSegmentator) the user did not ask for.
SMOOTH_ATTRIBUTE = "TramUNao.SmoothDisplay"

# Same palette as Neuro3DFloatingPanel (script 02) so both overlays read as one app.
FLOATING_STYLE = (
    "QFrame#TramUNaoFloating { background-color: rgba(18, 24, 31, 238); border: 1px solid #303d4d; border-radius: 9px; }"
    "QFrame#TramUNaoFloating QWidget { color: #e6edf3; font-family: 'Segoe UI', sans-serif; font-size: 13px; }"
    "QFrame#TramUNaoFloating QLabel { color: #c9d4e0; background: transparent; }"
    "QLabel#WizardStep { color: #9fb3c8; font-weight: 600; }"
    "QPushButton { background-color: #25303d; color: #dce6f0; border: 1px solid #39485a; border-radius: 5px;"
    " padding: 4px 7px; font-size: 12.5px; font-weight: 600; min-height: 24px; }"
    "QPushButton:hover { background-color: #2f3e4f; border-color: #587290; }"
    "QPushButton:checked { background-color: #1f6feb; color: #ffffff; border: 1px solid #6cb6ff; }"
    "QPushButton#WizardTitle { background: transparent; border: none; color: #ffffff; font-size: 14px;"
    " font-weight: 700; text-align: left; padding: 2px 2px; }"
    "QPushButton#StepChip { min-width: 22px; max-width: 28px; padding: 2px 0px; }"
    "QComboBox { background-color: #222c38; color: #e6edf3; border: 1px solid #39485a; border-radius: 4px;"
    " padding: 3px 6px; min-height: 24px; }"
    "QComboBox QAbstractItemView { background-color: #1b242e; color: #e6edf3; selection-background-color: #1f6feb; }"
    "QTableWidget { background-color: #141b23; color: #e6edf3; gridline-color: #2a3644; border: 1px solid #2a3644; }"
    "QHeaderView::section { background-color: #1d2733; color: #c9d4e0; border: none; padding: 3px; }"
    "QScrollArea { background: transparent; border: none; }"
    "QScrollBar:vertical { width: 6px; background: transparent; }"
    "QScrollBar::handle:vertical { background: #3b4b5e; border-radius: 3px; }"
)


class TramUNaoFloatingWizard:
    """3-YMF style floating menu over the views: one step at a time, Back / Next.

    The nine step pages built by TramUNaoWidget are moved (reparented) into this
    frame and moved back to their collapsible boxes on "Dock", so every button
    and its signal connection stays the same object in both places.
    """

    # Same as the 3D panel (PANEL_WIDTH / PANEL_MAX_WIDTH in script 02), so the overlay keeps
    # its size when the doctor switches between the two menus (2026-12-13).
    WIDTH = 340
    MAX_WIDTH = 520

    def __init__(self, widget, host=None, viewport=None):
        self.w = widget
        self.host = host or slicer.util.mainWindow()
        self._viewport = viewport
        self.active = False
        self.collapsed = False
        self.body_folded = False
        self.index = 0
        self._status_home = None
        # State of the 3D panel when this menu took the screen (None: not taken).
        self._viewer_was_collapsed = None

        self.frame = qt.QFrame(self.host)
        self.frame.setObjectName("TramUNaoFloating")
        self.frame.setFixedWidth(self.WIDTH)
        self.frame.setStyleSheet(FLOATING_STYLE)
        outer = qt.QVBoxLayout(self.frame)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)

        header = qt.QHBoxLayout()
        self.titleButton = qt.QPushButton("▾ Trạm U Não")
        self.titleButton.setObjectName("WizardTitle")
        self.titleButton.connect("clicked()", self.toggle_body)
        header.addWidget(self.titleButton)
        header.addStretch(1)
        self.dockButton = qt.QPushButton("Dock")
        self.dockButton.connect("clicked()", self.back_to_dock)
        self.hideButton = qt.QPushButton("Ẩn")
        self.hideButton.connect("clicked()", lambda: self.set_collapsed(True))
        header.addWidget(ui_text.language_button())
        header.addWidget(self.dockButton)
        header.addWidget(self.hideButton)
        outer.addLayout(header)

        self.body = qt.QWidget()
        body_layout = qt.QVBoxLayout(self.body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(6)
        self.stepLabel = qt.QLabel("")
        self.stepLabel.setObjectName("WizardStep")
        body_layout.addWidget(self.stepLabel)

        chips = qt.QHBoxLayout()
        chips.setSpacing(3)
        self.stepButtons = []
        for i in range(len(self.w._steps)):
            chip = qt.QPushButton(str(i + 1))
            chip.setObjectName("StepChip")
            chip.setCheckable(True)
            chip.connect("clicked()", lambda i=i: self.go_to(i))
            chips.addWidget(chip)
            self.stepButtons.append(chip)
        body_layout.addLayout(chips)

        self.stack = qt.QStackedWidget()
        self.scroll = qt.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.stack)
        # Never scroll sideways. With larger system fonts (125 % scaling) a page got wider
        # than the frame, and Qt scrolled right to show a focused combo box: the table lost its
        # name column and every hint its first words (doctor's screen, 2026-12-05).
        hbar = self.scroll.horizontalScrollBar()
        hbar.connect("valueChanged(int)", lambda value, bar=hbar: bar.setValue(0) if value else None)
        body_layout.addWidget(self.scroll, 1)

        footer = qt.QHBoxLayout()
        self.prevButton = qt.QPushButton("← Trước")
        self.prevButton.connect("clicked()", lambda: self.go_to(self.index - 1))
        self.nextButton = qt.QPushButton("Sau →")
        self.nextButton.connect("clicked()", lambda: self.go_to(self.index + 1))
        self.closeButton = qt.QPushButton("Đóng")
        self.closeButton.connect("clicked()", self.close)
        footer.addWidget(self.prevButton)
        footer.addWidget(self.nextButton)
        footer.addWidget(self.closeButton)
        body_layout.addLayout(footer)
        self.statusSlot = qt.QVBoxLayout()
        body_layout.addLayout(self.statusSlot)
        outer.addWidget(self.body, 1)
        self.frame.hide()

        self.pill = qt.QPushButton("Trạm U Não (N)", self.host)
        self.pill.setStyleSheet(
            "QPushButton { background-color: rgba(24, 34, 46, 235); color: #ffffff; border: 1px solid #4a7ec7;"
            " border-radius: 6px; padding: 6px 12px; font-size: 12px; font-weight: 700; }"
            "QPushButton:hover { background-color: #1f6feb; }")
        # show_floating (not set_collapsed) so N is taken back from the 3D viewer panel.
        self.pill.connect("clicked()", lambda: self.show_floating())
        self.pill.hide()

        self.hint = qt.QLabel(
            "N: ẩn / hiện menu   ·   Ctrl + cuộn: phóng to   ·   Shift + rê chuột: con trỏ chữ thập", self.host)
        self.hint.setAttribute(qt.Qt.WA_TransparentForMouseEvents, True)
        self.hint.setStyleSheet("QLabel { background-color: rgba(12, 19, 24, 175); color: #9aa7b5;"
                                " border-radius: 4px; padding: 3px 8px; font-size: 11px; }")
        self.hint.hide()

        self.shortcut = qt.QShortcut(qt.QKeySequence("N"), self.host)
        self.shortcut.setContext(qt.Qt.WindowShortcut)
        self.shortcut.connect("activated()", lambda: self.set_collapsed(not self.collapsed))
        self.shortcut.setEnabled(False)
        # The step pages live in this frame while it is shown; pill and hint sit on the host.
        for root in (self.frame, self.pill, self.hint):
            ui_text.register_root(root)

        self.timer = qt.QTimer()
        self.timer.setInterval(250)
        self.timer.connect("timeout()", self.reposition)

    # -- geometry
    def _viewport_rect(self):
        """(x, y, w, h) of the view area in host coordinates."""
        vp = self._viewport
        if vp is None and slicer.app.layoutManager() is not None:
            vp = slicer.app.layoutManager().viewport()
        if vp is None or vp is self.host:
            return 0, 0, self.host.width, self.host.height
        origin = vp.mapTo(self.host, qt.QPoint(0, 0))
        return origin.x(), origin.y(), vp.width, vp.height

    def reposition(self):
        if not self.active:
            return
        x, y, w, h = self._viewport_rect()
        margin = 12
        width = self.frame.width
        if self.body_folded:
            height = self.titleButton.sizeHint.height() + 20
        else:
            page = self.stack.currentWidget()
            if page is not None:
                # Widen the frame when the page needs it (larger system fonts), up to MAX_WIDTH.
                chrome = self.frame.width - self.scroll.viewport().width
                if not 0 < chrome < self.WIDTH // 2:
                    # Not laid out yet (the viewport still has Qt's default 640 px width).
                    chrome = 40
                needed = max(page.minimumSizeHint.width(), page.minimumWidth)
                width = max(self.WIDTH, min(self.MAX_WIDTH, needed + chrome + 2))
                if width != self.frame.width:
                    self.frame.setFixedWidth(width)
            content = page.sizeHint.height() if page is not None else 200
            # go_to() caps the stack at the page height; opening "Công cụ khác" makes the page
            # taller afterwards, so follow it here (this runs every 250 ms) or it gets clipped.
            if page is not None and self.stack.maximumHeight != max(60, content + 8):
                self.stack.setMaximumHeight(max(60, content + 8))
            height = content + 190
        height = max(120, min(height, h - 2 * margin))
        self.frame.setGeometry(x + w - width - margin, y + margin, width, height)
        self.pill.adjustSize()
        self.pill.move(x + w - self.pill.width - margin, y + margin)
        self.hint.adjustSize()
        self.hint.move(x + margin, y + h - self.hint.height - margin)
        (self.pill if self.collapsed else self.frame).raise_()
        self.hint.raise_()

    # -- page moves
    def _take_pages(self):
        for step in self.w._steps:
            # ctkCollapsibleButton hides all descendant widgets while collapsed; expand BEFORE
            # detaching the page so every button/combo/table inside steps 2..9 becomes visible,
            # then let QStackedWidget manage visibility of only the active page (never show() all pages).
            step["was_collapsed"] = bool(step["box"].collapsed)
            if step["box"].collapsed:
                step["box"].collapsed = False
            step["box_layout"].removeWidget(step["page"])
            self.stack.addWidget(step["page"])
            step["box"].hide()
        status = self.w.statusLabel
        self._status_home = self.w.layout.indexOf(status)
        self.w.layout.removeWidget(status)
        status.setMaximumWidth(self.WIDTH - 24)
        self.statusSlot.addWidget(status)

    def _return_pages(self):
        for step in self.w._steps:
            self.stack.removeWidget(step["page"])
            step["page"].setSizePolicy(qt.QSizePolicy.Preferred, qt.QSizePolicy.Preferred)
            step["box_layout"].addWidget(step["page"])
            step["page"].show()
            step["box"].show()
            if step.get("was_collapsed"):
                step["box"].collapsed = True
        status = self.w.statusLabel
        self.statusSlot.removeWidget(status)
        status.setMaximumWidth(16777215)
        self.w.layout.insertWidget(max(0, self._status_home or 0), status)

    # -- the other floating panel (script 02) also binds N
    @staticmethod
    def _viewer_panel():
        return getattr(slicer, "_tumor3dPanel", None)

    def _set_viewer_shortcut(self, enabled):
        panel = self._viewer_panel()
        shortcut = getattr(panel, "shortcut_n", None)
        if shortcut is not None:
            shortcut.setEnabled(bool(enabled))

    # -- public actions
    def show_floating(self, index=None):
        if not self.active:
            self._take_pages()
            self.active = True
        panel = self._viewer_panel()
        if panel is not None and hasattr(panel, "set_panel_collapsed"):
            if self._viewer_was_collapsed is None:
                self._viewer_was_collapsed = bool(getattr(panel, "panel_collapsed", False))
            panel.set_panel_collapsed(True)
            panel.pill_btn.hide()
            if hasattr(panel, "hint_lbl"):
                panel.hint_lbl.hide()
        self._set_viewer_shortcut(False)
        self.shortcut.setEnabled(True)
        self.collapsed = False
        self.frame.show()
        self.pill.hide()
        self.hint.show()
        self.go_to(self.index if index is None else index)
        self.timer.start()
        self.w.update_mode_bar()

    def go_to(self, index):
        count = len(self.w._steps)
        self.index = max(0, min(count - 1, int(index)))
        if self.active:
            # A stacked widget is as big as its biggest page; ignore the hidden pages so
            # a short step neither scrolls nor gets its wrapped notes clipped.
            for i in range(self.stack.count):
                w_i = self.stack.widget(i)
                policy = qt.QSizePolicy.Preferred if i == self.index else qt.QSizePolicy.Ignored
                w_i.setSizePolicy(policy, policy)
                w_i.setVisible(i == self.index)
            self.stack.setCurrentIndex(self.index)
            cur_page = self.stack.currentWidget()
            if cur_page is not None:
                cur_page.updateGeometry()
                cur_page.adjustSize()
                self.stack.setMinimumHeight(0)
                self.stack.setMaximumHeight(max(60, cur_page.sizeHint.height() + 8))
            self.stack.updateGeometry()
            self.stack.adjustSize()
        title = self.w._steps[self.index]["title"]
        name = title.split(". ", 1)[-1]
        ui_text.set_text(self.stepLabel, f"•  {self.index + 1} / {count}  ·  {name}")
        for i, chip in enumerate(self.stepButtons):
            chip.setChecked(i == self.index)
        self.prevButton.setEnabled(self.index > 0)
        self.nextButton.setEnabled(self.index < count - 1)
        self.reposition()

    def toggle_body(self):
        self.body_folded = not self.body_folded
        self.body.setVisible(not self.body_folded)
        ui_text.set_text(self.titleButton, ("▸ " if self.body_folded else "▾ ") + "Trạm U Não")
        self.reposition()

    def set_collapsed(self, collapsed):
        if not self.active:
            return
        self.collapsed = bool(collapsed)
        self.frame.setVisible(not self.collapsed)
        self.pill.setVisible(self.collapsed)
        self.reposition()

    def hide_for_viewer(self):
        """Step 8 hands the screen to the 3D viewer panel: hide pill & hint cleanly (9 bước button brings us back), give N back."""
        self.set_collapsed(True)
        self.pill.hide()
        self.hint.hide()
        self.shortcut.setEnabled(False)
        self._set_viewer_shortcut(True)
        self._viewer_was_collapsed = None  # the 3D panel has the screen again (step 8 opens it)
        panel = self._viewer_panel()
        if panel is not None and hasattr(panel, "hint_lbl"):
            panel.hint_lbl.show()
            panel.hint_lbl.raise_()

    def back_to_dock(self):
        self._deactivate()
        self.w._set_module_panel_visible(True)
        self.w.set_floating_preference(False)
        self.w._select_module("TramUNao")

    def close(self):
        self._deactivate()

    def _restore_viewer_panel(self):
        """Give the 3D panel (script 02) back the state it had before this menu opened.

        show_floating collapses it and hides its "Trạm 3D (N)" pill; closing or docking this
        menu used to leave it that way, so nothing on screen brought the 3D controls back
        (only the N key) - the doctor's "ẩn rồi chuyển tab thì không hiện lại", 2026-12-13.
        """
        panel = self._viewer_panel()
        was_collapsed = self._viewer_was_collapsed
        self._viewer_was_collapsed = None
        if panel is None or not hasattr(panel, "set_panel_collapsed"):
            return
        panel.set_panel_collapsed(bool(was_collapsed))  # shows the panel, or its pill
        if hasattr(panel, "hint_lbl"):
            panel.hint_lbl.show()
            panel.hint_lbl.raise_()

    def _deactivate(self):
        if self.active:
            self._return_pages()
            self.active = False
        self.timer.stop()
        self.frame.hide()
        self.pill.hide()
        self.hint.hide()
        self.shortcut.setEnabled(False)
        self._set_viewer_shortcut(True)
        self._restore_viewer_panel()
        self.w.update_mode_bar()


# Fibres on the slice views, the way the Dcom viewer draws them (FIBER_SLAB_DEFAULT_MM = 6 in
# webui/src/viewer.js): every streamline piece within half a slab of the slice, projected onto
# it. Slicer's own 2D display only marks where a fibre crosses the plane, a few dots per
# bundle, so the doctor saw no tracts on 2D at all (2026-12-05).
FIBER_SLAB_MM = 6.0
FIBER_SLAB_ATTRIBUTE = "TramUNao.FiberSlab"
ERASER_RADIUS_MM = 3.0
ERASER_NODE_NAME = "Tẩy sợi"


def visible_fibre_bundles():
    """Fibre bundles the 3D view shows (tube or line display on) that hold streamlines."""
    bundles = []
    for node in slicer.util.getNodesByClass("vtkMRMLFiberBundleNode"):
        displays = (node.GetTubeDisplayNode(), node.GetLineDisplayNode())
        polydata = node.GetPolyData()
        if polydata is None or polydata.GetNumberOfLines() == 0:
            continue
        if any(d is not None and d.GetVisibility() for d in displays):
            bundles.append(node)
    return bundles


def _bundle_color(node):
    display = node.GetTubeDisplayNode() or node.GetLineDisplayNode()
    return tuple(display.GetColor()) if display is not None else (0.2, 0.8, 1.0)


def _world_polydata(node):
    """The node's streamlines in RAS, its parent transforms applied."""
    polydata = node.GetPolyData()
    parent = node.GetParentTransformNode()
    if parent is None:
        return polydata
    transform = vtk.vtkGeneralTransform()
    parent.GetTransformToWorld(transform)
    moved = vtk.vtkTransformPolyDataFilter()
    moved.SetTransform(transform)
    moved.SetInputData(polydata)
    moved.Update()
    return moved.GetOutput()


def erase_fibres_near(bundles, point_ras, radius_mm=ERASER_RADIUS_MM):
    """Remove every streamline passing within `radius_mm` of `point_ras`.

    Returns [(bundle, polydata before)] for undo; bundles with nothing near are untouched.
    """
    import numpy as np
    from vtk.util.numpy_support import vtk_to_numpy
    removed = []
    for node in bundles:
        polydata = node.GetPolyData()
        if polydata is None or polydata.GetNumberOfLines() == 0:
            continue
        point = list(point_ras)
        parent = node.GetParentTransformNode()
        if parent is not None:
            from_world = vtk.vtkGeneralTransform()
            parent.GetTransformFromWorld(from_world)
            point = list(from_world.TransformPoint(point))
        points = vtk_to_numpy(polydata.GetPoints().GetData())
        near = ((points - np.asarray(point)) ** 2).sum(axis=1) <= radius_mm ** 2
        if not near.any():
            continue
        lines = polydata.GetLines()
        offsets = vtk_to_numpy(lines.GetOffsetsArray())
        connectivity = vtk_to_numpy(lines.GetConnectivityArray())
        line_of_entry = np.repeat(np.arange(lines.GetNumberOfCells()), np.diff(offsets))
        hit = np.unique(line_of_entry[near[connectivity]])
        if hit.size == 0:
            continue
        before = vtk.vtkPolyData()
        before.DeepCopy(polydata)
        after = vtk.vtkPolyData()
        after.DeepCopy(polydata)
        after.BuildLinks()
        first_line = after.GetNumberOfVerts()  # cell ids count vertices before lines
        for line in hit:
            after.DeleteCell(int(first_line + line))
        after.RemoveDeletedCells()
        node.SetAndObservePolyData(after)
        removed.append((node, before))
    return removed


class FiberSlabOverlay:
    """Draws the visible fibre bundles on every slice view as a slab of streamlines.

    One hidden model per slice view holds the streamline pieces within half a slab of that
    slice, shown only in that view in Projection mode, coloured like the bundles in 3D.
    It follows slice moves (slice node events, throttled) and bundle changes (a 1 s check
    of which bundles are shown, their colour and their data).
    """

    def __init__(self, slab_mm=FIBER_SLAB_MM):
        self.slab_mm = float(slab_mm)
        self.enabled = False
        self._merged = None
        self._signature = None
        self._models = {}
        self._observed = []
        self._timer = qt.QTimer()
        self._timer.setSingleShot(True)
        self._timer.setInterval(80)
        self._timer.connect("timeout()", self.update)
        self._poll = qt.QTimer()
        self._poll.setInterval(1000)
        self._poll.connect("timeout()", self._check_bundles)

    def set_enabled(self, on):
        self.enabled = bool(on)
        self._unobserve()
        if self.enabled:
            for slice_node in slicer.util.getNodesByClass("vtkMRMLSliceNode"):
                tag = slice_node.AddObserver(vtk.vtkCommand.ModifiedEvent, lambda *_args: self.schedule())
                self._observed.append((slice_node, tag))
            self._signature = None
            self._poll.start()
            self.update()
        else:
            self._poll.stop()
            self._timer.stop()
            self._remove_models()

    def set_slab(self, mm):
        self.slab_mm = max(1.0, min(40.0, float(mm)))
        if self.enabled:
            self.update()

    def schedule(self):
        if self.enabled:
            self._timer.start()

    def invalidate(self):
        self._signature = None
        self.schedule()

    @staticmethod
    def _bundle_signature(bundles):
        return tuple((node.GetID(), node.GetPolyData().GetMTime(), _bundle_color(node),
                      node.GetParentTransformNode().GetID() if node.GetParentTransformNode() else "")
                     for node in bundles)

    def _check_bundles(self):
        if self.enabled and self._bundle_signature(visible_fibre_bundles()) != self._signature:
            self.update()

    def update(self):
        if not self.enabled:
            return
        bundles = visible_fibre_bundles()
        signature = self._bundle_signature(bundles)
        if signature != self._signature:
            self._merged = self._merge(bundles) if bundles else None
            self._signature = signature
        if self._merged is None:
            self._remove_models()
            return
        half = self.slab_mm / 2.0
        for slice_node in slicer.util.getNodesByClass("vtkMRMLSliceNode"):
            matrix = slice_node.GetSliceToRAS()
            normal = [matrix.GetElement(row, 2) for row in range(3)]
            vtk.vtkMath.Normalize(normal)
            plane = vtk.vtkPlane()
            plane.SetNormal(normal)
            plane.SetOrigin([matrix.GetElement(row, 3) for row in range(3)])
            above = vtk.vtkClipPolyData()  # keeps the side where the plane value exceeds -half
            above.SetInputData(self._merged)
            above.SetClipFunction(plane)
            above.SetValue(-half)
            inside = vtk.vtkClipPolyData()
            inside.SetInputConnection(above.GetOutputPort())
            inside.SetClipFunction(plane)
            inside.SetValue(half)
            inside.InsideOutOn()
            inside.Update()
            slab = vtk.vtkPolyData()
            slab.DeepCopy(inside.GetOutput())
            self._model_for(slice_node).SetAndObservePolyData(slab)

    @staticmethod
    def _merge(bundles):
        append = vtk.vtkAppendPolyData()
        for node in bundles:
            source = _world_polydata(node)
            lines = vtk.vtkPolyData()
            lines.SetPoints(source.GetPoints())
            lines.SetLines(source.GetLines())
            colors = vtk.vtkUnsignedCharArray()
            colors.SetName("Color")
            colors.SetNumberOfComponents(3)
            colors.SetNumberOfTuples(source.GetNumberOfPoints())
            for component, value in enumerate(_bundle_color(node)):
                colors.FillComponent(component, int(round(255 * value)))
            lines.GetPointData().SetScalars(colors)
            append.AddInputData(lines)
        append.Update()
        merged = vtk.vtkPolyData()
        merged.DeepCopy(append.GetOutput())
        return merged

    def _model_for(self, slice_node):
        model = self._models.get(slice_node.GetID())
        if model is not None and model.GetScene() is not None:
            return model
        model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", f"Sợi DTI trên lát {slice_node.GetName()}")
        model.SetHideFromEditors(True)
        model.SetAttribute(FIBER_SLAB_ATTRIBUTE, "1")
        model.CreateDefaultDisplayNodes()
        display = model.GetDisplayNode()
        display.SetVisibility3D(False)
        display.SetVisibility2D(True)
        display.SetSliceDisplayModeToProjection()
        display.AddViewNodeID(slice_node.GetID())
        display.SetActiveScalar("Color", vtk.vtkAssignAttribute.POINT_DATA)
        display.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseDirectMapping)
        display.SetScalarVisibility(True)
        display.SetSliceIntersectionThickness(1)
        display.SetSliceIntersectionOpacity(0.9)
        self._models[slice_node.GetID()] = model
        return model

    def models(self):
        return {node_id: model for node_id, model in self._models.items() if model.GetScene() is not None}

    def _remove_models(self):
        for model in self._models.values():
            if model.GetScene() is not None:
                slicer.mrmlScene.RemoveNode(model)
        self._models = {}

    def _unobserve(self):
        for node, tag in self._observed:
            node.RemoveObserver(tag)
        self._observed = []


def disable_dicom_plugin(plugin_name):
    """Add a plugin to Slicer's disabled DICOM plugins; returns True if the setting changed.

    Slicer reads this setting as a QSettings array (DICOM.py onPluginStateChanged,
    DICOMUtils.getEnabledPlugins). The plain key "DICOM/disabledPlugins/<name>" that
    slicerrc.py used to write is ignored, so GE structural series kept loading as
    "- as DWI Volume" and step 1 tagged T1C, T2 and FLAIR as DWI (archive case, 2026-12-01).
    """
    settings = qt.QSettings()
    disabled = []
    if settings.contains("DICOM/disabledPlugins/size"):
        size = settings.beginReadArray("DICOM/disabledPlugins")
        for index in range(size):
            settings.setArrayIndex(index)
            disabled.extend(str(key) for key in settings.allKeys())
        settings.endArray()
    if plugin_name in disabled:
        return False
    disabled.append(plugin_name)
    settings.beginWriteArray("DICOM/disabledPlugins")
    for key in settings.allKeys():  # also drops the ignored plain key
        settings.remove(key)
    for index, name in enumerate(disabled):
        settings.setArrayIndex(index)
        settings.setValue(name, "disabled")
    settings.endArray()
    return True


class TramUNao(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        # Structural GE/Siemens MR must load as scalar volumes, also without .slicerrc.py.
        try:
            disable_dicom_plugin("DICOMDiffusionVolumePlugin")
        except Exception as exc:
            logging.warning(f"Could not disable DICOMDiffusionVolumePlugin: {exc}")
        self.parent.title = tr("Trạm U Não")
        self.parent.categories = [tr("Thần kinh")]
        self.parent.dependencies = []
        self.parent.contributors = ["Son Van Bui (Hanoi Medical University Hospital)"]
        self.parent.helpText = tr(
            "Đi lần lượt 9 bước cho một ca u não: nạp ca và gán vai trò chuỗi xung, tiền xử lý, "
            "phân đoạn u, định lượng, mạch máu và giải phẫu, DTI, kế hoạch mổ, hiển thị 3D, xuất kết quả."
        )
        self.parent.acknowledgementText = tr("Dựng trên 3D Slicer và các tiện ích mở rộng của cộng đồng Slicer.")


# ---------------------------------------------------------------------------- logic
class TramUNaoLogic(ScriptedLoadableModuleLogic):
    """Scene operations, kept free of widgets so the self-test can call them."""

    # -- series roles
    @staticmethod
    def case_volumes():
        out = []
        for node in slicer.util.getNodesByClass("vtkMRMLVolumeNode"):
            if node.IsA("vtkMRMLLabelMapVolumeNode") or node.GetHideFromEditors():
                continue
            if node.GetImageData() is None:
                continue
            out.append(node)
        return out

    @staticmethod
    def dicom_tag(node, tag):
        uids = (node.GetAttribute("DICOM.instanceUIDs") or "").split()
        if not uids or slicer.dicomDatabase is None:
            return ""
        try:
            path = slicer.dicomDatabase.fileForInstance(uids[0])
            return slicer.dicomDatabase.fileValue(path, tag) if path else ""
        except Exception:
            return ""

    def guess_role(self, node):
        if node.IsA("vtkMRMLDiffusionWeightedVolumeNode") and "as dwi volume" not in node.GetName().lower():
            return "DTI"
        description = self.dicom_tag(node, "0008,103e") or ""
        modality = self.dicom_tag(node, "0008,0060") or ""
        return series_roles.guess_role(f"{node.GetName()} {description}", modality)

    def role_of(self, node):
        return node.GetAttribute(ROLE_ATTRIBUTE) or ""

    def set_role(self, node, role):
        node.SetAttribute(ROLE_ATTRIBUTE, role)

    def assign_roles(self, overwrite=False):
        for node in self.case_volumes():
            if overwrite or not self.role_of(node):
                self.set_role(node, self.guess_role(node))

    @staticmethod
    def study_item(node):
        """Subject-hierarchy parent (the DICOM study) of a volume; the scene root for files."""
        sh = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(slicer.mrmlScene)
        item = sh.GetItemByDataNode(node)
        return sh.GetItemParent(item) if item else 0

    def volume_for_role(self, role, same_study_as=None):
        """Largest volume with that role; with `same_study_as`, only from that volume's study.

        Case folders on this machine hold several examinations of one patient (up to five
        dates); the AI must never pair a T1C from one date with a FLAIR from another.
        """
        study = self.study_item(same_study_as) if same_study_as is not None else None
        candidates = []
        for node in self.case_volumes():
            if study is not None and self.study_item(node) != study:
                continue
            image = node.GetImageData()
            candidates.append((node.GetID(), self.role_of(node), image.GetNumberOfPoints() if image else 0))
        node_id = series_roles.best_volume_for_role(candidates, role)
        return slicer.mrmlScene.GetNodeByID(node_id) if node_id else None

    # -- preprocessing
    def register_rigid(self, fixed, moving):
        transform = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode", f"Đăng ký {moving.GetName()}")
        params = {
            "fixedVolume": fixed.GetID(),
            "movingVolume": moving.GetID(),
            "linearTransform": transform.GetID(),
            "useRigid": True,
            "initializeTransformMode": "useMomentsAlign",
            "samplingPercentage": 0.02,
        }
        cli = slicer.cli.runSync(slicer.modules.brainsfit, None, params)
        failed = cli.GetStatus() & cli.ErrorsMask
        error_text = cli.GetErrorText() if failed else ""
        slicer.mrmlScene.RemoveNode(cli)
        if failed:
            slicer.mrmlScene.RemoveNode(transform)
            raise RuntimeError(f"BRAINSFit lỗi với {moving.GetName()}: {error_text}")
        moving.SetAndObserveTransformNodeID(transform.GetID())
        return transform

    def bias_correct(self, volume):
        out = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", f"{volume.GetName()} N4")
        cli = slicer.cli.runSync(slicer.modules.n4itkbiasfieldcorrection, None,
                                 {"inputImageName": volume.GetID(), "outputImageName": out.GetID()})
        failed = cli.GetStatus() & cli.ErrorsMask
        slicer.mrmlScene.RemoveNode(cli)
        if failed:
            slicer.mrmlScene.RemoveNode(out)
            raise RuntimeError(f"N4 lỗi với {volume.GetName()}")
        role = self.role_of(volume)
        if role:
            self.set_role(out, role)
            self.set_role(volume, "KHAC")
        return out

    def registration_movers(self, fixed):
        """Series with a role, from `fixed`'s own examination, still to be aligned onto it.

        Other examinations stay where they are: hardening a post-operative series onto a
        pre-operative T1C would silently move it (review of 2026-12-03).
        """
        study = self.study_item(fixed)
        return [n for n in self.case_volumes()
                if n is not fixed and n.IsA("vtkMRMLScalarVolumeNode")
                and not n.IsA("vtkMRMLDiffusionWeightedVolumeNode")
                and self.role_of(n) not in ("", "KHAC", "DTI")
                and self.study_item(n) == study
                and n.GetAttribute(REGISTERED_ATTRIBUTE) != fixed.GetID()]

    def align_onto(self, fixed, moving):
        """Rigid registration, hardened, remembered on the node so it is never done twice."""
        if moving is fixed or moving.GetAttribute(REGISTERED_ATTRIBUTE) == fixed.GetID():
            return False
        self.register_rigid(fixed, moving)
        moving.HardenTransform()
        moving.SetAttribute(REGISTERED_ATTRIBUTE, fixed.GetID())
        return True

    # -- one-click AI tumour segmentation (MONAIAuto3DSeg BraTS models)
    @staticmethod
    def monai_logic():
        try:
            import MONAIAuto3DSeg
        except ImportError:
            raise RuntimeError("Chưa có tiện ích MONAIAuto3DSeg. Chạy cai_extension.bat rồi khởi động lại Slicer.")
        return MONAIAuto3DSeg.MONAIAuto3DSegLogic()

    @staticmethod
    def cuda_available():
        try:
            import PyTorchUtils
            return bool(PyTorchUtils.PyTorchUtilsLogic().cuda)
        except Exception:
            return False

    def ai_plan(self, model_inputs, reference):
        """[(wanted_role, used_role)] for the model inputs, from the step 1 roles of the
        series in the reference's own study."""
        study = self.study_item(reference)
        roles = [self.role_of(n) for n in self.case_volumes() if self.study_item(n) == study]
        return ai_tumor.plan_inputs(model_inputs, roles)

    def examinations(self):
        """[(sort key, label, T1C)] one per study that has a T1C, oldest first.

        The key is the DICOM StudyDate + StudyTime the DICOM loader writes on the study
        item (case 38 had a pre- and a post-operative examination on the same day).
        """
        sh = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(slicer.mrmlScene)
        constants = slicer.vtkMRMLSubjectHierarchyConstants
        found = {}
        for node in self.case_volumes():
            if self.role_of(node) != "T1C":
                continue
            study = self.study_item(node)
            if study in found:
                continue
            date = sh.GetItemAttribute(study, constants.GetDICOMStudyDateAttributeName()) if study else ""
            time_of_day = sh.GetItemAttribute(study, constants.GetDICOMStudyTimeAttributeName()) if study else ""
            label = ai_tumor.display_date(date) or (sh.GetItemName(study) if study else node.GetName())
            if date and time_of_day:
                label += f" {time_of_day[:2]}:{time_of_day[2:4]}"
            found[study] = ((date or "") + (time_of_day or ""), (label, self.volume_for_role("T1C", same_study_as=node)))
        return [(key, label, t1c) for key, (label, t1c) in ai_tumor.order_examinations(list(found.values()))]

    def ai_reference(self, preferred=None, model_inputs=None):
        """The T1C the AI works on.

        With several examinations loaded, the T1C whose own study has the most of the
        series the model needs wins (archive case 38, 2026-12-02: two equal T1C, the one
        picked first came from an examination without T1 and T2, so two inputs were
        stand-ins). Ties go to `preferred` (step 2's reference), then to the larger volume.
        No post-contrast series at all: the largest T1.
        """
        candidates = [n for n in self.case_volumes() if self.role_of(n) == "T1C"]
        if not candidates:
            return self.volume_for_role("T1")

        def score(node):
            covered = 0
            if model_inputs:
                covered = sum(1 for wanted, used in self.ai_plan(model_inputs, node) if used == wanted)
            image = node.GetImageData()
            return (covered, node is preferred, image.GetNumberOfPoints() if image else 0)
        return max(candidates, key=score)

    @staticmethod
    def _work_volume(name):
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", name)
        node.SetHideFromEditors(True)  # keeps it out of step 1's table and every combo box
        node.SetAttribute(AI_WORK_ATTRIBUTE, "1")
        return node

    def work_grid(self, reference, spacing=AI_GRID_MM):
        """The voxel grid the AI works on: the reference itself when it is already about
        1 mm, else an empty volume covering the same box at `spacing` mm.

        BraTS models are trained at 1 mm and HD-BET works at 1.5 mm; feeding them the
        0.49 mm GE BRAVO grid (512 x 512 x 180) only made both slower (clinical case,
        2026-12-02). The result is mapped back onto the reference for measuring.
        """
        import math
        current = reference.GetSpacing()
        if min(current) >= 0.9 * spacing:
            return reference
        dims = reference.GetImageData().GetDimensions()
        new_dims = [max(1, int(math.ceil(d * s / spacing))) for d, s in zip(dims, current)]
        image = vtk.vtkImageData()
        image.SetDimensions(new_dims)
        image.AllocateScalars(vtk.VTK_SHORT, 1)
        image.GetPointData().GetScalars().Fill(0)
        grid = self._work_volume("AI lưới 1 mm")
        grid.SetAndObserveImageData(image)
        direction = vtk.vtkMatrix4x4()
        reference.GetIJKToRASDirectionMatrix(direction)
        grid.SetIJKToRASDirectionMatrix(direction)
        grid.SetSpacing(spacing, spacing, spacing)
        # Same outer corner: voxel centres sit half a voxel inside it on both grids.
        origin = list(reference.GetOrigin())
        for axis in range(3):
            shift = (spacing - current[axis]) / 2.0
            for row in range(3):
                origin[row] += direction.GetElement(row, axis) * shift
        grid.SetOrigin(origin)
        return grid

    def resample_onto(self, reference, volume, name):
        """A hidden copy of `volume` on the reference voxel grid.

        MONAIAuto3DSeg stacks its inputs by array shape only (it resizes, it does not
        resample by geometry), so every input must already share the reference grid.
        """
        out = self._work_volume(name)
        params = {
            "inputVolume": volume.GetID(),
            "referenceVolume": reference.GetID(),
            "outputVolume": out.GetID(),
            "pixelType": "float",
            "interpolationMode": "Linear",
        }
        # update_display=False: otherwise each hidden work copy ("AI T1C", "AI T2", ...)
        # became the slice views' background while the AI ran (doctor's case, 2026-12-05).
        cli = slicer.cli.runSync(slicer.modules.brainsresample, None, params, update_display=False)
        failed = cli.GetStatus() & cli.ErrorsMask
        slicer.mrmlScene.RemoveNode(cli)
        if failed:
            slicer.mrmlScene.RemoveNode(out)
            raise RuntimeError(f"Không đưa được {volume.GetName()} về lưới ảnh chuẩn")
        return out

    @staticmethod
    def apply_mask(volume, mask_array):
        import numpy as np
        array = slicer.util.arrayFromVolume(volume)
        array[np.asarray(mask_array) == 0] = 0
        slicer.util.arrayFromVolumeModified(volume)

    @staticmethod
    def ensure_ai_packages(monai_logic):
        """Install MONAI on first use, plus pynrrd: MONAI 1.6 no longer pulls it in through
        the extras the extension asks for, and the inference script then fails on
        `import nrrd` (seen on this machine, 2026-12-01)."""
        import importlib.util
        if importlib.util.find_spec("monai") is None:
            monai_logic.setupPythonRequirements()
        if importlib.util.find_spec("nrrd") is None:
            slicer.util.pip_install("pynrrd")
        monai_logic.DEPENDENCY_HANDLER.dependenciesInstalled = True

    @staticmethod
    def hd_bet_parent():
        """Folder holding the HD_BET package; HDBrainExtraction installs it on first use."""
        import importlib.util
        try:
            import HDBrainExtractionTool
        except ImportError:
            raise RuntimeError("Chưa có tiện ích HDBrainExtraction để tách sọ.")
        parent = os.path.dirname(slicer.util.modulePath("HDBrainExtractionTool"))
        if parent not in sys.path:
            sys.path.insert(0, parent)
        if importlib.util.find_spec("HD_BET") is None or importlib.util.find_spec("batchgenerators") is None:
            HDBrainExtractionTool.HDBrainExtractionToolLogic().setupPythonRequirements()
        return parent

    @staticmethod
    def hd_bet_ready():
        """True when HD-BET is installed, so a background strip never triggers a download."""
        import importlib.util
        try:
            import HDBrainExtractionTool  # noqa: F401
        except ImportError:
            return False
        parent = os.path.dirname(slicer.util.modulePath("HDBrainExtractionTool"))
        return os.path.isdir(os.path.join(parent, "HD_BET")) and importlib.util.find_spec("batchgenerators") is not None

    @staticmethod
    def cached_brain_mask(reference):
        """The brain mask already computed for this T1C, or None."""
        for node in slicer.util.getNodesByClass("vtkMRMLLabelMapVolumeNode"):
            if node.GetAttribute(BRAIN_MASK_ATTRIBUTE) == reference.GetID():
                return node
        return None

    @staticmethod
    def remove_ai_work_nodes():
        for node in slicer.util.getNodesByClass("vtkMRMLVolumeNode"):
            if node.GetAttribute(AI_WORK_ATTRIBUTE) == "1":
                slicer.mrmlScene.RemoveNode(node)

    @staticmethod
    def segment_has_voxels(segmentation_node, segment_id, reference):
        return bool(slicer.util.arrayFromSegmentBinaryLabelmap(segmentation_node, segment_id, reference).any())

    def import_ai_segments(self, ai_segmentation, target, reference, label_by_id=None):
        """Copy the AI output into the TramUNao segments; returns {target name: voxels}.

        `label_by_id` maps the AI segment IDs to the model's label values (MONAIAuto3DSeg
        names each segment after its labels.csv row: 1 Necrosis, 2 Edema, 3 Neoplasm).
        Only the segments the AI produces are overwritten; anything drawn in the others
        (for example haemorrhage) stays as it was.
        """
        import numpy as np
        label_by_id = label_by_id or {}
        merged = {}
        source = ai_segmentation.GetSegmentation()
        for index in range(source.GetNumberOfSegments()):
            segment_id = source.GetNthSegmentID(index)
            segment = source.GetSegment(segment_id)
            name = ai_tumor.target_for_ai_segment(label_by_id.get(segment_id, -1),
                                                  f"{segment_id} {segment.GetName()}")
            if name is None:
                continue
            mask = slicer.util.arrayFromSegmentBinaryLabelmap(ai_segmentation, segment_id, reference).astype(np.uint8)
            merged[name] = mask if name not in merged else np.maximum(merged[name], mask)
        segmentation = target.GetSegmentation()
        counts = {}
        for name, mask in merged.items():
            target_id = segmentation.GetSegmentIdBySegmentName(name)
            if not target_id:
                continue
            mask = self.smooth_upsampled(mask, reference)
            slicer.util.updateSegmentBinaryLabelmapFromArray(mask, target, target_id, reference)
            counts[name] = int(mask.sum())
        return counts

    @staticmethod
    def smooth_upsampled(mask, reference, source_mm=AI_GRID_MM):
        """Round off the staircase an AI mask from the 1 mm grid leaves on a finer T1C.

        Copying 1 mm labels onto a 0.49 mm BRAVO repeats every AI voxel 2 x 2 times, so
        outlines and surfaces showed 1 mm steps that the display smoothing, sized for the
        T1C voxel, cannot remove (doctor's screen, 2026-12-05). A Gaussian of half the AI
        voxel, cut at 0.5, keeps what the 1 mm grid resolved and drops the steps; the
        volume moves by about 1 %. Masks already on a grid of about 1 mm are left alone.
        """
        import numpy as np
        from scipy import ndimage
        spacing = np.array(reference.GetSpacing()[::-1], dtype=float)  # array order k, j, i
        if spacing.min() >= 0.9 * source_mm or not mask.any():
            return mask
        sigma = 0.5 * source_mm / spacing
        pad = np.ceil(4 * sigma).astype(int) + 1
        box = ndimage.find_objects(mask.astype(np.uint8))[0]
        box = tuple(slice(max(0, s.start - p), min(n, s.stop + p)) for s, p, n in zip(box, pad, mask.shape))
        blurred = ndimage.gaussian_filter(mask[box].astype(np.float32), sigma=sigma, mode="constant")
        result = np.zeros_like(mask, dtype=np.uint8)
        result[box] = blurred >= 0.5
        return result

    # -- segmentation
    def create_tumor_segmentation(self, reference, name="U não"):
        seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", name)
        seg.CreateDefaultDisplayNodes()
        seg.SetReferenceImageGeometryParameterFromVolumeNode(reference)
        segmentation = seg.GetSegmentation()
        for seg_name, color in TUMOR_SEGMENTS:
            segmentation.AddEmptySegment("", seg_name, list(color))
        display = seg.GetDisplayNode()
        edema_id = segmentation.GetSegmentIdBySegmentName("Phù quanh u")
        if display and edema_id:
            display.SetSegmentOpacity3D(edema_id, 0.25)
        self.smooth_display(seg)
        return seg

    @staticmethod
    def smooth_display(segmentation_node, smoothing=SURFACE_SMOOTHING):
        """Draw segments as smoothed surfaces in the slice views and in 3D.

        Without this the slice views draw the binary labelmap, whose outline is a voxel
        staircase (rule B1 in QUY_TAC_VA_CAI_DAT.md, already applied by scripts 00/02/03).
        The labelmap stays the source representation: measurements and the editor read it,
        only the drawing changes. Every edit of the labelmap drops the surface and Segment
        Editor switches the slice views back to the labelmap while it edits, so the widget
        calls this again when the user leaves Segment Editor (refresh_smooth_display).
        """
        segmentation_node.SetAttribute(SMOOTH_ATTRIBUTE, "1")
        segmentation = segmentation_node.GetSegmentation()
        closed = slicer.vtkSegmentationConverter.GetSegmentationClosedSurfaceRepresentationName()
        changed = segmentation.GetConversionParameter("Smoothing factor") != smoothing
        segmentation.SetConversionParameter("Smoothing factor", smoothing)
        segmentation.SetConversionParameter("Decimation factor", "0.0")
        segmentation.SetConversionParameter("Compute surface normals", "1")
        if changed and segmentation.ContainsRepresentation(closed):
            # A surface built with other parameters is not rebuilt on its own.
            segmentation.RemoveRepresentation(closed)
        segmentation_node.CreateClosedSurfaceRepresentation()
        display = segmentation_node.GetDisplayNode()
        if display is not None:
            display.SetPreferredDisplayRepresentationName2D(closed)
            display.SetPreferredDisplayRepresentationName3D(closed)
            display.SetSliceIntersectionThickness(1)
        return segmentation_node

    # -- measurements
    @staticmethod
    def _ijk_to_ras(volume):
        m = vtk.vtkMatrix4x4()
        volume.GetIJKToRASMatrix(m)
        return [[m.GetElement(r, c) for c in range(4)] for r in range(4)]

    def measure(self, segmentation_node, reference):
        rows = []
        segmentation = segmentation_node.GetSegmentation()
        ijk_to_ras = self._ijk_to_ras(reference)
        for index in range(segmentation.GetNumberOfSegments()):
            segment_id = segmentation.GetNthSegmentID(index)
            mask = slicer.util.arrayFromSegmentBinaryLabelmap(segmentation_node, segment_id, reference)
            values = measurements.summarize(mask, ijk_to_ras)
            values["name"] = segmentation.GetSegment(segment_id).GetName()
            # The D1 / D2 lines of the same despeckled mask the table numbers come from.
            values["lines"] = measurements.axial_diameter_lines(
                measurements.without_specks(mask, ijk_to_ras), ijk_to_ras)
            rows.append(values)
        return rows

    @staticmethod
    def show_diameter_lines(row):
        """Draw D1 and D2 of one measured segment as two locked ruler lines (any older
        TramUNao lines are replaced) and bring every slice view to them.
        Returns the two line nodes, or None for an empty segment."""
        for node in slicer.util.getNodesByClass("vtkMRMLMarkupsLineNode"):
            if node.GetAttribute(DIAMETER_LINE_ATTRIBUTE) == "1":
                slicer.mrmlScene.RemoveNode(node)
        lines = row.get("lines")
        if not lines:
            return None
        made = []
        for key, colour in (("d1", (1.0, 0.85, 0.1)), ("d2", (0.2, 0.9, 1.0))):
            # Plain "D1" / "D2": the label font of the slice views has no Vietnamese glyphs
            # ("U ngấm thuốc" showed as "U ngm thuc", case 37, 2026-12-03).
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", key.upper())
            node.SetAttribute(DIAMETER_LINE_ATTRIBUTE, "1")
            node.SetAttribute("TramUNao.Segment", row["name"])
            for point in lines[key]:
                node.AddControlPoint(vtk.vtkVector3d(*point))
            node.SetLocked(True)
            node.CreateDefaultDisplayNodes()
            display = node.GetDisplayNode()
            if display is not None:
                display.SetSelectedColor(colour)
                display.SetColor(colour)
                # A ruler floating through the 3D head only clutters it (doctor's screen, 2026-12-05).
                display.SetVisibility3D(False)
            made.append(node)
        a, b = lines["d1"]
        centre = [(a[i] + b[i]) / 2.0 for i in range(3)]
        slicer.modules.markups.logic().JumpSlicesToLocation(centre[0], centre[1], centre[2], True)
        return made

    @staticmethod
    def write_table(rows, name="Định lượng u"):
        table_node = slicer.mrmlScene.GetFirstNodeByName(name)
        if table_node is None or not table_node.IsA("vtkMRMLTableNode"):
            table_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", name)
        table = table_node.GetTable()
        table.Initialize()
        names = vtk.vtkStringArray()
        names.SetName("Phân đoạn")
        columns = [
            ("volume_ml", "Thể tích (ml)"),
            ("axial_d1_mm", "Đường kính lớn nhất trục ngang (mm)"),
            ("axial_d2_mm", "Đường kính vuông góc (mm)"),
            ("axial_product_mm2", "Tích hai đường kính (mm²)"),
            ("max_3d_mm", "Đường kính 3D lớn nhất (mm)"),
        ]
        arrays = []
        for _key, label in columns:
            arr = vtk.vtkDoubleArray()
            arr.SetName(label)
            arrays.append(arr)
        for row in rows:
            names.InsertNextValue(row["name"])
            for arr, (key, _label) in zip(arrays, columns):
                arr.InsertNextValue(round(float(row[key]), 2))
        table.AddColumn(names)
        for arr in arrays:
            table.AddColumn(arr)
        table_node.Modified()
        return table_node

    # -- export
    @staticmethod
    def export_stl(segmentation_node, folder):
        TramUNaoLogic.smooth_display(segmentation_node)
        ok = slicer.vtkSlicerSegmentationsModuleLogic.ExportSegmentsClosedSurfaceRepresentationToFiles(
            folder, segmentation_node, None, "STL")
        if not ok:
            raise RuntimeError("Xuất STL không thành công")
        return sorted(f for f in os.listdir(folder) if f.lower().endswith(".stl"))

    # -- display
    @staticmethod
    def show_volume_rendering(volume, preset_name="MR-Default"):
        vr_logic = slicer.modules.volumerendering.logic()
        display = vr_logic.CreateDefaultVolumeRenderingNodes(volume)
        preset = vr_logic.GetPresetByName(preset_name)
        if preset is not None:
            display.GetVolumePropertyNode().Copy(preset)
        for view in slicer.util.getNodesByClass("vtkMRMLViewNode"):
            # Jittered rays remove the "wood grain" rings on thick-slice MRI.
            view.SetVolumeRenderingSurfaceSmoothing(True)
            view.SetVolumeRenderingQuality(slicer.vtkMRMLViewNode.Normal)
            view.SetVolumeRenderingOversamplingFactor(2.0)
        display.SetVisibility(True)
        return display


# ---------------------------------------------------------------------------- widget
class TramUNaoWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    def __init__(self, parent=None):
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)

    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = TramUNaoLogic()
        self._role_rows = []
        self._steps = []
        self.wizard = None

        # Mode bar: switch between this dock and the floating menu over the views.
        self.modeNote = qt.QLabel("Các bước đang ở menu nổi trên khung ảnh (phím N để ẩn/hiện).")
        self.modeNote.wordWrap = True
        self.layout.addWidget(self.modeNote)
        self.modeButton = self._button("Menu nổi", self.on_toggle_floating)
        mode_row = qt.QHBoxLayout()
        mode_row.addWidget(self.modeButton, 1)
        mode_row.addWidget(ui_text.language_button())
        self.layout.addLayout(mode_row)

        self._build_step1()
        self._build_step2()
        self._build_step3()
        self._build_step4()
        self._build_step5()
        self._build_step6()
        self._build_step7()
        self._build_step8()
        self._build_step9()

        self.statusLabel = qt.QLabel("")
        self.statusLabel.wordWrap = True
        self.layout.addWidget(self.statusLabel)
        self.layout.addStretch(1)
        ui_text.register_root(self.parent)

        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.NodeAddedEvent, self._on_scene_changed)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.NodeRemovedEvent, self._on_scene_changed)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndCloseEvent, self._on_scene_changed)
        self._refresh_pending = False
        self._watch_module_changes()
        self.refresh_roles()
        self.update_mode_bar()

    def cleanup(self):
        if getattr(self, "_ai_job", None) is not None:
            self._cancel_ai_job()
        for reference_id in list(getattr(self, "_mask_jobs", {})):
            self._kill_mask_job(reference_id)
        if getattr(self, "_prefetch_timer", None) is not None:
            self._prefetch_timer.stop()
        if getattr(self, "fiber_overlay", None) is not None:
            self.fiber_overlay.set_enabled(False)
            self._stop_eraser()
        if self.wizard is not None:
            self.wizard.close()
        if self._module_selector is not None:
            self._module_selector.disconnect("moduleSelected(QString)", self._on_module_selected)
            self._module_selector = None
        self.removeObservers()

    # -- smooth drawing of segments
    def _watch_module_changes(self):
        self._module_selector = None
        if slicer.util.mainWindow() is None:
            return
        try:
            selector = slicer.util.moduleSelector()
        except RuntimeError:
            return
        selector.connect("moduleSelected(QString)", self._on_module_selected)
        self._module_selector = selector

    def _on_module_selected(self, name):
        if name != "SegmentEditor":
            self.refresh_smooth_display()

    @staticmethod
    def _segment_editor_open():
        try:
            return slicer.util.selectedModule() == "SegmentEditor"
        except RuntimeError:
            return False

    def refresh_smooth_display(self):
        """Put the smoothed drawing back on the segmentations this module made.

        Skipped while Segment Editor is open: there the outline must match the painted
        voxels exactly. Returns how many segmentations were redrawn.
        """
        if self._segment_editor_open():
            return 0
        count = 0
        for node in slicer.util.getNodesByClass("vtkMRMLSegmentationNode"):
            if node.GetAttribute(SMOOTH_ATTRIBUTE) == "1":
                self.logic.smooth_display(node)
                count += 1
        return count

    # -- floating menu (3-YMF style)
    @staticmethod
    def floating_preference():
        value = slicer.app.userSettings().value(FLOATING_SETTING, "true")
        return str(value).lower() not in ("false", "0")

    @staticmethod
    def set_floating_preference(enabled):
        slicer.app.userSettings().setValue(FLOATING_SETTING, "true" if enabled else "false")

    def ensure_wizard(self, host=None, viewport=None):
        if self.wizard is None:
            self.wizard = TramUNaoFloatingWizard(self, host=host, viewport=viewport)
        return self.wizard

    def floating_active(self):
        return self.wizard is not None and self.wizard.active

    def update_mode_bar(self):
        active = self.floating_active()
        self.modeNote.setVisible(active)
        ui_text.set_text(self.modeButton, "Đưa về dock" if active else "Menu nổi")

    def on_toggle_floating(self):
        if self.floating_active():
            self.wizard.back_to_dock()
        else:
            self.open_floating()

    @staticmethod
    def _set_module_panel_visible(visible):
        """Show/hide Slicer's left PanelDockWidget directly (slicer.util.setModulePanelVisible does not exist in 5.12.4)."""
        mw = slicer.util.mainWindow()
        if mw is None:
            return
        for d in mw.findChildren("QDockWidget"):
            if d.objectName == "PanelDockWidget":
                d.setVisible(bool(visible))
                break

    def open_floating(self, index=None):
        if slicer.util.mainWindow() is None:
            self._status("Menu nổi cần cửa sổ chính của Slicer.", error=True)
            return
        self.set_floating_preference(True)
        self.ensure_wizard().show_floating(index)
        def _hide_left_panel():
            if not self.floating_active():
                return
            self._set_module_panel_visible(False)
            if self.wizard is not None:
                self.wizard.reposition()
        _hide_left_panel()
        qt.QTimer.singleShot(0, _hide_left_panel)
        qt.QTimer.singleShot(250, _hide_left_panel)

    def enter(self):
        self.refresh_smooth_display()
        if slicer.util.mainWindow() is not None and self.floating_preference():
            self.open_floating()

    # -- small builders
    def _section(self, title, expanded=False):
        """A collapsible box in the dock; its page can move into the floating menu."""
        box = ctk.ctkCollapsibleButton()
        box.text = title
        box.collapsed = not expanded
        self.layout.addWidget(box)
        box_layout = qt.QVBoxLayout(box)
        page = qt.QWidget()
        form = qt.QVBoxLayout(page)
        form.setContentsMargins(0, 0, 0, 0)
        form.setAlignment(qt.Qt.AlignTop)
        box_layout.addWidget(page)
        self._steps.append({"title": title, "box": box, "box_layout": box_layout, "page": page})
        return form

    @staticmethod
    def _fit_table(table):
        """First column takes the spare width, the others fit their text, no horizontal scroll.

        Without this the tables demanded more than the floating menu's width and
        pushed hints and columns off the right edge (headless screenshot, 2026-11-29).
        """
        header = table.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, qt.QHeaderView.Stretch)
        for column in range(1, table.columnCount):
            header.setSectionResizeMode(column, qt.QHeaderView.ResizeToContents)
        table.setHorizontalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
        table.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)

    @staticmethod
    def _hint(layout, text):
        label = qt.QLabel(text)
        label.wordWrap = True
        label.setSizePolicy(qt.QSizePolicy.Preferred, qt.QSizePolicy.Minimum)
        # No hard-coded colour: Slicer can run a dark or light style, and grey
        # #6b7280 was hard to read on the dark one. Italic keeps hints distinct.
        label.setStyleSheet("font-style: italic;")
        layout.addWidget(label)
        return label

    @staticmethod
    def _button(text, slot):
        button = qt.QPushButton(text)
        button.connect("clicked()", slot)
        return button

    def _primary(self, layout, text, slot):
        """The one button of a step that does the whole job; the rest sit under "Công cụ khác"."""
        button = self._button(text, slot)
        button.setObjectName("PrimaryAction")
        # Own stylesheet so it wins over the floating menu's generic QPushButton rule.
        # White on #1f6feb is 4.6:1.
        button.setStyleSheet(
            "QPushButton { background-color: #1f6feb; color: #ffffff; border: 1px solid #6cb6ff;"
            " border-radius: 5px; padding: 6px 8px; font-weight: 700; min-height: 26px; }"
            "QPushButton:hover { background-color: #388bfd; }"
            "QPushButton:disabled { background-color: #3d4a5a; color: #c9d4e0; border-color: #4b5a6b; }")
        layout.addWidget(button)
        return button

    @staticmethod
    def _more(layout, title="Công cụ khác"):
        """Collapsed box for the manual tools of a step; returns its layout."""
        box = ctk.ctkCollapsibleButton()
        box.text = title
        box.collapsed = True
        layout.addWidget(box)
        inner = qt.QVBoxLayout(box)
        inner.setContentsMargins(0, 2, 0, 0)
        return inner

    def _row(self, layout, *buttons):
        row = qt.QHBoxLayout()
        for b in buttons:
            row.addWidget(b)
        layout.addLayout(row)
        return row

    @staticmethod
    def _volume_combo(none_enabled=True):
        combo = slicer.qMRMLNodeComboBox()
        combo.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        combo.showChildNodeTypes = False
        combo.addEnabled = False
        combo.removeEnabled = False
        combo.noneEnabled = none_enabled
        combo.setMRMLScene(slicer.mrmlScene)
        return combo

    def _status(self, text, *args, error=False, **kwargs):
        shown = ui_text.set_text(self.statusLabel, text, *args, **kwargs)
        self.statusLabel.setStyleSheet("color: #b91c1c;" if error else "")
        slicer.util.showStatusMessage(shown, 6000)

    def _run(self, action, busy_text):
        """Run an action with a wait cursor; report errors instead of raising."""
        self._status(busy_text)
        slicer.app.processEvents()
        qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
        try:
            return action()
        except Exception as exc:
            logging.error(traceback.format_exc())
            self._status(str(exc), error=True)
            slicer.util.errorDisplay(tr(str(exc)), windowTitle=tr("Trạm U Não"))
            return None
        finally:
            qt.QApplication.restoreOverrideCursor()

    def _select_module(self, name):
        """selectModule raises without a main window (headless self-test); report instead."""
        try:
            if name != "TramUNao" and self.floating_active():
                # The floating menu stays on screen; the other module needs the left panel.
                self._set_module_panel_visible(True)
            slicer.util.selectModule(name)
            return True
        except RuntimeError as exc:
            logging.warning(f"Cannot select module {name}: {exc}")
            return False

    def _open_module(self, key):
        manager = slicer.app.moduleManager()
        for name in MODULE_CANDIDATES[key]:
            if manager.module(name) is not None:
                if self._select_module(name):
                    self._status(f"Đã mở mô-đun {name}.")
                return name
        wanted = ", ".join(MODULE_CANDIDATES[key])
        self._status(f"Chưa có mô-đun {wanted}. Cài tiện ích tương ứng bằng cai_extension.bat rồi khởi động lại.", error=True)
        return None

    def _run_legacy(self, key):
        filename, label = LEGACY_SCRIPTS[key]
        path = os.path.join(WORKSTATION_DIR, filename)
        if not os.path.isfile(path):
            self._status(f"Không thấy {path}", error=True)
            return
        # One press runs it (doctor's request, 2026-12-01); the step's hint says to check the result.

        def action():
            with open(path, encoding="utf-8") as fh:
                code = compile(fh.read(), path, "exec")
            exec(code, {"__name__": "__main__", "__file__": path})
            return True

        if self._run(action, f"Đang chạy: {label} (có thể mất vài phút)...") is None:
            return
        if key == "02":
            self._status(f"Đã chạy xong: {label}.")
            return
        # Scripts 00, 01 and 03 only build material; the arranged 3D scene is step 8.
        self.tidy_views_after_script()
        if key == "01":
            self.show_fibres_on_slices()
        if self.floating_active():
            self.wizard.go_to(7)
        self._status(f"Đã chạy xong: {label}. Bấm \"Viewer 3D chuyên biệt\" (Bước 8) để dựng cảnh 3D đầy đủ.")

    # Script 00 leaves cortex, skull and scalp opaque in 3D over the tumour; script 01 leaves the
    # whole-brain tractogram, and its CLI outputs (DTI_MD, DTI_BrainMask at full opacity) become
    # the slice views' layers. Seen on the doctor's screen, 2026-12-05.
    WHOLE_BRAIN_FIBRES = "Toàn não (UKF 2-Tensor + FreeWater)"
    COVERING_SEGMENTATIONS = ("Vỏ não & Xương sọ 3D",)

    def tidy_views_after_script(self):
        """Put the slice views back on the case's T1C (no DTI maps, no label overlay) and hide
        the 3D layers that cover the tumour, until step 8 arranges the full scene."""
        reference = self.logic.ai_reference(self.fixedCombo.currentNode(), ai_tumor.BRATS_INPUTS) \
            or self.fixedCombo.currentNode()
        if reference is not None:
            slicer.util.setSliceViewerLayers(background=reference, foreground=None, label=None)
        for name in self.COVERING_SEGMENTATIONS:
            node = slicer.mrmlScene.GetFirstNodeByName(name)
            if node is not None and node.GetDisplayNode() is not None:
                node.GetDisplayNode().SetVisibility3D(False)
        fibres = slicer.mrmlScene.GetFirstNodeByName(self.WHOLE_BRAIN_FIBRES)
        if fibres is not None:
            for index in range(fibres.GetNumberOfDisplayNodes()):
                fibres.GetNthDisplayNode(index).SetVisibility(False)

    # -- step 1: load case
    def _build_step1(self):
        layout = self._section("1. Nạp ca và nhận diện chuỗi xung", expanded=True)
        self.loadDicomButton = self._primary(layout, "Nạp DICOM", self.on_load_dicom)
        self._hint(layout, "Mỗi chuỗi được đoán vai trò theo tên. Sửa ở cột Vai trò nếu đoán sai.")
        self.roleTable = qt.QTableWidget()
        self.roleTable.setColumnCount(3)
        self.roleTable.setHorizontalHeaderLabels(["Chuỗi", "Vai trò", "Kích thước"])
        self.roleTable.verticalHeader().setVisible(False)
        self.roleTable.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.roleTable.setMinimumHeight(140)
        # Series names in column 0 are raw DICOM descriptions and must never be translated.
        self.roleTable.setProperty(ui_text.SKIP_CELLS_PROPERTY, True)
        self._fit_table(self.roleTable)
        layout.addWidget(self.roleTable)
        more = self._more(layout)
        self.redetectButton = self._button("Nhận diện lại", self.on_redetect)
        self._row(more, self.redetectButton, self._button("Nạp tệp", slicer.util.openAddDataDialog))
        self._row(more, self._button("Dữ liệu mẫu", lambda: self._select_module("SampleData")))

    def on_load_dicom(self):
        if self._select_module("DICOM") and self.floating_active():
            # The open menu covered the browser's right columns and its Series list
            # (2026-12-13); fold it to the "Trạm U Não (N)" button while the case loads.
            self.wizard.set_collapsed(True)

    def _on_scene_changed(self, caller=None, event=None):
        if self._refresh_pending:
            return
        self._refresh_pending = True
        qt.QTimer.singleShot(200, self._deferred_refresh)

    def _deferred_refresh(self):
        self._refresh_pending = False
        self.refresh_roles()
        self._schedule_prefetch()

    def refresh_roles(self):
        self.logic.assign_roles(overwrite=False)
        volumes = self.logic.case_volumes()
        # Detach the previous combo boxes right away: removeCellWidget only
        # deleteLater()s them, and until the event loop gets there they stayed
        # children of the table and were painted over the series name column.
        for _node_id, old_combo in self._role_rows:
            old_combo.hide()
            old_combo.setParent(None)
            old_combo.deleteLater()
        self._role_rows = []
        self.roleTable.setRowCount(0)
        self.roleTable.setRowCount(len(volumes))
        self._role_rows = []
        for row, node in enumerate(volumes):
            self.roleTable.setItem(row, 0, qt.QTableWidgetItem(node.GetName()))
            combo = qt.QComboBox()
            for role in series_roles.ROLE_ORDER:
                combo.addItem(series_roles.ROLE_LABELS[role], role)
            current = self.logic.role_of(node)
            if current in series_roles.ROLE_ORDER:
                combo.setCurrentIndex(series_roles.ROLE_ORDER.index(current))
            node_id = node.GetID()
            combo.connect("currentIndexChanged(int)", lambda index, nid=node_id: self._on_role_changed(nid, index))
            self.roleTable.setCellWidget(row, 1, combo)
            dims = node.GetImageData().GetDimensions()
            self.roleTable.setItem(row, 2, qt.QTableWidgetItem(f"{dims[0]}×{dims[1]}×{dims[2]}"))
            self._role_rows.append((node_id, combo))
        # No resizeColumnsToContents(): it sized the name column to "1: 3-Plane Localizer -
        # imageOrientationPatient 1" and pushed Vai trò off the floating menu (2026-12-05);
        # _fit_table already stretches the names and fits the other columns.
        ui_text.translate_tree(self.roleTable)
        self._apply_default_selections()

    def _on_role_changed(self, node_id, index):
        node = slicer.mrmlScene.GetNodeByID(node_id)
        if node is not None and 0 <= index < len(series_roles.ROLE_ORDER):
            self.logic.set_role(node, series_roles.ROLE_ORDER[index])
            self._apply_default_selections()

    def on_redetect(self):
        self.logic.assign_roles(overwrite=True)
        self.refresh_roles()
        self._status("Đã nhận diện lại vai trò các chuỗi.")

    def _apply_default_selections(self):
        """Fill the reference combos with the T1C of the most complete examination.

        A combo the module filled itself is refilled when a better choice appears (series
        arrive one examination at a time while loading); one the doctor changed is kept.
        """
        t1c = self.logic.ai_reference(None, ai_tumor.BRATS_INPUTS)
        flair = self.logic.volume_for_role("FLAIR", same_study_as=t1c) if t1c else self.logic.volume_for_role("FLAIR")
        choices = [("fixed", self.fixedCombo, t1c), ("measure", self.measureReferenceCombo, t1c),
                   ("render", self.renderCombo, t1c), ("segment", self.segReferenceCombo, t1c or flair)]
        # While a case is loading the volume count grows, and every series Slicer loads after
        # the T1C takes the slice views (DWI on the doctor's case, 2026-12-13): put the T1C
        # back each time, as long as the module chose it.
        volume_count = len(self.logic.case_volumes())
        loading = volume_count > getattr(self, "_volume_count", 0)
        self._volume_count = volume_count
        auto = getattr(self, "_auto_selected", {})
        for key, combo, node in choices:
            if node is None:
                continue
            current = combo.currentNodeID
            if not current or current == auto.get(key):
                if key == "fixed" and (current != node.GetID() or loading):
                    # Slicer shows the series it loaded last (a DWI b1000 on the doctor's
                    # 19-series case, 2026-12-05); show the T1C the steps work on.
                    slicer.util.setSliceViewerLayers(background=node, foreground=None, label=None, fit=True)
                combo.setCurrentNode(node)
                auto[key] = node.GetID()
        self._auto_selected = auto

    # -- step 2: preprocessing
    def _build_step2(self):
        layout = self._section("2. Tiền xử lý")
        self.registerButton = self._primary(layout, "Tự căn chỉnh các chuỗi", self.on_register_all)
        self._hint(layout, "Đưa mọi chuỗi đã gán vai trò về ảnh chuẩn (T1 có thuốc). Mỗi chuỗi chỉ căn một lần.")
        more = self._more(layout)
        form = qt.QFormLayout()
        self.fixedCombo = self._volume_combo()
        form.addRow("Ảnh chuẩn:", self.fixedCombo)
        more.addLayout(form)
        self.hardenButton = self._button("Cố định phép biến đổi", self.on_harden_all)
        self.n4Button = self._button("Hiệu chỉnh trường lệch N4", self.on_bias_correct)
        self._row(more, self.hardenButton, self.n4Button)
        self._row(more,
                  self._button("Tách sọ", lambda: self._open_module("skull_strip")),
                  self._button("Elastix", lambda: self._open_module("registration_elastix")),
                  self._button("ANTs", lambda: self._open_module("registration_ants")))
        self._row(more, self._button("Ẩn danh", lambda: self._open_module("anonymize")))

    def align_all(self, fixed, progress_label=None):
        """Register (rigid) and harden every series with a role onto `fixed`; returns the names."""
        movers = self.logic.registration_movers(fixed)
        done = []
        for i, node in enumerate(movers):
            text = f"Căn chỉnh {node.GetName()} ({i + 1}/{len(movers)})"
            self._status(text)
            if progress_label is not None:
                progress_label(text)
            slicer.app.processEvents()
            self.logic.align_onto(fixed, node)
            done.append(node.GetName())
        return done

    def on_register_all(self):
        fixed = self.fixedCombo.currentNode()
        if fixed is None:
            self._status("Bước 1 chưa có ảnh T1 có thuốc (hoặc T1) làm ảnh chuẩn.", error=True)
            return
        if not self.logic.registration_movers(fixed):
            self._status("Mọi chuỗi đã nằm đúng trên {ref}, không cần căn thêm.", ref=fixed.GetName())
            return
        done = self._run(lambda: self.align_all(fixed), "Đang căn chỉnh các chuỗi...")
        if done is not None:
            self._status("Đã căn chỉnh {count} chuỗi về {ref}.", count=len(done), ref=fixed.GetName())

    def on_harden_all(self):
        count = 0
        for node in self.logic.case_volumes():
            if node.GetParentTransformNode() is not None:
                node.HardenTransform()
                count += 1
        self._status(f"Đã cố định phép biến đổi cho {count} chuỗi.")

    def on_bias_correct(self):
        volume = self.fixedCombo.currentNode()
        if volume is None:
            self._status("Chọn ảnh chuẩn trước.", error=True)
            return
        result = self._run(lambda: self.logic.bias_correct(volume), "Đang hiệu chỉnh N4 (có thể mất vài phút)...")
        if result is not None:
            self.fixedCombo.setCurrentNode(result)
            self._status("Đã tạo {name}.", name=result.GetName())

    # -- step 3: tumour segmentation
    def _build_step3(self):
        layout = self._section("3. Phân đoạn u")
        form = qt.QFormLayout()
        self.tumorTypeCombo = qt.QComboBox()
        for key, label, _prefix in ai_tumor.TUMOR_MODELS:
            self.tumorTypeCombo.addItem(label, key)
        form.addRow("Loại u:", self.tumorTypeCombo)
        layout.addLayout(form)
        # Measured on archive case 34 (2026-12-02): without skull stripping the BraTS model
        # painted "oedema" over both cerebellar hemispheres and the opposite temporal lobe
        # (348 ml vs 139 ml stripped). Only images already skull-stripped should skip it.
        self.skullStripCheck = qt.QCheckBox("Tách sọ trước khi chạy AI")
        self.skullStripCheck.checked = True
        layout.addWidget(self.skullStripCheck)
        self._hint(layout, "Luôn để tick với MRI lâm sàng. Chỉ bỏ tick khi ảnh đã tách sọ sẵn.")
        self.prefetchCheck = qt.QCheckBox("Tách sọ sẵn ngay khi nạp đủ ca")
        self.prefetchCheck.checked = True
        layout.addWidget(self.prefetchCheck)
        self.aiTumorButton = self._primary(layout, "AI tách u", self.on_ai_tumor)
        self._hint(layout, "AI vẽ u ngấm thuốc, hoại tử, phù quanh u rồi tự đo. "
                           "Cần T1 có thuốc, T1, T2, FLAIR. Sửa lại bằng Chỉnh tay.")
        self.editSegButton = self._button("Chỉnh tay", self.on_open_segment_editor)
        self._row(layout, self.editSegButton)
        more = self._more(layout)
        form = qt.QFormLayout()
        self.segReferenceCombo = self._volume_combo()
        form.addRow("Ảnh để vẽ:", self.segReferenceCombo)
        more.addLayout(form)
        self.createSegButton = self._button("Tạo bộ phân đoạn trống", self.on_create_segmentation)
        self._row(more, self.createSegButton)
        self._row(more,
                  self._button("MONAI gốc", lambda: self._open_module("monai")),
                  self._button("nnInteractive", lambda: self._open_module("nninteractive")),
                  self._button("SAM", lambda: self._open_module("sam")))
        self._ai_job = None
        self._mask_jobs = {}
        self._prefetch_timer = qt.QTimer()
        self._prefetch_timer.setSingleShot(True)
        self._prefetch_timer.setInterval(PREFETCH_DELAY_MS)
        self._prefetch_timer.connect("timeout()", self._maybe_prefetch)

    # -- one-click AI tumour segmentation
    def tumor_segmentation_node(self, reference):
        """The TramUNao segmentation the AI writes into: current one, else a new one."""
        node = self.measureSegCombo.currentNode()
        if node is not None and node.GetAttribute(SMOOTH_ATTRIBUTE) == "1":
            return node
        for candidate in slicer.util.getNodesByClass("vtkMRMLSegmentationNode"):
            if candidate.GetAttribute(SMOOTH_ATTRIBUTE) == "1":
                return candidate
        return self.logic.create_tumor_segmentation(reference)

    def on_ai_tumor(self):
        if self._ai_job is not None:
            self._cancel_ai_job()
            return
        if not self._confirm_ai_overwrite():
            return
        self.start_ai_job()

    def start_ai_job(self, reference=None, target_name=None, on_done=None):
        """Run the AI on `reference` (default: the best T1C) into the segmentation named
        `target_name` (default: the current TramUNao one); on_done(segmentation) after
        it was imported and measured. Returns False when it could not start."""
        job = self._run(lambda: self._prepare_ai_job(reference), "Đang chuẩn bị AI tách u...")
        if job is None:
            self.logic.remove_ai_work_nodes()
            return False
        job["target_name"] = target_name
        job["on_done"] = on_done
        self._ai_job = job
        ui_text.set_text(self.aiTumorButton, "Dừng AI")
        job["timer"] = qt.QTimer()
        job["timer"].setInterval(1000)
        job["timer"].connect("timeout()", self._tick_ai_job)
        job["timer"].start()
        if self.skullStripCheck.checked:
            reference = job["reference"]
            if self.logic.cached_brain_mask(reference) is not None:
                job["stage"] = "Dùng lại mặt nạ não đã tách"
            elif self.mask_job_running(reference):
                job["stage"] = "Đang chờ tách sọ chạy sẵn xong"
            else:
                # Measured on archive cases 34 and 38 (1 mm grid, CPU): 360-513 s.
                job["stage"] = "Đang tách sọ (HD-BET, CPU khoảng 6-9 phút)"
            self.brain_mask(reference, lambda mask, error, job=job: self._on_brain_mask_for_ai(job, mask, error))
        else:
            self._start_inference(job)
        return True

    def _confirm_ai_overwrite(self):
        """Ask before the AI replaces segments the doctor may already have polished."""
        node = self.measureSegCombo.currentNode()
        if node is None or node.GetAttribute(SMOOTH_ATTRIBUTE) != "1":
            return True
        segmentation = node.GetSegmentation()
        targets = sorted(set(ai_tumor.BRATS_LABEL_TARGETS.values()))
        drawn = []
        for name in targets:
            segment_id = segmentation.GetSegmentIdBySegmentName(name)
            if segment_id and slicer.util.arrayFromSegmentBinaryLabelmap(node, segment_id).any():
                drawn.append(name)
        if not drawn:
            return True
        return slicer.util.confirmYesNoDisplay(
            tr(f"\"{node.GetName()}\" đã có nét vẽ ở: {', '.join(drawn)}.\n\n"
               "AI sẽ vẽ lại các phân đoạn này. Các phân đoạn khác giữ nguyên. Tiếp tục?"),
            windowTitle=tr("Trạm U Não"))

    def _prepare_ai_job(self, reference=None):
        """Synchronous part: packages, model, series choice, alignment, common voxel grid."""
        import time
        monai = self.logic.monai_logic()
        key = self.tumorTypeCombo.currentData
        prefix = next(p for k, _label, p in ai_tumor.TUMOR_MODELS if k == key)
        model = ai_tumor.model_id(monai.models, prefix)
        if model is None:
            raise RuntimeError(f"Bản MONAIAuto3DSeg này không có mô hình {prefix}.")
        model_inputs = monai.model(model)["inputs"]
        # Series loaded a moment ago may not have a role yet (step 1 refreshes 200 ms later).
        self.logic.assign_roles(overwrite=False)
        if reference is None:
            reference = self.logic.ai_reference(self.fixedCombo.currentNode(), model_inputs)
        if reference is None:
            raise RuntimeError("Bước 1 chưa có chuỗi T1 có thuốc (hoặc T1). Gán đúng cột Vai trò rồi bấm lại.")
        plan = self.logic.ai_plan(model_inputs, reference)
        missing = ai_tumor.missing_roles(plan)
        if missing:
            labels = ", ".join(series_roles.ROLE_LABELS.get(r, r) for r in missing)
            raise RuntimeError(f"Lần chụp của {reference.GetName()} thiếu chuỗi {labels}. "
                               "Gán đúng cột Vai trò ở Bước 1 rồi bấm lại.")
        self._status("Đang kiểm tra thư viện AI (lần đầu sẽ tải về, vài phút)...")
        slicer.app.processEvents()
        self.logic.ensure_ai_packages(monai)
        self._status("Đang nạp mô hình AI (lần đầu sẽ tải về)...")
        slicer.app.processEvents()
        label_by_id = {d["name"]: value for value, d in monai.labelDescriptions(model).items()}
        sources = [self.logic.volume_for_role(used, same_study_as=reference) for _wanted, used in plan]
        grid = self.logic.work_grid(reference)
        inputs = []
        for (wanted, _used), source in zip(plan, sources):
            if source is not reference:
                self._status(f"Căn chỉnh {source.GetName()} về {reference.GetName()}...")
                slicer.app.processEvents()
                self.logic.align_onto(reference, source)
            self._status(f"Đưa {source.GetName()} về lưới làm việc của AI...")
            slicer.app.processEvents()
            inputs.append(self.logic.resample_onto(grid, source, f"AI {wanted}"))
        notes = [f"dùng {series_roles.ROLE_LABELS[u]} thay cho {series_roles.ROLE_LABELS[w]}"
                 for w, u in ai_tumor.substitutions(plan)]
        notes.append("chuỗi đã dùng: " + ", ".join(s.GetName() for s in sources))
        return {"monai": monai, "model": model, "reference": reference, "grid": grid, "inputs": inputs,
                "label_by_id": label_by_id, "notes": notes, "stage": "", "start": time.time(),
                "process": None, "task": None}

    def _tick_ai_job(self):
        import time
        job = self._ai_job
        if job is not None:
            self._status(f"{job['stage']} ({int(time.time() - job['start'])} s). Bấm Dừng AI để hủy.")

    # Without skull stripping the BraTS model painted "oedema" over both cerebellar
    # hemispheres of archive case 34 (348 ml vs 139 ml): a failed strip stops the job.
    SKULL_STRIP_FAILED = ("Không tách sọ được{detail}. AI chưa chạy, vì trên MRI chưa tách sọ AI tô sai vùng phù. "
                          "Chỉ bỏ tick \"Tách sọ\" khi ảnh đã tách sọ sẵn.")

    # -- brain mask (HD-BET): one run per T1C, shared by the AI step and the prefetch
    def brain_mask(self, reference, callback):
        """Call callback(mask_node, error_text) once `reference` has a brain mask.

        From the scene at once if it was computed before; otherwise after the HD-BET run
        that is already going for this T1C, or a new one.
        """
        cached = self.logic.cached_brain_mask(reference)
        if cached is not None:
            callback(cached, None)
            return
        job = self._mask_jobs.get(reference.GetID())
        if job is None:
            try:
                job = self._start_mask_job(reference)
            except Exception as exc:
                logging.error(traceback.format_exc())
                callback(None, str(exc))
                return
        job["callbacks"].append(callback)

    def mask_job_running(self, reference):
        return reference is not None and reference.GetID() in self._mask_jobs

    def _start_mask_job(self, reference):
        import shutil
        import time
        parent = self.logic.hd_bet_parent()
        grid = self.logic.work_grid(reference)
        copy = self.logic.resample_onto(grid, reference, "AI T1C tách sọ")
        # Holds a copy of the patient's T1C: removed when the run ends, whatever the outcome.
        folder = slicer.util.tempDirectory()
        source = os.path.join(folder, "t1c.nii.gz")
        storage = slicer.mrmlScene.CreateNodeByClass("vtkMRMLVolumeArchetypeStorageNode")
        storage.SetFileName(source)
        storage.WriteData(copy)
        storage.UnRegister(None)
        slicer.mrmlScene.RemoveNode(copy)
        if grid is not reference:
            slicer.mrmlScene.RemoveNode(grid)
        reference_id = reference.GetID()
        process = qt.QProcess()
        process.setProcessChannelMode(qt.QProcess.MergedChannels)
        process.connect("finished(int,QProcess::ExitStatus)",
                        lambda code, _status=None, rid=reference_id: self._on_mask_job_finished(rid, code))
        job = {"process": process, "folder": folder, "callbacks": [], "start": time.time(),
               "mask_file": os.path.join(folder, "brain_mask.nii.gz"), "name": reference.GetName()}
        self._mask_jobs[reference_id] = job
        device = "0" if self.logic.cuda_available() else "cpu"
        process.start(shutil.which("PythonSlicer"),
                      [os.path.join(_HERE, "TramUNaoLib", "hd_bet_mask.py"), parent, source,
                       os.path.join(folder, "brain.nii.gz"), device])
        return job

    def _on_mask_job_finished(self, reference_id, exit_code):
        import shutil
        job = self._mask_jobs.pop(reference_id, None)
        if job is None:
            return  # killed
        mask, error = None, None
        try:
            output = self._process_output(job["process"])
            if exit_code != 0 or not os.path.isfile(job["mask_file"]):
                logging.error(f"HD-BET failed ({exit_code}):\n{output}")
                error = f"HD-BET thoát mã {exit_code}"
            else:
                mask = slicer.util.loadLabelVolume(job["mask_file"], {"show": False})
                mask.SetName(f"Mặt nạ não - {job['name']}")
                mask.SetHideFromEditors(True)
                mask.SetAttribute(BRAIN_MASK_ATTRIBUTE, reference_id)
        except Exception as exc:
            logging.error(traceback.format_exc())
            error = str(exc)
        finally:
            # Patient images (T1C copy, brain mask) must not stay in %TEMP%; 48-134 MB
            # copies of archive cases were found there on 2026-12-03.
            shutil.rmtree(job["folder"], ignore_errors=True)
        for callback in job["callbacks"]:
            try:
                callback(mask, error)
            except Exception:
                logging.error(traceback.format_exc())

    def _kill_mask_job(self, reference_id):
        import shutil
        job = self._mask_jobs.pop(reference_id, None)
        if job is not None:
            job["process"].kill()
            job["process"].waitForFinished(5000)
            shutil.rmtree(job["folder"], ignore_errors=True)

    def _on_brain_mask_for_ai(self, job, mask, error):
        if self._ai_job is not job:
            return  # the AI run was stopped meanwhile
        if error:
            self._finish_ai_job(error=self.SKULL_STRIP_FAILED.format(detail=f" ({error})"))
            return
        try:
            on_grid = self.logic.resample_onto(job["grid"], mask, "AI mask")
            brain = slicer.util.arrayFromVolume(on_grid) > 0.5
            spacing = on_grid.GetSpacing()
            brain_ml = float(brain.sum()) * spacing[0] * spacing[1] * spacing[2] / 1000.0
            # An adult brain is about 1,100-1,600 ml; an almost empty mask would blank the inputs.
            if brain_ml < MIN_BRAIN_ML:
                slicer.mrmlScene.RemoveNode(mask)  # do not reuse a failed mask
                self._finish_ai_job(error=self.SKULL_STRIP_FAILED.format(
                    detail=f" (mặt nạ não chỉ {brain_ml:.0f} ml)"))
                return
            for volume in job["inputs"]:
                self.logic.apply_mask(volume, brain)
            self._start_inference(job)
        except Exception as exc:
            logging.error(traceback.format_exc())
            self._finish_ai_job(error=str(exc))

    # -- background skull strip right after a case is loaded
    def _schedule_prefetch(self):
        if self._prefetch_timer is not None:
            self._prefetch_timer.start()  # restarts: waits for loading to settle

    def _maybe_prefetch(self):
        """Start HD-BET for the case's T1C as soon as a complete case is loaded, so that
        pressing "AI tách u" later waits only for the 1-2 minute AI itself."""
        if not (self.prefetchCheck.checked and self.skullStripCheck.checked) or self._ai_job is not None:
            return
        reference = self.logic.ai_reference(None, ai_tumor.BRATS_INPUTS)
        if reference is None or ai_tumor.missing_roles(self.logic.ai_plan(ai_tumor.BRATS_INPUTS, reference)):
            return
        if self.logic.cached_brain_mask(reference) is not None or self.mask_job_running(reference):
            return
        if not self.logic.hd_bet_ready():
            return  # never download in the background
        self._status(f"Đang tách sọ sẵn cho {reference.GetName()} (chạy nền, khoảng 6-9 phút).")
        self.brain_mask(reference, lambda mask, error, name=reference.GetName(): self._status(
            f"Đã tách sọ sẵn cho {name}: bấm AI tách u chỉ còn khoảng 1-2 phút." if mask is not None
            else f"Tách sọ chạy nền lỗi ({error}); AI tách u sẽ thử lại.", error=mask is None))

    @staticmethod
    def _process_output(process):
        """Text a QProcess printed. PythonQt's QByteArray refuses bytes() (that crashed the
        first real HD-BET run after it had finished, 2026-12-01); the log is only for
        troubleshooting, so it must never fail the job."""
        try:
            data = process.readAll().data()
            return data.decode("utf-8", "replace") if isinstance(data, bytes) else str(data)
        except Exception as exc:
            return f"(output unreadable: {exc})"

    def _start_inference(self, job):
        try:
            out = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "AI kết quả tạm")
            out.SetHideFromEditors(True)
            job["output"] = out
            # Measured on archive cases 34 and 38 (1 mm grid, CPU): 66-117 s.
            job["stage"] = "AI đang tách u (CPU khoảng 1-2 phút)"
            job["task"] = job["monai"].process(job["inputs"], out, job["model"],
                                               cpu=not self.logic.cuda_available(),
                                               waitForCompletion=False, eventCallback=self._on_ai_event)
        except Exception as exc:
            logging.error(traceback.format_exc())
            self._finish_ai_job(error=str(exc))

    def _on_ai_event(self, event_code, task_list):
        if getattr(event_code, "name", str(event_code)) != "TASKLIST_PROCESSING_ENDED":
            return
        job = self._ai_job
        if job is None:
            return
        tasks = getattr(task_list, "segmentationTasks", [])
        ok = bool(tasks) and tasks[-1].backgroundProcess.procReturnCode == 0 and \
            job["output"].GetSegmentation().GetNumberOfSegments() > 0
        if not ok:
            self._finish_ai_job(error="AI không chạy xong. Xem nhật ký (Ctrl+0) để biết lý do.")
            return
        try:
            self._import_ai_result(job)
        except Exception as exc:
            logging.error(traceback.format_exc())
            self._finish_ai_job(error=str(exc))

    def _import_ai_result(self, job):
        import time
        reference = job["reference"]
        if job.get("target_name"):
            target = next((n for n in slicer.util.getNodesByClass("vtkMRMLSegmentationNode")
                           if n.GetName() == job["target_name"] and n.GetAttribute(SMOOTH_ATTRIBUTE) == "1"), None)
            target = target or self.logic.create_tumor_segmentation(reference, name=job["target_name"])
        else:
            target = self.tumor_segmentation_node(reference)
        counts = self.logic.import_ai_segments(job["output"], target, reference, job["label_by_id"])
        self.measureSegCombo.setCurrentNode(target)
        self.exportSegCombo.setCurrentNode(target)
        self.segReferenceCombo.setCurrentNode(reference)
        self.measureReferenceCombo.setCurrentNode(reference)
        elapsed = int(time.time() - job["start"])
        self._finish_ai_job()
        self.on_measure()  # also redraws the segments smoothed
        found = ", ".join(f"{name}" for name, voxels in counts.items() if voxels) or "không thấy u"
        text = f"AI xong sau {elapsed} s: {found}. Kiểm tra lại từng lát, sửa bằng Chỉnh tay."
        if job["notes"]:
            text += " Lưu ý: " + "; ".join(job["notes"]) + "."
        self._status(text)
        if job.get("on_done") is not None:
            job["on_done"](target)

    def _cancel_ai_job(self):
        job = self._ai_job
        if job is None:
            return
        # Stop means the CPU back: an HD-BET run for this T1C stops too, even a prefetch.
        self._kill_mask_job(job["reference"].GetID())
        self._comparison = None  # a pre/post comparison stops with it
        if job.get("task") is not None:
            job["monai"].cancelProcessing(job["task"])
        self._finish_ai_job(error="Đã dừng AI.")

    def _finish_ai_job(self, error=None):
        job, self._ai_job = self._ai_job, None
        if job is not None:
            if job.get("timer") is not None:
                job["timer"].stop()
            if job.get("output") is not None and job["output"].GetScene() is not None:
                slicer.mrmlScene.RemoveNode(job["output"])
        self.logic.remove_ai_work_nodes()
        reference = job.get("reference") if job is not None else None
        if reference is not None and reference.GetScene() is not None:
            # The hidden "AI T1C" work copy became the slice background while the AI ran;
            # removing it left the views black (doctor's case, 2026-12-05).
            slicer.util.setSliceViewerLayers(background=reference, foreground=None, label=None)
        ui_text.set_text(self.aiTumorButton, "AI tách u")
        if error:
            self._status(error, error=True)

    def _current_segmentation(self):
        node = self.measureSegCombo.currentNode() if hasattr(self, "measureSegCombo") else None
        if node is None:
            node = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLSegmentationNode")
        return node

    def on_create_segmentation(self):
        reference = self.segReferenceCombo.currentNode()
        if reference is None:
            self._status("Chọn ảnh để vẽ trước.", error=True)
            return
        seg = self.logic.create_tumor_segmentation(reference)
        self.measureSegCombo.setCurrentNode(seg)
        self.exportSegCombo.setCurrentNode(seg)
        self._status(f"Đã tạo bộ phân đoạn \"{seg.GetName()}\" với {len(TUMOR_SEGMENTS)} phân đoạn.")
        self.on_open_segment_editor()

    def on_open_segment_editor(self):
        seg = self._current_segmentation()
        reference = self.segReferenceCombo.currentNode()
        if not self._select_module("SegmentEditor") or seg is None:
            return
        editor_widget = slicer.util.getModuleWidget("SegmentEditor")
        editor_widget.editor.setSegmentationNode(seg)
        if reference is not None:
            editor_widget.editor.setSourceVolumeNodeID(reference.GetID())

    # -- step 4: measurements
    def _build_step4(self):
        layout = self._section("4. Định lượng")
        self.measureButton = self._primary(layout, "Đo", self.on_measure)
        self._hint(layout, "Thể tích, đường kính lớn nhất trên lát ngang và đường kính vuông góc (kiểu RANO), "
                           "đường kính 3D. AI tách u xong sẽ tự đo.")
        # Results right under the button; the manual choices go below them.
        self.measureTable = qt.QTableWidget()
        self.measureTable.setColumnCount(5)
        # Short headers so five columns fit the ~300 px floating menu; the hint above names them.
        self.measureTable.setHorizontalHeaderLabels(["Phân đoạn", "ml", "D1 mm", "D2 mm", "3D mm"])
        self.measureTable.verticalHeader().setVisible(False)
        self.measureTable.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.measureTable.setMinimumHeight(120)
        self.measureTable.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.measureTable.connect("cellClicked(int,int)", self._on_measure_row_clicked)
        self._fit_table(self.measureTable)
        layout.addWidget(self.measureTable)
        self.compareButton = self._button("So sánh hai lần chụp", self.on_compare_exams)
        self._row(layout, self.compareButton)
        self._hint(layout, "Nạp hai lần chụp của cùng người bệnh (ví dụ trước và sau mổ): AI tách u từng lần "
                           "theo ngày chụp, rồi báo thể tích u ngấm thuốc và mức thay đổi.")
        self._comparison = None
        more = self._more(layout)
        form = qt.QFormLayout()
        self.measureSegCombo = slicer.qMRMLNodeComboBox()
        self.measureSegCombo.nodeTypes = ["vtkMRMLSegmentationNode"]
        self.measureSegCombo.addEnabled = False
        self.measureSegCombo.removeEnabled = False
        self.measureSegCombo.noneEnabled = True
        self.measureSegCombo.setMRMLScene(slicer.mrmlScene)
        form.addRow("Bộ phân đoạn:", self.measureSegCombo)
        self.measureReferenceCombo = self._volume_combo()
        form.addRow("Ảnh tham chiếu:", self.measureReferenceCombo)
        more.addLayout(form)
        self._row(more,
                  self._button("Thống kê phân đoạn", lambda: self._open_module("segment_statistics")),
                  self._button("Radiomics", lambda: self._open_module("radiomics")))
        self._row(more, self._button("So sánh 2 thời điểm", lambda: self._open_module("change")))

    def on_measure(self):
        seg = self.measureSegCombo.currentNode()
        reference = self.measureReferenceCombo.currentNode()
        if seg is None or reference is None:
            self._status("Chọn bộ phân đoạn và ảnh tham chiếu trước.", error=True)
            return
        rows = self._run(lambda: self.logic.measure(seg, reference), "Đang đo...")
        if rows is None:
            return
        self.logic.write_table(rows)
        # Measuring reads the labelmap; the views go back to the smoothed drawing.
        self.logic.smooth_display(seg)
        self.measureTable.setRowCount(len(rows))
        for r, row in enumerate(rows):
            values = [row["name"], f"{row['volume_ml']:.2f}", f"{row['axial_d1_mm']:.1f}",
                      f"{row['axial_d2_mm']:.1f}", f"{row['max_3d_mm']:.1f}"]
            for c, text in enumerate(values):
                self.measureTable.setItem(r, c, qt.QTableWidgetItem(text))
        ui_text.translate_tree(self.measureTable)
        self.measureTable.resizeColumnsToContents()
        self._measure_rows = rows
        # Show where D1 / D2 were measured: the enhancing tumour if there is one (RANO).
        first = next((r for r, row in enumerate(rows) if row.get("lines")), None)
        if first is not None:
            self.logic.show_diameter_lines(rows[first])
        self._status(f"Đã đo {len(rows)} phân đoạn. Đường D1 (vàng) và D2 (xanh) vẽ trên lát đo; "
                     "bấm một dòng để xem đường đo của phân đoạn đó.")

    # -- two examinations of one patient (typically pre- and post-operative)
    # The module knows the examination dates, not the date of surgery: archive case 37 had two
    # pre-operative-looking examinations (27.12 then 25.30 ml), so nothing is called
    # "pre-op" / "post-op" or "resected" unless the doctor knows the second one is post-op.
    COMPARISON_CAVEAT = ("Nếu lần 2 là ảnh sau mổ: mô hình BraTS được huấn luyện trên ảnh trước mổ, máu và viền "
                         "ổ mổ ngấm thuốc dễ bị tô nhầm thành u; kiểm lại từng lát trước khi dùng số này.")

    def on_compare_exams(self):
        if self._ai_job is not None:
            self._status("AI đang chạy. Đợi xong hoặc bấm Dừng AI rồi so sánh.", error=True)
            return
        # Series loaded a moment ago may not have a role yet (step 1 refreshes 200 ms later).
        self.logic.assign_roles(overwrite=False)
        exams = self.logic.examinations()
        if len(exams) < 2:
            self._status("Cần nạp hai lần chụp của cùng người bệnh (ví dụ trước và sau mổ), mỗi lần có T1 có thuốc.",
                         error=True)
            return
        (_k1, pre_label, pre_t1c), (_k2, post_label, post_t1c) = exams[0], exams[-1]
        names = (f"U não {pre_label}", f"U não {post_label}")
        drawn = [name for name in names for node in slicer.util.getNodesByClass("vtkMRMLSegmentationNode")
                 if node.GetName() == name and any(
                     slicer.util.arrayFromSegmentBinaryLabelmap(node, node.GetSegmentation().GetNthSegmentID(i)).any()
                     for i in range(node.GetSegmentation().GetNumberOfSegments()))]
        if drawn and not slicer.util.confirmYesNoDisplay(
                tr(f"Đã có nét vẽ ở: {', '.join(drawn)}.\n\nAI sẽ vẽ lại u ngấm thuốc, hoại tử, phù ở hai lần chụp. Tiếp tục?"),
                windowTitle=tr("Trạm U Não")):
            return
        self._comparison = {"pre": (pre_label, pre_t1c, names[0]), "post": (post_label, post_t1c, names[1]),
                            "results": {}}
        self._run_comparison_step("pre")

    def _run_comparison_step(self, which):
        comparison = self._comparison
        if comparison is None:
            return
        _label, t1c, name = comparison[which]
        started = self.start_ai_job(reference=t1c, target_name=name,
                                    on_done=lambda segmentation, which=which: self._on_comparison_step_done(which, segmentation))
        if not started:
            self._comparison = None

    def _on_comparison_step_done(self, which, segmentation):
        comparison = self._comparison
        if comparison is None:
            return
        _label, t1c, _name = comparison[which]
        rows = self.logic.measure(segmentation, t1c)
        comparison["results"][which] = {row["name"]: row["volume_ml"] for row in rows}
        if which == "pre":
            # Start the second examination after the first job has fully unwound.
            qt.QTimer.singleShot(0, lambda: self._run_comparison_step("post"))
            return
        self._comparison = None
        self._report_comparison(comparison)

    def _report_comparison(self, comparison):
        pre_label, post_label = comparison["pre"][0], comparison["post"][0]
        pre, post = comparison["results"]["pre"], comparison["results"]["post"]
        enhancing = "U ngấm thuốc"
        eor = ai_tumor.extent_of_resection(pre.get(enhancing), post.get(enhancing))
        table_node = slicer.mrmlScene.GetFirstNodeByName("So sánh hai lần chụp")
        if table_node is None or not table_node.IsA("vtkMRMLTableNode"):
            table_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", "So sánh hai lần chụp")
        table = table_node.GetTable()
        table.Initialize()
        names = vtk.vtkStringArray()
        names.SetName("Phân đoạn")
        columns = []
        for title in (f"Lần 1 {pre_label} (ml)", f"Lần 2 {post_label} (ml)"):
            column = vtk.vtkDoubleArray()
            column.SetName(title)
            columns.append(column)
        for segment in (name for name, _colour in TUMOR_SEGMENTS):
            names.InsertNextValue(segment)
            columns[0].InsertNextValue(round(float(pre.get(segment, 0.0)), 2))
            columns[1].InsertNextValue(round(float(post.get(segment, 0.0)), 2))
        table.AddColumn(names)
        for column in columns:
            table.AddColumn(column)
        table_node.Modified()
        text = (f"Lần 1 ({pre_label}): u ngấm thuốc {pre.get(enhancing, 0.0):.2f} ml. "
                f"Lần 2 ({post_label}): {post.get(enhancing, 0.0):.2f} ml. ")
        if eor is None:
            text += "Lần 1 AI không thấy u ngấm thuốc nên không tính được mức thay đổi. "
        elif eor >= 0:
            text += (f"Giảm {eor:.1f} %; nếu lần 2 là ảnh sau mổ, đây là tỷ lệ thể tích u ngấm thuốc "
                     f"đã lấy (EOR). ")
        else:
            text += f"Tăng {-eor:.1f} %. "
        self.comparison_text = text + self.COMPARISON_CAVEAT
        self._status(self.comparison_text)

    def _on_measure_row_clicked(self, row, _column=None):
        rows = getattr(self, "_measure_rows", [])
        if 0 <= row < len(rows):
            if self.logic.show_diameter_lines(rows[row]) is None:
                self._status(f"{rows[row]['name']}: chưa có vùng nào để đo.")
            else:
                self._status(f"{rows[row]['name']}: D1 {rows[row]['axial_d1_mm']:.1f} mm, "
                             f"D2 {rows[row]['axial_d2_mm']:.1f} mm, đã đưa các lát cắt tới vị trí đo.")

    # -- step 5: vessels and anatomy
    def _build_step5(self):
        layout = self._section("5. Mạch máu và giải phẫu")
        self.anatomyButton = self._primary(layout, "Tự dựng mạch máu và giải phẫu", lambda: self._run_legacy("00"))
        self._hint(layout, "Mạch máu, não thất, vỏ não, xương sọ, da đầu theo ngưỡng tín hiệu. Vài phút; "
                           "kiểm tra lại trên từng lát.")
        more = self._more(layout)
        self._row(more,
                  self._button("Tăng cường mạch (VMTK)", lambda: self._open_module("vesselness")),
                  self._button("Dựng mạch (VMTK)", lambda: self._open_module("vessel_levelset")))
        self._row(more,
                  self._button("TotalSegmentator", lambda: self._open_module("totalsegmentator")),
                  self._button("Bản đồ AAL3", lambda: self._open_module("aal3")))

    # -- step 6: DTI
    def _build_step6(self):
        layout = self._section("6. Khuếch tán DTI và bó sợi")
        self.tractButton = self._primary(layout, "Tự dựng bó sợi DTI", lambda: self._run_legacy("01"))
        self._hint(layout, "Cần chuỗi DTI ở Bước 1. Vài phút.")
        self.fiber_overlay = FiberSlabOverlay()
        self._erase_undo = []
        self._eraser_node = None
        self._eraser_tag = None
        self.fiberSlabCheck = qt.QCheckBox("Sợi trên lát cắt")
        self.fiberSlabCheck.checked = True
        self.fiberSlabCheck.connect("toggled(bool)", self.on_fiber_slab_toggled)
        self.fiberSlabSpin = qt.QDoubleSpinBox()
        self.fiberSlabSpin.decimals = 0
        self.fiberSlabSpin.minimum = 1
        self.fiberSlabSpin.maximum = 40
        self.fiberSlabSpin.value = FIBER_SLAB_MM
        self.fiberSlabSpin.suffix = " mm"
        self.fiberSlabSpin.connect("valueChanged(double)", self.fiber_overlay.set_slab)
        self._row(layout, self.fiberSlabCheck, self.fiberSlabSpin)
        self.eraseFibresButton = self._button("Tẩy sợi", self.on_erase_fibres_toggled)
        self.eraseFibresButton.setCheckable(True)
        self.undoEraseButton = self._button("Hoàn tác tẩy", self.on_undo_erase)
        self.undoEraseButton.enabled = False
        self._row(layout, self.eraseFibresButton, self.undoEraseButton)
        self._hint(layout, f"Tẩy sợi: bấm lên lát cắt, bỏ mọi sợi đi qua trong {ERASER_RADIUS_MM:.0f} mm.")
        more = self._more(layout)
        self._row(more,
                  self._button("Tính tensor", lambda: self._open_module("dti_estimation")),
                  self._button("Gieo hạt bó sợi", lambda: self._open_module("tract_seeding")),
                  self._button("UKF", lambda: self._open_module("ukf")))

    # -- step 7: surgical planning
    def _build_step7(self):
        layout = self._section("7. Kế hoạch mổ")
        self.planButton = self._primary(layout, "Tự lập kế hoạch mổ", lambda: self._run_legacy("03"))
        self._hint(layout, "Cửa sổ mở sọ, ống an toàn, điện cực SEEG quanh khối u.")
        more = self._more(layout)
        self.trajectoryButton = self._button("Đặt đường tiếp cận", self.on_place_trajectory)
        self._row(more, self.trajectoryButton,
                  self._button("Khoảng cách mô hình", lambda: self._open_module("model_distance")))
        self._row(more,
                  self._button("Khung định vị", lambda: self._open_module("stereotaxia")),
                  self._button("SEEG", lambda: self._open_module("seeg")))

    def on_place_trajectory(self):
        line = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", "Đường tiếp cận")
        line.CreateDefaultDisplayNodes()
        selection = slicer.app.applicationLogic().GetSelectionNode()
        selection.SetReferenceActivePlaceNodeClassName("vtkMRMLMarkupsLineNode")
        selection.SetActivePlaceNodeID(line.GetID())
        interaction = slicer.app.applicationLogic().GetInteractionNode()
        interaction.SetCurrentInteractionMode(interaction.Place)
        self._status("Bấm 2 điểm: điểm vào trên da đầu rồi điểm đích trong u.")

    # -- step 8: 3D display
    def _build_step8(self):
        layout = self._section("8. Hiển thị 3D")
        self.viewer3dButton = self._primary(layout, "Viewer 3D chuyên biệt", self.on_open_viewer3d)
        self._hint(layout, "Nền tối, cửa sổ mở sọ, u, phù, mạch máu, bó sợi. Lần đầu dựng mất vài phút.")
        more = self._more(layout)
        form = qt.QFormLayout()
        self.renderCombo = self._volume_combo()
        form.addRow("Khối ảnh:", self.renderCombo)
        more.addLayout(form)
        self.renderButton = self._button("Dựng hình khối", self.on_volume_render)
        self.surfaceButton = self._button("Phân đoạn 3D", self.on_show_segments_3d)
        self._row(more, self.renderButton, self.surfaceButton)
        self._row(more,
                  self._button("Bốn khung", lambda: self._set_layout("SlicerLayoutFourUpView")),
                  self._button("Chỉ 3D", lambda: self._set_layout("SlicerLayoutOneUp3DView")),
                  self._button("Thông thường", lambda: self._set_layout("SlicerLayoutConventionalView")))

    def on_open_viewer3d(self):
        """Go back to the dark 3D viewer if it is already built; build it (script 02) only once."""
        panel = getattr(slicer, "_tumor3dPanel", None)
        if panel is None or not hasattr(panel, "_apply_dedicated_chrome"):
            self._run_legacy("02")
            panel = getattr(slicer, "_tumor3dPanel", None)
            if panel is None or not hasattr(panel, "_apply_dedicated_chrome"):
                return  # script 02 failed; _run_legacy reported it
            # First build: hand the screen over too. Returning here left the 9-step menu and
            # its key hint on top of the new 3D panel and its hint (doctor's case, 2026-12-05).
        if self.floating_active():
            self.wizard.hide_for_viewer()
        panel._apply_dedicated_chrome(True)
        panel.set_panel_collapsed(False)
        self.show_fibres_on_slices()
        self._status("Đã về Viewer 3D chuyên biệt. Phím N ẩn/hiện bảng 3D; nút Trạm U Não (N) góc phải mở lại menu.")

    # -- fibres on the slices, fibre eraser
    def on_fiber_slab_toggled(self, on=None):
        self.fiber_overlay.set_enabled(self.fiberSlabCheck.checked)

    def show_fibres_on_slices(self):
        """After the tracts exist (step 6) or the 3D viewer is built (step 8)."""
        if self.fiberSlabCheck.checked:
            self.fiber_overlay.set_enabled(True)

    def on_erase_fibres_toggled(self):
        logic = slicer.app.applicationLogic()
        interaction = logic.GetInteractionNode() if logic is not None else None
        if not self.eraseFibresButton.checked:
            self._stop_eraser(interaction)
            self._status("Đã tắt tẩy sợi.")
            return
        if not visible_fibre_bundles():
            self.eraseFibresButton.checked = False
            self._status("Chưa có bó sợi đang hiện để tẩy (chạy Bước 6 trước).", error=True)
            return
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", ERASER_NODE_NAME)
        node.SetHideFromEditors(True)
        node.CreateDefaultDisplayNodes()
        self._eraser_node = node
        self._eraser_tag = node.AddObserver(slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent, self._on_eraser_point)
        if logic is not None and logic.GetSelectionNode() is not None:
            selection = logic.GetSelectionNode()
            selection.SetReferenceActivePlaceNodeClassName("vtkMRMLMarkupsFiducialNode")
            selection.SetActivePlaceNodeID(node.GetID())
        if interaction is not None:
            interaction.SwitchToPersistentPlaceMode()
        self._status(f"Tẩy sợi: bấm lên lát cắt vào chỗ có sợi cần bỏ (bán kính {ERASER_RADIUS_MM:.0f} mm). "
                     "Bấm lại Tẩy sợi để thôi.")

    def _stop_eraser(self, interaction=None):
        if interaction is not None and interaction.GetCurrentInteractionMode() == interaction.Place:
            interaction.SwitchToViewTransformMode()
        node, self._eraser_node = self._eraser_node, None
        if node is not None:
            if self._eraser_tag is not None:
                node.RemoveObserver(self._eraser_tag)
            if node.GetScene() is not None:
                slicer.mrmlScene.RemoveNode(node)
        self._eraser_tag = None

    def _on_eraser_point(self, node, _event=None):
        count = node.GetNumberOfControlPoints()
        if count == 0:
            return
        position = [0.0, 0.0, 0.0]
        node.GetNthControlPointPositionWorld(count - 1, position)
        removed = erase_fibres_near(visible_fibre_bundles(), position)
        # Not inside the markups callback: the point being placed is still in use there.
        qt.QTimer.singleShot(0, lambda n=node: n.RemoveAllControlPoints() if n.GetScene() is not None else None)
        if not removed:
            self._status(f"Không có sợi nào trong {ERASER_RADIUS_MM:.0f} mm quanh điểm vừa bấm.")
            return
        self._erase_undo.append(removed)
        self.undoEraseButton.enabled = True
        self.fiber_overlay.invalidate()
        lines = sum(before.GetNumberOfLines() - bundle.GetPolyData().GetNumberOfLines() for bundle, before in removed)
        self._status(f"Đã tẩy {lines} sợi. Hoàn tác tẩy để lấy lại.")

    def on_undo_erase(self):
        if not self._erase_undo:
            return
        for bundle, before in self._erase_undo.pop():
            if bundle.GetScene() is not None:
                bundle.SetAndObservePolyData(before)
        self.undoEraseButton.enabled = bool(self._erase_undo)
        self.fiber_overlay.invalidate()
        self._status("Đã hoàn tác lần tẩy sợi gần nhất.")

    def _set_layout(self, name):
        manager = slicer.app.layoutManager()
        if manager is not None:
            manager.setLayout(getattr(slicer.vtkMRMLLayoutNode, name))

    def on_volume_render(self):
        volume = self.renderCombo.currentNode()
        if volume is None:
            self._status("Chọn khối ảnh trước.", error=True)
            return
        if self._run(lambda: self.logic.show_volume_rendering(volume), "Đang dựng hình khối...") is not None:
            self._status("Đã dựng hình khối {name} (mẫu MR-Default).", name=volume.GetName())

    def on_show_segments_3d(self):
        seg = self._current_segmentation()
        if seg is None:
            self._status("Chưa có bộ phân đoạn.", error=True)
            return
        self.logic.smooth_display(seg)
        self._status("Đã hiện 3D bộ phân đoạn {name} (viền và bề mặt đã làm mịn).", name=seg.GetName())

    # -- step 9: export
    def _build_step9(self):
        layout = self._section("9. Xuất kết quả")
        self.saveSceneButton = self._primary(layout, "Lưu cảnh (.mrb)", self.on_save_scene)
        self._hint(layout, "Một tệp chứa đủ ảnh, phân đoạn, số đo và cảnh 3D, mở lại được trên máy khác.")
        more = self._more(layout)
        form = qt.QFormLayout()
        self.exportSegCombo = slicer.qMRMLNodeComboBox()
        self.exportSegCombo.nodeTypes = ["vtkMRMLSegmentationNode"]
        self.exportSegCombo.addEnabled = False
        self.exportSegCombo.removeEnabled = False
        self.exportSegCombo.noneEnabled = True
        self.exportSegCombo.setMRMLScene(slicer.mrmlScene)
        form.addRow("Bộ phân đoạn:", self.exportSegCombo)
        more.addLayout(form)
        self.stlButton = self._button("Xuất STL", self.on_export_stl)
        self._row(more, self.stlButton, self._button("Xuất DICOM", self.on_export_dicom))
        self._row(more, self._button("Chụp ảnh / video", lambda: self._open_module("screen_capture")))

    def on_save_scene(self):
        path = qt.QFileDialog.getSaveFileName(None, tr("Lưu cảnh"), os.path.expanduser("~"), "Medical Reality Bundle (*.mrb)")
        if not path:
            return
        if not path.lower().endswith(".mrb"):
            path += ".mrb"
        if self._run(lambda: slicer.util.saveScene(path), "Đang lưu cảnh...") is not None:
            self._status("Đã lưu {path}", path=path)

    def on_export_stl(self, folder=None):
        seg = self.exportSegCombo.currentNode() or self._current_segmentation()
        if seg is None:
            self._status("Chưa có bộ phân đoạn.", error=True)
            return
        if not folder:
            folder = qt.QFileDialog.getExistingDirectory(None, tr("Thư mục lưu STL"), os.path.expanduser("~"))
        if not folder:
            return
        files = self._run(lambda: self.logic.export_stl(seg, folder), "Đang xuất STL...")
        if files is not None:
            self._status("Đã xuất {count} tệp STL vào {folder}", count=len(files), folder=folder)

    def on_export_dicom(self):
        seg = self.exportSegCombo.currentNode() or self._current_segmentation()
        try:
            dialog = slicer.qSlicerDICOMExportDialog()
            dialog.setMRMLScene(slicer.mrmlScene)
            sh = slicer.mrmlScene.GetSubjectHierarchyNode()
            item = sh.GetItemByDataNode(seg) if seg is not None else sh.GetSceneItemID()
            dialog.execDialog(item)
        except Exception as exc:
            logging.error(traceback.format_exc())
            self._status(
                "Không mở được hộp xuất DICOM ({err}). Dùng mô-đun Dữ liệu: bấm phải vào mục, chọn Xuất ra DICOM.",
                err=exc,
                error=True,
            )


# ---------------------------------------------------------------------------- self-test
class TramUNaoTest(ScriptedLoadableModuleTest):
    """Builds a synthetic case and drives the widget through its real buttons."""

    def setUp(self):
        slicer.mrmlScene.Clear(0)
        # A background HD-BET run would start on every complete synthetic case; only the
        # prefetch test switches it on.
        slicer.modules.tramunao.widgetRepresentation().self().prefetchCheck.checked = False
        # The tests read Vietnamese status lines; --testing starts Slicer without a language.
        ui_text.set_language("vi", save=False)
        ui_text.retranslate_all()

    def runTest(self):
        self.setUp()
        self.test_language_button()
        self.setUp()
        self.test_measure_through_widget()
        self.test_floating_wizard()
        self.test_floating_wizard_gives_3d_panel_back()
        self.test_work_grid_keeps_the_box()
        self.test_ai_mask_smooth_on_fine_reference()
        self.test_viewer3d_first_build_hands_over()
        self.test_fibres_on_slices_and_eraser()
        self.test_ai_tumor_through_button()
        self.test_brain_mask_prefetch()
        self.test_compare_pre_post_operative()
        self.test_views_tidied_after_step_script()
        slicer.modules.tramunao.widgetRepresentation().self().prefetchCheck.checked = True

    def test_language_button(self):
        """The EN button turns every text of the dock and the floating menu into English, and
        VI turns it back, without rebuilding the panels."""
        self.delayDisplay("Trạm U Não: nút EN / VI đổi toàn bộ chữ trên bảng")
        widget = slicer.modules.tramunao.widgetRepresentation().self()
        widget.refresh_roles()
        if slicer.util.mainWindow() is not None:
            widget.open_floating()
        roots = [widget.parent]
        if widget.wizard is not None:
            roots += [widget.wizard.frame, widget.wizard.pill, widget.wizard.hint]
        button = slicer.util.findChild(widget.parent, "LanguageButton")
        self.assertEqual(button.text, "EN")
        button.click()
        self.assertEqual(ui_text.language(), "en")
        self.assertEqual(button.text, "VI")
        left = [text for root in roots for _name, text in ui_text.visible_texts(root)
                if ui_text.has_vietnamese(text)]
        self.assertEqual(left, [], "Vietnamese left on the English panel")
        self.assertEqual(widget.loadDicomButton.text, "Load DICOM")
        # Dynamic widgets created AFTER switching to English must also come out in English,
        # while raw DICOM series names and filenames stay untouched.
        import numpy as np
        v1 = slicer.util.addVolumeFromArray(np.full((8, 8, 8), 100, dtype=np.int16), name="3D AX T1 BRAVO +C")
        v2 = slicer.util.addVolumeFromArray(np.full((8, 8, 8), 50, dtype=np.int16), name="Series, Khác")
        widget.refresh_roles()
        self.assertEqual(widget.roleTable.rowCount, 2)
        names_col0 = {widget.roleTable.item(r, 0).text() for r in range(2)}
        self.assertIn("Series, Khác", names_col0)
        for _nid, combo in widget._role_rows:
            for i in range(combo.count):
                self.assertFalse(ui_text.has_vietnamese(combo.itemText(i)), combo.itemText(i))
        seg = widget.logic.create_tumor_segmentation(v1, "U não test")
        mask = np.zeros((8, 8, 8), dtype=np.uint8)
        mask[2:6, 2:6, 2:6] = 1
        slicer.util.updateSegmentBinaryLabelmapFromArray(
            mask, seg, seg.GetSegmentation().GetSegmentIdBySegmentName("U ngấm thuốc"), v1)
        widget.measureSegCombo.setCurrentNode(seg)
        widget.measureReferenceCombo.setCurrentNode(v1)
        widget.on_measure()
        self.assertEqual(widget.measureTable.item(0, 0).text(), "Enhancing tumor")
        left_after = [text for root in roots for _name, text in ui_text.visible_texts(root)
                      if ui_text.has_vietnamese(text)]
        self.assertEqual(left_after, [], "Vietnamese left after refresh_roles/on_measure in English")
        widget._status("Đã lưu ảnh: {name}", name="Ảnh 3D 01.png")
        self.assertEqual(widget.statusLabel.text, "Picture saved: Ảnh 3D 01.png")
        button.click()
        self.assertEqual(ui_text.language(), "vi")
        self.assertEqual(widget.loadDicomButton.text, "Nạp DICOM")
        self.assertEqual(widget.measureTable.item(0, 0).text(), "U ngấm thuốc")
        self.assertEqual(widget.statusLabel.text, "Đã lưu ảnh: Ảnh 3D 01.png")
        slicer.mrmlScene.RemoveNode(seg)
        slicer.mrmlScene.RemoveNode(v1)
        slicer.mrmlScene.RemoveNode(v2)
        if widget.wizard is not None:
            widget.wizard.back_to_dock()

    # -- shared pieces of the AI tests
    @staticmethod
    def _slice_composites():
        """The scene's slice composite nodes. The headless run has no view layout, so there
        are none and every "views show the T1C" check would pass on an empty loop."""
        composites = slicer.util.getNodesByClass("vtkMRMLSliceCompositeNode")
        if not composites:
            for name in ("Red", "Green", "Yellow"):
                slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSliceCompositeNode").SetLayoutName(name)
            composites = slicer.util.getNodesByClass("vtkMRMLSliceCompositeNode")
        return composites

    @staticmethod
    def _four_series_case(study=None):
        """T1C, T1, T2, FLAIR with a "brain" (about 600 ml at 2.5 mm) and a "tumour"."""
        import numpy as np
        shape = (40, 64, 64)
        series = {"3D AX T1 BRAVO +C": 900, "AX T1 SE": 500, "AX T2 FSE": 700, "AX T2 FLAIR": 600}
        volumes = {}
        sh = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(slicer.mrmlScene)
        for name, level in series.items():
            array = np.full(shape, 50, dtype=np.int16)
            array[8:32, 12:52, 12:52] = level  # "brain"
            array[16:26, 26:40, 26:40] = level + 400  # "tumour"
            node = slicer.util.addVolumeFromArray(array, name=name)
            # 2.5 mm voxels: the "brain" is then about 600 ml, above MIN_BRAIN_ML like a real one.
            node.SetSpacing(2.5, 2.5, 2.5)
            if study is not None:
                sh.SetItemParent(sh.GetItemByDataNode(node), study)
            volumes[name] = node
        labels = np.zeros(shape, dtype=np.uint8)
        labels[14:28, 22:44, 22:44] = 2  # oedema
        labels[16:26, 26:40, 26:40] = 3  # enhancing
        labels[19:23, 30:36, 30:36] = 1  # necrosis
        return volumes, labels

    @staticmethod
    def _fake_monai(labels, received):
        """Stands in for MONAIAuto3DSegLogic: same process()/eventCallback contract, writes
        the labels the real BraTS model wrote on this machine (1 Necrosis, 2 Edema, 3 Neoplasm)."""
        import types

        import numpy as np

        class FakeMonai:
            DEPENDENCY_HANDLER = types.SimpleNamespace(dependenciesInstalled=True)
            models = [{"id": "brats-gli-v1.0.0", "deprecated": False, "inputs": ai_tumor.BRATS_INPUTS}]

            def model(self, model_id):
                return self.models[0]

            def labelDescriptions(self, model_id):
                return {1: {"name": "Necrosis"}, 2: {"name": "Edema"}, 3: {"name": "Neoplasm"}}

            def process(self, inputs, out, model, cpu=False, waitForCompletion=True, eventCallback=None):
                received["inputs"] = [(n.GetName(), n.GetImageData().GetDimensions()) for n in inputs]
                received["corner_values"] = [float(slicer.util.arrayFromVolume(n)[0, 0, 0]) for n in inputs]
                received["model"] = model
                received["calls"] = received.get("calls", 0) + 1
                # A list gives one label map per call (pre-, then post-operative examination).
                current = labels.pop(0) if isinstance(labels, list) else labels
                for value, name in ((1, "Necrosis"), (2, "Edema"), (3, "Neoplasm")):
                    segment_id = out.GetSegmentation().AddEmptySegment(name, name)
                    slicer.util.updateSegmentBinaryLabelmapFromArray(
                        (current == value).astype(np.uint8), out, segment_id, inputs[0])
                task = types.SimpleNamespace(backgroundProcess=types.SimpleNamespace(procReturnCode=0))
                info = types.SimpleNamespace(segmentationTasks=[task])
                done = types.SimpleNamespace(name="TASKLIST_PROCESSING_ENDED")
                qt.QTimer.singleShot(0, lambda: eventCallback(done, info))
                return info

            def cancelProcessing(self, info):
                received["cancelled"] = True

        return FakeMonai()

    @staticmethod
    def _fake_hd_bet(body, counter_file):
        """A stand-in HD_BET package that the real hd_bet_mask.py runs in a real PythonSlicer
        process (QProcess signal, output reading, mask loading). Each run appends a line to
        `counter_file`, so a test can count HD-BET runs."""
        folder = slicer.util.tempDirectory()
        os.makedirs(os.path.join(folder, "HD_BET"))
        with open(os.path.join(folder, "HD_BET", "__init__.py"), "w") as fh:
            fh.write("")
        with open(os.path.join(folder, "HD_BET", "run.py"), "w") as fh:
            fh.write("import nibabel as nib, numpy as np\n"
                     "def run_hd_bet(inputs, outputs, mode, config, device, postprocess, do_tta, keep_mask, overwrite, bet):\n"
                     f"    open(r'{counter_file}', 'a').write('run\\n')\n" + body)
        return folder

    WORKING_HD_BET = (
        "    image = nib.load(inputs[0])\n"
        "    mask = (np.asarray(image.dataobj) > 100).astype(np.uint8)\n"
        "    nib.save(nib.Nifti1Image(mask, image.affine), outputs[0].replace('.nii.gz', '_mask.nii.gz'))\n")

    @staticmethod
    def _runs(counter_file):
        if not os.path.exists(counter_file):
            return 0
        with open(counter_file) as fh:
            return len(fh.readlines())

    def test_views_tidied_after_step_script(self):
        """Press step 5 with a stand-in script 00 that leaves the scene the way the real
        scripts left it on the doctor's screen (2026-12-05): DTI maps and a full-opacity mask as
        slice layers, opaque cortex/skull and the whole-brain tractogram in 3D."""
        import numpy as np

        self.setUp()
        widget = slicer.modules.tramunao.widgetRepresentation().self()
        composites = self._slice_composites()
        volumes, _labels = self._four_series_case()
        t1c = volumes["3D AX T1 BRAVO +C"]
        widget.refresh_roles()
        script = os.path.join(slicer.util.tempDirectory(), "fake_00.py")
        with open(script, "w", encoding="utf-8") as fh:
            fh.write(
                "import numpy as np, slicer\n"
                "md = slicer.util.addVolumeFromArray(np.ones((5, 5, 5), dtype=np.float32), name='DTI_MD')\n"
                "mask = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLLabelMapVolumeNode', 'DTI_BrainMask')\n"
                "slicer.util.updateVolumeFromArray(mask, np.ones((5, 5, 5), dtype=np.uint8))\n"
                "slicer.util.setSliceViewerLayers(background=md, label=mask, labelOpacity=1.0)\n"
                "seg = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLSegmentationNode', 'Vỏ não & Xương sọ 3D')\n"
                "seg.CreateDefaultDisplayNodes()\n"
                "fb = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLFiberBundleNode', 'Toàn não (UKF 2-Tensor + FreeWater)')\n"
                "fb.CreateDefaultDisplayNodes()\n")
        original = LEGACY_SCRIPTS["00"]
        LEGACY_SCRIPTS["00"] = (script, original[1])  # os.path.join keeps an absolute path
        try:
            widget.anatomyButton.click()
        finally:
            LEGACY_SCRIPTS["00"] = original
        for composite in composites:
            self.assertEqual(composite.GetBackgroundVolumeID(), t1c.GetID())
            self.assertIsNone(composite.GetLabelVolumeID())
        cortex = slicer.mrmlScene.GetFirstNodeByName("Vỏ não & Xương sọ 3D")
        self.assertFalse(cortex.GetDisplayNode().GetVisibility3D())
        fibres = slicer.mrmlScene.GetFirstNodeByName("Toàn não (UKF 2-Tensor + FreeWater)")
        self.assertTrue(fibres.GetNumberOfDisplayNodes() > 0)
        self.assertFalse(any(fibres.GetNthDisplayNode(i).GetVisibility() for i in range(fibres.GetNumberOfDisplayNodes())))
        self.assertIn("Viewer 3D chuyên biệt", widget.statusLabel.text)
        self.assertIsNotNone(np)
        self.delayDisplay("Trạm U Não: dọn khung nhìn sau script bước 5")

    def _fake_bundle(self, name, xs, color):
        """A fibre bundle of straight streamlines along S (z from -40 to 40 mm) at the given x."""
        points = vtk.vtkPoints()
        lines = vtk.vtkCellArray()
        for x in xs:
            ids = []
            for z in range(-40, 41, 2):
                ids.append(points.InsertNextPoint(float(x), 0.0, float(z)))
            lines.InsertNextCell(len(ids), ids)
        polydata = vtk.vtkPolyData()
        polydata.SetPoints(points)
        polydata.SetLines(lines)
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLFiberBundleNode", name)
        node.SetAndObservePolyData(polydata)
        node.CreateDefaultDisplayNodes()
        node.GetTubeDisplayNode().SetColor(*color)
        node.GetTubeDisplayNode().SetVisibility(True)
        return node

    def test_fibres_on_slices_and_eraser(self):
        """Step 6 controls by their real buttons: the slab on each slice view holds only the
        streamline pieces within half a slab of the slice and follows the slice; the eraser
        removes the streamlines near the placed point; undo brings them back."""
        import time

        import numpy as np
        self.setUp()
        widget = slicer.modules.tramunao.widgetRepresentation().self()
        red = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSliceNode")
        red.SetLayoutName("Red")
        red.SetOrientationToAxial()
        red.JumpSliceByCentering(0.0, 0.0, 10.0)
        bundle = self._fake_bundle("CST trái", [-10.0, 0.0, 10.0], (0.9, 0.2, 0.2))
        hidden = self._fake_bundle("Toàn não", [30.0], (0.8, 0.8, 0.8))
        hidden.GetTubeDisplayNode().SetVisibility(False)
        hidden.GetLineDisplayNode().SetVisibility(False)

        def settle():
            deadline = time.time() + 0.5
            while time.time() < deadline:
                slicer.app.processEvents()
                time.sleep(0.02)

        try:
            widget.fiberSlabCheck.checked = False
            widget.fiberSlabCheck.click()  # real toggle on
            self.assertTrue(widget.fiber_overlay.enabled)
            model = widget.fiber_overlay.models()[red.GetID()]
            bounds = [0.0] * 6
            model.GetPolyData().GetBounds(bounds)
            self.assertGreaterEqual(bounds[4], 10.0 - FIBER_SLAB_MM / 2 - 1e-3)
            self.assertLessEqual(bounds[5], 10.0 + FIBER_SLAB_MM / 2 + 1e-3)
            self.assertAlmostEqual(bounds[0], -10.0, places=3)  # the hidden bundle at x=30 stays out
            self.assertAlmostEqual(bounds[1], 10.0, places=3)
            display = model.GetDisplayNode()
            self.assertFalse(display.GetVisibility3D())
            self.assertEqual(display.GetSliceDisplayMode(), display.SliceDisplayProjection)
            self.assertEqual(list(display.GetViewNodeIDs()), [red.GetID()])
            colors = model.GetPolyData().GetPointData().GetScalars()
            self.assertEqual([round(c) for c in colors.GetTuple3(0)], [230, 51, 51])

            red.JumpSliceByCentering(0.0, 0.0, -20.0)  # the slab follows the slice
            settle()
            model.GetPolyData().GetBounds(bounds)
            self.assertLessEqual(bounds[5], -20.0 + FIBER_SLAB_MM / 2 + 1e-3)

            widget.eraseFibresButton.click()
            self.assertTrue(widget.eraseFibresButton.checked)
            eraser = widget._eraser_node
            self.assertIsNotNone(eraser)
            # What placing a point on the slice at the middle streamline produces.
            eraser.AddControlPointWorld(vtk.vtkVector3d(0.5, 0.0, -20.0))
            settle()
            self.assertEqual(bundle.GetPolyData().GetNumberOfLines(), 2)
            remaining_x = sorted({round(p[0]) for p in np.array(
                [bundle.GetPolyData().GetPoint(bundle.GetPolyData().GetCell(c).GetPointId(0))
                 for c in range(bundle.GetPolyData().GetNumberOfCells())])})
            self.assertEqual(remaining_x, [-10, 10])
            self.assertEqual(eraser.GetNumberOfControlPoints(), 0)
            self.assertIn("Đã tẩy 1 sợi", widget.statusLabel.text)
            self.assertTrue(widget.undoEraseButton.enabled)
            settle()
            model.GetPolyData().GetBounds(bounds)
            self.assertAlmostEqual(bounds[0], -10.0, places=3)

            widget.undoEraseButton.click()
            self.assertEqual(bundle.GetPolyData().GetNumberOfLines(), 3)
            self.assertFalse(widget.undoEraseButton.enabled)
            widget.eraseFibresButton.click()
            self.assertIsNone(widget._eraser_node)
        finally:
            if widget.eraseFibresButton.checked:
                widget.eraseFibresButton.click()
            widget.fiberSlabCheck.checked = True
            widget.fiber_overlay.set_enabled(False)

    def test_viewer3d_first_build_hands_over(self):
        """The first press of step 8 builds the 3D panel (stand-in script 02) and must hand the
        screen over at once: the 9-step menu and its key hint hide, the panel's hint shows."""
        self.setUp()
        widget = slicer.modules.tramunao.widgetRepresentation().self()
        host = qt.QWidget()
        host.resize(1100, 760)
        previous_wizard = widget.wizard
        widget.wizard = TramUNaoFloatingWizard(widget, host=host, viewport=host)
        script = os.path.join(slicer.util.tempDirectory(), "fake_02.py")
        with open(script, "w", encoding="utf-8") as fh:
            fh.write(
                "import qt, slicer\n"
                "class FakePanel:\n"
                "    def __init__(self):\n"
                "        self.host = qt.QWidget()  # never shown: no window pops up in the test\n"
                "        self.hint_lbl = qt.QLabel('N: Ẩn / Hiện bảng', self.host)\n"
                "        self.pill_btn = qt.QPushButton('3D', self.host)\n"
                "        self.collapsed = None\n"
                "    def _apply_dedicated_chrome(self, on):\n"
                "        self.chrome = on\n"
                "    def set_panel_collapsed(self, collapsed):\n"
                "        self.collapsed = collapsed\n"
                "slicer._tumor3dPanel = FakePanel()\n")
        original = LEGACY_SCRIPTS["02"]
        LEGACY_SCRIPTS["02"] = (script, original[1])
        old_panel = getattr(slicer, "_tumor3dPanel", None)
        if old_panel is not None:
            del slicer._tumor3dPanel
        try:
            widget.wizard.show_floating(7)
            self.assertFalse(widget.wizard.hint.isHidden())
            widget.viewer3dButton.click()
            panel = slicer._tumor3dPanel
            self.assertTrue(widget.wizard.frame.isHidden())
            self.assertTrue(widget.wizard.hint.isHidden())
            self.assertFalse(panel.hint_lbl.isHidden())
            self.assertIs(panel.collapsed, False)
        finally:
            LEGACY_SCRIPTS["02"] = original
            widget.wizard.close()
            widget.wizard = previous_wizard
            if old_panel is not None:
                slicer._tumor3dPanel = old_panel
            elif hasattr(slicer, "_tumor3dPanel"):
                del slicer._tumor3dPanel

    def test_compare_pre_post_operative(self):
        """Press "So sánh hai lần chụp" with two dated examinations of one patient: the AI
        runs on each (oldest first) into its own segmentation and the resected percentage of
        the enhancing tumour is reported."""
        import time

        import numpy as np

        self.setUp()
        widget = slicer.modules.tramunao.widgetRepresentation().self()
        sh = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(slicer.mrmlScene)
        constants = slicer.vtkMRMLSubjectHierarchyConstants
        patient = sh.CreateSubjectItem(sh.GetSceneItemID(), "BN tổng hợp")
        studies = {}
        # Created post-operative first: the order must come from the DICOM dates, not from loading.
        for key, date, clock in (("post", "20261022", "093000"), ("pre", "20261019", "101500")):
            study = sh.CreateStudyItem(patient, key)
            sh.SetItemAttribute(study, constants.GetDICOMStudyDateAttributeName(), date)
            sh.SetItemAttribute(study, constants.GetDICOMStudyTimeAttributeName(), clock)
            studies[key] = study
        post_volumes, pre_labels = self._four_series_case(studies["post"])
        pre_volumes, _labels = self._four_series_case(studies["pre"])
        post_labels = np.zeros_like(pre_labels)
        post_labels[16:18, 26:30, 26:30] = 3  # a small enhancing residue
        voxel_ml = 2.5 ** 3 / 1000.0
        pre_ml = float((pre_labels == 3).sum()) * voxel_ml
        post_ml = float((post_labels == 3).sum()) * voxel_ml

        counter = os.path.join(slicer.util.tempDirectory(), "hd_bet_runs.txt")
        hd_bet = self._fake_hd_bet(self.WORKING_HD_BET, counter)
        received = {}
        widget.logic.hd_bet_parent = lambda: hd_bet
        monai = self._fake_monai([pre_labels, post_labels], received)
        widget.logic.monai_logic = lambda: monai
        widget.logic.ensure_ai_packages = lambda m: None
        try:
            widget.compareButton.click()
            deadline = time.time() + 180
            while (widget._ai_job is not None or widget._comparison is not None) and time.time() < deadline:
                slicer.app.processEvents()
                time.sleep(0.02)
        finally:
            for name in ("hd_bet_parent", "monai_logic", "ensure_ai_packages"):
                delattr(widget.logic, name)

        self.assertEqual(received.get("calls"), 2, widget.statusLabel.text)
        self.assertEqual(self._runs(counter), 2)  # one brain mask per examination
        text = widget.statusLabel.text
        self.assertIn("Lần 1 (19/10/2026 10:15)", text)
        self.assertIn("Lần 2 (22/10/2026 09:30)", text)
        self.assertIn(f"{pre_ml:.2f} ml", text)
        self.assertIn(f"{post_ml:.2f} ml", text)
        self.assertIn(f"Giảm {ai_tumor.extent_of_resection(pre_ml, post_ml):.1f} %", text)
        self.assertIn("nếu lần 2 là ảnh sau mổ", text)  # surgery date unknown to the module
        self.assertIn("kiểm lại từng lát", text)
        names = sorted(n.GetName() for n in slicer.util.getNodesByClass("vtkMRMLSegmentationNode"))
        self.assertEqual(names, ["U não 19/10/2026 10:15", "U não 22/10/2026 09:30"])
        table = slicer.mrmlScene.GetFirstNodeByName("So sánh hai lần chụp")
        self.assertIsNotNone(table)
        self.assertAlmostEqual(table.GetTable().GetValue(0, 1).ToDouble(), round(pre_ml, 2))
        self.assertAlmostEqual(table.GetTable().GetValue(0, 2).ToDouble(), round(post_ml, 2))
        # Each examination was segmented on its own T1C.
        pre_seg = slicer.mrmlScene.GetFirstNodeByName("U não 19/10/2026 10:15")
        pre_t1c = pre_volumes["3D AX T1 BRAVO +C"]
        enhancing = pre_seg.GetSegmentation().GetSegmentIdBySegmentName("U ngấm thuốc")
        self.assertEqual(int(slicer.util.arrayFromSegmentBinaryLabelmap(pre_seg, enhancing, pre_t1c).sum()),
                         int((pre_labels == 3).sum()))
        self.assertIsNotNone(post_volumes)
        self.delayDisplay("Trạm U Não: so sánh trước và sau mổ")

    def test_brain_mask_prefetch(self):
        """Loading a complete case starts HD-BET in the background (through the real scene
        observer and its timer); the AI button then reuses that mask instead of a second run."""
        import time

        self.setUp()
        widget = slicer.modules.tramunao.widgetRepresentation().self()
        counter = os.path.join(slicer.util.tempDirectory(), "hd_bet_runs.txt")
        hd_bet = self._fake_hd_bet(self.WORKING_HD_BET, counter)
        received = {}
        widget.logic.hd_bet_ready = lambda: True
        widget.logic.hd_bet_parent = lambda: hd_bet
        widget.logic.monai_logic = lambda: self._fake_monai(labels, received)
        widget.logic.ensure_ai_packages = lambda monai: None
        widget.prefetchCheck.checked = True
        composites = self._slice_composites()
        try:
            volumes, labels = self._four_series_case()
            t1c = volumes["3D AX T1 BRAVO +C"]
            deadline = time.time() + 90
            while widget.logic.cached_brain_mask(t1c) is None and time.time() < deadline:
                slicer.app.processEvents()
                time.sleep(0.05)
            self.assertIsNotNone(widget.logic.cached_brain_mask(t1c), widget.statusLabel.text)
            self.assertEqual(self._runs(counter), 1)
            self.assertIn("Đã tách sọ sẵn", widget.statusLabel.text)
            # Loading shows the T1C, not the series Slicer happened to load last.
            for composite in composites:
                self.assertEqual(composite.GetBackgroundVolumeID(), t1c.GetID())
            # While the AI runs its hidden work copy takes over the views (here: any other volume).
            slicer.util.setSliceViewerLayers(background=volumes["AX T2 FLAIR"])

            widget.aiTumorButton.click()
            self.assertIsNotNone(widget._ai_job)
            # The hidden work copies made for the AI never become what the views show.
            for composite in composites:
                shown = slicer.mrmlScene.GetNodeByID(composite.GetBackgroundVolumeID() or "")
                self.assertTrue(shown is None or shown.GetAttribute(AI_WORK_ATTRIBUTE) != "1",
                                shown is not None and shown.GetName())
            deadline = time.time() + 60
            while widget._ai_job is not None and time.time() < deadline:
                slicer.app.processEvents()
                time.sleep(0.02)
            self.assertIn("AI xong", widget.statusLabel.text)
            self.assertEqual(self._runs(counter), 1)  # the AI reused the prefetched mask
            self.assertEqual(received["corner_values"], [0.0, 0.0, 0.0, 0.0])
            # The slice views are back on the T1C, not blank after the work copies went away.
            for composite in composites:
                self.assertEqual(composite.GetBackgroundVolumeID(), t1c.GetID())
        finally:
            widget.prefetchCheck.checked = False
            for name in ("hd_bet_ready", "hd_bet_parent", "monai_logic", "ensure_ai_packages"):
                delattr(widget.logic, name)
        self.delayDisplay("Trạm U Não: tách sọ chạy sẵn khi nạp ca, AI dùng lại")

    def test_work_grid_keeps_the_box(self):
        """A 0.49 mm GE BRAVO-like volume gets a 1 mm grid over the same box; 1 mm keeps itself."""
        import numpy as np

        self.setUp()
        logic = TramUNaoLogic()
        fine = slicer.util.addVolumeFromArray(np.zeros((60, 200, 200), dtype=np.int16), name="fine")
        fine.SetSpacing(0.49, 0.49, 1.0)
        fine.SetOrigin(-49.0, 30.0, -12.0)
        tilt = vtk.vtkMatrix4x4()  # oblique acquisition: rotate 20 degrees about S
        angle = np.radians(20.0)
        for r, row in enumerate(((-np.cos(angle), np.sin(angle), 0), (-np.sin(angle), -np.cos(angle), 0), (0, 0, 1))):
            for c in range(3):
                tilt.SetElement(r, c, row[c])
        fine.SetIJKToRASDirectionMatrix(tilt)
        grid = logic.work_grid(fine)
        self.assertIsNot(grid, fine)
        self.assertEqual(grid.GetSpacing(), (1.0, 1.0, 1.0))
        self.assertEqual(grid.GetImageData().GetDimensions(), (98, 98, 60))
        fine_bounds, grid_bounds = [0.0] * 6, [0.0] * 6
        fine.GetRASBounds(fine_bounds)
        grid.GetRASBounds(grid_bounds)
        # Same box up to the rounding of 200 x 0.49 mm = 98 mm (exact here).
        for a, b in zip(fine_bounds, grid_bounds):
            self.assertAlmostEqual(a, b, places=3)
        self.assertEqual(grid.GetAttribute(AI_WORK_ATTRIBUTE), "1")

        coarse = slicer.util.addVolumeFromArray(np.zeros((40, 64, 64), dtype=np.int16), name="coarse")
        coarse.SetSpacing(1.0, 1.0, 1.0)
        self.assertIs(logic.work_grid(coarse), coarse)

    def test_ai_mask_smooth_on_fine_reference(self):
        """An AI sphere from the 1 mm grid, imported onto a 0.5 mm T1C, follows the true sphere
        more closely than the 2 x 2 voxel staircase, with the volume kept within 2 %."""
        import numpy as np

        self.setUp()
        logic = TramUNaoLogic()
        n, radius = 48, 9.3
        fine = slicer.util.addVolumeFromArray(np.zeros((n, n, n), dtype=np.int16), name="T1C mịn")
        fine.SetSpacing(0.5, 0.5, 0.5)
        fine.SetOrigin(0.25, 0.25, 0.25)  # outer corner at 0 mm, box 24 mm
        grid = logic.work_grid(fine)
        self.assertEqual(grid.GetSpacing(), (AI_GRID_MM,) * 3)

        def sphere(count, step):
            centres = (np.indices((count,) * 3) + 0.5) * step - n * 0.5 / 2
            return ((centres ** 2).sum(axis=0) <= radius ** 2).astype(np.uint8)

        ai = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "AI ra")
        ai.SetReferenceImageGeometryParameterFromVolumeNode(grid)
        ai_id = ai.GetSegmentation().AddEmptySegment("Neoplasm", "Neoplasm")
        slicer.util.updateSegmentBinaryLabelmapFromArray(sphere(n // 2, AI_GRID_MM), ai, ai_id, grid)
        target = logic.create_tumor_segmentation(fine)
        counts = logic.import_ai_segments(ai, target, fine, {ai_id: 3})
        self.assertIn("U ngấm thuốc", counts)

        truth = sphere(n, 0.5).astype(bool)
        blocky = slicer.util.arrayFromSegmentBinaryLabelmap(ai, ai_id, fine).astype(bool)
        target_id = target.GetSegmentation().GetSegmentIdBySegmentName("U ngấm thuốc")
        smooth = slicer.util.arrayFromSegmentBinaryLabelmap(target, target_id, fine).astype(bool)
        self.assertLess((smooth ^ truth).sum(), 0.75 * (blocky ^ truth).sum())
        self.assertAlmostEqual(smooth.sum() / blocky.sum(), 1.0, delta=0.02)
        self.assertEqual(counts["U ngấm thuốc"], int(smooth.sum()))

    def test_ai_tumor_through_button(self):
        """Press "AI tách u" on a synthetic 4-series case.

        Only the two networks are replaced. The fake MONAI writes the labels the real
        BraTS model wrote on this machine (1 Necrosis, 2 Edema, 3 Neoplasm, 2026-12-01)
        through the same process()/eventCallback contract; the fake HD_BET package is run
        by the real hd_bet_mask.py in a real PythonSlicer process. Registration,
        resampling, masking, import, measuring and clean-up are the production code.
        """
        import time

        import numpy as np

        self.setUp()
        shape = (40, 64, 64)
        # Earlier examination, created first and the same size as the T1C below: a tie the
        # old code broke by picking it, although its study has no T1 and no T2 (case 38).
        decoy_t1c = slicer.util.addVolumeFromArray(np.full(shape, 900, dtype=np.int16),
                                                   name="3D AX T1 BRAVO +C lần trước")
        widget = slicer.modules.tramunao.widgetRepresentation().self()
        # Loaded first, it is the only T1C: step 2 takes it for now...
        widget.refresh_roles()
        self.assertIs(widget.fixedCombo.currentNode(), decoy_t1c)
        sh = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(slicer.mrmlScene)
        patient = sh.CreateSubjectItem(sh.GetSceneItemID(), "BN tổng hợp")
        study_now = sh.CreateStudyItem(patient, "Lần chụp này")
        study_before = sh.CreateStudyItem(patient, "Lần chụp trước")
        volumes, labels = self._four_series_case(study_now)
        # Same patient, earlier examination: a bigger FLAIR the AI must not pick up.
        decoy = slicer.util.addVolumeFromArray(np.full((50, 80, 80), 300, dtype=np.int16), name="AX T2 FLAIR lần trước")
        sh.SetItemParent(sh.GetItemByDataNode(decoy), study_before)
        sh.SetItemParent(sh.GetItemByDataNode(decoy_t1c), study_before)
        received = {}
        counter = os.path.join(slicer.util.tempDirectory(), "hd_bet_runs.txt")
        working_hd_bet = self._fake_hd_bet(self.WORKING_HD_BET, counter)
        broken_hd_bet = self._fake_hd_bet("    raise RuntimeError('fake HD-BET failure')\n", counter)

        class FakeMonaiFactory:
            def __call__(self_inner):
                return self._fake_monai(labels, received)
        FakeMonai = FakeMonaiFactory()

        # ...and moves to the complete examination's T1C once that is loaded.
        widget.refresh_roles()
        self.assertEqual(sorted(widget.logic.role_of(v) for v in volumes.values()), ["FLAIR", "T1", "T1C", "T2"])
        self.assertEqual(widget.logic.role_of(decoy), "FLAIR")
        t1c = volumes["3D AX T1 BRAVO +C"]

        # Step 2 by its button: the default reference is the complete examination's T1C, and
        # only that examination is aligned (the earlier one must not be moved).
        self.assertIs(widget.fixedCombo.currentNode(), t1c)
        widget.registerButton.click()
        for name, node in volumes.items():
            if node is not t1c:
                self.assertEqual(node.GetAttribute(REGISTERED_ATTRIBUTE), t1c.GetID(), name)
        self.assertIsNone(decoy.GetAttribute(REGISTERED_ATTRIBUTE))
        self.assertIsNone(decoy_t1c.GetAttribute(REGISTERED_ATTRIBUTE))

        made_folders = []
        real_temp_directory = slicer.util.tempDirectory

        def recording_temp_directory(*args, **kwargs):
            folder = real_temp_directory(*args, **kwargs)
            made_folders.append(folder)
            return folder

        def press_ai_and_wait(hd_bet_folder):
            widget.logic.hd_bet_parent = lambda: hd_bet_folder
            slicer.util.tempDirectory = recording_temp_directory
            try:
                widget.aiTumorButton.click()
                deadline = time.time() + 120
                while widget._ai_job is not None and time.time() < deadline:
                    slicer.app.processEvents()
                    time.sleep(0.02)
            finally:
                slicer.util.tempDirectory = real_temp_directory
                del widget.logic.hd_bet_parent

        widget.logic.monai_logic = lambda: FakeMonai()
        widget.logic.ensure_ai_packages = lambda monai: None
        self.assertTrue(widget.skullStripCheck.checked)
        try:
            # A failed skull strip stops the job: the AI must not run on unstripped images.
            press_ai_and_wait(broken_hd_bet)
            self.assertIsNone(widget._ai_job)
            self.assertNotIn("inputs", received)
            self.assertIn("Không tách sọ được", widget.statusLabel.text)
            self.assertEqual(widget.aiTumorButton.text, "AI tách u")
            self.assertTrue(made_folders)
            self.assertFalse(any(os.path.exists(f) for f in made_folders), made_folders)
            self.assertEqual([n.GetName() for n in slicer.util.getNodesByClass("vtkMRMLVolumeNode")
                              if n.GetAttribute(AI_WORK_ATTRIBUTE) == "1"], [])

            made_folders.clear()
            press_ai_and_wait(working_hd_bet)
        finally:
            del widget.logic.monai_logic
            del widget.logic.ensure_ai_packages

        self.assertIsNone(widget._ai_job)
        # The patient's T1C copy and brain mask written for HD-BET are gone from %TEMP%.
        self.assertTrue(made_folders)
        self.assertFalse(any(os.path.exists(f) for f in made_folders), made_folders)
        # The brain mask reached the AI: the background (50, below the fake's threshold) is 0.
        self.assertEqual(received["corner_values"], [0.0, 0.0, 0.0, 0.0])
        self.assertNotIn("Không tách sọ được", widget.statusLabel.text)
        self.assertEqual(received["model"], "brats-gli-v1.0.0")
        # FLAIR, T1C, T1, T2 order, every input on the T1C grid.
        self.assertEqual([name for name, _dims in received["inputs"]], ["AI FLAIR", "AI T1C", "AI T1", "AI T2"])
        self.assertEqual({dims for _name, dims in received["inputs"]}, {(64, 64, 40)})
        for name, node in volumes.items():
            if node is not t1c:
                self.assertEqual(node.GetAttribute(REGISTERED_ATTRIBUTE), t1c.GetID(), name)

        seg = widget.measureSegCombo.currentNode()
        self.assertIsNotNone(seg)
        segmentation = seg.GetSegmentation()
        for value, name in ((3, "U ngấm thuốc"), (1, "Hoại tử"), (2, "Phù quanh u")):
            mask = slicer.util.arrayFromSegmentBinaryLabelmap(seg, segmentation.GetSegmentIdBySegmentName(name), t1c)
            self.assertEqual(int(mask.sum()), int((labels == value).sum()), name)
        self.assertEqual(widget.measureTable.rowCount, len(TUMOR_SEGMENTS))
        self.assertEqual(widget.measureTable.item(0, 0).text(), "U ngấm thuốc")
        self.assertGreater(float(widget.measureTable.item(0, 1).text()), 0)
        # Working copies and the temporary AI node are gone; the button is ready again.
        self.assertEqual([n.GetName() for n in slicer.util.getNodesByClass("vtkMRMLVolumeNode")
                          if n.GetAttribute(AI_WORK_ATTRIBUTE) == "1"], [])
        self.assertEqual([n.GetName() for n in slicer.util.getNodesByClass("vtkMRMLSegmentationNode")], [seg.GetName()])
        self.assertEqual(widget.aiTumorButton.text, "AI tách u")
        self.assertIn("AI xong", widget.statusLabel.text)
        # Only series of the T1C's own examination were used, and the doctor is told which.
        self.assertIn("AX T2 FLAIR,", widget.statusLabel.text + ",")
        self.assertNotIn("lần trước", widget.statusLabel.text)
        self.assertIsNone(decoy.GetAttribute(REGISTERED_ATTRIBUTE))
        self.assertIsNone(decoy_t1c.GetAttribute(REGISTERED_ATTRIBUTE))
        self.assertNotIn("thay cho", widget.statusLabel.text)  # no stand-in series were needed

        # Pressing the button again (say, for another tumour type) reuses the brain mask:
        # HD-BET ran twice so far (the failed run and the working one), it must not run again.
        self.assertEqual(self._runs(counter), 2)
        self.assertIsNotNone(widget.logic.cached_brain_mask(t1c))
        real_confirm = slicer.util.confirmYesNoDisplay
        slicer.util.confirmYesNoDisplay = lambda *args, **kwargs: True  # "overwrite the drawn segments?"
        widget.logic.monai_logic = lambda: FakeMonai()
        widget.logic.ensure_ai_packages = lambda monai: None
        try:
            started = time.time()
            press_ai_and_wait(working_hd_bet)
        finally:
            slicer.util.confirmYesNoDisplay = real_confirm
            del widget.logic.monai_logic
            del widget.logic.ensure_ai_packages
        self.assertIn("AI xong", widget.statusLabel.text)
        self.assertEqual(self._runs(counter), 2)
        self.assertLess(time.time() - started, 30)
        self.delayDisplay("Trạm U Não: nút AI tách u chạy trọn luồng")

    def test_floating_wizard(self):
        """Drive the floating menu by its real buttons on an offscreen host widget.

        Uses Close, not Dock: Dock writes the user's FloatingMenu preference.
        """
        widget = slicer.modules.tramunao.widgetRepresentation().self()
        host = qt.QWidget()
        host.resize(1100, 760)
        wizard = TramUNaoFloatingWizard(widget, host=host, viewport=host)
        wizard.show_floating(0)
        slicer.app.processEvents()

        self.assertTrue(wizard.active)
        self.assertEqual(wizard.stack.count, 9)
        # isHidden(), not visible: the host is never shown in the headless test.
        self.assertTrue(all(step["box"].isHidden() for step in widget._steps))
        self.assertFalse(wizard.frame.isHidden())
        self.assertGreaterEqual(wizard.statusSlot.indexOf(widget.statusLabel), 0)
        self.assertFalse(wizard.prevButton.enabled)

        wizard.stepButtons[2].click()
        self.assertEqual(wizard.stack.currentIndex, 2)
        self.assertIn("3 / 9", wizard.stepLabel.text)
        self.assertIn("Phân đoạn u", wizard.stepLabel.text)
        wizard.nextButton.click()
        self.assertEqual(wizard.stack.currentIndex, 3)
        # Steps 2..9 start inside collapsed ctkCollapsibleButtons; ensure active page controls are unhidden
        # and all non-active pages stay hidden (never paint on top of each other).
        self.assertFalse(widget.measureButton.isHidden())
        self.assertFalse(widget.measureTable.isHidden())
        for pi in range(wizard.stack.count):
            self.assertEqual(wizard.stack.widget(pi).isHidden(), pi != 3)
        # Opening "Công cụ khác" makes the page taller; the floating frame must follow
        # (its 250 ms timer) instead of clipping the tools that just appeared.
        import time
        page = wizard.stack.currentWidget()
        more = page.findChildren("ctkCollapsibleButton")[0]
        self.assertTrue(more.collapsed)
        before = page.sizeHint.height()
        more.click()
        self.assertFalse(more.collapsed)
        deadline = time.time() + 2.0
        while time.time() < deadline:
            slicer.app.processEvents()
            time.sleep(0.02)
        self.assertGreater(page.sizeHint.height(), before)
        self.assertGreaterEqual(wizard.stack.maximumHeight, page.sizeHint.height())
        more.click()

        # A page wider than the frame (larger system fonts on the doctor's 125 % screen): the
        # frame widens and never scrolls sideways when Qt brings a right-hand control into view.
        needed = TramUNaoFloatingWizard.WIDTH + 60
        page.setMinimumWidth(needed)
        deadline = time.time() + 2.0
        while time.time() < deadline:
            slicer.app.processEvents()
            time.sleep(0.02)
        self.assertGreater(wizard.frame.width, needed)
        self.assertLessEqual(wizard.frame.width, TramUNaoFloatingWizard.MAX_WIDTH)
        wizard.scroll.ensureWidgetVisible(widget.measureButton, 400, 0)
        slicer.app.processEvents()
        self.assertEqual(wizard.scroll.horizontalScrollBar().value, 0)
        page.setMinimumWidth(0)
        wizard.prevButton.click()
        self.assertEqual(wizard.stack.currentIndex, 2)
        wizard.stepButtons[8].click()
        self.assertFalse(wizard.nextButton.enabled)

        wizard.hideButton.click()
        self.assertTrue(wizard.frame.isHidden())
        self.assertFalse(wizard.pill.isHidden())
        wizard.pill.click()
        self.assertFalse(wizard.frame.isHidden())
        self.assertTrue(wizard.pill.isHidden())

        wizard.closeButton.click()
        self.assertFalse(wizard.active)
        self.assertTrue(wizard.frame.isHidden())
        for step in widget._steps:
            self.assertGreaterEqual(step["box_layout"].indexOf(step["page"]), 0)
            self.assertFalse(step["box"].isHidden())
            # A page left on the Ignored policy would collapse to nothing in the dock.
            self.assertEqual(step["page"].sizePolicy.verticalPolicy(), qt.QSizePolicy.Preferred)
        self.assertGreaterEqual(widget.layout.indexOf(widget.statusLabel), 0)
        self.delayDisplay("Trạm U Não: menu nổi chuyển bước và trả về dock đúng")

    def test_floating_wizard_gives_3d_panel_back(self):
        """Closing the 9-step menu brings back the 3D panel it folded (doctor, 2026-12-13).

        The stand-in has the interface the menu uses on script 02's panel; the menu itself
        is driven by its real Close button.
        """
        widget = slicer.modules.tramunao.widgetRepresentation().self()
        host = qt.QWidget()
        host.resize(1100, 760)

        class ViewerPanelStandIn:
            def __init__(self):
                self.panel_collapsed = False
                self.pill_btn = qt.QPushButton("Trạm 3D (N)", host)
                self.pill_btn.hide()
                self.hint_lbl = qt.QLabel("", host)
                self.shortcut_n = qt.QShortcut(qt.QKeySequence("N"), host)

            def set_panel_collapsed(self, collapsed):
                self.panel_collapsed = bool(collapsed)
                self.pill_btn.setVisible(self.panel_collapsed)

        previous = getattr(slicer, "_tumor3dPanel", None)
        panel = ViewerPanelStandIn()
        slicer._tumor3dPanel = panel
        try:
            wizard = TramUNaoFloatingWizard(widget, host=host, viewport=host)
            wizard.show_floating(0)
            self.assertTrue(panel.panel_collapsed)
            self.assertTrue(panel.pill_btn.isHidden())
            wizard.closeButton.click()
            # Before the fix the panel stayed folded with its button hidden: nothing to click.
            self.assertFalse(panel.panel_collapsed)
            # A panel the doctor had folded comes back folded, with its button.
            panel.set_panel_collapsed(True)
            wizard.show_floating(0)
            wizard.closeButton.click()
            self.assertTrue(panel.panel_collapsed)
            self.assertFalse(panel.pill_btn.isHidden())
        finally:
            slicer._tumor3dPanel = previous
        self.delayDisplay("Trạm U Não: đóng menu 9 bước thì bảng 3D hiện lại")

    def test_measure_through_widget(self):
        import numpy as np

        volume_array = np.zeros((40, 64, 64), dtype=np.int16)
        volume_array[15:25, 20:40, 20:40] = 800
        volume = slicer.util.addVolumeFromArray(volume_array, name="3D AX T1 BRAVO +C")
        volume.SetSpacing(0.5, 0.5, 1.0)

        widget = slicer.modules.tramunao.widgetRepresentation().self()
        widget.refresh_roles()
        widget.refresh_roles()
        slicer.app.processEvents()
        self.assertEqual(widget.logic.role_of(volume), "T1C")
        # Re-filling the table must not leave stale combo boxes over the name column.
        self.assertEqual(widget.roleTable.rowCount, 1)
        self.assertEqual(widget.roleTable.item(0, 0).text(), "3D AX T1 BRAVO +C")
        self.assertIsNone(widget.roleTable.cellWidget(0, 0))
        self.assertEqual(len(widget.roleTable.findChildren("QComboBox")), widget.roleTable.rowCount)

        widget.segReferenceCombo.setCurrentNode(volume)
        widget.createSegButton.click()
        seg = widget.measureSegCombo.currentNode()
        self.assertIsNotNone(seg)
        enhancing_id = seg.GetSegmentation().GetSegmentIdBySegmentName("U ngấm thuốc")
        mask = np.zeros(volume_array.shape, dtype=np.uint8)
        mask[15:25, 20:40, 20:40] = 1
        slicer.util.updateSegmentBinaryLabelmapFromArray(mask, seg, enhancing_id, volume)

        widget.measureReferenceCombo.setCurrentNode(volume)
        widget.measureButton.click()
        self.assertEqual(widget.measureTable.rowCount, len(TUMOR_SEGMENTS))
        self.assertEqual(widget.measureTable.item(0, 0).text(), "U ngấm thuốc")
        expected_ml = 10 * 20 * 20 * 0.5 * 0.5 * 1.0 / 1000.0
        self.assertAlmostEqual(float(widget.measureTable.item(0, 1).text()), expected_ml, places=2)

        # D1 / D2 drawn where they were measured, as long as the table says.
        lines = {n.GetName(): n for n in slicer.util.getNodesByClass("vtkMRMLMarkupsLineNode")
                 if n.GetAttribute(DIAMETER_LINE_ATTRIBUTE) == "1"}
        self.assertEqual(sorted(lines), ["D1", "D2"])
        self.assertEqual({n.GetAttribute("TramUNao.Segment") for n in lines.values()}, {"U ngấm thuốc"})
        self.assertAlmostEqual(lines["D1"].GetLineLengthWorld(),
                               float(widget.measureTable.item(0, 2).text()), delta=0.06)
        self.assertAlmostEqual(lines["D2"].GetLineLengthWorld(),
                               float(widget.measureTable.item(0, 3).text()), delta=0.06)

        # A real mouse click on the "Hoại tử" row (empty here) replaces the lines and says so.
        def click_row(row):
            table = widget.measureTable
            was_hidden = table.isHidden()
            table.show()
            slicer.app.processEvents()
            centre = table.visualItemRect(table.item(row, 0)).center()
            for kind in (qt.QEvent.MouseButtonPress, qt.QEvent.MouseButtonRelease):
                slicer.app.sendEvent(table.viewport(), qt.QMouseEvent(
                    kind, qt.QPointF(centre), qt.Qt.LeftButton, qt.Qt.LeftButton, qt.Qt.NoModifier))
            slicer.app.processEvents()
            if was_hidden:
                table.hide()

        click_row(1)
        self.assertIn("Hoại tử: chưa có vùng nào để đo", widget.statusLabel.text)
        self.assertEqual([n for n in slicer.util.getNodesByClass("vtkMRMLMarkupsLineNode")
                          if n.GetAttribute(DIAMETER_LINE_ATTRIBUTE) == "1"], [])
        click_row(0)
        self.assertIn("U ngấm thuốc: D1", widget.statusLabel.text)

        # Slice views must draw the smoothed surface, not the voxel-staircase labelmap,
        # and that surface must follow an edit made after the node was created.
        closed = slicer.vtkSegmentationConverter.GetSegmentationClosedSurfaceRepresentationName()
        display = seg.GetDisplayNode()
        self.assertEqual(display.GetPreferredDisplayRepresentationName2D(), closed)
        self.assertEqual(seg.GetSegmentation().GetConversionParameter("Smoothing factor"), SURFACE_SMOOTHING)
        surface = seg.GetSegmentation().GetSegment(enhancing_id).GetRepresentation(closed)
        self.assertIsNotNone(surface)
        self.assertGreater(surface.GetNumberOfPoints(), 0)
        # An unsmoothed voxel surface has every vertex on the 0.25 mm half-voxel grid.
        from vtk.util.numpy_support import vtk_to_numpy
        points = vtk_to_numpy(surface.GetPoints().GetData())
        off_grid = np.abs(points / 0.25 - np.round(points / 0.25)) > 0.02
        self.assertGreater(float(off_grid.any(axis=1).mean()), 0.5)

        # Segment Editor shows the labelmap in 2D while editing, and an edit drops the surface;
        # leaving the editor must bring the smoothed drawing back.
        display.SetPreferredDisplayRepresentationName2D(
            slicer.vtkSegmentationConverter.GetSegmentationBinaryLabelmapRepresentationName())
        mask[14, 20:40, 20:40] = 1  # the user paints one more slice
        slicer.util.updateSegmentBinaryLabelmapFromArray(mask, seg, enhancing_id, volume)
        self.assertFalse(seg.GetSegmentation().ContainsRepresentation(closed))
        self.assertGreaterEqual(widget.refresh_smooth_display(), 1)
        self.assertEqual(display.GetPreferredDisplayRepresentationName2D(), closed)
        self.assertTrue(seg.GetSegmentation().ContainsRepresentation(closed))
        self.delayDisplay("Trạm U Não: đo trên ca tổng hợp đúng")
