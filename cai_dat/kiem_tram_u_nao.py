r"""
Headless check of the TramUNao module (no window on screen):

    Slicer.exe --no-splash --no-main-window --python-script kiem_tram_u_nao.py <out_dir>

Registers the module from ..\TramUNao, runs TramUNaoTest (which clicks the real
buttons on a synthetic case), grabs the dock widget to <out_dir>\tram_u_nao.png
and writes <out_dir>\kiem_tram_u_nao.json. Exit code 0 only if the test passed.

Every function imports what it uses: loading a scripted module from a
--python-script removed os/sys/json from the shared __main__ namespace on the
first run (NameError), and the script then never reached exit() and hung.
"""

MODULE_REL = ("TramUNao", "TramUNao.py")


def _module_path():
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), *MODULE_REL)


def _run_checks(result, out_dir, module_path):
    import os

    import qt
    import slicer

    factory = slicer.app.moduleManager().factoryManager()
    factory.registerModule(qt.QFileInfo(module_path))
    factory.loadModules(["TramUNao"])
    result["loaded"] = slicer.app.moduleManager().module("TramUNao") is not None

    import TramUNao
    tester = TramUNao.TramUNaoTest()
    tester.runTest()
    result["passed"] = True

    widget = slicer.modules.tramunao.widgetRepresentation()
    result["measure_rows"] = widget.self().measureTable.rowCount
    result["measure_first_row"] = [widget.self().measureTable.item(0, c).text() for c in range(5)]
    result["status_text"] = widget.self().statusLabel.text
    result["roles"] = {n.GetName(): n.GetAttribute("TramUNao.Role") for n in TramUNao.TramUNaoLogic.case_volumes()}
    # Open every step so the screenshot shows the whole dock.
    for box in widget.findChildren("ctkCollapsibleButton"):
        box.collapsed = False
    widget.resize(440, 1900)
    widget.show()
    slicer.app.processEvents()
    png = os.path.join(out_dir, "tram_u_nao.png")
    result["screenshot_saved"] = bool(widget.grab().save(png))
    widget.hide()
    result["screenshot"] = png

    # Floating menu over a dark stand-in for the view area, at steps 1 and 4.
    host = qt.QWidget()
    host.setStyleSheet("background-color: #0c1318;")
    host.resize(1280, 820)
    wizard = TramUNao.TramUNaoFloatingWizard(widget.self(), host=host, viewport=host)
    shots = []
    for index in (0, 3):
        wizard.show_floating(index)
        host.show()
        slicer.app.processEvents()
        wizard.reposition()
        slicer.app.processEvents()
        page = wizard.stack.currentWidget()
        result.setdefault("floating_widths", {})[f"step{index + 1}"] = {
            "page_min_width": page.minimumSizeHint.width(),
            "viewport_width": wizard.scroll.viewport().width,
            "horizontal_scroll_visible": bool(wizard.scroll.horizontalScrollBar().visible),
        }
        path = os.path.join(out_dir, f"tram_u_nao_floating_step{index + 1}.png")
        if host.grab().save(path):
            shots.append(path)
    result["floating_frame"] = [wizard.frame.x, wizard.frame.y, wizard.frame.width, wizard.frame.height]
    wizard.close()
    host.hide()
    result["floating_screenshots"] = shots


def main():
    import json
    import os
    import sys
    import traceback

    import slicer

    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.expanduser("~"), "SlicerBrainTumor3D_out", "kiem")
    os.makedirs(out_dir, exist_ok=True)
    module_path = _module_path()
    result = {"module_path": module_path, "passed": False}
    status = 1
    try:
        _run_checks(result, out_dir, module_path)
        status = 0
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        try:
            with open(os.path.join(out_dir, "kiem_tram_u_nao.json"), "w", encoding="utf-8") as fh:
                json.dump(result, fh, ensure_ascii=False, indent=2)
        finally:
            slicer.util.exit(status)


main()
