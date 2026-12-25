r"""
Compile viet_hoa\dau_ra\Slicer_vi.ts to .qm, install it and switch Slicer to Vietnamese.

    Slicer.exe --no-splash --no-main-window --python-script install_vietnamese.py

Uses the LanguagePacks extension logic (same steps as its "Update translation
files" button with the "Local folder" source) but skips installFontFiles():
this LanguagePacks build ships no font files, yet that call still points the
viewer fonts at NotoSansTC, which would not exist.

To go back to English: Python console -> slicer.app.settings().setValue('language', 'en_US'), restart.
"""

import datetime
import json
import os
import traceback

import qt
import slicer

HERE = os.path.dirname(os.path.abspath(__file__))
TS_FOLDER = os.path.join(os.path.dirname(HERE), "viet_hoa", "dau_ra")
LOG_DIR = os.environ.get("NEURO_INSTALL_LOG_DIR") or os.path.join(
    os.path.expanduser("~"), "SlicerBrainTumor3D_out", "logs")


def main():
    # Local imports: a --python-script may lose module globals (see kiem_tram_u_nao.py).
    import datetime
    import json
    import os
    import traceback

    import qt
    import slicer

    os.makedirs(LOG_DIR, exist_ok=True)
    result = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "ts_folder": TS_FOLDER}
    status = 1
    try:
        import LanguageTools

        logic = LanguageTools.LanguageToolsLogic()
        logic.logCallback = lambda message: result.setdefault("log", []).append(message)
        logic.removeTemporaryFolder()
        logic.copyTsFilesFromFolder(TS_FOLDER, False)
        logic.normalizeTsFiles()
        logic.convertTsFilesToQmFiles()
        qm_files = sorted(f for f in os.listdir(logic.translationFilesFolder) if f.endswith(".qm"))
        result["qm_files"] = qm_files
        logic.installQmFiles()
        logic.enableInternationalization()

        language = qt.QLocale("vi").name()  # the language selector stores QLocale names, e.g. vi_VN
        slicer.app.settings().setValue("language", language)
        target = slicer.app.translationFolders()[0]
        result.update({
            "language": language,
            "translation_folder": target,
            "installed": [f for f in os.listdir(target) if f.startswith("Slicer_vi")],
        })
        status = 0 if result["installed"] else 1
    except Exception:
        result["error"] = traceback.format_exc()
    with open(os.path.join(LOG_DIR, "cai_tieng_viet_ketqua.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    slicer.util.exit(status)


main()
