#!/usr/bin/env bash
# Install slicerrc.py into ~/.slicerrc.py and record this workstation folder for macOS/Linux.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${SCRIPT_DIR}/slicerrc.py"
DST="${HOME}/.slicerrc.py"
MARKER="${HOME}/.slicer_tram3d_dir"

if [ ! -f "${SRC}" ]; then
    echo "[ERROR] Not found: ${SRC}" >&2
    exit 1
fi

if [ -f "${DST}" ]; then
    cp -f "${DST}" "${DST}.bak"
    echo "[OK] Backed up existing file to ${DST}.bak"
fi

cp -f "${SRC}" "${DST}"
printf '%s' "${SCRIPT_DIR}" > "${MARKER}"

echo "[OK] Installed ${DST}"
echo "     Workstation folder: ${SCRIPT_DIR}"
echo ""
echo "Next step — install required extensions (core = 12, or pass --full for all ~45):"
echo "  SLICER_INSTALL_PROFILE=core /path/to/Slicer --no-splash --no-main-window --python-script \"${SCRIPT_DIR}/cai_dat/install_extensions.py\""
echo "  (run twice so PyTorch installs after PyTorchUtils loads on restart)"
