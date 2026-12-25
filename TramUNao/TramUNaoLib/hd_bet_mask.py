"""
Brain mask with HD-BET, run in its own PythonSlicer process so Slicer stays responsive.

    PythonSlicer hd_bet_mask.py <folder holding HD_BET> <input.nii.gz> <output.nii.gz> <cpu|0>

Writes <output>_mask.nii.gz next to <output>. HD-BET downloads its weights on first use.
"""

import os
import sys


def main(argv):
    hd_bet_parent, input_file, output_file, device = argv[1:5]
    sys.path.insert(0, hd_bet_parent)
    import HD_BET
    from HD_BET.run import run_hd_bet

    if device != "cpu":
        device = int(device)
    config_file = os.path.join(HD_BET.__path__[0], "config.py")
    # "fast" + no test-time augmentation: one model instead of five, about 8x quicker on CPU.
    run_hd_bet([input_file], [output_file], "fast" if device == "cpu" else "accurate", config_file, device,
               postprocess=True, do_tta=device != "cpu", keep_mask=True, overwrite=True, bet=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
