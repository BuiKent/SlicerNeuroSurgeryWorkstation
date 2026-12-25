r"""
Command line for the Vietnamese Slicer translation.

    python viet_hoa.py split    # goc\Slicer_vi_upstream.ts -> can_dich\*.json
    python viet_hoa.py status   # coverage per tier
    python viet_hoa.py build    # ban_dich\*.json -> dau_ra\Slicer_vi.ts (exit 1 if any rejected)

Install the result in Slicer: module "Language Tools" (LanguagePacks extension),
option "Local folder", input folder = dau_ra, then "Update translation files",
set "Application language" to Vietnamese and restart.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ts_tools  # noqa: E402

UPSTREAM = os.path.join(HERE, "goc", "Slicer_vi_upstream.ts")
CAN_DICH = os.path.join(HERE, "can_dich")
BAN_DICH = os.path.join(HERE, "ban_dich")
DAU_RA = os.path.join(HERE, "dau_ra", "Slicer_vi.ts")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Việt hóa lõi 3D Slicer")
    parser.add_argument("command", choices=["split", "status", "build"])
    args = parser.parse_args(argv)

    if args.command == "split":
        counts = ts_tools.split(UPSTREAM, CAN_DICH)
        for tier, n in counts.items():
            print(f"{tier}: {n} chuỗi")
        return 0

    if args.command == "status":
        stats = ts_tools.coverage_by_tier(UPSTREAM, BAN_DICH)
        done = sum(v[0] for v in stats.values())
        total = sum(v[1] for v in stats.values())
        for tier, (d, t) in stats.items():
            print(f"{tier}: {d}/{t}")
        print(f"Tổng: {done}/{total} ({100.0 * done / max(total, 1):.1f}%)")
        return 0

    os.makedirs(BAN_DICH, exist_ok=True)
    report = ts_tools.build(UPSTREAM, BAN_DICH, DAU_RA)
    print(f"Đã ghi {DAU_RA}")
    print(f"Đã dịch {report['translated']}/{report['total']}")
    if report["unknown_ids"]:
        print(f"⚠ {len(report['unknown_ids'])} id không có trong tệp gốc: {report['unknown_ids'][:10]}")
    if report["rejected"]:
        print(f"❌ {len(report['rejected'])} bản dịch bị loại vì sai placeholder:")
        for item in report["rejected"][:40]:
            print(json.dumps(item, ensure_ascii=False))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
