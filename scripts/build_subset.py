"""统计各学科 val 题数，并生成冻结评测子集。

先 --list 看题数，再定学科——C-Eval 的 val 各学科题数不均，
拍脑袋选学科很可能遇到"某科不足 20 题"。

用法：
    python scripts/build_subset.py --list
    python scripts/build_subset.py --subjects high_school_physics,law,... --per-subject 50 --out subsets/subset_v1.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data as D
from src.config import ROOT

RAW = ROOT / "data/raw/ceval-exam"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="只打印各学科 val 题数")
    ap.add_argument("--split", default="val")
    ap.add_argument("--subjects", default="", help="逗号分隔的学科 id")
    ap.add_argument("--per-subject", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="subsets/subset_v1.json")
    ap.add_argument("--min-per-subject", type=int, default=20, help="说明书的硬门槛")
    args = ap.parse_args()

    if not (RAW / args.split).exists():
        print(f"[x] 找不到 {RAW / args.split}，先运行 scripts/download_data.py")
        return 2

    counts = D.available_subjects(RAW, args.split)
    mapping = D.load_mapping(RAW)
    total = sum(counts.values())

    if args.list or not args.subjects:
        print(f"{args.split} 划分共 {len(counts)} 个学科、{total} 题\n")
        print(f"{'学科 id':<34}{'中文名':<14}{'题数':>5}")
        for subject, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            flag = "  <-- 够 50" if n >= 50 else ("  <-- 仅够 20" if n >= 20 else "  [!] 不足 20")
            print(f"{subject:<34}{D.subject_zh(mapping, subject):<14}{n:>5}{flag}")
        enough50 = [s for s, n in counts.items() if n >= 50]
        print(f"\n可凑 50 题/科的学科数：{len(enough50)}")
        print(f"这批学科合计题数：{sum(counts[s] for s in enough50)}")
        if not args.subjects:
            print("\n挑好学科后重新运行，例如：")
            print(f"  python scripts/build_subset.py --subjects {','.join(sorted(enough50)[:8])} "
                  f"--per-subject 50")
            return 0

    subjects = [s.strip() for s in args.subjects.split(",") if s.strip()]
    missing = [s for s in subjects if s not in counts]
    if missing:
        print(f"[x] 未知学科：{missing}")
        return 1
    short = [(s, counts[s]) for s in subjects if counts[s] < args.min_per_subject]
    if short:
        print(f"[x] 以下学科不足 {args.min_per_subject} 题，违反说明书门槛：{short}")
        return 1

    records = D.select_subset(RAW, subjects, args.per_subject, args.split, args.seed)
    meta = {
        "name": "C-Eval 本组自选子集",
        "split": args.split,
        "seed": args.seed,
        "per_subject": args.per_subject,
        "subjects": subjects,
        "n_total": len(records),
        "rule": "每学科内按 sample_id 升序后，用 Random(f'{seed}:{subject}') 无放回抽样",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "note": "冻结后不得更换。若确需修改，所有配置必须全量重评并记录原因。",
    }
    out = ROOT / args.out
    D.save_subset(out, records, meta)

    print(f"已生成 {out}")
    print(f"  学科 {len(subjects)} 个，共 {len(records)} 题，种子 {args.seed}")
    print(f"  分布：" + json.dumps(
        {s: args.per_subject for s in subjects}, ensure_ascii=False))
    print("\n接着冻结：")
    print('  git add subsets/ src/parser_v1.py && git commit -m "freeze: subset_v1 + parser_v1"')
    print("  git tag frozen-v1")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(main())
