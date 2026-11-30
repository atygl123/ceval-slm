"""两实验配对比较：McNemar 检验 + 分学科差异表。

为什么必须做配对检验：
同一批 300 题上"+1.67pp"听起来是提升，但如果改对 18 题、改错 13 题，
在统计上完全可能是噪声。不报 p 值就下结论，是这类实验最常被抓的点。

用法：
    python scripts/compare.py logs/E01_b0_zeroshot.jsonl logs/E02_i1_cot.jsonl
    python scripts/compare.py <基线> <对照> --label 基线 --label CoT
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load(path: str) -> dict:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    index = {(r["subject"], r["sample_id"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError(f"{path}: 重复题号")
    if any(r["status"] in {"error", "timeout"} for r in rows):
        raise ValueError(f"{path}: 有系统失败的题目，须先补跑完整实验")
    return index


def mcnemar_exact(b: int, c: int) -> float:
    """双侧精确 McNemar（二项检验），不依赖 scipy。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("other")
    ap.add_argument("--label", action="append", default=[])
    args = ap.parse_args()

    base = load(args.base)
    other = load(args.other)
    keys = sorted(set(base) & set(other))
    if not keys:
        print("[x] 两个实验没有交集题号，检查是否使用了同一份子集")
        return 1

    only_a, only_b = set(base) - set(other), set(other) - set(base)
    if only_a or only_b:
        print(f"[!] 题号不一致：仅基线有 {len(only_a)} 题，仅对照有 {len(only_b)} 题")
        return 1
    if any(base[k]["gold"] != other[k]["gold"] for k in keys):
        print("[x] 参考选项不一致，拒绝比较")
        return 1

    acc_a = sum(base[k]["correct"] for k in keys) / len(keys)
    acc_b = sum(other[k]["correct"] for k in keys) / len(keys)
    fix = sum(1 for k in keys if not base[k]["correct"] and other[k]["correct"])
    broke = sum(1 for k in keys if base[k]["correct"] and not other[k]["correct"])
    p = mcnemar_exact(fix, broke)

    name_a = args.label[0] if args.label else Path(args.base).stem
    name_b = args.label[1] if len(args.label) > 1 else Path(args.other).stem

    print("=" * 62)
    print(f"配对比较  n={len(keys)}")
    print("=" * 62)
    print(f"  {name_a:<28}{acc_a*100:6.2f}%")
    print(f"  {name_b:<28}{acc_b*100:6.2f}%")
    print(f"  {'差值':<26}{(acc_b - acc_a)*100:+6.2f} pp")
    print()
    print(f"  改对（基线错 → 对照对）  {fix:>4} 题")
    print(f"  改错（基线对 → 对照错）  {broke:>4} 题")
    print(f"  净变化                   {fix-broke:+4} 题")
    print(f"  McNemar 精确检验         p = {p:.4g}")
    print("  " + ("差异显著（p<0.05）" if p < 0.05 else "差异不显著，不能宣称有效提升"))

    # 这批"改错"的题就是错误案例分析的现成素材
    to_wrong = [k for k in keys if base[k]["correct"] and not other[k]["correct"]]

    per = defaultdict(lambda: [0, 0, 0])
    for k in keys:
        s = k[0]
        per[s][0] += 1
        per[s][1] += base[k]["correct"]
        per[s][2] += other[k]["correct"]

    print()
    print(f"  {'学科':<34}{'n':>4}{name_a[:8]:>9}{name_b[:8]:>9}{'差值':>9}")
    for s, (n, ca, cb) in sorted(per.items(), key=lambda kv: (kv[1][2] / kv[1][0] - kv[1][1] / kv[1][0])):
        print(f"  {s:<34}{n:>4}{ca/n*100:>8.1f}%{cb/n*100:>8.1f}%{(cb-ca)/n*100:>+8.1f}pp")

    # 时长与调用开销
    ta = sum(base[k]["gen_seconds"] for k in keys)
    tb = sum(other[k]["gen_seconds"] for k in keys)
    print()
    print(f"  生成总耗时   {name_a}: {ta:.1f}s   {name_b}: {tb:.1f}s   "
          f"（{tb/max(ta,1e-9):.2f}×）")
    print(f"  平均单题     {ta/len(keys)*1000:.0f} ms  →  {tb/len(keys)*1000:.0f} ms")

    if to_wrong:
        print()
        print(f"  「改对变错」的 {len(to_wrong)} 题（挑 5 个放进错误案例）：")
        for s, sid in to_wrong[:5]:
            r = other[(s, sid)]
            print(f"    {s}/{sid}: 基线 {base[(s,sid)]['pred']} → 对照 {r['pred']}，"
                  f"正确 {r['gold']}，状态 {r['status']}")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(main())
