"""评分层：只做聚合，不做判定。

判定在 parser + run 里完成（correct = pred == gold），这里负责把逐题记录
汇总成说明书 §3.2 要求的指标：
- 总体准确率 = 答对题数 / 全部评测题数（解析失败的题也算在分母里，不许剔）
- 各学科准确率
- 答案格式有效率 = 能唯一确定选项的题数 / 全部题数
- 截断率、解析失败数、总耗时、平均单题耗时
"""
from __future__ import annotations

from collections import defaultdict
from statistics import mean


def _rate(num: int, den: int) -> float:
    return round(num / den, 4) if den else 0.0


def summarize(rows: list[dict], exp_id: str = "") -> dict:
    n = len(rows)
    if n == 0:
        return {"exp_id": exp_id, "n": 0}

    correct = sum(1 for r in rows if r.get("correct"))
    parsed = sum(1 for r in rows if r.get("pred"))
    truncated = sum(1 for r in rows if r.get("status") == "truncated")
    errors = sum(1 for r in rows if r.get("status") == "error")

    by_subject: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_subject[r["subject"]].append(r)

    per_subject = {}
    for subject, rs in sorted(by_subject.items()):
        per_subject[subject] = {
            "n": len(rs),
            "acc": _rate(sum(1 for r in rs if r.get("correct")), len(rs)),
            "format_valid": _rate(sum(1 for r in rs if r.get("pred")), len(rs)),
        }

    lat = [r["gen_seconds"] for r in rows if r.get("gen_seconds") is not None]
    tokens = [r["n_new_tokens"] for r in rows if r.get("n_new_tokens") is not None]

    # 解析规则的命中分布：知道分数是靠哪条规则"救回来"的，很有用
    rule_dist: dict[str, int] = defaultdict(int)
    for r in rows:
        rule_dist[r.get("parse_rule") or "none"] += 1

    summary = {
        "exp_id": exp_id,
        "n": n,
        "acc": _rate(correct, n),
        "format_valid_rate": _rate(parsed, n),
        "truncation_rate": _rate(truncated, n),
        "error_count": errors,
        "n_correct": correct,
        "total_gen_seconds": round(sum(lat), 2) if lat else 0.0,
        "mean_gen_ms_per_q": round(mean(lat) * 1000, 1) if lat else 0.0,
        "mean_new_tokens": round(mean(tokens), 1) if tokens else 0.0,
        "per_subject": per_subject,
        "parse_rule_dist": dict(sorted(rule_dist.items(), key=lambda kv: -kv[1])),
    }
    if all("sample_truncated" in r for r in rows):
        flags = [flag for r in rows for flag in r["sample_truncated"]]
        summary["n_truncated_samples"] = sum(flags)
        summary["sample_truncation_rate"] = _rate(sum(flags), len(flags))
    return summary


def format_table(summary: dict) -> str:
    """命令行里打印一个小表，方便一眼看出基线跑得对不对。"""
    lines = [
        f"实验 {summary['exp_id']}  n={summary['n']}",
        f"  总体准确率       {summary['acc']*100:6.2f}%",
        f"  格式有效率       {summary['format_valid_rate']*100:6.2f}%",
        f"  截断率           {summary['truncation_rate']*100:6.2f}%",
        f"  平均单题耗时     {summary['mean_gen_ms_per_q']:8.1f} ms",
        f"  平均输出 token   {summary['mean_new_tokens']:8.1f}",
        f"  总生成耗时       {summary['total_gen_seconds']:8.1f} s",
        "",
        f"  {'学科':<28}{'n':>5}{'准确率':>9}{'格式有效':>10}",
    ]
    for subject, v in summary["per_subject"].items():
        lines.append(
            f"  {subject:<28}{v['n']:>5}{v['acc']*100:>8.1f}%{v['format_valid']*100:>9.1f}%"
        )
    return "\n".join(lines)
