"""核验两个正式运行的配置、题目、模型输入和逐题结果，不改写日志。"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ROOT
from src.data import load_subset
from src.run_artifacts import output_paths
from src.score import summarize


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_run(run_id: str, expected: list[tuple[str, str, str]]) -> tuple[dict, list[dict]]:
    path, summary_path = output_paths(ROOT / "logs", run_id)
    summary = json.loads(summary_path.read_bytes())
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    require(summary["exp_id"] == run_id and not summary["debug"], f"{run_id} 不是正式运行")
    require(bool(re.fullmatch(r"[a-f0-9]{40}", summary["commit"])), f"{run_id} 没有干净的 Git commit")
    require([(r["subject"], r["sample_id"], r["gold"]) for r in rows] == expected,
            f"{run_id} 的题目、顺序或参考答案与冻结子集不一致")
    for r in rows:
        require(r["exp_id"] == run_id and r["commit"] == summary["commit"],
                f"{run_id} 的逐题日志与汇总标识不一致")
        require(r["status"] in {"ok", "truncated", "parse_fail"}, f"{run_id} 有系统失败，须完整复跑")
        require(r["correct"] == (r["pred"] == r["gold"]), f"{run_id} 有逐题判分不一致")
    require(all(summary[k] == v for k, v in summarize(rows, run_id).items()),
            f"{run_id} 的汇总与逐题日志不一致")
    return summary, rows


def _protocol(summary: dict) -> dict:
    cfg = dict(summary["config"])
    for key in ("owner", "note", "exp_id"):
        cfg.pop(key, None)
    # 早期归档的 E13 比自检代码更早；未启用的 review 在两种配置中语义相同。
    cfg.setdefault("review", {"template": ""})
    return cfg


def _output(row: dict) -> tuple:
    first = row.get("initial") or {}
    return (row["raw_output"], row.get("all_samples"), first.get("raw_output"))


def _state(row: dict) -> tuple:
    first = row.get("initial") or {}
    return (row["status"], row.get("sample_truncated"), row.get("sample_token_counts"),
            row.get("sample_preds"), first.get("pred"))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference", help="原始运行编号")
    ap.add_argument("repeat", help="成员新运行编号")
    args = ap.parse_args()
    try:
        require(args.reference != args.repeat, "复现必须用新的运行编号，不能用同一份日志自比")
        subset, _ = load_subset(ROOT / "subsets" / "subset_v1.json")
        expected = [(r.subject, r.sample_id, r.answer) for r in subset]
        require(len(expected) == 300, "预期 300 题的冻结子集")
        a, left = read_run(args.reference, expected)
        b, right = read_run(args.repeat, expected)
        require(_protocol(a) == _protocol(b), "模型、提示、生成配置或种子不同")
        for k in ("subset_sha256", "parser_version", "example_ids_by_subject", "warmup_batches",
                  "n_calls", "generate_calls", "oom_retries", "timing_scope"):
            require(a[k] == b[k], f"评测条件不同：{k}")
        require(a["oom_retries"] == 0, "有 OOM 拆批，不是正式同设置复现")
        require(all(x["model_input"] == y["model_input"] for x, y in zip(left, right)),
                "首轮模型完整输入不一致；检查题目、dev 数据、学科映射或对话模板")
        require(all((x.get("review") or {}).get("prompt") == (y.get("review") or {}).get("prompt")
                    for x, y in zip(left, right)), "复核提示不一致")
    except (ValueError, OSError, KeyError) as error:
        print(f"不能核验：{error}", file=sys.stderr)
        return 2

    n = len(expected)
    discordances = []
    raw_diff = state_diff = 0
    for x, y in zip(left, right):
        raw_diff += _output(x) != _output(y)
        state_diff += _state(x) != _state(y)
        if x["pred"] != y["pred"]:
            discordances.append((x["subject"], x["sample_id"], x["pred"], y["pred"]))
    delta = (b["n_correct"] - a["n_correct"]) * 100 / n
    within_tolerance = abs(delta) <= 1.0
    exact = not (raw_diff or discordances or state_diff)
    verdict = ("逐题一致" if exact else "准确率在容差内，仍须说明逐题差异"
               if within_tolerance else "超出容差，须排查")
    print(f"原实验 {args.reference}（{a['commit'][:8]}）→ 复跑 {args.repeat}（{b['commit'][:8]}）")
    print(f"准确率：{a['acc']:.2%} → {b['acc']:.2%}，差异 {delta:+.2f} pp；格式有效率："
          f"{a['format_valid_rate']:.2%} → {b['format_valid_rate']:.2%}")
    print(f"完整输入匹配 {n}/{n}；原始输出不同 {raw_diff}/{n}，预测不同 {len(discordances)}/{n}，"
          f"生成/解析状态不同 {state_diff}/{n}")
    print(f"生成耗时 {a['total_gen_seconds']:.2f} → {b['total_gen_seconds']:.2f} s（仅记录，不作通过判据）")
    env_diff = sorted(k for k in a["environment"].keys() | b["environment"].keys()
                      if a["environment"].get(k) != b["environment"].get(k))
    if env_diff:
        print(f"环境字段不同：{', '.join(env_diff)}；请记录，不作同环境耗时比较")
    for subject, sid, pred, new in discordances[:5]:
        print(f"  {subject}/{sid}：{pred} → {new}")
    print(f"技术结果：{verdict}。实际运行人、日期、机器和只按 README 操作的情况须由成员确认。")
    return 0 if within_tolerance else 1


if __name__ == "__main__":
    raise SystemExit(main())
