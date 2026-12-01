"""复核 E08 的四组提示和日志，并输出同题配对的参数对比表。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.compare import mcnemar_exact
from src import data, parser_v2, score
from src.config import ROOT, load_config

CONFIGS = {
    0: "E11_b0_matched",
    1: "E08_i2_fewshot1_matched",
    3: "E08_i2_fewshot3_matched",
    5: "E13_i2_fewshot5_matched",
}


def protocol(cfg: dict) -> tuple:
    """项目编号、备注、负责人和 shots 不参与非研究因素比较。"""
    return (
        cfg["model"], cfg["gen"], cfg["data"],
        {key: value for key, value in cfg["prompt"].items() if key != "shots"},
        cfg.get("review", {}).get("template", ""),
    )


def holm(p_values: list[float]) -> list[float]:
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for i, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        running = max(running, min(1.0, p_values[index] * (len(p_values) - i)))
        adjusted[index] = running
    return adjusted


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preflight", action="store_true", help="只验证四个配置和已留存的 0/5-shot 两端")
    args = ap.parse_args()
    configs = {k: load_config(ROOT / "configs" / f"{name}.yaml") for k, name in CONFIGS.items()}
    base = configs[0]
    common = protocol(asdict(base))
    check(base.prompt.example_split == "dev" and base.data.split == "val", "示例与评测划分不对")
    for k, cfg in configs.items():
        check(cfg.prompt.shots == k and protocol(asdict(cfg)) == common, f"{k}-shot 配置不受控")

    subset_path = base.abspath(base.data.subset_file)
    subset_sha = hashlib.sha256(subset_path.read_bytes()).hexdigest()
    records, meta = data.load_subset(subset_path)
    check(len(records) == 300 and meta["split"] == "val", "冻结子集不匹配")
    raw_dir = base.abspath(base.data.raw_dir)
    mapping = data.load_mapping(raw_dir)
    template = base.abspath(base.prompt.template).read_text(encoding="utf-8")
    subjects = sorted({r.subject for r in records})
    pools = {s: data.load_subject(raw_dir, s, "dev")[:5] for s in subjects}
    check(all(len(pool) == 5 for pool in pools.values()), "某学科不足 5 条 dev 示例")

    runs = {}
    for k in (0, 5) if args.preflight else CONFIGS:
        name = configs[k].exp_id
        summary = json.loads((ROOT / "logs" / f"{name}_summary.json").read_bytes())
        rows = [json.loads(line) for line in (ROOT / "logs" / f"{name}.jsonl").read_bytes().splitlines()]
        check(protocol(summary["config"]) == common and summary["config"]["prompt"]["shots"] == k,
              f"{name}: 实际运行配置不匹配")
        check(summary["subset_sha256"] == subset_sha and summary["parser_version"] == parser_v2.RULES_VERSION
              and not summary["debug"] and summary["oom_retries"] == 0, f"{name}: 评测口径不匹配")
        check(summary["n_calls"] == 300 and summary["generate_calls"] == 75,
              f"{name}: 推理次数不符合预设")
        expected_ids = {s: [r.sample_id for r in pool[:k]] for s, pool in pools.items()} if k else {}
        check(summary["example_ids_by_subject"] == expected_ids, f"{name}: 示例来源或顺序不一致")
        check(len(rows) == len(records), f"{name}: 题数不一致")
        examples = {s: data.render_examples(pool, cot=False, n=k) for s, pool in pools.items()}
        for r, row in zip(records, rows):
            expected = data.build_prompt(r, template, data.subject_zh(mapping, r.subject), examples[r.subject])
            check((row["subject"], row["sample_id"], row["gold"], row["prompt"])
                  == (r.subject, r.sample_id, r.answer, expected), f"{name}: {r.subject}/{r.sample_id} 输入不一致")
            check(parser_v2.extract(row["raw_output"]).pred == row["pred"]
                  and (row["pred"] == r.answer) == row["correct"], f"{name}: 逐题评分不一致")
        check(all(summary[key] == value for key, value in score.summarize(rows, name).items()),
              f"{name}: 日志重算与汇总不一致")
        if k:
            base_summary = runs[0][1]
            check(all(summary[key] == base_summary[key] for key in ("timing_scope", "environment", "warmup_batches")),
                  f"{name}: 环境或计时口径与基线不同")
        runs[k] = (rows, summary)
    if args.preflight:
        print("四组配置仅差 shots；0/5-shot 端点的完整提示、示例和评分已通过核验。")
        return

    outcomes = [row["correct"] for row in runs[0][0]]
    pairs = []
    for k in (1, 3, 5):
        other = [row["correct"] for row in runs[k][0]]
        fixed = sum(not a and b for a, b in zip(outcomes, other))
        broken = sum(a and not b for a, b in zip(outcomes, other))
        pairs.append((fixed, broken, mcnemar_exact(fixed, broken)))
    adjusted = holm([p for _, _, p in pairs])
    metrics = {k: (*pair, adj) for k, pair, adj in zip((1, 3, 5), pairs, adjusted)}
    print("| shots | 实验 | 答对数 | 准确率 | 格式有效率 | 截断率 | 生成总耗时 | 改对 / 改错 | McNemar p | Holm p |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, (_, summary) in runs.items():
        cells = ["—", "—", "—"]
        if k:
            fixed, broken, p, adj = metrics[k]
            cells = [f"{fixed} / {broken}", f"{p:.4g}", f"{adj:.4g}"]
        print(f"| {k} | {summary['exp_id']} | {summary['n_correct']}/{summary['n']} | {summary['acc']:.2%} | "
              f"{summary['format_valid_rate']:.2%} | {summary['truncation_rate']:.2%} | "
              f"{summary['total_gen_seconds']:.2f} s | {' | '.join(cells)} |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
