"""用 v2 统一重评 E01–E03 的原始输出，不做任何推理或覆盖。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data, parser_v2, score
from src.config import ROOT
from src.run_artifacts import ensure_unused, output_paths, require_clean_commit


def main() -> None:
    commit = require_clean_commit()
    logs = ROOT / "logs"
    sources = ("E01_b0_zeroshot", "E02_i1_cot", "E03_i2_fewshot5")
    records, _ = data.load_subset(ROOT / "subsets/subset_v1.json")
    expected = {(r.subject, r.sample_id): r.answer for r in records}
    prepared = []
    for source in sources:
        src, src_summary = output_paths(logs, source)
        original = json.loads(src_summary.read_text(encoding="utf-8"))
        with src.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        observed = {(r["subject"], r["sample_id"]): r["gold"] for r in rows}
        if len(rows) != len(expected) or observed != expected:
            raise ValueError(f"{source}: 题目或标签不匹配，拒绝重评")
        exp_id = f"{source}_v2_rescore"
        paths = output_paths(logs, exp_id)
        ensure_unused(*paths)
        changed = 0
        for r in rows:
            if r.get("all_samples") or r["status"] not in {"ok", "truncated", "parse_fail"}:
                raise ValueError(f"{source}: 只支持已完整结束的历史单样本实验")
            result = parser_v2.extract(r["raw_output"])
            changed += result.pred != r["pred"]
            r.update(
                source_exp_id=source, exp_id=exp_id, scoring_commit=commit,
                parser_version=parser_v2.RULES_VERSION, pred=result.pred,
                correct=result.pred == r["gold"], parse_rule=result.rule,
                status="truncated" if r["status"] == "truncated"
                else "parse_fail" if result.pred is None else "ok",
            )
        summary = {
            **original, **score.summarize(rows, exp_id), "source_exp_id": source,
            "source_jsonl": f"logs/{src.name}", "source_commit": original["commit"],
            "scoring_commit": commit, "parser_version": parser_v2.RULES_VERSION,
            "rescore_only": True, "pred_changed_count": changed,
        }
        prepared.append((paths, rows, summary))
    for (out, summary_path), rows, summary in prepared:
        with out.open("x", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with summary_path.open("x", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"{out.stem}: n={summary['n']}, acc={summary['acc']:.2%}, "
              f"pred_changed={summary['pred_changed_count']}")


if __name__ == "__main__":
    main()
