"""单实验执行入口。

用法：
    python -m src.run --config configs/E01_b0_zeroshot.yaml

产出：
    logs/<exp_id>.jsonl          逐题记录（边跑边写，中断不丢已完成部分）
    logs/<exp_id>_summary.json   聚合指标

设计要点：
- 逐题落盘。跑 400 题中途崩了不用从头再来，这是实验管理的基本功。
- 每行都带 commit hash、模型、精度、种子、解码参数，事后能追溯。
- 解析失败/截断/异常都如实记录并计入分母，不剔除。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data as D
from src import parser_v1 as P
from src import score as S
from src.config import ROOT, Config, load_config
from src.infer import Generator, peak_vram_gb, reset_peak_vram


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or "nogit"
    except Exception:
        return "nogit"


def majority_vote(samples: list[str]) -> tuple[str | None, str, list[str | None]]:
    """自一致性投票。平票时按 A<B<C<D 取字典序最小者，规则固定可复现。"""
    preds: list[str | None] = []
    rules: list[str] = []
    for s in samples:
        r = P.extract(s)
        preds.append(r.pred)
        rules.append(r.rule)
    valid = [p for p in preds if p]
    if not valid:
        return None, "no_valid_sample", preds
    counts = Counter(valid)
    best = max(counts.values())
    winners = sorted([k for k, v in counts.items() if v == best])
    return winners[0], "vote", preds


def build_items(cfg: Config) -> tuple[list[D.Record], dict]:
    raw_dir = cfg.abspath(cfg.data.raw_dir)

    if cfg.data.subset_file:
        recs, meta = D.load_subset(cfg.abspath(cfg.data.subset_file))
        return recs, meta

    if not cfg.data.subjects or cfg.data.per_subject <= 0:
        raise ValueError("config 里要么给 data.subset_file，要么给 subjects + per_subject")
    recs = D.select_subset(
        raw_dir, cfg.data.subjects, cfg.data.per_subject, cfg.data.split, cfg.gen.seed
    )
    return recs, {"mode": "on_the_fly", "seed": cfg.gen.seed}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题，调试用")
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw_dir = cfg.abspath(cfg.data.raw_dir)
    mapping = D.load_mapping(raw_dir)

    records, subset_meta = build_items(cfg)
    if args.limit:
        records = records[: args.limit]

    with open(cfg.abspath(cfg.prompt.template), "r", encoding="utf-8") as f:
        template = f.read()

    # 少样本示例：只从 dev 取，且只取本学科内、不在评测子集里的题
    eval_ids = {(r.subject, r.sample_id) for r in records}
    examples_by_subject: dict[str, str] = {}
    if cfg.prompt.shots > 0:
        for subject in sorted({r.subject for r in records}):
            dev = D.load_subject(raw_dir, subject, cfg.prompt.example_split)
            dev = [d for d in dev if (d.subject, d.sample_id) not in eval_ids]
            examples_by_subject[subject] = D.render_examples(
                dev, cot="cot" in Path(cfg.prompt.template).stem, n=cfg.prompt.shots
            )

    prompts = [
        D.build_prompt(
            r, template, D.subject_zh(mapping, r.subject), examples_by_subject.get(r.subject, "")
        )
        for r in records
    ]

    gen = Generator(
        str(cfg.abspath(cfg.model.path)),
        dtype=cfg.model.dtype,
        device=cfg.model.device,
        system_prompt=cfg.prompt.system,
    )
    print(f"[{cfg.exp_id}] 加载模型 {cfg.model.path} ...")
    try:
        gen.load()
    except FileNotFoundError as e:
        print(f"\n[x] {e}")
        return 2
    print(f"[{cfg.exp_id}] 模型加载 {gen.load_seconds:.1f}s，题目 {len(records)} 道")

    logs_dir = ROOT / "logs"
    logs_dir.mkdir(exist_ok=True)
    jsonl_path = logs_dir / f"{cfg.exp_id}.jsonl"
    commit = git_commit()
    reset_peak_vram()

    t_start = time.perf_counter()
    rows: list[dict] = []
    bs = cfg.gen.batch_size

    with open(jsonl_path, "w", encoding="utf-8") as fout:
        for i in range(0, len(records), bs):
            chunk = records[i:i + bs]
            chunk_prompts = prompts[i:i + bs]
            out = gen.generate(
                chunk_prompts,
                max_new_tokens=cfg.gen.max_new_tokens,
                do_sample=cfg.gen.do_sample,
                temperature=cfg.gen.temperature,
                top_p=cfg.gen.top_p,
                num_samples=cfg.gen.num_samples,
            )
            per_q_seconds = out.seconds / len(chunk)

            for j, rec in enumerate(chunk):
                samples = out.texts[j]
                if cfg.gen.num_samples > 1:
                    pred, rule, sample_preds = majority_vote(samples)
                    raw = samples[0] if samples else ""
                else:
                    res = P.extract(samples[0] if samples else "")
                    pred, rule, sample_preds = res.pred, res.rule, [res.pred]
                    raw = samples[0] if samples else ""

                n_tok = out.per_item_new_tokens[j]
                # 生成恰好达到上限，视为可能被截断（保守判定，宁多不少）
                status = "truncated" if n_tok >= cfg.gen.max_new_tokens else "ok"
                if pred is None:
                    status = "parse_fail" if status == "ok" else status

                row = {
                    "exp_id": cfg.exp_id,
                    "owner": cfg.owner,
                    "subject": rec.subject,
                    "sample_id": rec.sample_id,
                    "prompt": chunk_prompts[j],
                    "raw_output": raw,
                    "all_samples": samples if cfg.gen.num_samples > 1 else None,
                    "sample_preds": sample_preds if cfg.gen.num_samples > 1 else None,
                    "pred": pred,
                    "gold": rec.answer,
                    "correct": pred == rec.answer,
                    "parse_rule": rule,
                    "gen_seconds": round(per_q_seconds, 4),
                    "n_new_tokens": n_tok,
                    "status": status,
                    "model": cfg.model.path,
                    "dtype": cfg.model.dtype,
                    "max_new_tokens": cfg.gen.max_new_tokens,
                    "temperature": cfg.gen.temperature,
                    "batch_size": bs,
                    "num_samples": cfg.gen.num_samples,
                    "seed": cfg.gen.seed,
                    "commit": commit,
                    "ts": datetime.now().isoformat(timespec="seconds"),
                }
                rows.append(row)
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()

            done = min(i + bs, len(records))
            acc = sum(1 for r in rows if r["correct"]) / len(rows)
            print(f"\r  进度 {done}/{len(records)}  当前准确率 {acc*100:5.1f}%", end="", flush=True)

    print()
    total_wall = time.perf_counter() - t_start
    summary = S.summarize(rows, cfg.exp_id)
    summary.update({
        "config_file": str(args.config),
        "commit": commit,
        "model": cfg.model.path,
        "dtype": cfg.model.dtype,
        "subset_meta": subset_meta,
        "n_calls": len(rows) * cfg.gen.num_samples,
        "wall_seconds": round(total_wall, 2),
        "peak_vram_gb": round(peak_vram_gb(), 2),
        "num_samples": cfg.gen.num_samples,
        "batch_size": bs,
    })
    with open(logs_dir / f"{cfg.exp_id}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print()
    print(S.format_table(summary))
    print(f"\n  峰值显存 {summary['peak_vram_gb']:.2f} GB   墙钟 {total_wall:.1f}s")
    print(f"  逐题记录 -> {jsonl_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(main())
