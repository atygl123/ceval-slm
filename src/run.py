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
    """返回 commit hash；若代码有未提交修改，追加 -dirty。

    为什么要标 dirty：说明书要求「每次正式实验记录 commit hash」，
    但如果改完代码没提交就开跑，那个 hash 指向的是旧代码，事后无法复现。
    这里只检查代码与配置目录，不看 logs/（跑实验必然会改日志）。
    """
    dirs = ["src", "scripts", "configs", "prompts", "subsets", "tests"]
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        if not head:
            return "nogit"
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", *dirs],
            cwd=ROOT, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        return f"{head}-dirty" if dirty else head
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

    # 少样本示例：只从 dev 取。
    # 注意：C-Eval 的 dev 与 val 各自独立编号（都是 0 起），所以「用 id 判断示例是否
    # 落在评测集里」只在同一划分内才有意义。跨划分比对会把 dev 的前几条全部误删，
    # 导致 shots=5 实际只注入 2 条——这类静默错误必须靠下面的自检拦住。
    eval_ids = {(r.subject, r.sample_id) for r in records}
    same_split = cfg.prompt.example_split == cfg.data.split
    examples_by_subject: dict[str, str] = {}
    example_counts: dict[str, int] = {}
    if cfg.prompt.shots > 0:
        if same_split:
            print("[!] 示例划分与评测划分相同，已启用题目去重；"
                  "正常情况下示例应取自 dev、评测取自 val")
        for subject in sorted({r.subject for r in records}):
            pool = D.load_subject(raw_dir, subject, cfg.prompt.example_split)
            if same_split:
                pool = [d for d in pool if (d.subject, d.sample_id) not in eval_ids]
            use = pool[: cfg.prompt.shots]
            example_counts[subject] = len(use)
            examples_by_subject[subject] = D.render_examples(
                use, cot="cot" in Path(cfg.prompt.template).stem, n=cfg.prompt.shots
            )
        short = {s: n for s, n in example_counts.items() if n < cfg.prompt.shots}
        if short:
            print(f"[!] 以下学科示例不足 {cfg.prompt.shots} 条：{short}"
                  f"（{cfg.prompt.example_split} 划分题数有限）")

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
    if commit.endswith("-dirty"):
        print(f"[!] 代码有未提交修改，本次实验记为 {commit}")
        print("    正式实验请先 commit 再跑，否则该 hash 无法复现")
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
