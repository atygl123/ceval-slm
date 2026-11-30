"""单实验执行入口。

用法：
    python -m src.run --config configs/E01_b0_zeroshot.yaml

产出：
    logs/<exp_id>.jsonl          逐题记录（边跑边写，中断不丢已完成部分）
    logs/<exp_id>_summary.json   聚合指标

设计要点：
- 逐题落盘；中断留下的日志不覆盖，须用新编号按统一规则重跑。
- 每行都带 commit hash、模型、精度、种子、解码参数，事后能追溯。
- 解析失败/截断/异常都如实记录并计入分母，不剔除。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data as D
from src import parser_v2 as P
from src import score as S
from src.config import ROOT, Config, load_config
from src.infer import GenOutput, Generator, peak_vram_gb, reset_peak_vram
from src.run_artifacts import code_commit, ensure_unused, output_paths, require_clean_commit


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)  # PyTorch CPU 与所有 CUDA 设备


def majority_vote(samples: list[str]) -> tuple[str | None, str, list[str | None]]:
    """自一致性投票。平票时按 A<B<C<D 取字典序最小者，规则固定可复现。"""
    preds = [P.extract(s).pred for s in samples]
    valid = [p for p in preds if p]
    if not valid:
        return None, "no_valid_sample", preds
    counts = Counter(valid)
    best = max(counts.values())
    winners = sorted([k for k, v in counts.items() if v == best])
    return winners[0], "vote", preds


def review_batch(
    gen: Generator, prompts: list[str], first: GenOutput, review_prompt: str, kwargs: dict
) -> GenOutput:
    # 第二轮只能看到首轮问题和模型首答；标签不经过这条路径。
    return gen.generate(
        prompts, followups=[(samples[0], review_prompt) for samples in first.texts], **kwargs
    )


def review_fields(first: GenOutput, review: GenOutput, i: int, review_prompt: str) -> dict:
    initial_pred = P.extract(first.texts[i][0]).pred
    return {
        "initial": {
            "raw_output": first.texts[i][0],
            "pred": initial_pred,
            "gen_seconds": first.seconds / len(first.texts),
            "n_new_tokens": first.sample_token_counts[i][0],
            "truncated": first.sample_truncated[i][0],
        },
        "review": {
            "prompt": review_prompt,
            "model_input": review.chats[i],
            "gen_seconds": review.seconds / len(review.texts),
            "n_new_tokens": review.sample_token_counts[i][0],
            "truncated": review.sample_truncated[i][0],
        },
    }


def summarize_review(rows: list[dict]) -> dict:
    first_correct = [r["initial"]["pred"] == r["gold"] for r in rows]
    return {
        "initial_correct": sum(first_correct),
        "initial_acc": round(sum(first_correct) / len(rows), 4),
        "initial_format_valid_rate": round(sum(r["initial"]["pred"] is not None for r in rows) / len(rows), 4),
        "wrong_to_right": sum(not c and r["correct"] for c, r in zip(first_correct, rows)),
        "right_to_wrong": sum(c and not r["correct"] for c, r in zip(first_correct, rows)),
        "prediction_changed": sum(r["initial"]["pred"] != r["pred"] for r in rows),
        "initial_gen_seconds": round(sum(r["initial"]["gen_seconds"] for r in rows), 2),
        "review_gen_seconds": round(sum(r["review"]["gen_seconds"] for r in rows), 2),
        "review_truncated": sum(r["review"]["truncated"] for r in rows),
    }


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
    ap.add_argument("--limit", type=int, help="只跑前 N 题，写入 logs/debug/")
    ap.add_argument("--run-id", help="可选的新运行编号，默认使用配置的 exp_id")
    args = ap.parse_args()

    debug = args.limit is not None
    if debug and args.limit <= 0:
        ap.error("--limit 必须为正整数")
    cfg = load_config(args.config)
    run_id = args.run_id or cfg.exp_id
    try:
        jsonl_path, summary_path = output_paths(ROOT / "logs", run_id, debug)
        ensure_unused(jsonl_path, summary_path)
        commit = code_commit() if debug else require_clean_commit(Path(args.config))
    except (ValueError, FileExistsError) as exc:
        ap.error(str(exc))
    if not debug and not cfg.data.subset_file:
        ap.error("正式运行必须指定冻结子集")
    if min(cfg.gen.batch_size, cfg.gen.num_samples, cfg.gen.max_new_tokens) <= 0:
        ap.error("batch_size、num_samples、max_new_tokens 都必须为正整数")
    if cfg.gen.num_samples > 1 and not cfg.gen.do_sample:
        ap.error("多次回答须启用 do_sample")
    review_prompt = None
    if cfg.review.template:
        if cfg.gen.do_sample or cfg.gen.num_samples != 1:
            ap.error("两阶段自检只支持与直答基线相同的单条贪心生成")
        review_prompt = cfg.abspath(cfg.review.template).read_text(encoding="utf-8").strip()
        if not review_prompt:
            ap.error("复核提示不能为空")
    raw_dir = cfg.abspath(cfg.data.raw_dir)
    mapping = D.load_mapping(raw_dir)

    records, subset_meta = build_items(cfg)
    if debug:
        records = records[: args.limit]
    if not records:
        ap.error("没有可评测的题目")

    with open(cfg.abspath(cfg.prompt.template), "r", encoding="utf-8") as f:
        template = f.read()

    # 少样本示例：只从 dev 取。
    # 注意：C-Eval 的 dev 与 val 各自独立编号（都是 0 起），所以「用 id 判断示例是否
    # 落在评测集里」只在同一划分内才有意义。跨划分比对会把 dev 的前几条全部误删，
    # 导致 shots=5 实际只注入 2 条——这类静默错误必须靠下面的自检拦住。
    examples_by_subject: dict[str, str] = {}
    example_ids: dict[str, list[str]] = {}
    if cfg.prompt.shots > 0:
        if (cfg.prompt.example_split != "dev"
                or subset_meta.get("split", cfg.data.split) == "dev"):
            ap.error("少样本示例须取自 dev，且评测不得使用 dev")
        if "[[EXAMPLES]]" not in template:
            ap.error("模板缺少 [[EXAMPLES]]，不会静默略过少样本示例")
        for subject in sorted({r.subject for r in records}):
            pool = D.load_subject(raw_dir, subject, cfg.prompt.example_split)
            use = pool[: cfg.prompt.shots]
            if len(use) != cfg.prompt.shots:
                ap.error(f"{subject} 的 dev 示例不足 {cfg.prompt.shots} 条")
            example_ids[subject] = [r.sample_id for r in use]
            examples_by_subject[subject] = D.render_examples(
                use, cot="cot" in Path(cfg.prompt.template).stem, n=cfg.prompt.shots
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
        allow_oom_split=debug,
    )
    print(f"[{run_id}] 加载模型 {cfg.model.path} ...", flush=True)
    try:
        gen.load()
    except FileNotFoundError as e:
        print(f"\n[x] {e}")
        return 2
    print(f"[{run_id}] 模型加载 {gen.load_seconds:.1f}s，题目 {len(records)} 道", flush=True)
    bs = cfg.gen.batch_size
    gen_kwargs = {
        "max_new_tokens": cfg.gen.max_new_tokens,
        "do_sample": cfg.gen.do_sample,
        "temperature": cfg.gen.temperature,
        "top_p": cfg.gen.top_p,
        "num_samples": cfg.gen.num_samples,
    }
    set_seed(cfg.gen.seed)
    print(f"[{run_id}] 正式参数预热一批，不计入实验", flush=True)
    first_warmup = gen.generate(prompts[:bs], **gen_kwargs)
    if review_prompt is not None:
        review_batch(gen, prompts[:bs], first_warmup, review_prompt, gen_kwargs)
    set_seed(cfg.gen.seed)
    reset_peak_vram()

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    total_generate_calls = 0
    oom_retries = 0
    t_start = time.perf_counter()
    rows: list[dict] = []

    with jsonl_path.open("x", encoding="utf-8") as fout:
        for i in range(0, len(records), bs):
            chunk = records[i:i + bs]
            chunk_prompts = prompts[i:i + bs]
            first = None
            review_out = None
            try:
                first = gen.generate(chunk_prompts, **gen_kwargs)
                if review_prompt is not None:
                    review_out = review_batch(gen, chunk_prompts, first, review_prompt, gen_kwargs)
            except Exception as exc:
                for j, (rec, prompt) in enumerate(zip(chunk, chunk_prompts)):
                    row = {
                        "exp_id": run_id, "commit": commit,
                        "subject": rec.subject, "sample_id": rec.sample_id, "prompt": prompt,
                        "gold": rec.answer, "pred": None, "raw_output": None, "correct": False,
                        "status": "timeout" if isinstance(exc, TimeoutError) else "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    if first is not None:
                        row["failed_stage"] = "review"
                        row["initial_raw_output"] = first.texts[j][0]
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"\n[{run_id}] 生成失败，不发布汇总；请用新编号重跑。", file=sys.stderr)
                raise
            stages = [first, review_out] if review_out is not None else [first]
            out = stages[-1]
            total_generate_calls += sum(stage.generate_calls for stage in stages)
            oom_retries += sum(stage.oom_retries for stage in stages)
            per_q_seconds = sum(stage.seconds for stage in stages) / len(chunk)

            for j, rec in enumerate(chunk):
                samples = out.texts[j]
                if cfg.gen.num_samples > 1:
                    pred, rule, sample_preds = majority_vote(samples)
                    raw = samples[0] if samples else ""
                else:
                    res = P.extract(samples[0] if samples else "")
                    pred, rule, sample_preds = res.pred, res.rule, [res.pred]
                    raw = samples[0] if samples else ""

                sample_token_counts = [n for stage in stages for n in stage.sample_token_counts[j]]
                sample_truncated = [f for stage in stages for f in stage.sample_truncated[j]]
                status = "truncated" if any(sample_truncated) else "ok"
                if pred is None:
                    status = "parse_fail" if status == "ok" else status

                row = {
                    "exp_id": run_id,
                    "config_exp_id": cfg.exp_id,
                    "owner": cfg.owner,
                    "subject": rec.subject,
                    "sample_id": rec.sample_id,
                    "prompt": chunk_prompts[j],
                    "model_input": first.chats[j],
                    "raw_output": raw,
                    "all_samples": samples if cfg.gen.num_samples > 1 else None,
                    "sample_preds": sample_preds if cfg.gen.num_samples > 1 else None,
                    "sample_token_counts": sample_token_counts,
                    "sample_truncated": sample_truncated,
                    "pred": pred,
                    "gold": rec.answer,
                    "correct": pred == rec.answer,
                    "parse_rule": rule,
                    "parser_version": P.RULES_VERSION,
                    "gen_seconds": per_q_seconds,
                    "n_new_tokens": sum(sample_token_counts),
                    "status": status,
                    "model": cfg.model.path,
                    "dtype": cfg.model.dtype,
                    "max_new_tokens": cfg.gen.max_new_tokens,
                    "temperature": cfg.gen.temperature,
                    "do_sample": cfg.gen.do_sample,
                    "top_p": cfg.gen.top_p,
                    "batch_size": bs,
                    "num_samples": cfg.gen.num_samples,
                    "seed": cfg.gen.seed,
                    "commit": commit,
                    "ts": datetime.now().isoformat(timespec="seconds"),
                }
                if review_out is not None:
                    row.update(review_fields(first, review_out, j, review_prompt))
                rows.append(row)
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()

            done = min(i + bs, len(records))
            acc = sum(1 for r in rows if r["correct"]) / len(rows)
            print(f"\r  进度 {done}/{len(records)}  当前准确率 {acc*100:5.1f}%", end="", flush=True)

    print()
    total_wall = time.perf_counter() - t_start
    summary = S.summarize(rows, run_id)
    summary.update({
        "config_file": str(args.config),
        "config": asdict(cfg),
        "debug": debug,
        "parser_version": P.RULES_VERSION,
        "commit": commit,
        "model": cfg.model.path,
        "dtype": cfg.model.dtype,
        "subset_meta": subset_meta,
        "subset_sha256": hashlib.sha256(cfg.abspath(cfg.data.subset_file).read_bytes()).hexdigest()
        if cfg.data.subset_file else None,
        "example_ids_by_subject": example_ids,
        "n_calls": sum(len(r["sample_token_counts"]) for r in rows),
        "generate_calls": total_generate_calls,
        "oom_retries": oom_retries,
        "warmup_batches": 2 if review_prompt is not None else 1,
        "timing_scope": "synchronized model.generate only; excludes warmup and tokenization",
        "environment": {
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "transformers": version("transformers"),
            "device": cfg.model.device,
            "gpu": torch.cuda.get_device_name(gen.model.device) if cfg.model.device == "cuda" else None,
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
        },
        "wall_seconds": round(total_wall, 2),
        "peak_vram_gb": round(peak_vram_gb(), 2),
        "num_samples": cfg.gen.num_samples,
        "batch_size": bs,
    })
    if review_prompt is not None:
        summary["self_check"] = summarize_review(rows)
    with summary_path.open("x", encoding="utf-8") as f:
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
