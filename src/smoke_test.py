"""G0 冒烟测试：用 10 道题量出真实成本，再决定预算。

这个脚本存在的唯一目的，是回答四个问题（说明书 §4.3 第 4 条）：
1. 单题耗时多少 ms？
2. 输出长度多少 token？
3. 峰值显存多少 GB，离 6GB 还有多少余量？
4. 400 题全量跑要多久？

用法：
    python -m src.smoke_test --model cache/models/Qwen2.5-1.5B-Instruct --n 10
    python -m src.smoke_test --model ... --probe-long     # 额外测 5-shot 长提示是否爆显存

注意计时口径：
- 第一次 forward 含 cudnn autotune，必须先 warmup 一次再计时，否则耗时虚高数倍。
- 计时只覆盖 generate()，不含模型加载与数据读取。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data as D
from src import parser_v1 as P
from src.config import ROOT
from src.infer import (
    Generator,
    peak_vram_gb,
    reset_peak_vram,
    vram_free_gb,
    vram_total_gb,
)


def pick_probe_records(raw_dir: Path, mapping: dict, n: int) -> list[D.Record]:
    """每学科取 1 题，尽量覆盖不同学科；学科不够再回头补。"""
    counts = D.available_subjects(raw_dir, "val")
    subjects = [s for s, c in sorted(counts.items(), key=lambda kv: -kv[1]) if c > 0]
    picked: list[D.Record] = []
    for subject in subjects:
        if len(picked) >= n:
            break
        recs = sorted(D.load_subject(raw_dir, subject, "val"), key=lambda r: int(r.sample_id))
        if recs:
            picked.append(recs[0])
    if len(picked) < n:
        for subject in subjects:
            recs = sorted(D.load_subject(raw_dir, subject, "val"), key=lambda r: int(r.sample_id))
            for rec in recs[1:]:
                if len(picked) >= n:
                    break
                picked.append(rec)
    return picked[:n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cache/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--template", default="prompts/zero_shot_direct.txt")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=1, help="冒烟阶段用 1，测「单题」耗时")
    ap.add_argument("--full-size", type=int, default=300, help="用于外推全量耗时的题数")
    ap.add_argument("--probe-long", action="store_true", help="额外测 5-shot 长提示的显存占用")
    args = ap.parse_args()

    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not model_path.exists():
        print(f"[x] 模型目录不存在：{model_path}")
        print("    先运行： python scripts/download_model.py")
        return 2

    raw_dir = ROOT / "data/raw/ceval-exam"
    if not (raw_dir / "val").exists():
        print(f"[x] 数据目录不存在：{raw_dir / 'val'}")
        print("    先运行： python scripts/download_data.py")
        return 2

    mapping = D.load_mapping(raw_dir)
    template = (ROOT / args.template).read_text(encoding="utf-8")
    records = pick_probe_records(raw_dir, mapping, args.n)
    prompts = [D.build_prompt(r, template, D.subject_zh(mapping, r.subject)) for r in records]

    print("=" * 62)
    print("C-Eval 冒烟测试（G0）")
    print("=" * 62)
    print(f"模型      {model_path.name}")
    print(f"精度      {args.dtype}")
    print(f"显存      总 {vram_total_gb():.2f} GB / 当前空闲 {vram_free_gb():.2f} GB")
    print(f"题目      {len(records)} 道，覆盖 {len({r.subject for r in records})} 个学科")
    print(f"模板      {args.template}  max_new_tokens={args.max_new_tokens}")

    gen = Generator(str(model_path), dtype=args.dtype, system_prompt="你是一个中文考试助手，回答简洁准确。")

    print("\n[1/4] 加载模型 ...")
    gen.load()
    print(f"      完成，耗时 {gen.load_seconds:.1f}s")
    print(f"      加载后空闲显存 {vram_free_gb():.2f} GB")

    chat = gen.build_chat(prompts)
    in_lens = gen.count_tokens(chat)
    print(f"\n[2/4] 输入长度 平均 {statistics.mean(in_lens):.0f} tok，"
          f"最长 {max(in_lens)} tok，最短 {min(in_lens)} tok")

    reset_peak_vram()
    print("\n[3/4] warmup（不计入统计）...")
    gen.generate([prompts[0]], max_new_tokens=min(4, args.max_new_tokens))
    reset_peak_vram()
    print("      完成")

    print(f"\n[4/4] 正式计时 {len(records)} 题 ...")
    per_q_ms: list[float] = []
    out_lens: list[int] = []
    parsed_ok = 0
    details: list[dict] = []

    bs = max(1, args.batch_size)
    for start in range(0, len(records), bs):
        chunk = records[start:start + bs]
        chunk_prompts = prompts[start:start + bs]
        out = gen.generate(chunk_prompts, max_new_tokens=args.max_new_tokens)
        per_q_sec = out.seconds / len(chunk)

        for j, rec in enumerate(chunk):
            idx = start + j
            n_tok = out.per_item_new_tokens[j]
            text = out.texts[j][0]
            res = P.extract(text)

            per_q_ms.append(per_q_sec * 1000)
            out_lens.append(n_tok)
            parsed_ok += 1 if res.pred else 0
            details.append({
                "subject": rec.subject,
                "sample_id": rec.sample_id,
                "input_tokens": in_lens[idx],
                "ms": round(per_q_sec * 1000, 1),
                "n_new_tokens": n_tok,
                "raw_output": text,
                "pred": res.pred,
                "rule": res.rule,
                "gold": rec.answer,
            })
            print(f"      [{idx + 1}/{len(records)}] {rec.subject:<22} {per_q_sec*1000:7.0f} ms  "
                  f"{n_tok:3d} tok  -> {res.pred or '解析失败'} (gold={rec.answer})")

    peak = peak_vram_gb()
    mean_ms = statistics.mean(per_q_ms)
    p50_ms = statistics.median(per_q_ms)
    max_ms = max(per_q_ms)
    mean_out = statistics.mean(out_lens)
    est_full_min = mean_ms * args.full_size / 1000 / 60

    print("\n" + "=" * 62)
    print("结果")
    print("=" * 62)
    print(f"  单题耗时    平均 {mean_ms:7.0f} ms   p50 {p50_ms:7.0f} ms   最大 {max_ms:7.0f} ms")
    print(f"  输出长度    平均 {mean_out:5.1f} tok   最大 {max(out_lens)} tok")
    print(f"  峰值显存    {peak:.2f} GB / {vram_total_gb():.2f} GB "
          f"（余量 {vram_total_gb() - peak:.2f} GB）")
    print(f"  格式可解析  {parsed_ok}/{len(records)} = {parsed_ok/len(records)*100:.0f}%")
    print(f"  按单题均耗时外推 {args.full_size} 题：约 {est_full_min:.1f} 分钟")

    oom_risk = "低"
    if vram_total_gb() - peak < 0.6:
        oom_risk = "高（余量不足 0.6GB，5-shot 长提示很可能爆）"
    elif vram_total_gb() - peak < 1.2:
        oom_risk = "中（建议 5-shot 时 batch=1）"
    print(f"  显存风险    {oom_risk}")

    long_probe = None
    if args.probe_long:
        print("\n附加：5-shot 长提示显存探测")
        dev = D.load_subject(raw_dir, records[0].subject, "dev")
        examples = D.render_examples(dev, cot=False, n=5)
        # 必须用带 [[EXAMPLES]] 占位的 few-shot 模板，否则示例拼不进去，
        # 测出来的"5-shot 长度"和零样本一模一样，等于没测
        fs_tpl_path = ROOT / "prompts/few_shot_direct.txt"
        fs_template = fs_tpl_path.read_text(encoding="utf-8")
        long_prompt = D.build_prompt(
            records[0], fs_template, D.subject_zh(mapping, records[0].subject), examples
        )
        long_tokens = gen.count_tokens(gen.build_chat([long_prompt]))[0]
        print(f"      5-shot 输入长度 {long_tokens} tok（零样本 {in_lens[0]} tok）")
        reset_peak_vram()
        try:
            out = gen.generate([long_prompt], max_new_tokens=args.max_new_tokens)
            long_peak = peak_vram_gb()
            print(f"      跑通，峰值显存 {long_peak:.2f} GB，耗时 {out.seconds*1000:.0f} ms")
            long_probe = {"ok": True, "input_tokens": long_tokens,
                          "peak_vram_gb": round(long_peak, 2),
                          "ms": round(out.seconds * 1000, 1)}
        except Exception as e:  # noqa: BLE001
            print(f"      [x] 失败：{type(e).__name__}: {str(e)[:160]}")
            long_probe = {"ok": False, "input_tokens": long_tokens, "error": str(e)[:300]}

    report = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "model": str(model_path),
        "dtype": args.dtype,
        "template": args.template,
        "max_new_tokens": args.max_new_tokens,
        "n": len(records),
        "load_seconds": round(gen.load_seconds, 2),
        "mean_input_tokens": round(statistics.mean(in_lens), 1),
        "mean_ms_per_q": round(mean_ms, 1),
        "p50_ms_per_q": round(p50_ms, 1),
        "max_ms_per_q": round(max_ms, 1),
        "mean_new_tokens": round(mean_out, 1),
        "peak_vram_gb": round(peak, 2),
        "vram_total_gb": round(vram_total_gb(), 2),
        "format_valid_rate": round(parsed_ok / len(records), 3),
        "est_full_run_minutes": round(est_full_min, 1),
        "full_size": args.full_size,
        "long_probe": long_probe,
        "details": details,
    }
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    out_path = log_dir / "smoke_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已保存 -> {out_path}")
    print("把上面四行数字填进《选型与环境一页纸》，G0 即通过。")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(main())
