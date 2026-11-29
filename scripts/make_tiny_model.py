"""生成一个「迷你 Qwen2」用于管线自检（随机权重，约 20MB）。

用途：在 3.1GB 真模型还没下完时，先验证 data → infer → parser → score → 日志
整条链路是通的。它的输出是乱码、准确率约 25%，**这是正常的**——它只证明代码能跑，
不产生任何可用结果，不要写进实验记录表。

用法：
    python scripts/make_tiny_model.py
    python -m src.smoke_test --model cache/models/_tiny_qwen --n 5
    python -m src.run --config configs/E00_smoke.yaml --limit 4   # 需先把 model.path 指过去

真模型就绪后请直接用 cache/models/Qwen2.5-1.5B-Instruct。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "cache/models/Qwen2.5-1.5B-Instruct"
DST = ROOT / "cache/models/_tiny_qwen"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    args = ap.parse_args()

    try:
        from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    except ImportError:
        print("[x] 需要 torch + transformers：pip install torch transformers")
        return 2

    # tokenizer 必须是真的，否则 chat template 与特殊 token 都验证不到
    tok_src = SRC if (SRC / "tokenizer.json").exists() else None
    if tok_src is None:
        print(f"[x] 找不到 tokenizer：{SRC / 'tokenizer.json'}")
        print("    先运行 scripts/download_model.py（只需小文件也能跑，权重可后补）")
        return 2

    tokenizer = AutoTokenizer.from_pretrained(str(tok_src), trust_remote_code=True)
    vocab_size = len(tokenizer)
    print(f"词表大小 {vocab_size}")

    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=args.hidden,
        intermediate_size=args.hidden * 2,
        num_hidden_layers=args.layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        tie_word_embeddings=True,
    )
    model = Qwen2ForCausalLM(cfg)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"随机初始化 {n_param/1e6:.1f}M 参数")

    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(DST))
    tokenizer.save_pretrained(str(DST))

    size_mb = sum(f.stat().st_size for f in DST.iterdir()) / 1024**2
    print(f"已生成 {DST}（{size_mb:.0f} MB）")
    print("\n自检命令：")
    print("  python -m src.smoke_test --model cache/models/_tiny_qwen --n 5")
    print("注意：随机权重输出无意义，只用于验证管线；结果不得进实验记录表。")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(main())
