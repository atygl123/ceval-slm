"""环境自检：装完依赖先跑这个，别等 smoke test 报错才发现 torch 是 CPU 版。

用法： python scripts/check_env.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    print("=" * 58)
    print("环境自检")
    print("=" * 58)
    ok = True

    print(f"Python      {sys.version.split()[0]}  ({sys.executable})")

    try:
        import torch
    except ImportError:
        print("[x] torch 未安装")
        return 2

    print(f"torch       {torch.__version__}")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA 可用   {cuda_ok}", end="")
    if cuda_ok:
        print(f"  (编译版本 {torch.version.cuda})")
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        print(f"GPU         {props.name}")
        print(f"显存        总 {total/1024**3:.2f} GB / 当前空闲 {free/1024**3:.2f} GB")
        # 真跑一次矩阵乘，确认不是"能看见卡但用不了"
        try:
            a = torch.randn(512, 512, device="cuda", dtype=torch.float16)
            b = a @ a
            torch.cuda.synchronize()
            print(f"GPU 计算    通过（结果范数 {b.norm().item():.1f}）")
        except Exception as e:  # noqa: BLE001
            print(f"[x] GPU 计算失败：{e}")
            ok = False
    else:
        print()
        print("[!] CUDA 不可用。多半是装成了 CPU 版 torch。重装：")
        print("    pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124")
        ok = False

    try:
        import transformers
        print(f"transformers {transformers.__version__}")
    except ImportError:
        print("[x] transformers 未安装")
        ok = False

    for mod in ("accelerate", "datasets", "yaml", "pandas"):
        try:
            m = __import__(mod)
            print(f"{mod:<12} {getattr(m, '__version__', 'ok')}")
        except ImportError:
            print(f"[x] {mod} 未安装")
            ok = False

    root = Path(__file__).resolve().parent.parent
    model_dir = root / "cache/models/Qwen2.5-1.5B-Instruct"
    data_dir = root / "data/raw/ceval-exam/val"
    print()
    ckpt = model_dir / "model.safetensors"
    if ckpt.exists():
        print(f"模型        已就绪（{ckpt.stat().st_size/1024**3:.2f} GB）")
    elif model_dir.exists():
        print("模型        仅有配置文件，权重缺失（运行 scripts/download_model.py）")
        print("            可先用 scripts/make_tiny_model.py 验证管线")
    else:
        print("模型        缺失（运行 scripts/download_model.py）")
    print(f"数据        {'已就绪' if data_dir.exists() else '缺失（运行 scripts/download_data.py）'}")

    usage = shutil.disk_usage(root)
    print(f"磁盘        {root.drive} 剩余 {usage.free/1024**3:.1f} GB")

    print()
    print("结论：" + ("可以开始跑 smoke test" if ok else "先修上面的问题"))
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(main())
