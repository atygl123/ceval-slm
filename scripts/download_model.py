"""下载 Qwen2.5-Instruct 权重到项目内 cache/models/。

为什么不用 huggingface_hub.snapshot_download：
1. 单连接在国内常被限速到 0.3–0.6 MB/s，3.1GB 要两小时；
2. 多连接分块后通常能到 3–4 MB/s，并支持断点续传（中断重跑不会从头开始）。

用法：
    python scripts/download_model.py                       # 1.5B（3.1GB，本课题基线）
    python scripts/download_model.py --size 0.5B           # 0.5B（1.0GB，快速验证/CPU 兜底）
    python scripts/download_model.py --conns 12            # 加并发
    python scripts/download_model.py --endpoint https://huggingface.co   # 海外直连
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
    "1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
    "3B": "Qwen/Qwen2.5-3B-Instruct",
}
SMALL_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
]
UA = {"User-Agent": "ceval-course/1.0"}

# 官方 sha256，用于合并后校验。体积对但内容错（多轮续传拼错分块）是这类脚本
# 最隐蔽的失败模式，必须校验，不能只看字节数。
KNOWN_SHA256 = {
    "Qwen2.5-1.5B-Instruct": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
    "Qwen2.5-0.5B-Instruct": "",
    "Qwen2.5-3B-Instruct": "",
}


def sha256_of(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def head_size(url: str, attempts: int = 6) -> int:
    last = None
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, method="HEAD", headers=UA)
            with urllib.request.urlopen(req, timeout=45) as r:
                return int(r.headers["Content-Length"])
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"无法获取文件大小（HEAD 连续 {attempts} 次失败）：{last}")


def get_small(url: str, dst: Path, attempts: int = 4) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                dst.write_bytes(r.read())
            return
        except Exception:  # noqa: BLE001
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"下载 {dst.name} 失败")


def fetch_chunk(url: str, path: Path, start: int, end: int, counter: dict, lock: threading.Lock) -> None:
    """下载单个分块，支持断点续传与失败重试（长连接常被中途掐断）。"""
    total = end - start + 1
    for attempt in range(6):
        have = path.stat().st_size if path.exists() else 0
        if have >= total:
            with lock:
                counter["done"] += 0
            return
        headers = dict(UA)
        headers["Range"] = f"bytes={start + have}-{end}"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=180) as r:
                with open(path, "ab") as f:
                    while True:
                        buf = r.read(1 << 20)
                        if not buf:
                            break
                        f.write(buf)
                        with lock:
                            counter["done"] += len(buf)
            if path.stat().st_size >= total:
                return
        except Exception:  # noqa: BLE001
            time.sleep(2 * (attempt + 1))   # 退避后从断点继续
    raise RuntimeError(f"分块下载失败：{path.name}（已下 {path.stat().st_size if path.exists() else 0} 字节）")


def download_big(url: str, dst: Path, conns: int) -> None:
    total = head_size(url)
    print(f"  文件大小 {total / 1024**3:.2f} GB，{conns} 连接分块下载")

    if dst.exists() and dst.stat().st_size == total:
        print("  已完整下载，跳过")
        return

    chunk = total // conns
    parts = [dst.with_suffix(dst.suffix + f".part{i}") for i in range(conns)]
    spans = []
    for i in range(conns):
        s = i * chunk
        e = total - 1 if i == conns - 1 else (i + 1) * chunk - 1
        spans.append((s, e))

    # 分块边界必须与上次一致，否则把旧分片当成新分片续传会拼出
    # 「体积正确、内容错误」的权重——这是最难发现的失败模式。
    plan_file = dst.with_suffix(dst.suffix + ".plan.json")
    plan = {"total": total, "conns": conns, "chunk": chunk}
    if plan_file.exists():
        try:
            old = json.loads(plan_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            old = None
        if old and (old.get("total") != total or old.get("chunk") != chunk):
            print(f"  [!] 发现上次的分块方案不同（{old.get('conns')} 块 → {conns} 块），"
                  "旧分片不可复用，已清除")
            for p in parts:
                if p.exists():
                    p.unlink()
            counter_reset_needed = True
        else:
            counter_reset_needed = False
    else:
        counter_reset_needed = False
    plan_file.write_text(json.dumps(plan), encoding="utf-8")

    counter = {"done": 0}
    lock = threading.Lock()
    if not counter_reset_needed:
        for p in parts:
            if p.exists() and p.stat().st_size > 0:
                counter["done"] += p.stat().st_size
    base = counter["done"]   # 续传时已有字节，不计入本次速度

    threads = []
    for (s, e), p in zip(spans, parts):
        t = threading.Thread(target=fetch_chunk, args=(url, p, s, e, counter, lock), daemon=True)
        t.start()
        threads.append(t)

    t0 = time.time()
    tty = sys.stdout.isatty()
    last_print = 0.0
    while any(t.is_alive() for t in threads):
        time.sleep(2)
        el = max(time.time() - t0, 1)
        if tty:
            print(f"\r  {counter['done']/1024**2:7.0f}/{total/1024**2:.0f} MB  "
                  f"{counter['done']/1024**2/el:.2f} MB/s（累计）  "
                  f"{(counter['done']-base)/1024**2/el:.2f} MB/s（本次）", end="", flush=True)
        elif time.time() - last_print > 15:
            last_print = time.time()
            print(f"  {counter['done']/1024**2:7.0f}/{total/1024**2:.0f} MB  "
                  f"{(counter['done']-base)/1024**2/el:.2f} MB/s（本次）", flush=True)

    for t in threads:
        t.join()
    if tty:
        print()

    # 合并前必须逐个核对大小，缺一块就报错并保留分块（下次续传）
    missing = [p.name for p, (s, e) in zip(parts, spans)
               if not p.exists() or p.stat().st_size != (e - s + 1)]
    if missing:
        raise RuntimeError(
            f"以下分块未完成：{missing}\n"
            "    分块已保留，重跑本脚本会从断点续传"
        )

    with open(dst, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                while True:
                    buf = f.read(1 << 22)
                    if not buf:
                        break
                    out.write(buf)
            p.unlink()

    size = dst.stat().st_size
    if size != total:
        raise RuntimeError(f"合并后大小不符：{size} != {total}")

    expect = KNOWN_SHA256.get(dst.parent.name, "")
    if expect:
        print("  校验 sha256 ...", end="", flush=True)
        got = sha256_of(dst)
        if got != expect:
            print(" 失败")
            raise RuntimeError(
                f"权重内容损坏！\n    期望 {expect}\n    实际 {got}\n"
                "    体积正确但内容错误，通常是分块续传拼错。请删除该目录下的 "
                "*.part* 与 model.safetensors 后重新下载。"
            )
        print(" 通过")
    print(f"  完成 {size / 1024**3:.2f} GB，用时 {time.time() - t0:.0f}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="1.5B", choices=list(MODELS))
    ap.add_argument("--endpoint", default="https://hf-mirror.com",
                    help="默认走 hf-mirror，海外可用 https://huggingface.co")
    ap.add_argument("--conns", type=int, default=8)
    ap.add_argument("--revision", default="main", help="Hugging Face 分支或固定 commit")
    args = ap.parse_args()

    repo_id = MODELS[args.size]
    target = ROOT / "cache/models" / repo_id.split("/")[-1]
    target.mkdir(parents=True, exist_ok=True)
    base = f"{args.endpoint.rstrip('/')}/{repo_id}/resolve/{args.revision}"

    print(f"下载 {repo_id} -> {target}")
    for name in SMALL_FILES:
        try:
            get_small(f"{base}/{name}", target / name)
        except Exception as e:  # noqa: BLE001
            print(f"  [!] {name} 下载失败：{type(e).__name__}（部分模型没有该文件，可忽略）")

    ckpt = target / "model.safetensors"
    try:
        download_big(f"{base}/model.safetensors", ckpt, args.conns)
    except Exception as e:  # noqa: BLE001
        print(f"\n[x] 权重下载中断：{e}")
        print("    重跑本脚本会从断点续传，不会重新开始")
        return 1

    print(f"\n完成：{ckpt}（{ckpt.stat().st_size/1024**3:.2f} GB）")
    print("下一步：python scripts/check_env.py && python -m src.smoke_test --n 10")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(main())
