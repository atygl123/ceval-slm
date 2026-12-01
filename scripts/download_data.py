"""下载 C-Eval（ceval-exam）数据到 data/raw/ceval-exam/，并转成 CSV。

数据源说明（重要）：
官方 README 里的 ceval-exam.zip 链接已失效（404），Hugging Face 上的数据集
现已改为「每学科 × 每划分一个 parquet」的目录结构。本脚本从 parquet 拉取后
转成传统的 <subject>_<split>.csv，使下游代码（src/data.py）不依赖 parquet 格式。

只取 dev 与 val：test 的标签不公开，本课题无法使用。

用法：
    python scripts/download_data.py
    python scripts/download_data.py --mirror     # 国内网络走 hf-mirror.com
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import time
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/ceval-exam"
TMP = ROOT / "data/raw/_hf_ceval"

REPO_ID = "ceval/ceval-exam"
MAPPING = "https://raw.githubusercontent.com/SJTU-LIT/ceval/main/subject_mapping.json"
FIELDS = ["id", "question", "A", "B", "C", "D", "answer", "explanation"]


def already_done() -> int:
    if (RAW / "val").exists():
        return len(list((RAW / "val").glob("*_val.csv")))
    return 0


def fetch_mapping(url: str = MAPPING) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ceval-course/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            (RAW / "subject_mapping.json").write_bytes(r.read())
        return True
    except Exception:  # noqa: BLE001
        return False


def _get_json(url: str, timeout: int = 60) -> dict:
    import json

    req = urllib.request.Request(url, headers={"User-Agent": "ceval-course/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def list_subjects() -> list[str]:
    """从仓库文件列表解析学科名，纯标准库。"""
    d = _get_json(f"https://huggingface.co/api/datasets/{REPO_ID}")
    subjects = {
        s["rfilename"].split("/")[0]
        for s in d.get("siblings", [])
        if s["rfilename"].endswith(".parquet") and "/" in s["rfilename"]
    }
    return sorted(subjects)


def download_via_api() -> int:
    """兜底路径：走 datasets-server 的 rows 接口，纯标准库，不需要 pyarrow。

    parquet 路径要 huggingface_hub + pyarrow；装不上时用这条。
    每学科 dev/val 都只有几十行，直接分页取完。
    """
    subjects = list_subjects()
    if not subjects:
        print("[x] 无法从仓库列表解析学科名")
        return 0
    print(f"    解析到 {len(subjects)} 个学科，按 dev/val 逐科抓取（较慢，约 1–3 分钟）...")

    (RAW / "dev").mkdir(parents=True, exist_ok=True)
    (RAW / "val").mkdir(parents=True, exist_ok=True)
    n_written = 0
    failed: list[str] = []

    for subject in subjects:
        for split in ("dev", "val"):
            rows: list[dict] = []
            offset = 0
            ok = False
            # 接口有速率限制，必须重试 + 退避，否则会静默少掉大半学科
            for attempt in range(4):
                try:
                    while True:
                        url = (
                            "https://datasets-server.huggingface.co/rows"
                            f"?dataset={REPO_ID}&config={subject}&split={split}"
                            f"&offset={offset}&length=100"
                        )
                        d = _get_json(url)
                        batch = [r["row"] for r in d.get("rows", [])]
                        rows.extend(batch)
                        if len(batch) < 100:
                            break
                        offset += 100
                    ok = True
                    break
                except Exception:  # noqa: BLE001
                    rows.clear()
                    offset = 0
                    time.sleep(1.5 * (attempt + 1))

            if not ok or not rows:
                failed.append(f"{subject}/{split}")
                continue

            out = RAW / split / f"{subject}_{split}.csv"
            with open(out, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                for r in rows:
                    w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in FIELDS})
            n_written += 1
            print(f"      {subject}/{split}: {len(rows)} 题", flush=True)

    total = len(subjects) * 2
    print(f"    成功 {n_written}/{total}")
    if failed:
        print(f"    [!] {len(failed)} 个请求最终失败：{failed[:6]}")
        print("        可重跑本脚本补齐（已存在的文件会被覆盖）")
    return n_written


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirror", action="store_true", help="使用 hf-mirror.com 镜像")
    ap.add_argument("--keep-tmp", action="store_true", help="保留 parquet 临时目录")
    ap.add_argument("--revision", help="Hugging Face 数据集固定 commit；指定后不回退到未固定版本的 API")
    ap.add_argument("--mapping-revision", help="C-Eval 官方 GitHub 学科映射文件的固定 commit")
    args = ap.parse_args()
    mapping_url = MAPPING
    if args.mapping_revision:
        if not re.fullmatch(r"[0-9a-f]{40}", args.mapping_revision):
            ap.error("--mapping-revision 需要完整的 Git commit hash")
        mapping_url = f"https://raw.githubusercontent.com/hkust-nlp/ceval/{args.mapping_revision}/subject_mapping.json"

    n_exist = already_done()
    if n_exist > 20:
        print(f"数据已存在：{RAW}（{n_exist} 个学科的 val）")
        if args.mapping_revision and not (RAW / "subject_mapping.json").is_file():
            return 0 if fetch_mapping(mapping_url) else 1
        print("本次未覆盖既有文件；请用 scripts/verify_submission.py 核验版本")
        return 0

    if args.mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("使用镜像 https://hf-mirror.com")

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        snapshot_download = None

    try:
        import pyarrow.parquet as pq
    except ImportError:
        pq = None

    if snapshot_download is None or pq is None:
        missing = "huggingface_hub" if snapshot_download is None else "pyarrow"
        if args.revision:
            print(f"[x] 固定版本下载需要 {missing}；不会回退到未固定的 datasets-server")
            return 1
        print(f"[!] 缺少 {missing}，改走 datasets-server 接口（无需这两个依赖）")
        n = download_via_api()
        if n == 0:
            print("[x] 兜底路径也失败了，请检查网络或手动准备数据")
            return 1
        if not fetch_mapping(mapping_url) and args.mapping_revision:
            print("[x] 未能获取指定版本的学科映射")
            return 1
        print(f"\n完成，共写入 {n} 个 CSV -> {RAW}")
        print("下一步：python scripts/build_subset.py --list")
        print(f"（想用更快的 parquet 路径：pip install {missing}）")
        return 0

    print(f"下载 {REPO_ID}（parquet，约 3.7MB）...")
    try:
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=args.revision,
            local_dir=str(TMP),
            allow_patterns=["*/*.parquet"],
        )
    except Exception as e:  # noqa: BLE001
        print(f"[x] 下载失败：{type(e).__name__}: {e}")
        print("    国内网络建议加 --mirror 重试")
        return 1

    files = sorted(TMP.glob("*/*.parquet"))
    if not files:
        print(f"[x] {TMP} 下没找到 parquet 文件")
        return 1
    print(f"    收到 {len(files)} 个 parquet 文件，转换为 CSV ...")

    (RAW / "dev").mkdir(parents=True, exist_ok=True)
    (RAW / "val").mkdir(parents=True, exist_ok=True)

    n_written = 0
    for p in files:
        subject = p.parent.name
        split = p.name.split("-")[0]          # dev / val / test
        if split not in ("dev", "val"):
            continue
        table = pq.read_table(p)
        rows = table.to_pylist()
        out = RAW / split / f"{subject}_{split}.csv"
        with open(out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in FIELDS})
        n_written += 1

    if not args.keep_tmp:
        shutil.rmtree(TMP, ignore_errors=True)

    for split in ("dev", "val"):
        n = len(list((RAW / split).glob(f"*_{split}.csv")))
        print(f"    {split:<4} {n} 个学科")

    if fetch_mapping(mapping_url):
        print("    subject_mapping.json 已保存")
    elif args.mapping_revision:
        print("[x] 未能获取指定版本的学科映射；保留已下载的数据表，可重试补齐")
        return 1
    else:
        print("    [!] subject_mapping.json 下载失败，将使用内置学科名兜底")

    print(f"\n完成，共写入 {n_written} 个 CSV -> {RAW}")
    print("下一步：python scripts/build_subset.py --list   # 先看各学科 val 题数")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(main())
