"""离线校验提交所依赖的模型／数据文件，并从原始提示核验示例清单。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.download_data import REPO_ID
from scripts.download_model import KNOWN_SHA256, SMALL_FILES
from src import data
from src.config import ROOT, load_config

MANIFESTS = ROOT / "manifests"
RUNS = {
    "E03_i2_fewshot5": ("E03_i2_fewshot5", 5),
    "E08_i2_fewshot1_matched": ("E08_i2_fewshot1_matched", 1),
    "E08_i2_fewshot3_matched": ("E08_i2_fewshot3_matched", 3),
    "E13_i2_fewshot5_matched": ("E13_i2_fewshot5_matched", 5),
    "repro_A_E13": ("E13_i2_fewshot5_matched", 5),
}


def file_info(path: Path) -> dict:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def _question_key(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def collect() -> tuple[dict, dict]:
    final = load_config(ROOT / "configs/E10_final_direct.yaml")
    model_dir = final.abspath(final.model.path)
    raw_dir = final.abspath(final.data.raw_dir)
    subset_path = final.abspath(final.data.subset_file)
    records, meta = data.load_subset(subset_path)
    subjects = sorted(meta["subjects"])
    if not (len(records) == 300 and len(subjects) == 12 and meta["split"] == "val" and meta["seed"] == 42):
        raise ValueError("待提交的冻结子集与课程实验范围不符")
    if records != data.select_subset(raw_dir, meta["subjects"], meta["per_subject"], meta["split"], meta["seed"]):
        raise ValueError("从本地原始数据重建的 300 题与冻结清单不同")

    subset_info = file_info(subset_path)
    logs = ROOT / "logs"
    final_summary = json.loads((logs / "E10_final_direct_summary.json").read_bytes())
    if subset_info["sha256"] != final_summary["subset_sha256"]:
        raise ValueError("子集文件校验值与 E10 运行记录不符")
    model_files = [file_info(model_dir / name) for name in ("model.safetensors", *SMALL_FILES)]
    if model_files[0]["sha256"] != KNOWN_SHA256[model_dir.name]:
        raise ValueError("模型权重与项目锁定的 SHA-256 不符")
    raw_files = [file_info(raw_dir / "subject_mapping.json")]
    raw_files.extend(file_info(raw_dir / split / f"{s}_{split}.csv") for split in ("dev", "val") for s in subjects)
    checksums = {"schema_version": 1, "model_files": model_files, "ceval_files": raw_files, "frozen_subset": subset_info}

    all_dev = {s: data.load_subject(raw_dir, s, "dev")[:5] for s in subjects}
    eval_questions = {_question_key(r.question) for r in records}
    for s, examples in all_dev.items():
        if len(examples) != 5 or len({r.sample_id for r in examples}) != 5:
            raise ValueError(f"{s}: 预期恰有 5 条不同 ID 的 dev 示例")
        if any(_question_key(r.question) in eval_questions for r in examples):
            raise ValueError(f"{s}: 示例题干与冻结评测题重复")

    mapping = data.load_mapping(raw_dir)
    for name, (config_name, shots) in RUNS.items():
        cfg = load_config(ROOT / "configs" / f"{config_name}.yaml")
        if cfg.prompt.example_split != "dev" or cfg.prompt.shots != shots:
            raise ValueError(f"{name}: shots 或示例来源改变")
        template = cfg.abspath(cfg.prompt.template).read_text(encoding="utf-8")
        examples = {s: data.render_examples(pool, cot=False, n=shots) for s, pool in all_dev.items()}
        prompts = [data.build_prompt(r, template, data.subject_zh(mapping, r.subject), examples[r.subject])
                   for r in records]
        rows = [json.loads(line) for line in (logs / f"{name}.jsonl").read_bytes().splitlines()]
        observed = [(r["subject"], r["sample_id"], r["prompt"]) for r in rows]
        if observed != [(r.subject, r.sample_id, prompt) for r, prompt in zip(records, prompts)]:
            raise ValueError(f"{name}: 归档提示与重建的题目或示例内容不一致")
        summary = json.loads((logs / f"{name}_summary.json").read_bytes())
        if "example_ids_by_subject" in summary:
            expected_ids = {s: [r.sample_id for r in pool[:shots]] for s, pool in all_dev.items()}
            if summary["example_ids_by_subject"] != expected_ids:
                raise ValueError(f"{name}: 日志示例 ID 或顺序不一致")

    example_manifest = {
        "schema_version": 1,
        "dataset": REPO_ID,
        "license": "CC BY-NC-SA 4.0",
        "split": "dev",
        "selection": "每科按源文件顺序取前 k 条；只使用题干、A–D 选项及示例答案，不使用解析。",
        "shots_by_run": {name: shots for name, (_, shots) in RUNS.items()},
        "subjects": {
            s: {
                "source_file": f"{s}/dev-00000-of-00001.parquet",
                "subject_zh": data.subject_zh(mapping, s),
                "examples": [
                    {"position": i, "sample_id": r.sample_id, "question": r.question,
                     "options": r.options, "answer": r.answer}
                    for i, r in enumerate(pool, 1)
                ],
            } for s, pool in all_dev.items()
        },
    }
    return checksums, example_manifest


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--describe", action="store_true", help="将重新计算的清单输出到终端，不修改文件")
    args = ap.parse_args()
    checksums, examples = collect()
    if args.describe:
        print(json.dumps({"artifact_hashes": checksums, "few_shot_examples": examples}, ensure_ascii=False))
        return
    for stem, current in (("artifact_hashes", checksums), ("few_shot_examples", examples)):
        expected = json.loads((MANIFESTS / f"{stem}.json").read_bytes())
        if current != expected:
            ap.error(f"{stem}.json 与本地核验结果不一致，勿覆盖原清单；先检查本地文件及日志。")
    print("通过：7 个模型文件、24 份选定学科的 dev/val 表、学科映射、冻结子集和 60 条示例均一致。")
    print(f"已逐题重建 {len(RUNS)} 组已归档的少样本提示。")


if __name__ == "__main__":
    main()
