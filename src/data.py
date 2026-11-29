"""数据层：读 C-Eval CSV、拼提示词、构造固定评测子集。

三个必须守住的规矩（说明书 §3.1 / §10）：
1. 只用 val 划分。test 的标签不公开，课程也无法提交。
2. 子集一旦冻结不得更换；抽样必须记录种子。
3. 少样本示例只能取自 dev，dev 与 val 不重叠，不存在泄题。
"""
from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path

# C-Eval 官方 52 学科的中文名。download_data.py 会拉取 subject_mapping.json，
# 这里只是缺文件时的兜底，避免提示词里出现英文 slug。
SUBJECT_ZH_FALLBACK = {
    "high_school_physics": "高中物理",
    "high_school_chemistry": "高中化学",
    "high_school_biology": "高中生物",
    "high_school_mathematics": "高中数学",
    "college_physics": "大学物理",
    "college_chemistry": "大学化学",
    "college_medicine": "大学医学",
    "computer_network": "计算机网络",
    "operating_system": "操作系统",
    "computer_architecture": "计算机组成",
    "modern_chinese_history": "中国近现代史",
    "marxist_theory": "马克思主义基本原理",
    "law": "法学",
    "logic": "逻辑学",
    "advanced_mathematics": "高等数学",
    "probability_and_statistics": "概率统计",
    "discrete_mathematics": "离散数学",
    "linear_algebra": "线性代数",
    "economy": "经济学",
    "business_administration": "工商管理",
    "clinical_medicine": "临床医学",
    "sports_science": "体育学",
    "art_studies": "艺术学",
    "chinese_language_and_literature": "中国语言文学",
    "education": "教育学",
    "psychology": "心理学",
    "sociology": "社会学",
    "philosophy": "哲学",
    "world_history": "世界历史",
    "environmental_science": "环境科学",
    "civil_engineering": "土木工程",
    "mechanical_engineering": "机械工程",
    "electrical_engineering": "电气工程",
    "metallurgical_engineering": "冶金工程",
    "materials_science": "材料科学",
    "agriculture": "农学",
    "plant_protection": "植物保护",
    "veterinary_medicine": "兽医学",
    "accounting": "会计学",
    "finance": "金融学",
    "marketing": "市场营销",
    "management": "管理学",
    "political_science": "政治学",
    "journalism": "新闻传播",
    "social_work": "社会工作",
    "architecture": "建筑学",
    "fine_arts": "美术学",
    "music": "音乐学",
    "physical_education": "体育教育",
    "military_theory": "军事理论",
    "special_education": "特殊教育",
    "education_science": "教育科学",
}


@dataclass
class Record:
    subject: str
    sample_id: str
    question: str
    options: dict[str, str]
    answer: str
    explanation: str = ""

    def to_prompt_fields(self) -> dict[str, str]:
        return {
            "QUESTION": self.question,
            "A": self.options.get("A", ""),
            "B": self.options.get("B", ""),
            "C": self.options.get("C", ""),
            "D": self.options.get("D", ""),
        }


def csv_path(raw_dir: Path, subject: str, split: str) -> Path:
    return raw_dir / split / f"{subject}_{split}.csv"


def load_subject(raw_dir: Path, subject: str, split: str) -> list[Record]:
    p = csv_path(raw_dir, subject, split)
    if not p.exists():
        raise FileNotFoundError(
            f"找不到 {p}。请先运行 python scripts/download_data.py"
        )
    out: list[Record] = []
    # C-Eval 的 CSV 是 UTF-8，但个别版本带 BOM，用 utf-8-sig 兼容两种情况
    with open(p, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rec = Record(
                subject=subject,
                sample_id=str(row.get("id", "")).strip(),
                question=(row.get("question") or "").strip(),
                options={k: (row.get(k) or "").strip() for k in "ABCD"},
                answer=(row.get("answer") or "").strip().upper()[:1],
                explanation=(row.get("explanation") or "").strip(),
            )
            if rec.answer not in {"A", "B", "C", "D"}:
                continue  # 防御：无答案的行不进评测集
            out.append(rec)
    return out


def available_subjects(raw_dir: Path, split: str) -> dict[str, int]:
    """返回 {学科: 该划分题数}。选学科之前必须先跑这个，别拍脑袋定。"""
    d = raw_dir / split
    if not d.exists():
        raise FileNotFoundError(f"找不到目录 {d}，请先下载数据")
    counts: dict[str, int] = {}
    for p in sorted(d.glob(f"*_{split}.csv")):
        subject = p.stem[: -(len(split) + 1)]
        counts[subject] = max(len(load_subject(raw_dir, subject, split)), 0)
    return counts


def load_mapping(raw_dir: Path) -> dict[str, str]:
    p = raw_dir / "subject_mapping.json"
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            raw = json.load(f)
        # 官方格式: {"computer_network": ["Computer Network", "计算机网络", "STEM"], ...}
        out = {}
        for k, v in raw.items():
            if isinstance(v, list) and len(v) >= 2:
                out[k] = v[1]
        if out:
            return out
    return dict(SUBJECT_ZH_FALLBACK)


def subject_zh(mapping: dict[str, str], subject: str) -> str:
    return mapping.get(subject, SUBJECT_ZH_FALLBACK.get(subject, subject))


def render(template: str, fields: dict[str, str]) -> str:
    """用 token 替换而不是 str.format。

    C-Eval 题干里满是 LaTeX 花括号（\\frac{1}{2}），用 .format() 会直接抛
    KeyError 或悄悄吃掉内容——这是这类项目最典型的静默 bug。
    """
    text = template
    for k, v in fields.items():
        text = text.replace(f"[[{k}]]", v)
    return text


def render_examples(dev: list[Record], cot: bool, n: int) -> str:
    """把 dev 示例拼成若干「题面 + 答案」块，供 [[EXAMPLES]] 占位。"""
    blocks: list[str] = []
    for rec in dev[:n]:
        lines = [rec.question]
        for k in "ABCD":
            lines.append(f"{k}. {rec.options[k]}")
        if cot:
            exp = rec.explanation.strip()
            if exp:
                lines.append(f"答案：让我们一步一步思考，{exp}")
                lines.append(f"所以答案是{rec.answer}。")
            else:
                lines.append(f"答案：{rec.answer}")
        else:
            lines.append(f"答案：{rec.answer}")
        blocks.append("\n".join(lines) + "\n\n")
    return "".join(blocks)


def build_prompt(
    rec: Record,
    template: str,
    subject_name: str,
    examples: str = "",
) -> str:
    fields = rec.to_prompt_fields()
    fields["SUBJECT"] = subject_name
    fields["EXAMPLES"] = examples
    return render(template, fields)


def select_subset(
    raw_dir: Path,
    subjects: list[str],
    per_subject: int,
    split: str = "val",
    seed: int = 42,
) -> list[Record]:
    """按学科固定种子抽样。同一 subject 内按 sample_id 排序后再 sample，
    保证与文件行序无关、换台机器也抽出同一批题。"""
    chosen: list[Record] = []
    for subject in subjects:
        recs = sorted(load_subject(raw_dir, subject, split), key=lambda r: int(r.sample_id))
        if len(recs) < per_subject:
            raise ValueError(
                f"{subject} 的 {split} 只有 {len(recs)} 题，不足 per_subject={per_subject}，"
                "请改选学科或降低每科题数"
            )
        rng = random.Random(f"{seed}:{subject}")  # 每科独立子种子，增删学科不影响其他科
        chosen.extend(rng.sample(recs, per_subject))
    return chosen


def save_subset(path: Path, records: list[Record], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta,
        "records": [asdict(r) for r in records],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_subset(path: Path) -> tuple[list[Record], dict]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    records = [Record(**r) for r in payload["records"]]
    return records, payload.get("meta", {})
