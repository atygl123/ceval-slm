"""实验配置：每个实验一个 YAML，代码只读配置，不读魔法常量。

配置字段对齐说明书 §7.2 的「实验记录表」必填项：
exp_id / 负责人 / 模型路径与精度 / 子集 / 提示模板 / 解码参数 / 种子 / batch。
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ModelCfg:
    path: str = "cache/models/Qwen2.5-1.5B-Instruct"
    dtype: str = "float16"      # float16 | bfloat16 | float32
    device: str = "cuda"        # cuda | cpu


@dataclass
class GenCfg:
    max_new_tokens: int = 8     # 只输出选项字母时 8 足够；CoT 需要 256
    do_sample: bool = False     # 基线必须贪心，保证可复现
    temperature: float = 0.0
    top_p: float = 1.0
    batch_size: int = 4
    num_samples: int = 1        # >1 用于自一致性投票
    seed: int = 42


@dataclass
class DataCfg:
    raw_dir: str = "data/raw/ceval-exam"
    split: str = "val"          # 只能用 val：test 标签不公开
    subset_file: str = ""       # 为空则按 subjects + per_subject 现场抽样
    subjects: list[str] = field(default_factory=list)
    per_subject: int = 0


@dataclass
class PromptCfg:
    template: str = "prompts/zero_shot_direct.txt"
    shots: int = 0
    example_split: str = "dev"  # 少样本示例只能来自 dev，与 val 不重叠
    system: str = "你是一个中文考试助手，回答简洁准确。"


@dataclass
class ReviewCfg:
    template: str = ""  # 非空时在首答后追加一轮复核；生成设置与首答相同


@dataclass
class Config:
    exp_id: str = "E00"
    owner: str = ""
    note: str = ""
    model: ModelCfg = field(default_factory=ModelCfg)
    gen: GenCfg = field(default_factory=GenCfg)
    data: DataCfg = field(default_factory=DataCfg)
    prompt: PromptCfg = field(default_factory=PromptCfg)
    review: ReviewCfg = field(default_factory=ReviewCfg)

    def abspath(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else (ROOT / q)


def _build(cls, d: dict[str, Any]):
    """只取 dataclass 已声明的字段，忽略 YAML 里多余的键。"""
    known = {f.name for f in fields(cls)}
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"{cls.__name__} 中有未定义的配置项: {sorted(unknown)}")
    return cls(**d)


def load_config(path: str | Path) -> Config:
    # 延迟导入：只用到 ROOT 的脚本（如 build_subset）不需要装 pyyaml
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    top = {k: raw.pop(k) for k in ("exp_id", "owner", "note") if k in raw}
    cfg = Config(**top)
    if "model" in raw:
        cfg.model = _build(ModelCfg, raw.pop("model"))
    if "gen" in raw:
        cfg.gen = _build(GenCfg, raw.pop("gen"))
    if "data" in raw:
        cfg.data = _build(DataCfg, raw.pop("data"))
    if "prompt" in raw:
        cfg.prompt = _build(PromptCfg, raw.pop("prompt"))
    if "review" in raw:
        cfg.review = _build(ReviewCfg, raw.pop("review"))
    if raw:
        raise ValueError(f"配置顶层有未定义的键: {sorted(raw)}")
    return cfg
