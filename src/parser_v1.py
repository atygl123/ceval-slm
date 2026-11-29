"""答案提取规则 v1 —— 本文件一经冻结（git tag frozen-v1）不得为提高分数而修改。

设计原则（对应说明书 §3.2 与 §10.5）：
- 只看「最终选项」，不把推理过程中提到的字母当答案。
- 规则按优先级从上到下，命中即返回，行为完全确定，无随机性。
- 无法唯一确定时返回 None，计为错误，并计入「格式不可解析」而不是被悄悄丢弃。

升级流程：若确实存在解析错误，必须写明原因，并对**所有**历史配置统一重评，
不允许只对涨分的那一项重跑。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# 优先级 1：显式的最终答案标记。取最后一次匹配——推理里先出现"选项A不对"、
# 末尾才给"答案：B"时，应取 B。
_P_FINAL_ANSWER = re.compile(r"答案\s*(?:是|为|应为|应该是)?\s*[:：]?\s*[\(（\[【]?\s*([A-D])\s*[\)）\]】]?")

# 优先级 2：中文表述的"选项 X" / "选 X"
_P_OPTION_PICK = re.compile(r"(?:正确|最终)?(?:选项|答案选项)\s*(?:是|为)?\s*[:：]?\s*[\(（\[【]?\s*([A-D])\s*[\)）\]】]?")
_P_CHOOSE = re.compile(r"应?\s*(?:选择|选|挑)\s*[\(（\[【]?\s*([A-D])\s*[\)）\]】]?")

# 优先级 3：\boxed{B} 这类数学排版
_P_BOXED = re.compile(r"\\boxed\s*\{\s*([A-D])\s*\}")

# 优先级 4：输出极短且只有一个字母。仅在去空白后长度 <= 8 时启用，
# 避免从长推理文本里瞎抓一个字母。
_P_SHORT = re.compile(r"^[\s\W_]{0,4}([A-D])[\s\W_]{0,4}$")
_SHORT_MAX_LEN = 8


@dataclass
class ParseResult:
    pred: str | None
    rule: str          # 命中的规则名，便于统计"靠哪条规则救回来的"
    ambiguous: bool    # 是否出现多个候选但无法唯一确定


def _last(patterns: list[re.Pattern[str]], text: str) -> tuple[str | None, str]:
    for name, pat in patterns:
        matches = pat.findall(text)
        if matches:
            return matches[-1].upper(), name
    return None, ""


def extract(text: str) -> ParseResult:
    """从模型原始输出中提取唯一最终选项。"""
    if not text or not text.strip():
        return ParseResult(None, "empty", False)

    s = text.strip()

    # 优先级 1
    pred, rule = _last([("final_answer", _P_FINAL_ANSWER)], s)
    if pred:
        return ParseResult(pred, rule, False)

    # 优先级 2
    pred, rule = _last([("option_pick", _P_OPTION_PICK), ("choose_verb", _P_CHOOSE)], s)
    if pred:
        return ParseResult(pred, rule, False)

    # 优先级 3
    pred, rule = _last([("boxed", _P_BOXED)], s)
    if pred:
        return ParseResult(pred, rule, False)

    # 优先级 4：只有当整段输出本身就是一个字母时才算，否则宁可不猜
    if len(s) <= _SHORT_MAX_LEN:
        m = _P_SHORT.match(s)
        if m:
            return ParseResult(m.group(1).upper(), "short_only", False)

    # 兜底：整段只出现唯一一个大写选项字母，也算确定（但要标记规则来源）
    letters = set(re.findall(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", s))
    if len(letters) == 1 and len(s) <= 40:
        return ParseResult(letters.pop(), "unique_letter", False)

    return ParseResult(None, "unparsed", len(letters) > 1)


def extract_batch(texts: list[str]) -> list[ParseResult]:
    return [extract(t) for t in texts]


RULES_VERSION = "v1"
