"""固定评分规则 v2：只接受能确定唯一最终选项的输出。v1 保留供审计。"""
from __future__ import annotations

import re

from src.parser_v1 import ParseResult

RULES_VERSION = "v2"
_OPTION = r"[（(\[【]?\s*([A-D])(?![A-Za-z])\s*[）)\]】]?"
_END = r"[。.!！；;\s]*$"
_MARKER = re.compile(
    r"(?:^|[，,。；;！？!?])\s*(?:(?:所以|因此|综上|故)[，,]?\s*)?"
    r"(?:本题\s*)?(?:(?:最终)?答案(?:应该是|应为|是|为)?|"
    r"(?:正确|最终)选项(?:应为|是|为)?|(?:我认为\s*)?(?:最终|应该|应当|应)(?:选择|选))"
    r"\s*[:：]?\s*"
)
_DIRECT = re.compile(_OPTION + _END)
_BOXED = re.compile(r"\\boxed\s*\{\s*([A-D])\s*\}" + _END)
_LABELED = re.compile(r"([A-D])[.．、]\s*(.+)")
_LETTERS = re.compile(r"(?<![A-Za-z])([A-D])(?![A-Za-z])")
_REJECTED = re.compile(r"^(?:(?:显然|明显|并)?(?:不对|不是|不正确|不符合|错误|排除)|或(?:者)?)")


def _parse_choice(text: str, labeled: bool = False) -> str | None:
    match = _DIRECT.fullmatch(text) or _BOXED.fullmatch(text)
    if match:
        return match[1]
    # 保留「B. 选项文字」的短直答格式；不是在任意推理里搜索字母。
    if labeled and len(text) <= 40:
        match = _LABELED.fullmatch(text)
        if match and _LETTERS.findall(text) == [match[1]] and not _REJECTED.match(match[2]):
            return match[1]
    return None


def extract(text: str) -> ParseResult:
    lines = [line.strip().replace("**", "") for line in text.splitlines() if line.strip()]
    if not lines:
        return ParseResult(None, "empty", False)
    last = lines[-1]
    # 只看最后一行中最后一个明确的结论标记；不能回退到较早的候选。
    markers = list(_MARKER.finditer(last))
    if markers:
        suffix = last[markers[-1].end():]
        pred = _parse_choice(suffix, labeled=True)
        if pred:
            return ParseResult(pred, "final_answer", False)
    elif len(lines) == 1:
        pred = _parse_choice(last, labeled=True)
        if pred:
            return ParseResult(pred, "direct_answer", False)
    return ParseResult(None, "unparsed", len(set(_LETTERS.findall(text))) > 1)
