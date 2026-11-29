"""解析器回归测试（种子用例，丙在 W1 里扩到 20+ 条真实模型输出）。

解析规则一旦冻结，这里就是"证明评分规则没被偷偷改过"的证据。
运行：
    python tests/test_parser.py        # 直接跑，打印结果
    pytest tests/test_parser.py -q     # 用 pytest 跑
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.parser_v1 import extract

# (原始输出, 期望选项, 用例说明)
CASES: list[tuple[str, str | None, str]] = [
    ("B", "B", "只输出一个字母"),
    ("B。", "B", "字母 + 中文句号"),
    ("（C）", "C", "带全角括号"),
    ("答案：C", "C", "标准答案标记"),
    ("答案: D", "D", "半角冒号"),
    ("答案是 A。", "A", "答案是 X"),
    ("答案： B", "B", "冒号后带空格"),
    (
        "让我们一步一步思考，pH=2 的强酸 c(H+)=0.01，pH=13 的强碱 c(OH-)=0.1，"
        "按体积比中和计算得到 9:1。所以答案是B。",
        "B",
        "CoT 长输出，末尾给答案",
    ),
    (
        "选项A明显不对，因为它混淆了单位和量纲。选项D也不符合题意。答案：C",
        "C",
        "推理中提到其他字母，只取最终答案",
    ),
    ("\\boxed{A}", "A", "LaTeX boxed 格式"),
    ("我认为应该选 C", "C", "选 X 表述"),
    ("这道题我不会。", None, "完全不可解析"),
    ("A 和 B 都无法确定哪个正确", None, "多个候选，不得瞎猜"),
    ("", None, "空输出"),
    ("   ", None, "仅空白"),
    (
        "分析：由题意可知 A 项错误，B 项正确，C 项表述不完整。综上，本题正确选项为 B。",
        "B",
        "正确选项为 X",
    ),
]


def run() -> int:
    failed = 0
    for i, (text, expect, note) in enumerate(CASES, 1):
        got = extract(text)
        ok = got.pred == expect
        if not ok:
            failed += 1
        mark = "PASS" if ok else "FAIL"
        shown = text.replace("\n", " ")[:46]
        print(f"[{mark}] {i:2d}. {note:<26} expect={expect!s:<5} got={got.pred!s:<5} "
              f"rule={got.rule:<14} | {shown}")
    print(f"\n{len(CASES) - failed}/{len(CASES)} 通过")
    return 0 if failed == 0 else 1


def test_parser_cases() -> None:
    """供 pytest 调用。"""
    for text, expect, note in CASES:
        assert extract(text).pred == expect, f"{note}: {text!r}"


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(run())
