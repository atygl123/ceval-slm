from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

# 直接 `python tests/test_protocol.py` 时要能找到 src 包；
# 缺这一行会报 ModuleNotFoundError: No module named 'src'，把交叉复现卡在第一步。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.config import ROOT, load_config
from src.infer import GenOutput, Generator, sequence_stats
from src.parser_v2 import extract
from src.run import majority_vote, review_batch, review_fields, set_seed, summarize_review
from src.run_artifacts import ensure_unused, output_paths
from src.score import summarize


class ProtocolTests(unittest.TestCase):
    def test_parser_v2(self):
        cases = [
            ("A", "A"), ("（C）", "C"), ("B. 教学", "B"), ("\\boxed{A}", "A"),
            ("推理：A 不正确。\n最后得到：不确定", None),
            ("选项A明显不对。", None), ("A不正确。", None), ("不选B", None),
            ("答案：A 或 B", None), ("答案：A、B", None), ("答案：A是错的", None),
            ("A\nB\nD\nA", None), ("答案：A\n但还不能确定", None),
            ("选项A明显不对。最终选 B。", "B"),
            ("分析：A 和 D 有误。\n**答案：C**", "C"),
            ("因此，答案是 B. 增加了2倍。", "B"), ("答案：Crossover", None),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(extract(raw).pred, expected)

    def test_real_truncated_reasoning(self):
        with (ROOT / "logs/E02_i1_cot.jsonl").open(encoding="utf-8") as f:
            target = next(r for r in map(json.loads, f)
                          if (r["subject"], r["sample_id"]) == ("civil_servant", "30"))
        self.assertEqual(target["parse_rule"], "option_pick")
        self.assertIsNone(extract(target["raw_output"]).pred)

    def test_single_sequence_truncation(self):
        self.assertEqual(sequence_stats([5, 7, 0, 0], {7}, 4), (2, False))
        self.assertEqual(sequence_stats([5, 0, 0], {0, 7}, 4), (2, False))
        self.assertEqual(sequence_stats([3, 4, 5, 7], {7}, 4), (4, False))
        self.assertEqual(sequence_stats([3, 4, 5, 6], {7}, 4), (4, True))
        one = dict(subject="s", pred="B", correct=True, status="ok",
                   n_new_tokens=10, sample_truncated=[False] * 5)
        two = dict(one, status="truncated", sample_truncated=[True] + [False] * 4)
        s = summarize([one, two])
        self.assertEqual(s["truncation_rate"], 0.5)
        self.assertEqual(s["sample_truncation_rate"], 0.1)
        self.assertEqual(s["acc"], 1.0)

    def test_seed_and_vote(self):
        set_seed(42)
        expected = random.random(), torch.rand(5).tolist()
        set_seed(42)
        self.assertEqual((random.random(), torch.rand(5).tolist()), expected)
        self.assertEqual(majority_vote(["D", "B", "不选A", "B", "A"]),
                         ("B", "vote", ["D", "B", None, "B", "A"]))
        self.assertEqual(majority_vote(["D", "B"])[0], "B")
        self.assertIsNone(majority_vote(["A 或 B", "不能确定"])[0])

    def test_outputs_are_disjoint_and_non_overwriting(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            formal, formal_summary = output_paths(base, "E01")
            debug, debug_summary = output_paths(base, "E01", debug=True)
            self.assertNotEqual(formal, debug)
            self.assertNotEqual(formal_summary, debug_summary)
            formal.write_text("keep me")
            ensure_unused(debug, debug_summary)
            with self.assertRaises(FileExistsError):
                ensure_unused(formal, formal_summary)
            self.assertEqual(formal.read_text(), "keep me")
            with self.assertRaises(ValueError):
                output_paths(base, "../E01")

    def test_matched_controls(self):
        base, cot, few = [load_config(ROOT / rel) for rel in (
            "configs/E11_b0_matched.yaml", "configs/E12_i1_cot_matched.yaml",
            "configs/E13_i2_fewshot5_matched.yaml",
        )]
        self.assertEqual(base.gen, cot.gen)
        self.assertEqual(base.gen, few.gen)
        self.assertEqual(base.data, cot.data)
        self.assertEqual(base.data, few.data)
        self.assertEqual(base.model, cot.model)
        self.assertEqual(base.model, few.model)
        self.assertEqual(base.prompt.template, few.prompt.template)
        direct = (ROOT / base.prompt.template).read_text(encoding="utf-8")
        reasoning = (ROOT / cot.prompt.template).read_text(encoding="utf-8")
        self.assertEqual(
            direct.replace("请直接作答，不要输出解析。", "请先简要分析，再作答。"), reasoning
        )

    def test_review_and_vote_configs(self):
        base, review, sample1, vote5 = [load_config(ROOT / rel) for rel in (
            "configs/E11_b0_matched.yaml", "configs/E04_i3_self_check.yaml",
            "configs/E05_i4_sample1.yaml", "configs/E05_i4_vote5.yaml",
        )]
        for cfg in (review, sample1, vote5):
            self.assertEqual((cfg.model, cfg.data, cfg.prompt), (base.model, base.data, base.prompt))
        self.assertEqual(review.gen, base.gen)
        self.assertTrue(review.review.template)
        self.assertEqual(replace(sample1.gen, num_samples=5), vote5.gen)
        self.assertEqual(sample1.gen, replace(base.gen, do_sample=True, temperature=0.7))
        self.assertFalse(sample1.review.template or vote5.review.template)

    def test_review_passes_unparsed_first_output_and_preserves_chat_roles(self):
        first = GenOutput(
            [["想不出来"], ["答案：C"]], 4, 2.0, [2, 2], [[2], [2]],
            [[False], [False]], ["原始聊天 1", "原始聊天 2"], 1,
        )
        gen = Mock()
        review_batch(gen, ["题目 1", "题目 2"], first, "请复核", {"num_samples": 1})
        gen.generate.assert_called_once_with(
            ["题目 1", "题目 2"], followups=[("想不出来", "请复核"), ("答案：C", "请复核")],
            num_samples=1,
        )
        model = Generator("unused", system_prompt="系统")
        model.tokenizer = Mock()
        model.tokenizer.apply_chat_template.side_effect = lambda conversation, **_: conversation
        self.assertEqual(model.build_chat(["题目 1"], [("想不出来", "请复核")])[0], [
            {"role": "system", "content": "系统"}, {"role": "user", "content": "题目 1"},
            {"role": "assistant", "content": "想不出来"}, {"role": "user", "content": "请复核"},
        ])

    def test_review_summary_keeps_both_directions_and_costs(self):
        first = GenOutput(
            [["答案：A"], ["答案：B"]], 6, 2.0, [3, 3], [[3], [3]],
            [[False], [False]], ["原始聊天 1", "原始聊天 2"], 1,
        )
        review = GenOutput(
            [["答案：B"], ["答案：A"]], 6, 3.0, [3, 3], [[3], [3]],
            [[False], [True]], ["复核聊天 1", "复核聊天 2"], 1,
        )
        rows = [
            dict(review_fields(first, review, i, "复核"), pred=pred, gold="B", correct=pred == "B")
            for i, pred in enumerate(["B", "A"])
        ]
        self.assertEqual(summarize_review(rows), {
            "initial_correct": 1, "initial_acc": 0.5, "initial_format_valid_rate": 1.0,
            "wrong_to_right": 1, "right_to_wrong": 1, "prediction_changed": 2,
            "initial_gen_seconds": 2.0, "review_gen_seconds": 3.0, "review_truncated": 1,
        })


if __name__ == "__main__":
    unittest.main()
