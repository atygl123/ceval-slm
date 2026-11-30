from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

from src.config import ROOT, load_config
from src.infer import sequence_stats
from src.parser_v2 import extract
from src.run import majority_vote, set_seed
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


if __name__ == "__main__":
    unittest.main()
