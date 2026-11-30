"""推理层：加载模型、批量生成、计时、显存统计。

三个工程要点（都是踩过的坑）：
1. Qwen2.5-Instruct 必须走 chat template。直接用裸文本续写，零样本准确率会明显偏低，
   而且和官方基线不可比。
2. decoder-only 批量生成必须 left padding，否则生成位置错位。
3. 第一次 forward 含 cudnn autotune / 显存分配，明显偏慢，必须 warmup 后再计时。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch

DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


@dataclass
class GenOutput:
    texts: list[list[str]]        # 每题一个列表，长度 = num_samples
    n_new_tokens: int             # 本次调用生成的 token 总数（含所有样本）
    seconds: float                # 仅 generate 的墙钟时间，不含加载与数据读取
    per_item_new_tokens: list[int]  # 每题（含其全部样本）实际生成的 token 数
    sample_token_counts: list[list[int]]
    sample_truncated: list[list[bool]]
    chats: list[str]
    generate_calls: int
    oom_retries: int = 0


def sequence_stats(token_ids: list[int], eos_ids: set[int], limit: int) -> tuple[int, bool]:
    """计入第一个 EOS（之后才是填充），自然结束不算被上限截断。"""
    for i, token in enumerate(token_ids):
        if token in eos_ids:
            return i + 1, False
    return len(token_ids), len(token_ids) >= limit


class Generator:
    def __init__(
        self,
        model_path: str,
        dtype: str = "float16",
        device: str = "cuda",
        system_prompt: str = "你是一个中文考试助手，回答简洁准确。",
        allow_oom_split: bool = True,
    ):
        self.model_path = model_path
        self.dtype = dtype
        self.device = device
        self.system_prompt = system_prompt
        self.allow_oom_split = allow_oom_split
        self.model = None
        self.tokenizer = None
        self.load_seconds = 0.0

    def load(self) -> None:
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # 先自查权重是否存在，给出人话提示，而不是抛 transformers 的裸 OSError
        mdir = Path(self.model_path)
        if mdir.is_dir() and not any(
            (mdir / f).exists() for f in ("model.safetensors", "pytorch_model.bin")
        ):
            raise FileNotFoundError(
                f"{mdir} 下没有模型权重文件。\n"
                "  请先运行：python scripts/download_model.py\n"
                "  只想验证管线：python scripts/make_tiny_model.py，"
                "再把 config 里的 model.path 指向 cache/models/_tiny_qwen"
            )

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        # decoder-only 批量生成必须左填充
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # transformers 5.x 把 torch_dtype 改名为 dtype，这里做版本适配，
        # 使代码在 4.5x 与 5.x 上都能跑
        dtype_key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        kwargs = {dtype_key: DTYPES[self.dtype], "trust_remote_code": True}
        if self.device == "cuda":
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, device_map={"": 0}, **kwargs
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **kwargs)
            self.model.to("cpu")
        self.model.eval()
        self.load_seconds = time.perf_counter() - t0

    # ---------- 提示词 ----------

    def build_chat(
        self, user_texts: list[str], followups: list[tuple[str, str]] | None = None
    ) -> list[str]:
        convs = [
            [{"role": "system", "content": self.system_prompt},
             {"role": "user", "content": t}]
            for t in user_texts
        ]
        if followups is not None:
            if len(followups) != len(convs):
                raise ValueError("每道题必须恰好对应一份首答和复核提示")
            for conv, (answer, followup) in zip(convs, followups):
                conv.extend([
                    {"role": "assistant", "content": answer},
                    {"role": "user", "content": followup},
                ])
        return [
            self.tokenizer.apply_chat_template(
                c, tokenize=False, add_generation_prompt=True
            )
            for c in convs
        ]

    def count_tokens(self, chat_texts: list[str]) -> list[int]:
        return [len(self.tokenizer.encode(t, add_special_tokens=False)) for t in chat_texts]

    # ---------- 生成 ----------

    def generate(
        self,
        user_texts: list[str],
        max_new_tokens: int = 8,
        do_sample: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        num_samples: int = 1,
        *,
        followups: list[tuple[str, str]] | None = None,
    ) -> GenOutput:
        chats = self.build_chat(user_texts, followups)
        return self._generate_chats(
            chats, max_new_tokens, do_sample, temperature, top_p, num_samples
        )

    def _generate_chats(
        self,
        chats: list[str],
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
        num_samples: int,
    ) -> GenOutput:
        enc = self.tokenizer(
            chats, return_tensors="pt", padding=True, truncation=False
        )
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        prompt_len = enc["input_ids"].shape[1]

        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            num_return_sequences=num_samples,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if do_sample:
            gen_kwargs.update(temperature=temperature, top_p=top_p)

        if self.model.device.type == "cuda":
            torch.cuda.synchronize(self.model.device)
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                out = self.model.generate(**enc, **gen_kwargs)
            if self.model.device.type == "cuda":
                torch.cuda.synchronize(self.model.device)
        except torch.cuda.OutOfMemoryError:
            # 正式实验不能悄悄改变 batch 或采样 RNG 的消耗顺序。
            if not self.allow_oom_split or len(chats) == 1:
                raise
            out = None
        seconds = time.perf_counter() - t0
        if out is None:
            del enc
            torch.cuda.empty_cache()
            mid = len(chats) // 2
            left = self._generate_chats(
                chats[:mid], max_new_tokens, do_sample, temperature, top_p, num_samples
            )
            right = self._generate_chats(
                chats[mid:], max_new_tokens, do_sample, temperature, top_p, num_samples
            )
            return GenOutput(
                texts=left.texts + right.texts,
                n_new_tokens=left.n_new_tokens + right.n_new_tokens,
                seconds=seconds + left.seconds + right.seconds,
                per_item_new_tokens=left.per_item_new_tokens + right.per_item_new_tokens,
                sample_token_counts=left.sample_token_counts + right.sample_token_counts,
                sample_truncated=left.sample_truncated + right.sample_truncated,
                chats=chats,
                generate_calls=1 + left.generate_calls + right.generate_calls,
                oom_retries=1 + left.oom_retries + right.oom_retries,
            )

        new_tokens = out[:, prompt_len:].tolist()
        eos = self.model.generation_config.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        stats = [sequence_stats(seq, eos_ids, max_new_tokens) for seq in new_tokens]
        decoded = self.tokenizer.batch_decode(
            [seq[:n] for seq, (n, _) in zip(new_tokens, stats)], skip_special_tokens=True
        )
        starts = range(0, len(stats), num_samples)
        counts = [[n for n, _ in stats[i:i + num_samples]] for i in starts]
        truncated = [[flag for _, flag in stats[i:i + num_samples]] for i in starts]
        per_item = [sum(ns) for ns in counts]
        grouped = [decoded[i:i + num_samples] for i in starts]
        return GenOutput(
            texts=grouped,
            n_new_tokens=sum(per_item),
            seconds=seconds,
            per_item_new_tokens=per_item,
            sample_token_counts=counts,
            sample_truncated=truncated,
            chats=chats,
            generate_calls=1,
        )


def peak_vram_gb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024**3
    return 0.0


def reset_peak_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def vram_total_gb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.get_device_properties(0).total_memory / 1024**3
    return 0.0


def vram_free_gb() -> float:
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        return free / 1024**3
    return 0.0
