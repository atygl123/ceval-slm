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


class Generator:
    def __init__(
        self,
        model_path: str,
        dtype: str = "float16",
        device: str = "cuda",
        system_prompt: str = "你是一个中文考试助手，回答简洁准确。",
    ):
        self.model_path = model_path
        self.dtype = dtype
        self.device = device
        self.system_prompt = system_prompt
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

    def build_chat(self, user_texts: list[str]) -> list[str]:
        convs = [
            [{"role": "system", "content": self.system_prompt},
             {"role": "user", "content": t}]
            for t in user_texts
        ]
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
    ) -> GenOutput:
        chats = self.build_chat(user_texts)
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

        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                out = self.model.generate(**enc, **gen_kwargs)
        except torch.cuda.OutOfMemoryError:
            # 显存不足时降级：拆半递归，不静默丢样本
            if len(chats) == 1:
                torch.cuda.empty_cache()
                raise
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
                seconds=left.seconds + right.seconds,
                per_item_new_tokens=left.per_item_new_tokens + right.per_item_new_tokens,
            )
        seconds = time.perf_counter() - t0

        new_tokens = out[:, prompt_len:]
        decoded = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        n_new = int((new_tokens != self.tokenizer.pad_token_id).sum().item())

        # 逐题 token 数：pad 位置不计入
        mask = (new_tokens != self.tokenizer.pad_token_id).sum(dim=1).tolist()
        per_item = [
            int(sum(mask[i * num_samples:(i + 1) * num_samples]))
            for i in range(len(chats))
        ]

        # 每题的 num_samples 个样本按行优先排列
        grouped = [decoded[i * num_samples:(i + 1) * num_samples] for i in range(len(chats))]
        return GenOutput(
            texts=grouped,
            n_new_tokens=n_new,
            seconds=seconds,
            per_item_new_tokens=per_item,
        )


def peak_vram_gb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024**3
    return 0.0


def reset_peak_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def vram_total_gb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.get_device_properties(0).total_memory / 1024**3
    return 0.0


def vram_free_gb() -> float:
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        return free / 1024**3
    return 0.0
