# C-Eval 小语言模型基准评测、改进与消融

课程课题代码库。在本地（单张消费级显卡 / CPU）复现 Qwen2.5-Instruct 在 C-Eval 上的评测，
并在提示词、少样本、自检、多次采样等推理环节做受控改进，报告效果与计算开销。

- 基准：**C-Eval 本组自选子集**（不使用完整 C-Eval，不代表官方成绩）
- 模型：Qwen2.5-1.5B-Instruct（fp16）
- 评测方式：生成式作答 + 固定规则提取选项（不使用选项似然打分）

[结果分析报告](docs/结果分析报告.md)汇总正式对照、参数分析、七个逐题案例、最终方案与交叉复现。
[提交与复现清单](docs/提交与复现清单.md)列出固定的模型／数据版本、SHA-256、示例来源及交付文件。

---

## 1. 硬件与软件要求

| 项 | 本组实测环境 | 最低可用 |
|---|---|---|
| GPU | RTX 3060 Laptop 6GB（可用约 4.3GB） | 无独显亦可，改用 0.5B + CPU，但会慢 10 倍以上 |
| CPU | Ryzen 7 5800H | 任意 x86 |
| 内存 | 15.4GB | 8GB（0.5B）/ 12GB（1.5B） |
| 磁盘 | 项目占用约 9GB | 15GB 空闲 |
| 系统 | Windows 11 | Linux / macOS 亦可（命令中路径分隔符需自行调整） |
| Python | 3.13.14 | 3.10–3.13 |

依赖版本见 `requirements.txt`，当前实验机实测为 `torch 2.6.0+cu124`、`transformers 5.24.1`。

---

## 2. 环境准备

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
```

**torch 必须单独用 CUDA 索引安装。** 直接 `pip install torch` 在 Windows 上装到的是 CPU 版
（`torch.__version__` 会显示 `+cpu`），之后 `torch.cuda.is_available()` 为 False，
推理会静默退化成 CPU，白跑几小时：

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

> 国内网络从 `download.pytorch.org` 拉 2.4GB 常常只有 0.5MB/s。实测可用阿里云镜像，
> 速度相近但更稳定：`pip install torch==2.6.0 -f https://mirrors.aliyun.com/pytorch-wheels/cu124/`

验证环境（会真跑一次 GPU 矩阵乘）：

```bash
python scripts/check_env.py
```

关键看两行：`torch 2.6.0+cu124`（必须带 `+cu124`）与 `CUDA 可用 True`。末行应为
「可以开始跑 smoke test」。

---

## 3. 数据准备

课程提交或新机精确复现时，优先按[提交与复现清单](docs/提交与复现清单.md#3-复现命令与环境)
的固定 revision 下载模型和数据，再运行 `python scripts/verify_submission.py`。以下命令为通用准备流程。

只使用 C-Eval 的 **dev** 与 **val**：test 划分的标签不公开、需提交官网，本课题无法使用。

> 说明：官方 README 里的 `ceval-exam.zip` 直链已失效（404），Hugging Face 上的数据集
> 现在改为「每学科 × 每划分一个 parquet」。`download_data.py` 从 parquet 拉取后
> 转成传统 CSV，使下游代码不依赖 parquet 格式。

```bash
python scripts/download_data.py            # 约 3.7MB
python scripts/download_data.py --mirror   # 国内网络走 hf-mirror.com
```

产物结构：

```
data/raw/ceval-exam/
├── dev/<subject>_dev.csv      # 每学科 5 题，带解析，供少样本示例
├── val/<subject>_val.csv      # 每学科约 10–40 题，标签公开，唯一可评测的划分
├── test/<subject>_test.csv    # 无标签，不使用
└── subject_mapping.json       # 学科中英文名
```

## 4. 模型准备

```bash
python scripts/download_model.py                 # 1.5B，约 3.1GB
python scripts/download_model.py --mirror        # 国内镜像
python scripts/download_model.py --size 0.5B     # 可选，约 1.0GB，用于冒烟或 CPU 兜底
```

**模型文件校验值**（说明书 §7.1 要求，用于确认拿到的是同一个文件）：

| 文件 | 大小 | sha256 |
|---|---:|---|
| `Qwen2.5-1.5B-Instruct/model.safetensors` | 3,087,467,144 B | `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee` |

`download_model.py` 合并分块后会**自动校验**该值，不匹配即报错并提示重下——
体积正确但内容损坏（多轮续传拼错分块）是这类下载最隐蔽的失败模式。
自检命令：

```bash
python -c "import hashlib;p='cache/models/Qwen2.5-1.5B-Instruct/model.safetensors';print(hashlib.sha256(open(p,'rb').read()).hexdigest())"
```

权重下载到 `cache/models/`（项目内），不走 `~/.cache/huggingface`，
避免"缓存一份 + 项目再拷一份"的双倍磁盘占用。整个 `cache/` 目录可直接拷到别的机器离线运行。

---

## 5. 冒烟测试（先做这一步）

跑 10 道题，量出单题耗时、输出长度、峰值显存，再决定实验预算：

```bash
python -m src.smoke_test --model cache/models/Qwen2.5-1.5B-Instruct --n 10

# 额外探测 5-shot 长提示是否会爆显存（6GB 卡上很关键）
python -m src.smoke_test --model cache/models/Qwen2.5-1.5B-Instruct --n 10 --probe-long
```

输出示例：

```
单题耗时    平均    620 ms   p50     610 ms   最大    980 ms
输出长度    平均   2.1 tok   最大 8 tok
峰值显存    3.42 GB / 6.00 GB （余量 2.58 GB）
格式可解析  10/10 = 100%
按单题均耗时外推 300 题：约 3.1 分钟
```

报告同时写入 `logs/smoke_report.json`。**计时口径**：只覆盖 `generate()`，
不含模型加载与数据读取；首次 forward 含 cudnn autotune，已 warmup 后排除。

### 真模型还没下完？先用迷你模型验证管线

「代码写得对不对」和「模型下没下完」是两件事。先花 30 秒生成一个随机权重的迷你
Qwen2（约 48MB，复用真 tokenizer），即可验证 data → infer → parser → score → 日志
整条链路是通的：

```bash
python scripts/make_tiny_model.py
python -m src.smoke_test --model cache/models/_tiny_qwen --n 5
```

它的输出是乱码、解析率 0%、准确率约 25%，**这是正常的**——它只证明管线能跑，
产生的任何结果都不得写进实验记录表。真模型就绪后请指向 `Qwen2.5-1.5B-Instruct`。

---

## 6. 构造评测子集（冻结后不得更换）

先看各学科 val 到底有多少题——**不要先定学科再发现题不够**：

```bash
python scripts/build_subset.py --list
```

再按说明书门槛（≥200 题、≥5 学科、每学科 ≥20 题）挑学科。

⚠️ **注意：C-Eval val 每学科题数很少**（最多 55 题，多数 20–40 题，52 学科均值约 26）。
所以是「多学科 × 少题」，不是「少学科 × 多题」。下面这个组合是 12 学科 × 25 题 = 300 题：

```bash
python scripts/build_subset.py \
  --subjects college_economics,accountant,civil_servant,college_programming,electrical_engineer,art_studies,business_administration,education_science,college_chemistry,chinese_language_and_literature,clinical_medicine,computer_architecture \
  --per-subject 25 \
  --seed 42 \
  --out subsets/subset_v1.json
```

> 上面这个学科清单只是示例。**请先跑 `--list` 用真实题数确认**，学科名以 `--list` 输出为准
> （不同数据版本的 slug 可能不同，如 `electrical_engineer` 而非 `electrical_engineering`）。

冻结：

```bash
git add subsets/subset_v1.json src/parser_v1.py
git commit -m "freeze: subset_v1 + parser_v1"
git tag frozen-v1
```

冻结后，基线、全部改进与消融必须使用同一份 `subset_v1.json`。
修改子集意味着所有实验作废重跑。

> 为什么建议 300 题而不是刚好 200：n=200、p≈0.4 时 95% 置信区间约 ±6.8pp，
> 而改进通常只有 2–4pp，200 题分不出真提升与噪声。

---

## 7. 跑实验

```bash
python -m src.run --config configs/E11_b0_matched.yaml          # E11b 直答基线
python -m src.run --config configs/E12_i1_cot_matched.yaml     # 只改变是否要求先分析
python -m src.run --config configs/E13_i2_fewshot5_matched.yaml # 只加入 5 条同科 dev 示例
```

自检和投票：

```bash
python -m src.run --config configs/E04_i3_self_check.yaml
python -m src.run --config configs/E05_i4_sample1.yaml
python -m src.run --config configs/E05_i4_vote5.yaml
```

E04 首答完全沿用 E11b，随后将原题和模型首答放进同一对话追加复核，不提供参考答案。
复核答复用 v2 评分，不回退到首答；`initial` 保存首答，`review` 保存复核输入和开销，
最外层 `raw_output`、`pred` 是复核答复及选项。
E05 固定采样参数，`k=1` 直接评分，`k=5` 对可解析候选投票，平票按 A→D 取字母最小者；
全部不可解析时计错，不减少分母。复现同一实验时用新 `--run-id`，不要覆盖原日志。

E08 示例数量对照（0/5-shot 复用 E11b 和 E13）：

```bash
python -m src.run --config configs/E08_i2_fewshot1_matched.yaml
python -m src.run --config configs/E08_i2_fewshot3_matched.yaml
python scripts/analyze_shots.py
```

核验脚本需要本地 dev 数据，检查四组生成设置和所用示例，并输出相对 0-shot 的配对统计。
复跑可用新 `--run-id`；核验脚本默认读已归档的四组日志。

最终方案 E10 沿用 E11b 零样本贪心直答；[选择依据与定稿结果](docs/最终方案.md)。

```bash
python -m src.run --config configs/E10_final_direct.yaml --run-id E10_final_direct_repro
python scripts/compare.py logs/E10_final_direct.jsonl logs/E10_final_direct_repro.jsonl
```

E11b/E12/E13 统一 batch、生成上限、采样和最终答案格式。正式运行只接受已提交的 `configs/`
下的配置，以及非日志文件干净的工作区。历史 E01–E03 保留，首次 E11 尝试中途停止、
无汇总，不用于正式对比。已有同名结果时用 `--run-id <新编号>`；所有输出拒绝覆盖。
调试用 `--limit`，结果只写入不入库的 `logs/debug/`：

```bash
python -m src.run --config configs/E11_b0_matched.yaml --limit 20 --run-id debug_b0_try1
python -m src.run --config configs/E11_b0_matched.yaml --run-id E11b_b0_reproduction
```

每次运行产出：

- `logs/<run_id>.jsonl` —— 逐题记录，**边跑边写**，中断不丢已完成部分
- `logs/<run_id>_summary.json` —— 聚合指标，完整结束才生成

逐题记录字段（对齐说明书 §7.2）：

```
exp_id, subject, sample_id, prompt, model_input, raw_output, pred, gold, correct,
parser_version, parse_rule, gen_seconds, n_new_tokens, status,
sample_token_counts, sample_truncated, model, dtype, max_new_tokens, temperature,
do_sample, top_p, batch_size, num_samples, seed, commit, ts
```

`ok` / `truncated` / `parse_fail` 一律计入分母；被截断的回答仍按统一规则评分。
若推理抛出异常，记录 `error` 或 `timeout` 并停止，不发布汇总；修复后用新编号全量重跑。
`n_calls` 是生成的回答序列数（自检计两轮，投票计全部候选）；
`generate_calls` 是 `model.generate()` 实际批次数，均不含预热。

### 三人交叉复现

每位成员亲自根据本段复跑另一位成员的实验。三人使用同一 Git 版本，最好在原实验机上依次运行。
进入仓库根目录，准备 §2–§4 的依赖、数据和模型，运行 `python scripts/check_env.py` 确认 CUDA 可用。
再用 `git status --short` 确认非日志文件干净；在同一个工作区依次跑时，先全跑完再填贡献表。
使用现有冻结子集，**不要重建或更换题目，不要加 `--limit`**。在 PowerShell 若不激活环境，可将下面的
`python` 替换为 `.\.venv\Scripts\python.exe`。

每人只执行自己对应的那一组命令：

```bash
# 余光雷：复现方子涵的 E13（5-shot）
python -m src.run --config configs/E13_i2_fewshot5_matched.yaml --run-id repro_A_E13
python scripts/check_reproduction.py E13_i2_fewshot5_matched repro_A_E13

# 方子涵：复现林焕新的 E05-k5（投票）
python -m src.run --config configs/E05_i4_vote5.yaml --run-id repro_B_E05_k5
python scripts/check_reproduction.py E05_i4_vote5 repro_B_E05_k5

# 林焕新：复现余光雷的 E04（两阶段自检）
python -m src.run --config configs/E04_i3_self_check.yaml --run-id repro_C_E04
python scripts/check_reproduction.py E04_i3_self_check repro_C_E04
```

- 原始准确率是 E13 **59.67%**、E05-k5 **59.33%**、E04 **53.67%**，各 300 题。
- 跑完保留新编号对应的 `.jsonl` 和 `_summary.json`。已有同名文件就用新编号，如
  `repro_A_E13_try2`，并把核验命令中的复跑编号改成同一个；中断后按原配置重跑全量。
- 核验先对配置、题目、完整输入、调用数量及评分版本，再报告原始输出与预测差异。准确率容差为
  1 个百分点；总分在容差内但逐题不同也要记录，耗时只记录不作通过条件。
- 每人把实际姓名、日期、机器、复跑编号、commit 和核验结果填入[成员贡献表](docs/成员贡献表.md)，
  同时记录 README 卡点。日志的 `owner` 是原实验负责人，不是实际操作员；不要为复现改 YAML。
  助手预检、本机基线复跑和他人代跑都不算成员交叉复现。

---

## 8. 评分

评分在 `run` 结束时自动完成，也可对既有日志重新聚合：

```python
from src import score
import json
rows = [json.loads(l) for l in open("logs/E01_b0_zeroshot.jsonl", encoding="utf-8")]
print(score.format_table(score.summarize(rows, "E01_b0_zeroshot")))
```

指标定义：

| 指标 | 定义 |
|---|---|
| 总体准确率 | 答对题数 / **全部**评测题数（解析失败计错，不从分母剔除） |
| 各学科准确率 | 同上，按 subject 分组 |
| 答案格式有效率 | 能按固定规则确定唯一选项的题数 / 全部题数 |
| 截断率 | 任一轮或任一候选达到生成上限且未遇到 EOS 的题数 / 全部题数；另报序列级截断率 |
| 总耗时 / 平均单题耗时 | CUDA 同步后的 `model.generate()` 墙钟时间之和 / 除以题数；不含加载、预热、分词和解码 |

**新实验统一使用 `src/parser_v2.py`**。多行回答须在最后一行明确给出结论；
兼容单行字母、短选项标签和 `\boxed{}`。不再从分析文本中任取首个或唯一出现的字母。
`python scripts/rescore.py` 为 E01–E03 生成独立的 `*_v2_rescore` 结果，拒绝覆盖已有文件。
回归测试：`python -m unittest discover -s tests -v`。

> 该规则一经冻结不得为提高某项方法的分数而修改。
> 若确属修复真实解析错误，须写明原因并对**所有**配置统一重评。

---

## 9. 目录结构

```
.
├── configs/              每个实验一个 YAML，字段即实验记录表
├── prompts/              提示模板（[[TOKEN]] 占位，避免 LaTeX 花括号被 format 吃掉）
├── subsets/              冻结的评测子集
├── src/
│   ├── config.py         配置加载
│   ├── data.py           数据读取 / 提示拼装 / 子集抽样
│   ├── parser_v1.py      旧评分规则（冻结）
│   ├── parser_v2.py      修复后统一评分规则
│   ├── infer.py          模型加载 / 批量生成 / 计时 / 显存
│   ├── score.py          指标聚合
│   ├── run.py            单实验入口
│   └── smoke_test.py     10 题冒烟测试
├── scripts/              环境自检、数据与模型下载、子集构造
├── tests/                解析器回归测试
├── docs/                 方案、错误案例、成员贡献表
├── logs/                 正式逐题记录与汇总（debug/ 不入库）
├── cache/                模型权重（不入库）
└── data/raw/             原始数据（不入库）
```

## 10. 实验编号约定

| 编号 | 内容 | 负责人 |
|---|---|---|
| E01 | 历史基线：0-shot 直答 | 余光雷 |
| E02 | 历史 I1：0-shot CoT 引导 | 方子涵 |
| E03 | 历史 I2：5-shot 示例 | 方子涵 |
| E04 | I3 两阶段自检 | 余光雷 |
| E05 | I4 自一致性投票 k=5 及 k=1 采样对照 | 林焕新 |
| E06 | I5 效率优化（batch + 短解码） | 余光雷 |
| E07、E09 | 可选的其他消融和参数分析 | 全组 |
| E08 | 示例数量 0/1/3/5 参数分析 | 方子涵 |
| E10 | 最终方案：零样本贪心直答 | 全组 |
| E11b–E13 | 受控的直答基线、CoT、5-shot 对照 | 余光雷 / 方子涵 |

每次正式实验必须在 `docs/实验记录表.md` 登记：实验编号、负责人、commit hash、
改动说明、调用次数、耗时、准确率、格式有效率。

---

## 11. 常见问题

**Q：`torch.cuda.is_available()` 是 False**
装成了 CPU 版。卸载后按 §2 用 CUDA 索引重装：`pip uninstall torch -y` 再装。

**Q：CUDA out of memory**
按顺序尝试：`batch_size` 降到 1 → 降低 `max_new_tokens` → 设环境变量
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
仅调试允许自动拆批并记录重试数；正式实验若需改变 batch，须用新编号统一重跑可比配置。

**Q：格式有效率很低**
先看 `logs/<exp_id>.jsonl` 里的 `raw_output`。常见原因是模型没按「只输出字母」作答，
或 `max_new_tokens` 太小导致被截断（看 `status=truncated`）。
**不要**为此放宽解析规则；应改提示词并把它作为一次独立改动来记录。

**Q：换了台机器，数字对不上**
核对 `logs/*_summary.json` 里的 `commit`、`dtype`、`batch_size`。
不同精度（fp16 / bf16）与不同 batch 会带来 1–2pp 波动，对照实验必须在同一台机器上跑。

**Q：能不能用 CPU 跑**
可以，但 1.5B 在 CPU 上单题约 5–15 秒，300 题需 1 小时以上。建议 CPU 只跑 0.5B 验证流程。

---

## 12. 验证状态

诚实记录哪些环节已经跑通、哪些还没：

| 环节 | 状态 | 证据 |
|---|---|---|
| 解析器规则 | ✅ 已验证 | v1 16/16；v2 含真实截断误判回归，旧 900 条统一重评 |
| 数据读取与提示拼装 | ✅ 已验证 | 真实 C-Eval val 数据，LaTeX 花括号未被破坏 |
| 子集抽样与题数统计 | ✅ 已验证 | `build_subset.py --list` 输出 17 学科真实题数 |
| 批量推理 / 投票 / 少样本 / 计时 / 显存 | ✅ 已验证（迷你模型） | `_tiny_qwen` 上跑通 few-shot + 3 采样投票，逐题 JSONL 正常落盘 |
| GPU 可用性 | ✅ 已验证 | `check_env.py`：torch 2.6.0+cu124，matmul 通过 |
| 1.5B 真模型端到端数字 | ✅ 已验证 | E11b/E12/E13 各 300 题，基线复跑逐题一致，详见 [实验记录表](docs/实验记录表.md) |
| 自检与投票 | ✅ 已全量验证 | E04 首答与基线逐题一致；E05 完成 k=1 与 k=5 的全量配对对照 |
| 示例数量分析 | ✅ 已完成 | 0/1/3/5-shot 四组各 300 题，仅改变示例数；结果见实验记录表 |
| 最终方案 | ✅ 已全量评估 | E10 与 E11b 逐题一致；同一子集上的定稿复跑 |
| 成员交叉复现 | ✅ 已完成 | 余光雷、方子涵、林焕新分别复现 E13、E05-k5、E04，三组各 300 题逐题一致；见[成员贡献表](docs/成员贡献表.md#交叉复现记录) |

冒烟记录：单题平均 345.3 ms、输出平均 2.9 token、峰值显存 2.90 GB、格式有效率 100%。

> 迷你模型（`cache/models/_tiny_qwen`，48MB）可以长期留着：以后改代码先跑它，
> 30 秒就能知道管线有没有被改坏，不用等 3GB 加载。

## 13. 学术规范

- 模型、数据、评测代码来源已在上文标注；本组修改部分见 git 提交历史。
- 不将论文或模型卡上的分数作为本组 baseline，所有分数均来自本仓库实际运行。
- 少样本示例只取自 `dev`，与评测子集无重叠；不向模型提供任何评测题目的参考答案或解析。
- 不按模型答对与否筛选评测题目，不为不同方法挑选不同题目。
- AI 编程辅助的使用情况记录于 `docs/成员贡献表.md`。
