"""提交材料自检：按说明书 §7 逐项核对，找出缺失、过期、断链。

人工翻 20 份日志和上百个链接容易漏，这里机器过一遍。
只报告问题，不修改任何文件。

用法：
    python scripts/self_check.py
    python scripts/self_check.py --zip 提交包/xxx.zip
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

OK, WARN, BAD = "✅", "⚠️ ", "❌"
issues: list[tuple[str, str, str]] = []   # (等级, 条目, 说明)


def add(level: str, item: str, msg: str) -> None:
    issues.append((level, item, msg))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def md_files() -> list[Path]:
    return sorted(list(DOCS.rglob("*.md")) + [ROOT / "README.md"])


# ---------- 7.1 断链与占位符 ----------

def check_links() -> None:
    broken, total = [], 0
    pat = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    for f in md_files():
        text = f.read_text(encoding="utf-8")
        for m in pat.finditer(text):
            # Markdown 里的空格常写成 %20，需先解码再判断存在性
            from urllib.parse import unquote
            target = unquote(m.group(1).split("#")[0].strip())
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            total += 1
            # 文档内相对路径以该文档所在目录为基准
            p = (f.parent / target).resolve()
            if not p.exists():
                line = text[: m.start()].count("\n") + 1
                broken.append(f"{f.relative_to(ROOT)}:{line} → {target}")
    if broken:
        add(BAD, "§7.1 文档链接", f"{len(broken)}/{total} 条断链：\n      " + "\n      ".join(broken[:12]))
    else:
        add(OK, "§7.1 文档链接", f"{total} 条内部链接全部可达")


def check_placeholders() -> None:
    words = ["〔填〕", "〔待补〕", "〔待填〕", "TODO", "待补", "待填", "XXX"]
    hits = []
    for f in md_files():
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            for w in words:
                if w in line:
                    hits.append(f"{f.relative_to(ROOT)}:{i} 「{w}」 {line.strip()[:60]}")
                    break
    if hits:
        add(BAD, "§7.2/§6 未填项", f"{len(hits)} 处占位符：\n      " + "\n      ".join(hits[:10]))
    else:
        add(OK, "§7.2/§6 未填项", "未发现占位符")


# ---------- 7.2 实验记录与逐题日志 ----------

REQUIRED_FIELDS = ["subject", "sample_id", "prompt", "raw_output", "pred", "gold",
                   "correct", "gen_seconds", "status"]


def check_jsonl() -> None:
    logs = sorted((ROOT / "logs").glob("*.jsonl"))
    bad_field, empty, total_rows = [], [], 0
    for f in logs:
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not rows:
            empty.append(f.name)
            continue
        total_rows += len(rows)
        missing = [k for k in REQUIRED_FIELDS if k not in rows[0]]
        if missing:
            bad_field.append(f"{f.name} 缺 {missing}")
    if bad_field or empty:
        add(BAD, "§7.2 逐题记录字段",
            f"{len(bad_field)} 份缺字段 / {len(empty)} 份为空\n      "
            + "\n      ".join((bad_field + empty)[:8]))
    else:
        add(OK, "§7.2 逐题记录字段", f"{len(logs)} 份日志、{total_rows} 条记录，字段齐全")


def check_exp_coverage() -> None:
    """记录表里提到的实验编号，是否都有对应的 jsonl + summary。"""
    table = (DOCS / "实验记录表.md").read_text(encoding="utf-8")
    ids = sorted(set(re.findall(r"\b(E\d+[a-z]?|repro_[ABC])", table)))
    missing = []
    for eid in ids:
        cands = list((ROOT / "logs").glob(f"{eid}*.jsonl"))
        if not cands:
            missing.append(eid)
    if missing:
        add(WARN, "§7.2 实验覆盖", f"记录表提到但无日志的编号：{missing}")
    else:
        add(OK, "§7.2 实验覆盖", f"记录表涉及的 {len(ids)} 个实验编号都有逐题日志")


def check_commits() -> None:
    table = (DOCS / "实验记录表.md").read_text(encoding="utf-8")
    hashes = sorted(set(re.findall(r"`([0-9a-f]{7,40})(?:-dirty)?`", table)))
    bad = [h for h in hashes if not git("cat-file", "-e", f"{h}^{{commit}}") and
           subprocess.run(["git", "cat-file", "-e", f"{h}^{{commit}}"],
                          cwd=ROOT, capture_output=True).returncode != 0]
    dirty = [h for h in hashes if "dirty" in table.split(h)[1][:12]]
    if bad:
        add(BAD, "§7.1 commit 可追溯", f"git 中不存在：{bad}")
    else:
        add(OK, "§7.1 commit 可追溯", f"{len(hashes)} 个 commit hash 均存在于 git 历史")


# ---------- 7.1 子集、模型、依赖 ----------

def check_subset() -> None:
    sub = ROOT / "subsets" / "subset_v1.json"
    if not sub.exists():
        add(BAD, "§7.1 子集清单", "subsets/subset_v1.json 不存在")
        return
    d = json.loads(sub.read_text(encoding="utf-8"))
    meta, recs = d.get("meta", {}), d.get("records", [])
    need = ["seed", "per_subject", "subjects", "n_total"]
    miss = [k for k in need if k not in meta]
    if miss:
        add(BAD, "§7.1 子集清单", f"meta 缺 {miss}")
    else:
        add(OK, "§7.1 子集清单",
            f"{len(recs)} 题 / {len(meta['subjects'])} 学科 / seed={meta['seed']}")
    if not (ROOT / "scripts" / "build_subset.py").exists():
        add(BAD, "§7.1 抽样脚本", "build_subset.py 缺失")


def check_model_ref() -> None:
    txt = (ROOT / "README.md").read_text(encoding="utf-8")
    has_sha = bool(re.search(r"\b[0-9a-f]{64}\b", txt))
    if has_sha:
        add(OK, "§7.1 模型校验值", "README 含 64 位 sha256")
    else:
        add(WARN, "§7.1 模型校验值", "README 未见完整 sha256（说明书要求文件校验值）")
    if "download_model.py" not in txt:
        add(BAD, "§7.1 模型获取", "README 未给出模型获取方式")


def check_requirements() -> None:
    req = ROOT / "requirements.txt"
    lines = [l for l in req.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    unpinned = [l for l in lines if "==" not in l]
    if unpinned:
        add(WARN, "§7.1 依赖版本", f"未锁版本：{unpinned}")
    else:
        add(OK, "§7.1 依赖版本", f"{len(lines)} 个依赖均锁定版本")
    if "torch" not in req.read_text(encoding="utf-8"):
        add(WARN, "§7.1 依赖版本", "requirements 未列 torch（README 有单独说明则无碍，需人工确认）")


def check_shot_examples() -> None:
    """少样本示例须提交内容及来源（说明书 §7.1 末段）。"""
    has_fewshot = any("shots" in p.read_text(encoding="utf-8") and
                      not re.search(r"shots:\s*0\b", p.read_text(encoding="utf-8"))
                      for p in (ROOT / "configs").glob("*.yaml"))
    if not has_fewshot:
        return
    doc = (DOCS / "提交与复现清单.md")
    txt = doc.read_text(encoding="utf-8") if doc.exists() else ""
    if "dev" in txt and ("示例" in txt):
        add(OK, "§7.1 少样本示例来源", "提交清单说明了示例取自 dev")
    else:
        add(WARN, "§7.1 少样本示例来源", "用到 few-shot，但清单未明确示例来源")


# ---------- 7.3 结果分析文档八项 ----------

REQUIRED_SECTIONS = {
    "选型与预算": ["选型", "预算"],
    "子集与评分": ["子集", "评分"],
    "改进假设与控制": ["假设", "控制"],
    "结果与分学科": ["分学科", "开销"],
    "消融或参数分析": ["参数分析"],
    "错误案例": ["错误案例"],
    "负结果与局限": ["局限"],
    "分工与复现": ["复现"],
}


def check_report() -> None:
    f = DOCS / "结果分析报告.md"
    if not f.exists():
        add(BAD, "§7.3 结果分析文档", "docs/结果分析报告.md 不存在")
        return
    txt = f.read_text(encoding="utf-8")
    miss = [k for k, kws in REQUIRED_SECTIONS.items() if not all(w in txt for w in kws)]
    if miss:
        add(WARN, "§7.3 结果分析文档", f"可能缺内容：{miss}")
    else:
        add(OK, "§7.3 结果分析文档", f"八项内容关键词齐全，{len(txt)} 字")
    cases = len(re.findall(r"^###\s*6\.\d", txt, re.M))
    if cases >= 5:
        add(OK, "§7.3 错误案例数量", f"{cases} 个（要求 ≥5）")
    else:
        add(BAD, "§7.3 错误案例数量", f"仅 {cases} 个（要求 ≥5）")


# ---------- 提交包 ----------

def check_zip(zip_path: Path | None) -> None:
    if zip_path is None:
        zips = sorted((ROOT / "提交包").glob("*.zip"))
        if not zips:
            add(WARN, "提交包", "未找到 zip，若交 Git 链接可忽略")
            return
        zip_path = zips[-1]
    if not zip_path.exists():
        add(BAD, "提交包", f"{zip_path} 不存在")
        return

    z = zipfile.ZipFile(zip_path)
    names = {n.split("/", 1)[-1] for n in z.namelist() if not n.endswith("/")}
    tracked = [p for p in git("ls-tree", "-r", "--name-only", "HEAD").splitlines() if p]
    missing = [p for p in tracked if p not in names]
    if missing:
        add(WARN, "提交包完整性",
            f"包内缺 {len(missing)} 个 HEAD 中的文件，例如：{missing[:6]}")
    else:
        add(OK, "提交包完整性", f"HEAD 的 {len(tracked)} 个文件全部在包内")

    # 关键文件内容是否与当前工作区一致（判断是否过期）
    stale = []
    for key in ["README.md", "subsets/subset_v1.json", "docs/实验记录表.md",
                "docs/结果分析报告.md", "docs/成员贡献表.md"]:
        inner = next((n for n in z.namelist() if n.endswith("/" + key)), None)
        if inner is None:
            stale.append(f"{key}（包内缺失）")
        elif z.read(inner) != (ROOT / key).read_bytes():
            stale.append(key)
    if stale:
        add(WARN, "提交包时效", f"与当前工作区不一致，需重建：{stale}")
    else:
        add(OK, "提交包时效", "关键文件与当前工作区一致")


def check_untracked() -> None:
    out = git("status", "--porcelain")
    lines = [l for l in out.splitlines() if l.strip()]
    if lines:
        add(WARN, "版本控制", f"{len(lines)} 个未提交项：{[l[3:][:40] for l in lines[:6]]}")
    else:
        add(OK, "版本控制", "工作区干净，无未提交改动")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=None)
    args = ap.parse_args()

    print("=" * 74)
    print("提交材料自检（对照说明书 §7）")
    print("=" * 74)
    check_links()
    check_placeholders()
    check_jsonl()
    check_exp_coverage()
    check_commits()
    check_subset()
    check_model_ref()
    check_requirements()
    check_shot_examples()
    check_report()
    check_zip(Path(args.zip) if args.zip else None)
    check_untracked()

    for level, item, msg in issues:
        print(f"{level} {item}\n      {msg}")

    n_bad = sum(1 for l, _, _ in issues if l == BAD)
    n_warn = sum(1 for l, _, _ in issues if l == WARN)
    print()
    print(f"合计：{n_bad} 项必须修 · {n_warn} 项建议核对 · "
          f"{len(issues) - n_bad - n_warn} 项通过")
    return 1 if n_bad else 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(main())
