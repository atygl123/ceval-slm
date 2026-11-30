"""正式运行的版本检查与无覆盖输出路径。"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from src.config import ROOT


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=5, check=True
    ).stdout.strip()


def code_commit() -> str:
    try:
        head = _git("rev-parse", "HEAD")
        # 日志是产物，不影响执行代码；其余未提交修改（含新增文件）都会拦截正式运行。
        dirty = _git("status", "--porcelain", "--untracked-files=all", "--", ".", ":(exclude)logs")
        return f"{head}-dirty" if dirty else head
    except (OSError, subprocess.SubprocessError):
        return "nogit"


def require_clean_commit(config: Path | None = None) -> str:
    commit = code_commit()
    if commit == "nogit" or commit.endswith("-dirty"):
        raise ValueError("正式运行必须从 clean commit 启动；如需调试，请用 --limit N。")
    if config is not None:
        try:
            rel = config.resolve().relative_to(ROOT).as_posix()
            # 限定为已提交的配置，避免日志目录中的配置绕过 clean 检查。
            if not rel.startswith("configs/"):
                raise ValueError()
            _git("cat-file", "-e", f"{commit}:{rel}")
            if _git("hash-object", "--", rel) != _git("rev-parse", f"{commit}:{rel}"):
                raise ValueError()
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            raise ValueError("正式配置必须是 configs/ 下已提交且未修改的 YAML。") from exc
    return commit


def output_paths(logs: Path, run_id: str, debug: bool = False) -> tuple[Path, Path]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run_id):
        raise ValueError("运行编号只能由字母、数字、下划线、连字符组成。")
    folder = logs / "debug" if debug else logs
    return folder / f"{run_id}.jsonl", folder / f"{run_id}_summary.json"


def ensure_unused(*paths: Path) -> None:
    if existing := next((p for p in paths if p.exists() or p.is_symlink()), None):
        raise FileExistsError(f"拒绝覆盖已有日志：{existing}。请改用新的运行编号。")
