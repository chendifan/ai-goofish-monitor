"""
生成型 prompt 文件的清理。参考范例是全任务共用的，不能随单个任务删除。
"""
from __future__ import annotations

from pathlib import Path

PROMPTS_DIR = "prompts"
# 仓库里提交的参考范例（base_prompt.txt、macbook_criteria.txt）是全任务共用的。
REFERENCE_PROMPT_FILES = {"base_prompt.txt", "macbook_criteria.txt"}


def _resolve_generated_prompt_file(path: str, prompts_dir: str) -> Path | None:
    if not path:
        return None
    root = Path(prompts_dir).resolve()
    target = Path(path).resolve()
    if target.parent != root:
        return None
    if target.name in REFERENCE_PROMPT_FILES:
        return None
    return target


def delete_prompt_file(path: str, *, prompts_dir: str = PROMPTS_DIR) -> bool:
    """只删除 prompts/ 下由任务生成的文件，参考范例保留。"""
    target = _resolve_generated_prompt_file(path, prompts_dir)
    if target is None:
        if path:
            print(f"跳过 prompt 文件删除：{path} 不是可随任务删除的生成文件")
        return False
    if not target.is_file():
        return False
    try:
        target.unlink()
    except OSError as exc:
        print(f"删除 prompt 文件失败，已跳过: {target} ({exc})")
        return False
    print(f"已删除任务 prompt 文件: {target}")
    return True
