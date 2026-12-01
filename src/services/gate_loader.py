"""
按任务名加载硬性门禁定义。门禁文件放在 gates/ 下，文件名用任务名 slug。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from src.domain.models.gate import Gate

GATES_DIR = Path("gates")


def normalize_gate_slug(name: str) -> str:
    text = "".join(
        char for char in str(name or "").lower().replace(" ", "_")
        if char.isalnum() or char in "_-"
    ).rstrip("_")
    return text or "unknown"


def resolve_gate_path(task_name: str, gates_dir: Optional[Path] = None) -> Path:
    directory = gates_dir or GATES_DIR
    return directory / f"{normalize_gate_slug(task_name)}.json"


def target_spec_from_gates(gates: list[Gate]) -> dict[str, Any]:
    """容量门禁就是历史价格换算目标规格时要用的口径。"""
    for gate in gates:
        if gate.kind == "capacity":
            return dict(gate.params)
    return {}


def load_gates(task_name: str, gates_dir: Optional[Path] = None) -> list[Gate]:
    path = resolve_gate_path(task_name, gates_dir)
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[门禁] 读取 {path} 失败: {exc}")
        return []

    gates: list[Gate] = []
    for item in payload.get("gates", []):
        try:
            gates.append(Gate(**item))
        except Exception as exc:
            print(f"[门禁] 跳过无效门禁 {item}: {exc}")
    return gates
