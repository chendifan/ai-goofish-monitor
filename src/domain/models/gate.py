"""
硬性门禁的领域模型。

门禁分两种来源：
- code：代码从当前商品的标题和描述里判定，要求可核验的事实。
- llm：模型判定（卖家画像、图片形态等），代码核验它给出的引用是否属于当前商品。
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

GateStatus = Literal["pass", "fail", "needs_confirm"]
GateKind = Literal["term", "capacity", "number", "credit", "price_basis", "shipping", "llm"]


class Gate(BaseModel):
    """一条硬性门禁。hard 表示不满足即一票否决。"""

    id: str
    label: str
    kind: GateKind = "term"
    hard: bool = True
    patterns: list[str] = Field(default_factory=list)
    forbidden: list[str] = Field(default_factory=list)
    anchors: list[str] = Field(default_factory=list)
    value_pattern: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    source: Literal["code", "llm"] = "code"

    def describe(self) -> str:
        description = f"{self.label}（{'必须满足' if self.hard else '偏好项'}）"
        if self.patterns:
            description += f"：{'/'.join(self.patterns)}"
        if self.forbidden:
            description += f"，禁止 {'/'.join(self.forbidden)}"
        if self.anchors:
            description += f"，数值证据要紧邻 {'/'.join(self.anchors)}"
        if self.params:
            description += f"，判定参数 {self.params}"
        return description


class GateResult(BaseModel):
    """单条门禁的判定结果，evidence 必须是商品文本里的原文片段。"""

    gate_id: str
    label: str
    status: GateStatus
    hard: bool = True
    evidence: str = ""
    detail: str = ""


class GateClaim(BaseModel):
    """模型针对某条门禁给出的结论。source=text 时引用必须能在商品文本里核验。"""

    status: str = ""
    quote: str = ""
    source: str = "text"
