"""
AI 请求消息构造辅助函数
"""
from typing import Dict, List, Union

from src.domain.models.gate import Gate


TEXT_ONLY_ANALYSIS_NOTE = (
    "补充说明：本次未提供商品图片，请仅根据商品文字字段和卖家信息判断，不要推断图片内容。"
)


def build_analysis_text_prompt(
    product_json: str,
    prompt_text: str,
    *,
    include_images: bool,
) -> str:
    note = "" if include_images else f"\n{TEXT_ONLY_ANALYSIS_NOTE}\n"
    value_note = (
        "\n如果商品 JSON 中包含“价格参考”或 price_insight，请结合价格位置、历史走势、"
        "配置、成色、附件、卖家信息综合判断性价比。"
        "你可以额外输出可选字段 value_score(0-100) 和 value_summary，"
        "但必须保留原有 is_recommended/reason 等字段。\n"
    )
    return f"""请基于你的专业知识和我的要求，分析以下完整的商品JSON数据：

```json
{product_json}
```

    {prompt_text}
    {value_note}
    {note}"""


def build_user_message_content(
    text_prompt: str,
    image_data_urls: List[str],
) -> Union[str, List[Dict[str, object]]]:
    if not image_data_urls:
        return text_prompt

    user_content: List[Dict[str, object]] = [
        {"type": "image_url", "image_url": {"url": url}}
        for url in image_data_urls
    ]
    user_content.append({"type": "text", "text": text_prompt})
    return user_content


def build_gate_block(gates: List[Gate]) -> str:
    """把任务的硬性门禁写成可逐条核对的清单，要求模型给出可核验的原文引用。"""
    if not gates:
        return ""
    lines = ["### 硬性门禁（逐条给出结论）"]
    for gate in gates:
        lines.append(f"- {gate.id}: {gate.describe()}")
    lines.append("")
    lines.append("必须额外输出 gate_claims，格式为 {gate_id: {status, quote, source}}。")
    lines.append("status 取 pass / fail / needs_manual_check。quote 必须是当前商品标题或描述里的原文片段。")
    lines.append("source 取 text（商品文本）/ image（图片）/ seller（卖家信息）。")
    lines.append("搜索关键词和商品链接里出现的关键词不能作为证据。")
    return "\n".join(lines) + "\n"
