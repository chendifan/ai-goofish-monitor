"""
商品规格事实抽取。

只看当前商品的标题和描述，不读取卖家其它在售商品和评价内容，
这样别处的 4090D 或 16G 不会串到当前商品的判定上。
"""
from __future__ import annotations

import re
from typing import Any, Optional, Sequence

from src.keyword_rule_engine import normalize_text

# 汉字属于 Python 的 \w，所以数字结尾不能用 \b，否则 "48G双宽涡轮"、
# "内存条32G"、"6400c32海力士" 这类标题里的规格会匹配不到。
_CAPACITY_PAIR = re.compile(r"(?<!\d)(\d+)\s*(?:gb|g)\s*[x×]\s*(\d+)(?!\d)", re.IGNORECASE)
_CAPACITY_PAIR_REVERSED = re.compile(r"(?<!\d)(\d+)\s*[x×]\s*(\d+)\s*(?:gb|g)(?![a-z0-9])", re.IGNORECASE)
_SINGLE_CAPACITY = re.compile(r"(?<!\d)(\d+)\s*(?:gb|g)(?![a-z0-9])", re.IGNORECASE)
DEFAULT_NUMBER_PATTERN = re.compile(r"(?<![a-z0-9])(\d{4,5})(?!\d)", re.IGNORECASE)
_COMPARISON_JOIN = re.compile(r"[→~]\s*\d", re.IGNORECASE)
_DATE_FOLLOW = re.compile(r"^[年月日]", re.IGNORECASE)
# 数字紧跟时序、容量、数量或频率单位时，说明它写在规格位置上。
_SPEC_SUFFIX = re.compile(
    r"^\s*(?:c\d{2,3}|[x×]\d+|\d{2,3}\s*(?:gb|g)|mhz|mt/s)", re.IGNORECASE
)
_SPEC_PREFIX = re.compile(r"(?:f\d-|ddr\d?)$", re.IGNORECASE)
# 数字之间被空格断开的写法（"64 00MHz"）只在后面带单位时合并，
# 否则 "6400 32G" 会被连成 "640032"，"6400C32 32G×2" 里的时序也会被连错。
_SPACED_NUMBER = re.compile(r"(?<=\d{2})\s+(?=\d{2}(?:mhz|mt/s))", re.IGNORECASE)
_VARIANT_SEGMENT = re.compile(r"价格\s*[:：]\s*(.{0,60}?)(?=价格|$)")
_MODEL_CODE = re.compile(r"(?<![a-z0-9])[a-z]*[0-9]+[a-z0-9]*(?![a-z0-9])", re.IGNORECASE)

_UNIT_PRICE_WORDS = ("单条", "单根", "每条", "每根", "一支", "一个价格")
_KIT_PRICE_WORDS = ("套条", "套装", "两条", "两根", "2条", "2根", "标价是两根", "标价为两根")
_KIT_MODULE_COUNT = re.compile(r"(?:k|x)(\d)(?!\d)", re.IGNORECASE)
_KIT_TOTAL_SUFFIX = re.compile(r"-(\d+)(?!\d)")

CREDIT_RANKS = {"极好": 2, "良好": 1, "一般": 0, "较差": -1}
PLAUSIBLE_CAPACITY_VALUES = {8, 12, 16, 24, 32, 48, 64, 96, 128, 192}
_PRICE_GUARD_WINDOW = 6
_ANCHOR_WINDOW = 10


def parse_price(value: Any) -> Optional[float]:
    text = str(value or "").replace("¥", "").strip()
    if not text:
        return None
    if "万" in text:
        try:
            return float(text.replace("万", "")) * 10000
        except ValueError:
            return None
    try:
        return float(text)
    except ValueError:
        return None


def build_item_text(record: dict[str, Any]) -> str:
    item = record.get("商品信息", {}) or {}
    parts = [str(item.get("商品标题") or ""), str(item.get("商品描述") or "")]
    return normalize_text(" ".join(part for part in parts if part))


def build_facts(
    record: dict[str, Any], price_baseline: Optional[dict[int, dict[str, Any]]] = None
) -> dict[str, Any]:
    item = record.get("商品信息", {}) or {}
    seller = record.get("卖家信息", {}) or {}
    item_text = build_item_text(record)
    dense_text = _SPACED_NUMBER.sub("", item_text)
    credit_text = str(seller.get("卖家信用等级") or "")

    return {
        "item_text": item_text,
        "dense_item_text": dense_text,
        "displayed_price": parse_price(item.get("当前售价")),
        "capacities": _extract_capacities(item_text),
        "model_code_kit": _extract_model_code_kit(item_text),
        "variant_prices": _extract_variant_prices(item_text),
        "price_basis_words": {
            "unit": _first_match(item_text, _UNIT_PRICE_WORDS),
            "kit": _first_match(item_text, _KIT_PRICE_WORDS),
        },
        "price_baseline": price_baseline or {},
        "fields": {
            "region": normalize_text(str(item.get("发货地区") or "")),
            "seller_credit": normalize_text(credit_text),
        },
        "seller_credit_rank": _credit_rank(credit_text),
    }


def _extract_capacities(item_text: str) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    seen: set[tuple[int, Optional[int], Optional[int]]] = set()
    pair_spans = [match.span() for match in _CAPACITY_PAIR.finditer(item_text)]
    pair_spans += [match.span() for match in _CAPACITY_PAIR_REVERSED.finditer(item_text)]

    def add(total: int, per_module: Optional[int], quantity: Optional[int], evidence: str) -> None:
        key = (total, per_module, quantity)
        if key in seen:
            return
        seen.add(key)
        groups.append({"total": total, "per_module": per_module, "quantity": quantity, "evidence": evidence})

    for match in _CAPACITY_PAIR.finditer(item_text):
        per_module = int(match.group(1))
        quantity = int(match.group(2))
        add(per_module * quantity, per_module, quantity, match.group(0))

    for match in _CAPACITY_PAIR_REVERSED.finditer(item_text):
        quantity = int(match.group(1))
        per_module = int(match.group(2))
        add(per_module * quantity, per_module, quantity, match.group(0))

    for match in _SINGLE_CAPACITY.finditer(item_text):
        if any(start <= match.start() < end for start, end in pair_spans):
            continue
        value = int(match.group(1))
        if value in PLAUSIBLE_CAPACITY_VALUES:
            add(value, None, None, match.group(0))

    return groups


def extract_number_values(
    pattern: re.Pattern[str], text: str, anchors: Sequence[str] = ()
) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    seen: set[int] = set()
    for match in pattern.finditer(text):
        value = int(match.group(1))
        prefix = text[max(0, match.start() - _PRICE_GUARD_WINDOW) : match.start()]
        suffix = text[match.end() : match.end() + _PRICE_GUARD_WINDOW]
        if "价" in prefix or "元" in suffix:
            continue
        # 两个数字连在一起（"4800→5600"）是在说差别，不是这条商品的规格。
        if _COMPARISON_JOIN.search(prefix) or _COMPARISON_JOIN.search(suffix):
            continue
        # 紧跟年月的数字是日期，不是规格。
        if _DATE_FOLLOW.match(suffix):
            continue
        window = text[max(0, match.start() - _ANCHOR_WINDOW) : match.end() + _ANCHOR_WINDOW]
        if anchors and not _is_spec_position(prefix, suffix, window, anchors):
            continue
        if value in seen:
            continue
        seen.add(value)
        values.append({"value": value, "evidence": match.group(0)})
    return values


def _is_spec_position(prefix: str, suffix: str, window: str, anchors: Sequence[str]) -> bool:
    """数字要么写在规格位置上，要么在上下文里紧邻门禁声明的锚点词。"""
    return bool(
        _SPEC_SUFFIX.match(suffix)
        or _SPEC_PREFIX.search(prefix)
        or any(anchor in window for anchor in anchors)
    )


def _extract_model_code_kit(item_text: str) -> Optional[dict[str, Any]]:
    for token in _MODEL_CODE.finditer(item_text):
        code = token.group(0)
        total_match = _KIT_TOTAL_SUFFIX.search(code)
        quantity_match = _KIT_MODULE_COUNT.search(code)
        if not total_match or not quantity_match:
            continue
        total = int(total_match.group(1))
        quantity = int(quantity_match.group(1))
        if quantity < 1 or total % quantity:
            continue
        return {
            "total": total,
            "per_module": total // quantity,
            "quantity": quantity,
            "evidence": code,
        }
    return None


def _extract_variant_prices(item_text: str) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []
    for match in _VARIANT_SEGMENT.finditer(item_text):
        segment = match.group(1)
        capacity = None
        prices: list[int] = []
        for token in re.finditer(r"(\d{2,6})\s*(?:gb|g)?", segment):
            value = int(token.group(1))
            if token.group(0).lower().endswith("g"):
                capacity = value
            elif len(token.group(1)) >= 3:
                prices.append(value)
        if capacity is None or not prices:
            continue
        variants.append({"capacity": capacity, "price": float(max(prices)), "evidence": match.group(0)})
    return variants


def _first_match(text: str, words: tuple[str, ...]) -> str:
    for word in words:
        if word in text:
            return word
    return ""


def _credit_rank(credit_text: str) -> Optional[int]:
    for label, rank in CREDIT_RANKS.items():
        if label in credit_text:
            return rank
    return None
