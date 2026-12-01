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
# 标题里乘号常写成 *，例如 "32G*2套装"。
_CAPACITY_PAIR = re.compile(r"(?<!\d)(\d+)\s*(?:gb|g)\s*[x×*]\s*(\d+)(?!\d)", re.IGNORECASE)
_CAPACITY_PAIR_REVERSED = re.compile(r"(?<!\d)(\d+)\s*[x×*]\s*(\d+)\s*(?:gb|g)(?![a-z0-9])", re.IGNORECASE)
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

# 标题里的条数经常不带单位（"16x2"、"32*2"），只在内存语境里才当成容量对。
_BARE_CAPACITY_PAIR = re.compile(r"(?<!\d)(\d{1,3})\s*[x×*]\s*(\d{1,3})(?!\d)", re.IGNORECASE)
_MEMORY_ANCHORS = ("ddr", "内存", "ram", "颗粒")

_UNIT_PRICE_WORDS = ("单条", "单根", "每条", "每根", "一支", "一个价格")
_KIT_PRICE_WORDS = ("套条", "套装", "两条", "两根", "2条", "2根", "标价是两根", "标价为两根")
_KIT_MODULE_COUNT = re.compile(r"(?:k|x)(\d)(?!\d)", re.IGNORECASE)
_KIT_TOTAL_SUFFIX = re.compile(r"-(\d+)(?!\d)")

# “单条”“单根”有时是在说单条容量或单根不出，不能当成标价口径。
_PRICE_CONTEXT_MARKERS = ("价", "价格", "元", "￥")
_NOT_PRICE_CONTEXT = re.compile(r"^\s*(?:容量|规格|编号|颗粒|不[出卖拆]|单卖)", re.IGNORECASE)

# 邮寄维度单独抽出来：平台的包邮标签和文本里的自提说法是两个来源。
# 卖家写“本地自提”通常只是补一个可选的自提方式，不等于不接受邮寄，
# 只有明确排除邮寄的说法才构成冲突。
_SHIPPING_TERMS = ("包邮", "邮寄", "快递", "顺丰", "到付", "自提", "面交", "当面", "同城", "发货", "配送", "运费")
_SHIPPING_SEGMENT_SPLIT = re.compile(r"[，,。；;！!？?、\n]")
_PRICE_AFTER_WORD = re.compile(r"^\s*(\d{2,6})(?!\d)")

# 卖家写整套价时通常紧跟数量词或“套条/套装”，例如“标价为32g单根，两根6588”。
_KIT_PRICE_NUMBER = re.compile(
    r"(?:(?:[2-9]|两|俩|二)\s*(?:条|根|支|张)|(?:套条|套装|整套|一套|全套))\s*(?:价|价格)?\s*[:：]?\s*(\d{2,6})(?!\d)",
    re.IGNORECASE,
)
_CHINESE_QUANTITIES = {"两": 2, "俩": 2, "二": 2}

# 卖家实际出售几份和标价按什么口径读是两件事。“只出一条”“一根单出”是单条出售，
# “单根不出”“两条一起出”是整套出售，只有可选项（“也可单出一条”）不能当成实际出售份数。
_OFFER_SINGLE_MARKERS = (
    re.compile(r"(?<![不无没])(?:单|一|1)\s*(?:条|根|支)\s*(?:单|可)?\s*(?:出|卖|发|拍)"),
    re.compile(r"(?:只|仅|就)\s*(?:出|卖|发|拍)\s*(?:一|1|单)\s*(?:条|根|支)"),
    re.compile(r"(?<![不无没])(?:出|卖|发|拍)\s*(?:一|1)\s*(?:条|根|支)"),
    re.compile(r"(?<![不无没])(?:单出|单卖|单条出|单根出)"),
)
_OFFER_KIT_MARKERS = (
    re.compile(r"(?:单|一|1)\s*(?:条|根|支)\s*(?:不[出卖发拆拍]|不出|不卖)"),
    re.compile(r"(?:不|只|仅)\s*(?:拆|单)\s*(?:卖|出)"),
    re.compile(r"(?:两|二|[2-9])\s*(?:条|根|支)\s*(?:一起|一套|同出|打包|都出|一起拍|可卖)"),
    re.compile(r"(?:套装|套条|整套|一套|全套)\s*(?:都|一起)?\s*(?:出|卖|拍)"),
)
# 带“可”的那一边是备选说法，不能当成当前商品的出售份数。
_OPTIONAL_OFFER = re.compile(r"(?:也可|或者|或|按需)?\s*可")
_OFFER_COUNT = re.compile(r"(?:两|俩|二|三|[2-9])")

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


def extract_shipping_dimension(record: dict[str, Any]) -> str:
    """把邮寄与自提相关的表述单独读出来，包含平台标签里的包邮。"""
    item = record.get("商品信息", {}) or {}
    parts: list[str] = []
    for tag in item.get("商品标签") or []:
        text = normalize_text(str(tag))
        if any(term in text for term in _SHIPPING_TERMS):
            parts.append(text)
    for segment in _SHIPPING_SEGMENT_SPLIT.split(build_item_text(record)):
        text = normalize_text(segment)
        if any(term in text for term in _SHIPPING_TERMS):
            parts.append(text)
    return " ".join(parts)


def build_title_facts(
    record: dict[str, Any],
    price_baseline: Optional[dict[int, dict[str, Any]]] = None,
    target_spec: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """标题初筛只看标题，描述、卖家画像和图片要到精筛阶段才读得到。"""
    item = record.get("商品信息", {}) or {}
    return build_facts(
        {
            "商品信息": {
                "商品标题": item.get("商品标题") or "",
                "当前售价": item.get("当前售价"),
                "商品标签": item.get("商品标签") or [],
            }
        },
        price_baseline,
        target_spec,
    )


def build_facts(
    record: dict[str, Any],
    price_baseline: Optional[dict[int, dict[str, Any]]] = None,
    target_spec: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    item = record.get("商品信息", {}) or {}
    seller = record.get("卖家信息", {}) or {}
    item_text = build_item_text(record)
    dense_text = _SPACED_NUMBER.sub("", item_text)
    credit_text = str(seller.get("卖家信用等级") or "")
    capacities = _extract_capacities(item_text)
    model_code_kit = _extract_model_code_kit(item_text)
    variant_prices = _extract_variant_prices(item_text)
    spec_numbers = {
        value
        for group in capacities
        for value in (group["total"], group["per_module"], group["quantity"])
        if value is not None
    }

    facts = {
        "item_text": item_text,
        "dense_item_text": dense_text,
        "displayed_price": parse_price(item.get("当前售价")),
        "capacities": capacities,
        "model_code_kit": model_code_kit,
        "variant_prices": variant_prices,
        "offer_quantity": detect_offer_quantity(
            item_text,
            next((group["quantity"] for group in capacities if group.get("quantity") is not None), None),
            (target_spec or {}).get("quantity"),
        ),
        "price_basis_words": {
            "unit": _unit_price_word(item_text, spec_numbers),
            "kit": _first_match(item_text, _KIT_PRICE_WORDS),
        },
        "price_baseline": price_baseline or {},
        "target_spec": target_spec or {},
        "fields": {
            "region": normalize_text(str(item.get("发货地区") or "")),
            "seller_credit": normalize_text(credit_text),
            "shipping": extract_shipping_dimension(record),
        },
        "seller_credit_rank": _credit_rank(credit_text),
        "spec_numbers": spec_numbers,
    }
    facts["price_resolution"] = resolve_price(facts)
    return facts


def resolve_price(facts: dict[str, Any]) -> dict[str, Any]:
    """把标价换算成目标规格对应的价格，并说明这个价格是按什么口径读出来的。

    标价可能是单条价，也可能在描述里另写明整套价。历史价格要记换算后的价格，
    否则单条标价会被当成整套规格的历史最低价。
    """
    displayed = facts["displayed_price"]
    spec = facts["target_spec"]
    if displayed is None:
        return {"effective_price": None, "basis": "unknown", "evidence": ""}
    if not spec:
        return {"effective_price": displayed, "basis": "not_applicable", "evidence": ""}

    groups = list(facts["capacities"])
    if facts.get("model_code_kit"):
        groups.append(facts["model_code_kit"])
    quantity = int(spec.get("quantity", 1) or 1)
    offer = facts.get("offer_quantity") or {}
    # 两份都能出时，这个标价对应哪一份说不清，不能当成目标规格的价格样本。
    if offer.get("mode") == "ambiguous":
        return {"effective_price": None, "basis": "ambiguous_offer", "evidence": offer["evidence"]}
    # 卖家实际只卖单条时，这个标价不能算成目标规格的整套价格。
    if offer.get("quantity") is not None and offer["quantity"] != quantity:
        return {"effective_price": None, "basis": "quantity_mismatch", "evidence": offer["evidence"]}
    matched = [group for group in groups if group_matches(group, spec)]
    if not matched:
        if not groups:
            return {"effective_price": None, "basis": "unknown", "evidence": ""}
        return {
            "effective_price": None,
            "basis": "spec_mismatch",
            "evidence": groups[0]["evidence"],
        }

    explicit_kit = _explicit_kit_price(facts, quantity)
    if explicit_kit:
        return {
            "effective_price": explicit_kit["price"],
            "basis": "explicit_kit",
            "evidence": explicit_kit["evidence"],
        }
    target_total = int(spec.get("total", 0) or 0)
    variant = next((item for item in facts["variant_prices"] if item["capacity"] == target_total), None)
    if variant:
        return {"effective_price": variant["price"], "basis": "variant_price", "evidence": variant["evidence"]}
    unit_word = facts["price_basis_words"]["unit"]
    # 只有卖家确实按整组报价、标价却写在单条口径上时才需要乘数量换算。
    if unit_word and matched[0].get("quantity") == quantity:
        return {
            "effective_price": round(displayed * max(1, quantity), 2),
            "basis": "unit_price",
            "evidence": unit_word,
        }
    return {"effective_price": displayed, "basis": "assumed", "evidence": ""}


def _explicit_kit_price(facts: dict[str, Any], target_quantity: int) -> Optional[dict[str, Any]]:
    """找文本里写明的整套价：数量要对得上，数字不能是频率或容量这类规格值。"""
    displayed = facts["displayed_price"]
    for match in _KIT_PRICE_NUMBER.finditer(facts["item_text"]):
        value = int(match.group(1))
        # 数量词只认价格数字之前的部分，否则 6588 里的 6 会被当成数量。
        phrase = match.group(0)[: match.start(1) - match.start(0)]
        quantity_token = re.search(r"(?:[2-9]|两|俩|二)", phrase)
        if quantity_token:
            token = quantity_token.group(0)
            quantity = _CHINESE_QUANTITIES[token] if token in _CHINESE_QUANTITIES else int(token)
            if quantity != target_quantity:
                continue
        suffix = facts["item_text"][match.end() : match.end() + _PRICE_GUARD_WINDOW]
        if _SPEC_SUFFIX.match(suffix) or value in facts["spec_numbers"]:
            continue
        # 整套价不可能比卖家自己写明的单条标价还低。
        if displayed is not None and value < displayed:
            continue
        return {"price": float(value), "evidence": match.group(0)}
    return None


def group_matches(group: dict[str, Any], required: dict[str, Any]) -> bool:
    for key, value in required.items():
        if key == "mode" or group.get(key) is None:
            continue
        if group.get(key) != int(value):
            return False
    return True


def detect_offer_quantity(
    item_text: str,
    group_quantity: Optional[int],
    target_quantity: Optional[int],
) -> dict[str, Any]:
    """卖家实际出售几份。明确说法优先，带“可”的那一边只是备选说法。"""
    single = _offer_matches(item_text, _OFFER_SINGLE_MARKERS)
    kit = _offer_matches(item_text, _OFFER_KIT_MARKERS)
    single_said = [match for match, optional in single if not optional]
    kit_said = [match for match, optional in kit if not optional]

    if single_said and kit_said:
        return {
            "quantity": None,
            "mode": "ambiguous",
            "evidence": single_said[0].group(0) + " / " + kit_said[0].group(0),
        }
    if single_said:
        return {"quantity": 1, "mode": "single", "evidence": single_said[0].group(0)}
    if kit_said:
        return {
            "quantity": _kit_quantity(kit_said[0].group(0), group_quantity, target_quantity),
            "mode": "kit",
            "evidence": kit_said[0].group(0),
        }
    if single or kit:
        return {"quantity": None, "mode": "ambiguous", "evidence": (single or kit)[0][0].group(0)}
    return {"quantity": None, "mode": "unknown", "evidence": ""}


def _offer_matches(item_text: str, patterns: Sequence[re.Pattern[str]]) -> list[tuple[re.Match[str], bool]]:
    matches: list[tuple[re.Match[str], bool]] = []
    for pattern in patterns:
        for match in pattern.finditer(item_text):
            prefix = item_text[max(0, match.start() - 8) : match.start()]
            optional = bool(_OPTIONAL_OFFER.search(prefix) or _OPTIONAL_OFFER.search(match.group(0)))
            matches.append((match, optional))
    return matches


def _kit_quantity(
    phrase: str,
    group_quantity: Optional[int],
    target_quantity: Optional[int],
) -> Optional[int]:
    token = _OFFER_COUNT.search(phrase)
    if token:
        value = token.group(0)
        if value.isdigit():
            return int(value)
        return _CHINESE_QUANTITIES.get(value)
    return group_quantity or target_quantity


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

    for match in _BARE_CAPACITY_PAIR.finditer(item_text):
        if any(start <= match.start() < end for start, end in pair_spans):
            continue
        per_module = int(match.group(1))
        quantity = int(match.group(2))
        total = per_module * quantity
        if per_module not in PLAUSIBLE_CAPACITY_VALUES or total not in PLAUSIBLE_CAPACITY_VALUES:
            continue
        if not any(anchor in item_text for anchor in _MEMORY_ANCHORS):
            continue
        pair_spans.append(match.span())
        add(total, per_module, quantity, match.group(0))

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


def _unit_price_word(text: str, spec_numbers: set[int]) -> str:
    """只有出现在价格上下文里的单条/单根才算标价口径。"""
    for word in _UNIT_PRICE_WORDS:
        position = text.find(word)
        while position >= 0:
            window = text[max(0, position - 8) : position + len(word) + 10]
            after = text[position + len(word) : position + len(word) + 10]
            if any(marker in window for marker in _PRICE_CONTEXT_MARKERS):
                return word
            digits = _PRICE_AFTER_WORD.match(after)
            if digits and int(digits.group(1)) not in spec_numbers:
                return word
            if not _NOT_PRICE_CONTEXT.match(after):
                return word
            position = text.find(word, position + 1)
    return ""


def _credit_rank(credit_text: str) -> Optional[int]:
    for label, rank in CREDIT_RANKS.items():
        if label in credit_text:
            return rank
    return None
