"""
硬性门禁判定与三态决策。

code 门禁只认当前商品文本里的事实。llm 门禁的引用如果不在商品文本里，不能判 pass。
决策三态：reject（否决）、needs_confirm（需要跟卖家确认）、recommend（推荐）。
"""
from __future__ import annotations

import re
from typing import Any

from src.domain.models.gate import Gate, GateClaim, GateResult
from src.services.spec_facts import DEFAULT_NUMBER_PATTERN, extract_number_values, group_matches

_PASS_STATUSES = {"pass", "ok", "通过"}
_FAIL_STATUSES = {"fail", "reject", "否决"}
_TITLE_STAGE_KINDS = {"term", "capacity", "number", "shipping"}


def evaluate_code_gates(facts: dict[str, Any], gates: list[Gate]) -> list[GateResult]:
    return [evaluate_code_gate(gate, facts) for gate in gates if gate.source == "code"]


def evaluate_title_stage(facts: dict[str, Any], gates: list[Gate]) -> list[GateResult]:
    """标题初筛。只有标题本身和硬性要求矛盾时才否决，标题读不出的事实留给精筛阶段。"""
    results: list[GateResult] = []
    for gate in gates:
        if gate.source != "code" or not gate.hard or gate.kind not in _TITLE_STAGE_KINDS:
            continue
        result = evaluate_code_gate(gate, facts)
        if result.status == "fail":
            results.append(result)
    return results


def evaluate_code_gate(gate: Gate, facts: dict[str, Any]) -> GateResult:
    if gate.kind == "term":
        return _evaluate_term(gate, facts)
    if gate.kind == "capacity":
        return _evaluate_capacity(gate, facts)
    if gate.kind == "number":
        return _evaluate_number(gate, facts)
    if gate.kind == "credit":
        return _evaluate_credit(gate, facts)
    if gate.kind == "price_basis":
        return _evaluate_price_basis(gate, facts)
    if gate.kind == "shipping":
        return _evaluate_shipping(gate, facts)
    return _result(gate, "needs_confirm", detail=f"未知门禁类型 {gate.kind}")


def verify_llm_claims(
    gates: list[Gate],
    facts: dict[str, Any],
    claims: dict[str, Any],
) -> list[GateResult]:
    results: list[GateResult] = []
    for gate in gates:
        if gate.source != "llm":
            continue
        claim = GateClaim(**claims[gate.id]) if isinstance(claims, dict) and claims.get(gate.id) else None
        if claim is None or not claim.status:
            results.append(_result(gate, "needs_confirm", detail="模型没有给出这条门禁的结论"))
            continue
        status = claim.status.strip().lower()
        quote = claim.quote.strip().lower()
        if status in _FAIL_STATUSES:
            results.append(_result(gate, "fail", evidence=claim.quote, detail="模型判定不通过"))
        elif status in _PASS_STATUSES and claim.source == "text":
            if quote and quote in facts["item_text"]:
                results.append(_result(gate, "pass", evidence=claim.quote, detail="引用已核验"))
            else:
                results.append(_result(gate, "needs_confirm", evidence=claim.quote, detail="引用不属于当前商品文本，无法核验"))
        elif status in _PASS_STATUSES:
            results.append(_result(gate, "pass", evidence=claim.quote, detail="引用来自图片或卖家信息，无法机器核验"))
        else:
            results.append(_result(gate, "needs_confirm", evidence=claim.quote, detail=f"模型结论为 {claim.status}"))
    return results


def build_decision(
    gates: list[Gate],
    results: list[GateResult],
    analysis: dict[str, Any],
) -> dict[str, Any]:
    hard_fail = [item for item in results if item.status == "fail" and item.hard]
    pending = [item for item in results if item.status == "needs_confirm"]
    soft_fail = [item for item in results if item.status == "fail" and not item.hard]

    if hard_fail:
        decision = "reject"
    elif pending or soft_fail:
        decision = "needs_confirm"
    elif analysis.get("is_recommended"):
        decision = "recommend"
    else:
        decision = "reject"

    payload = dict(analysis)
    payload["decision"] = decision
    payload["open_questions"] = [item.label for item in pending + soft_fail]
    if gates:
        payload["is_recommended"] = decision == "recommend"
        if pending or soft_fail:
            payload["reason"] = _build_confirm_reason(analysis, pending + soft_fail)
    if results:
        payload["gate_results"] = [item.model_dump() for item in results]
    return payload


def _build_confirm_reason(analysis: dict[str, Any], pending: list[GateResult]) -> str:
    questions = "；".join(f"{item.label}（{item.detail}）" for item in pending)
    original = str(analysis.get("reason") or "").strip()
    if original:
        return f"待确认：{questions}。模型原结论：{original}"
    return f"待确认：{questions}"


def _evaluate_term(gate: Gate, facts: dict[str, Any]) -> GateResult:
    haystack = facts["fields"].get(gate.params.get("field", ""), facts["item_text"])
    for word in gate.forbidden:
        if word in haystack:
            return _result(gate, "fail", evidence=_snippet(haystack, word), detail=f"出现禁止项 {word}")
    for pattern in gate.patterns:
        if pattern in haystack:
            return _result(gate, "pass", evidence=_snippet(haystack, pattern), detail=f"命中 {pattern}")
    if not gate.patterns or gate.params.get("pass_when_absent"):
        return _result(gate, "pass", detail="未出现禁止项")
    return _result(gate, "needs_confirm", detail="文本里没有 " + "/".join(gate.patterns))


def _evaluate_shipping(gate: Gate, facts: dict[str, Any]) -> GateResult:
    """只看邮寄维度。提到自提不算冲突，明确排除邮寄才算。"""
    dimension = facts["fields"].get("shipping", "")
    excluded = [word for word in gate.forbidden if word in dimension]
    signals = [word for word in gate.patterns if word in dimension]
    if excluded and signals:
        return _result(
            gate,
            "needs_confirm",
            evidence=f"{excluded[0]} / {signals[0]}",
            detail=f"文本写 {excluded[0]}，与邮寄信息 {signals[0]} 矛盾",
        )
    if excluded:
        return _result(gate, "fail", evidence=_snippet(dimension, excluded[0]), detail=f"明确排除邮寄：{excluded[0]}")
    if signals:
        return _result(gate, "pass", evidence=_snippet(dimension, signals[0]), detail=f"支持邮寄（{signals[0]}）")
    if gate.params.get("pass_when_absent"):
        return _result(gate, "pass", detail="没有说明邮寄方式，按不限邮寄处理")
    return _result(gate, "needs_confirm", detail="没有说明邮寄方式")


def _evaluate_capacity(gate: Gate, facts: dict[str, Any]) -> GateResult:
    required = gate.params
    groups = list(facts["capacities"])
    if facts.get("model_code_kit"):
        groups.append(facts["model_code_kit"])
    offer = facts.get("offer_quantity") or {}
    required_quantity = int(required.get("quantity", 0) or 0)
    if offer.get("quantity") is not None and required_quantity and offer["quantity"] != required_quantity:
        return _result(
            gate,
            "fail",
            evidence=offer["evidence"],
            detail=f"卖家实际出售 {offer['quantity']} 份，与要求的 {required_quantity} 份不符",
        )
    if not groups:
        return _result(gate, "needs_confirm", detail="文本里没有容量信息")

    matched = [group for group in groups if _group_matches(group, required)]
    conflicts = [group for group in groups if not _group_matches(group, required)]

    if conflicts and not matched:
        evidence = conflicts[0]["evidence"]
        return _result(gate, "fail", evidence=evidence, detail=f"实际规格 {evidence} 不符合要求 {required}")
    if conflicts and matched:
        return _result(
            gate,
            "needs_confirm",
            evidence=matched[0]["evidence"] + " / " + conflicts[0]["evidence"],
            detail="同一段文本出现多个规格，标价对应哪一档无法确定",
        )
    return _result(gate, "pass", evidence=matched[0]["evidence"], detail="规格符合要求")


def _evaluate_number(gate: Gate, facts: dict[str, Any]) -> GateResult:
    pattern = re.compile(gate.value_pattern or DEFAULT_NUMBER_PATTERN.pattern, re.IGNORECASE)
    anchors = [anchor.lower() for anchor in gate.anchors]
    values = extract_number_values(pattern, facts["item_text"], anchors)
    if not values:
        # 数字被空格断开时（"64 00MHz"）再去掉空格的文本里读一次。
        values = extract_number_values(pattern, facts["dense_item_text"], anchors)
    allowed = {int(value) for value in gate.params.get("allowed", [])}
    if not values:
        return _result(gate, "needs_confirm", detail="文本里没有该数值")
    conflicts = [item for item in values if item["value"] not in allowed]
    if conflicts:
        return _result(
            gate,
            "fail",
            evidence=conflicts[0]["evidence"],
            detail=f"实际为 {conflicts[0]['value']}，不在允许值 {sorted(allowed)}",
        )
    matched = [item for item in values if item["value"] in allowed]
    return _result(gate, "pass", evidence=matched[0]["evidence"], detail="数值符合要求")


def _evaluate_credit(gate: Gate, facts: dict[str, Any]) -> GateResult:
    rank = facts["seller_credit_rank"]
    evidence = facts["fields"].get("seller_credit", "")
    if rank is None:
        return _result(gate, "needs_confirm", evidence=evidence, detail="读不到卖家信用等级")
    min_rank = int(gate.params.get("min_rank", 1))
    if rank < min_rank:
        return _result(gate, "fail", evidence=evidence, detail=f"信用等级低于要求 {min_rank}")
    return _result(gate, "pass", evidence=evidence, detail="信用等级符合要求")


def _evaluate_price_basis(gate: Gate, facts: dict[str, Any]) -> GateResult:
    params = gate.params
    displayed = facts["displayed_price"]
    if displayed is None:
        return _result(gate, "needs_confirm", detail="无法解析标价")

    resolution = facts["price_resolution"]
    if resolution["basis"] == "unknown":
        return _result(gate, "needs_confirm", detail="文本里没有规格，无法判断标价对应哪一份")
    if resolution["basis"] == "ambiguous_offer":
        return _result(
            gate,
            "needs_confirm",
            evidence=resolution["evidence"],
            detail="卖家说两种都能出，标价对应哪一份无法确定",
        )
    if resolution["basis"] == "quantity_mismatch":
        return _result(
            gate,
            "fail",
            evidence=resolution["evidence"],
            detail="卖家实际出售的份数不是目标规格，标价不能算成目标规格价格",
        )
    if resolution["basis"] == "spec_mismatch":
        return _result(
            gate,
            "fail",
            evidence=resolution["evidence"],
            detail=f"文本里的规格 {resolution['evidence']} 不是目标规格，标价无法换算成目标规格价格",
        )

    if params.get("mode") == "baseline_compare":
        baseline = facts.get("price_baseline") or {}
        target = int(params.get("target_capacity", 0))
        evidence = f"标价 {displayed}"
        words = facts["price_basis_words"]
        if resolution["basis"] == "explicit_kit":
            return _result(
                gate,
                "pass",
                evidence=resolution["evidence"],
                detail=f"文本写明了整套价 {resolution['effective_price']}",
            )
        if words["kit"]:
            return _result(gate, "pass", evidence=evidence, detail=f"文本说明按整套计价（{words['kit']}）")
        if resolution["basis"] == "unit_price":
            return _result(
                gate,
                "pass",
                evidence=resolution["evidence"],
                detail=(
                    f"文本按单条计价（{words['unit']}），"
                    f"按目标规格数量换算成 {resolution['effective_price']}"
                ),
            )
        if words["unit"]:
            return _result(gate, "fail", evidence=evidence, detail=f"文本说明按单条计价（{words['unit']}），标价不是整套价格")
        kit_bucket = baseline.get("kit", {}).get(target)
        unit_bucket = baseline.get("unit", {}).get(int(params.get("per_module", 0)))
        if not kit_bucket or not unit_bucket:
            return _result(gate, "needs_confirm", evidence=evidence, detail="整套和单条的历史基线不全，无法判断标价对应哪一份")
        kit_distance = abs(displayed - kit_bucket["median"]) / kit_bucket["median"]
        unit_distance = abs(displayed - unit_bucket["median"]) / unit_bucket["median"]
        if kit_distance <= unit_distance:
            return _result(gate, "pass", evidence=evidence, detail=f"标价按整套基线 {kit_bucket['median']}（样本 {kit_bucket['count']}）成立")
        return _result(
            gate,
            "needs_confirm",
            evidence=evidence,
            detail=f"标价更接近单条基线 {unit_bucket['median']}（样本 {unit_bucket['count']}），整套基线是 {kit_bucket['median']}（样本 {kit_bucket['count']}）",
        )

    target = int(params.get("target_capacity", 0))
    tolerance = float(params.get("tolerance", 0.02))
    variants = facts["variant_prices"]
    if not variants:
        return _result(gate, "pass", detail="文本里没有多档标价，按展示价判定")

    same_price = [item for item in variants if _same_price(item["price"], displayed, tolerance)]
    if same_price:
        capacity = same_price[0]["capacity"]
        evidence = same_price[0]["evidence"]
        if capacity == target:
            return _result(gate, "pass", evidence=evidence, detail="标价对应目标规格")
        if capacity:
            return _result(gate, "fail", evidence=evidence, detail=f"标价对应的是 {capacity}G 这一档，不是目标规格")
        return _result(gate, "needs_confirm", evidence=evidence, detail="标价所在的那一档没有标明规格")

    higher_target = [item for item in variants if item["capacity"] == target and item["price"] > displayed]
    if higher_target:
        evidence = higher_target[0]["evidence"]
        return _result(
            gate,
            "needs_confirm",
            evidence=evidence,
            detail=f"目标规格的标价是 {higher_target[0]['price']}，展示价 {displayed} 更低",
        )
    return _result(gate, "needs_confirm", detail="标价与文本里的任何一档都对不上")


def _group_matches(group: dict[str, Any], required: dict[str, Any]) -> bool:
    return group_matches(group, required)


def _same_price(price: float, displayed: float, tolerance: float) -> bool:
    return abs(price - displayed) <= max(displayed, price) * tolerance


def _snippet(text: str, needle: str) -> str:
    position = text.find(needle)
    if position < 0:
        return needle
    start = max(0, position - 40)
    return text[start : position + len(needle) + 40]


def _result(gate: Gate, status: str, evidence: str = "", detail: str = "") -> GateResult:
    return GateResult(
        gate_id=gate.id,
        label=gate.label,
        status=status,
        hard=gate.hard,
        evidence=evidence,
        detail=detail,
    )
