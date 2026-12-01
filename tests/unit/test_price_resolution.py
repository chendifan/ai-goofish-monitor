import json
from pathlib import Path

from src.services.gate_engine import evaluate_code_gates
from src.services.gate_loader import load_gates, target_spec_from_gates
from src.services.price_history_service import (
    build_price_history_insights,
    load_price_snapshots,
    record_market_snapshots,
    update_price_snapshot_resolution,
)
from src.services.spec_facts import build_facts


TARGET_SPEC = {"total": 64, "per_module": 32, "quantity": 2}


def _record(title: str, price: str, description: str = "") -> dict:
    return {"商品信息": {"商品标题": title, "商品描述": description, "当前售价": price}}


def test_explicit_kit_price_in_description_beats_single_stick_display():
    """写明单条标价时，描述里的整套价才是目标规格的真实价格。"""
    facts = build_facts(
        _record(
            "几乎全新阿斯加特女武神II代 DDR5 6400 CL32 64G（32G×2）海力士A-die",
            "3333",
            "京东自营购入，支持连号套装。标价为32g单根，两根6588",
        ),
        target_spec=TARGET_SPEC,
    )
    resolution = facts["price_resolution"]
    assert resolution["basis"] == "explicit_kit"
    assert resolution["effective_price"] == 6588.0
    assert "6588" in resolution["evidence"]


def test_unit_price_scales_by_target_quantity():
    facts = build_facts(
        _record("芝奇 ddr5 6400 64g（32g×2）套条 海力士 c32", "3000", "单条价"),
        target_spec=TARGET_SPEC,
    )
    resolution = facts["price_resolution"]
    assert resolution["basis"] == "unit_price"
    assert resolution["effective_price"] == 6000.0


def test_single_module_listing_is_not_a_target_spec_price():
    """只有一条 32G 的商品不能当成 64G 的历史价格样本。"""
    facts = build_facts(_record("芝奇 ddr5 6400 32g 单条 海力士 c32", "3000"), target_spec=TARGET_SPEC)
    assert facts["price_resolution"]["basis"] == "spec_mismatch"
    assert facts["price_resolution"]["effective_price"] is None


def test_unit_word_outside_a_price_context_is_not_a_price_basis():
    """单条容量和单根不出都不是标价口径，不能乘数量换算。"""
    capacity = build_facts(
        _record("阿斯加特 ddr5 6000 cl30 两条", "5150", "单条容量32GB，一共64g容量"),
        target_spec=TARGET_SPEC,
    )
    assert capacity["price_basis_words"]["unit"] == ""
    assert capacity["price_resolution"]["effective_price"] == 5150.0

    refuse = build_facts(
        _record("芝奇幻锋戟 ddr5 6000 32g×2 共64g", "5600", "单根不出，最好是本地来谈"),
        target_spec=TARGET_SPEC,
    )
    assert refuse["price_basis_words"]["unit"] == ""
    assert refuse["price_resolution"]["effective_price"] == 5600.0


def test_unit_price_in_price_context_scales_by_target_quantity():
    facts = build_facts(_record("芝奇 ddr5 6400 32g×2 套条 c32", "3400", "单条价"), target_spec=TARGET_SPEC)
    assert facts["price_resolution"]["basis"] == "unit_price"
    assert facts["price_resolution"]["effective_price"] == 6800.0


def test_spec_number_after_kit_word_is_not_read_as_a_price():
    """“套条 6400 c32” 里的 6400 是频率，不是标价。"""
    facts = build_facts(_record("金百达白刃 ddr5 6400 32g×2 套条 海力士 c32", "4000"), target_spec=TARGET_SPEC)
    assert facts["price_resolution"]["basis"] == "assumed"
    assert facts["price_resolution"]["effective_price"] == 4000.0


def test_price_basis_gate_accepts_resolved_effective_price():
    gates = load_gates("DDR5 6400 64G")
    facts = build_facts(
        _record(
            "阿斯加特女武神II代 DDR5 6400 CL32 64G（32G×2）海力士",
            "3333",
            "标价为32g单根，两根6588",
        ),
        target_spec=target_spec_from_gates(gates),
    )
    result = next(item for item in evaluate_code_gates(facts, gates) if item.gate_id == "price_basis")
    assert result.status == "pass"
    assert "6588" in result.detail


def test_snapshot_records_effective_price_after_description(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    item = {
        "商品ID": "1094842795528",
        "商品标题": "阿斯加特女武神II代 DDR5 6400 CL32 64G（32G×2）",
        "当前售价": "3333",
        "商品链接": "https://www.goofish.com/item?id=1094842795528",
    }
    record_market_snapshots(
        keyword="DDR5 6400 64G",
        task_name="DDR5 6400 64G",
        items=[item],
        run_id="run-1",
        snapshot_time="2026-12-01T12:00:00",
        seen_item_ids=set(),
        target_spec=TARGET_SPEC,
    )
    # 列表页只有标题，读不出标价是单条还是整套，先按展示价记。
    assert load_price_snapshots("DDR5 6400 64G")[0]["effective_price"] == 3333.0

    resolution = update_price_snapshot_resolution(
        keyword="DDR5 6400 64G",
        run_id="run-1",
        item_id="1094842795528",
        record=_record(item["商品标题"], "3333", "标价为32g单根，两根6588"),
        target_spec=TARGET_SPEC,
    )
    assert resolution["effective_price"] == 6588.0

    snapshot = load_price_snapshots("DDR5 6400 64G")[0]
    assert snapshot["effective_price"] == 6588.0
    assert snapshot["price_basis"] == "explicit_kit"
    insights = build_price_history_insights("DDR5 6400 64G")
    assert insights["history_summary"]["min_price"] == 6588.0

