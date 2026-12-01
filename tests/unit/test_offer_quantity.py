from src.services.gate_engine import evaluate_code_gates, evaluate_title_stage
from src.services.gate_loader import load_gates, target_spec_from_gates
from src.services.spec_facts import build_facts, build_title_facts

TARGET_SPEC = {"total": 64, "per_module": 32, "quantity": 2}
GATES = load_gates("DDR5 6400 64G")
CODE_GATES = [gate for gate in GATES if gate.source == "code"]


def _facts(title: str, description: str = "", price: str = "3300") -> dict:
    return build_facts(
        {"商品信息": {"商品标题": title, "商品描述": description, "当前售价": price}},
        target_spec=TARGET_SPEC,
    )


def _status(facts: dict, gate_id: str) -> str:
    return next(item.status for item in evaluate_code_gates(facts, CODE_GATES) if item.gate_id == gate_id)


def test_single_stick_offer_is_not_a_two_module_listing():
    facts = _facts("内存条光威神策c32 DDR5 32G✖️2，出一根留着自用一根，一根单出内存条")
    assert facts["offer_quantity"]["quantity"] == 1
    assert _status(facts, "capacity") == "fail"
    assert facts["price_resolution"]["effective_price"] is None
    assert facts["price_resolution"]["basis"] == "quantity_mismatch"


def test_single_stick_offer_can_be_read_from_the_title_alone():
    facts = build_title_facts(
        {"商品信息": {"商品标题": "光威龙武DDR5 6400 海力士 c32 只出一条！", "当前售价": "3666"}},
        target_spec=TARGET_SPEC,
    )
    rejections = evaluate_title_stage(facts, GATES)
    assert [item.gate_id for item in rejections] == ["capacity"]
    assert "出售 1 份" in rejections[0].detail


def test_negated_single_offer_keeps_the_whole_set():
    facts = _facts("芝奇幻锋戟 DDR5 6000 32G×2 共64G 海力士 单根不出")
    assert facts["offer_quantity"]["mode"] == "kit"
    assert facts["offer_quantity"]["quantity"] == 2
    assert _status(facts, "capacity") == "pass"
    assert facts["price_resolution"]["effective_price"] == 3300.0


def test_optional_quantity_clause_stays_confirmable():
    facts = _facts("阿斯加特 64G（32G×2）6400 c32 海力士 可单出一条 3150，也可套装一起出 6500")
    assert facts["offer_quantity"]["mode"] == "ambiguous"
    assert _status(facts, "capacity") == "pass"
    assert facts["price_resolution"]["effective_price"] is None
    assert facts["price_resolution"]["basis"] == "ambiguous_offer"
    assert _status(facts, "price_basis") == "needs_confirm"


def test_price_context_words_are_not_sale_quantity():
    facts = _facts("芝奇 DDR5 6400 64G（32G×2）海力士 c32 单条价", price="3000")
    assert facts["offer_quantity"]["mode"] == "unknown"
    # 单条价是标价口径，不是出售份数：整套按单条价时报换算后的整套价。
    assert facts["price_resolution"]["basis"] == "unit_price"
    assert facts["price_resolution"]["effective_price"] == 6000.0
    assert _status(facts, "price_basis") == "pass"


def test_title_stage_rejects_only_when_the_title_itself_contradicts():
    facts = build_title_facts(
        {"商品信息": {"商品标题": "金百达 ddr5 6400 海力士 m cl32 16x2", "当前售价": "3163"}},
        target_spec=TARGET_SPEC,
    )
    assert [item.gate_id for item in evaluate_title_stage(facts, GATES)] == ["capacity"]


def test_title_stage_defers_when_the_title_cannot_decide_a_gate():
    facts = build_title_facts(
        {"商品信息": {"商品标题": "芝奇 DDR5 6400 32G×2 海力士 c32", "当前售价": "3000"}},
        target_spec=TARGET_SPEC,
    )
    assert evaluate_title_stage(facts, GATES) == []
    assert _status(facts, "capacity") == "pass"
