import json
from pathlib import Path

from src.ai_message_builder import build_gate_block
from src.domain.models.gate import Gate
from src.services.gate_engine import build_decision, evaluate_code_gates, evaluate_title_stage, verify_llm_claims
from src.services.gate_loader import load_gates
from src.services.spec_facts import build_facts, build_item_text, build_title_facts


def _record(title: str, price: str, *, region: str = "广东", credit: str = "卖家信用极好") -> dict:
    return {
        "商品信息": {
            "商品标题": title,
            "当前售价": price,
            "商品描述": "",
            "发货地区": region,
        },
        "卖家信息": {
            "卖家信用等级": credit,
            "卖家发布的商品列表": [{"商品标题": "4090D 24G涡轮", "商品价格": "24000"}],
        },
    }


def _result_for(gates: list[Gate], record: dict, gate_id: str):
    results = evaluate_code_gates(build_facts(record), gates)
    return next(item for item in results if item.gate_id == gate_id)


def test_memory_capacity_gate_rejects_single_16g_modules():
    gates = load_gates("DDR5 6400 64G")
    title = "金士顿fury beast ddr5内存条，16g×2，6400mhz，c32，海力士a die颗粒，型号kf564c32bbek2-32"
    result = _result_for(gates, _record(title, "5000"), "capacity")
    assert result.status == "fail"
    assert "16g×2" in result.evidence or "kf564c32bbek2-32" in result.evidence


def test_memory_capacity_gate_rejects_24g_kit():
    gates = load_gates("DDR5 6400 64G")
    title = "光威龙武 ddr5 6400 24g×2套装，海力士 m-die 颗粒，cl32 时序"
    assert _result_for(gates, _record(title, "4199"), "capacity").status == "fail"


def test_memory_capacity_gate_accepts_32g_kit():
    gates = load_gates("DDR5 6400 64G")
    title = "芝奇幻锋戟 ddr5 64g（32g×2），6400mhz，cl32，海力士 adie，个人自用"
    assert _result_for(gates, _record(title, "6379"), "capacity").status == "pass"


def test_frequency_gate_handles_spaced_digits_in_title():
    gates = load_gates("DDR5 6400 64G")
    record = _record("金士顿内存 64 00MHz c32 海力士 32g×2 芝奇", "6000")
    assert _result_for(gates, record, "frequency").status == "pass"


def test_number_gate_only_counts_numbers_that_describe_the_item():
    """数字门禁要读商品规格，正文里的对比区间和单条价不能当成规格。"""
    gates = load_gates("DDR5 6400 64G")
    prose = _record("阿斯加特 ddr5 6400 32g×2 套条 64g，这是6400频率的，带宽差距 - 4800→5600", "4200")
    assert _result_for(gates, prose, "frequency").status == "pass"
    price = _record("芝奇 ddr5 6400 32g×2 套条 c32，单条价3400", "3400")
    assert _result_for(gates, price, "frequency").status == "pass"
    adjacency = _record("芝奇幻锋戟6800 c34 24g×2 套条 海力士颗粒", "4200")
    assert _result_for(gates, adjacency, "frequency").status == "fail"


def test_gpu_multi_sku_listing_is_confirm_not_pass():
    gates = load_gates("4090 48G")
    title = "4090 24g双宽涡轮 现货150张 4090 48g双宽涡轮 现货200张 质保三年 广东发货"
    record = _record(title, "24800")
    facts = build_facts(record)
    results = evaluate_code_gates(facts, gates)
    decision = build_decision(gates, results + verify_llm_claims(gates, facts, {}), {"is_recommended": True, "reason": "模型放行"})
    assert decision["decision"] == "needs_confirm"
    assert decision["is_recommended"] is False
    assert "显存必须是48G" in decision["open_questions"]


def test_gpu_variant_price_match_rejects_low_sku_price():
    gates = load_gates("4090 48G")
    title = "图威rtx4090 48gb 一体水冷 三年保修 价格：4090 24g 27999 价格：4090 48g 29999"
    result = _result_for(gates, _record(title, "27900"), "price_basis")
    assert result.status == "fail"
    assert "24g" in result.evidence


def test_gate_text_only_reads_current_item_not_other_seller_listings():
    record = _record("rtx4090 48g 涡轮 质保三年 深圳自提", "27700")
    item_text = build_item_text(record)
    assert "4090d" not in item_text
    assert "24g" not in item_text


def test_llm_claim_quote_outside_item_text_cannot_pass():
    gates = load_gates("4090 48G")
    record = _record("rtx4090 48g 涡轮 白牌 质保三年 广东", "25000")
    claims = {"seller_type": {"status": "pass", "quote": "搜索关键字: 4090 48G", "source": "text"}}
    verified = verify_llm_claims(gates, build_facts(record), claims)
    assert verified[0].status == "needs_confirm"


def test_llm_claim_from_image_source_is_accepted_as_unverifiable():
    gates = load_gates("4090 48G")
    record = _record("rtx4090 48g 涡轮 白牌 质保三年 广东", "25000")
    claims = {"form_factor": {"status": "pass", "quote": "图片显示第三方散热模组", "source": "image"}}
    verified = verify_llm_claims(gates, build_facts(record), claims)
    assert verified[0].status == "pass"


def test_clean_record_reaches_recommend():
    gates = load_gates("DDR5 6400 64G")
    title = "芝奇 64g（32g×2）ddr5 6400 c32 海力士 adie 个人自用 包邮 信用极好"
    record = _record(title, "6200")
    facts = build_facts(
        record,
        {"kit": {64: {"median": 6400, "count": 120}}, "unit": {32: {"median": 3600, "count": 20}}},
    )
    claims = {"seller_type": {"status": "pass", "quote": "个人自用", "source": "text"}}
    results = evaluate_code_gates(facts, gates) + verify_llm_claims(gates, facts, claims)
    decision = build_decision(gates, results, {"is_recommended": True, "reason": "个人玩家"})
    assert decision["decision"] == "recommend"
    assert decision["is_recommended"] is True


def test_soft_gate_preference_blocks_recommend_without_rejecting():
    """C32 是用户说的“一般是”，属于软门禁：不能推荐，但也不至于直接否决。"""
    gates = load_gates("DDR5 6400 64G")
    record = _record(
        "芝奇 64g（32g×2）ddr5 6400 c30 海力士 adie 个人自用 包邮 信用极好",
        "6200",
    )
    facts = build_facts(record)
    results = evaluate_code_gates(facts, gates)
    timing = next(item for item in results if item.gate_id == "timing")
    assert timing.status == "fail"
    assert timing.hard is False
    decision = build_decision(gates, results, {"is_recommended": True, "reason": "个人玩家"})
    assert decision["decision"] == "needs_confirm"
    assert decision["is_recommended"] is False
    assert "C32（CL32）时序" in decision["open_questions"]


def test_hard_fail_before_model_call():
    gates = load_gates("DDR5 6400 64G")
    record = _record("金士顿内存 16g×2 6400 c32 海力士", "5000")
    facts = build_facts(record)
    results = evaluate_code_gates(facts, gates)
    hard_fail = [item for item in results if item.status == "fail" and item.hard]
    assert hard_fail
    assert any(item.gate_id == "capacity" for item in hard_fail)


def test_spec_numbers_followed_by_chinese_are_still_matched():
    """汉字紧跟数字时不能丢规格，这是历史数据里最常见的漏判来源。"""
    gpu_facts = build_facts(_record("4090 48G双宽涡轮 全新三年质保", "26000"))
    assert any(group["total"] == 48 for group in gpu_facts["capacities"])

    memory_facts = build_facts(_record("芝奇内存条64G 6400C32 32G×2套条 海力士Adie", "6200"))
    assert any(group["total"] == 64 for group in memory_facts["capacities"])
    memory_results = {
        item.gate_id: item
        for item in evaluate_code_gates(memory_facts, load_gates("DDR5 6400 64G"))
    }
    assert memory_results["frequency"].status == "pass"
    assert memory_results["timing"].status == "pass"


def test_description_text_can_satisfy_gates_that_title_alone_cannot():
    """详情页描述里才有规格和保修条款时，门禁要能判通过；只有标题时只能待确认。"""
    gates = load_gates("4090 48G")
    title_only = _record("4090 涡轮卡 支持自提", "26000")
    title_results = {item.gate_id: item for item in evaluate_code_gates(build_facts(title_only), gates)}
    assert title_results["capacity"].status == "needs_confirm"
    assert title_results["warranty"].status == "needs_confirm"

    with_description = _record("4090 涡轮卡 支持自提", "26000")
    with_description["商品信息"]["商品描述"] = "单卡 48G 涡轮，全新，三年质保，深圳可自提验货"
    desc_results = {item.gate_id: item for item in evaluate_code_gates(build_facts(with_description), gates)}
    assert desc_results["capacity"].status == "pass"
    assert desc_results["warranty"].status == "pass"
    assert desc_results["category"].status == "pass"


def test_pickup_option_alone_does_not_fail_shipping_gate():
    """卖家写“本地自提”只是补一个可选的自提方式，平台标签显示包邮时不能当成不接受邮寄。"""
    gates = load_gates("DDR5 6400 64G")
    record = _record("芝奇幻锋戟 ddr5 6400 64g 双32g套条 本地自提", "5205")
    record["商品信息"]["商品标签"] = ["包邮"]
    assert _result_for(gates, record, "shipping").status == "pass"


def test_shipping_dimension_is_read_from_platform_tags_at_title_stage():
    gates = load_gates("DDR5 6400 64G")
    record = {
        "商品信息": {
            "商品标题": "芝奇 64g（32g×2）6400 c32 套条 本地自提",
            "当前售价": "5205",
            "商品标签": ["包邮"],
        }
    }
    assert not [item for item in evaluate_title_stage(build_title_facts(record), gates) if item.gate_id == "shipping"]


def test_shipping_gate_still_rejects_text_that_excludes_shipping():
    gates = load_gates("DDR5 6400 64G")
    result = _result_for(gates, _record("芝奇 64g（32g×2）6400 c32 套条 仅自提 不出外地", "6200"), "shipping")
    assert result.status == "fail"
    assert "仅自提" in result.evidence


def test_pickup_only_text_against_free_shipping_tag_needs_confirm():
    gates = load_gates("DDR5 6400 64G")
    record = _record("芝奇 64g（32g×2）6400 c32 套条", "6200")
    record["商品信息"]["商品标签"] = ["包邮"]
    record["商品信息"]["商品描述"] = "仅自提，不出外地"
    assert _result_for(gates, record, "shipping").status == "needs_confirm"


def test_price_baseline_flags_a_price_closer_to_a_lower_spec_bucket():
    """基线用历史单规格样本算，标价更接近哪一档就说明标价可能对应那一档。"""
    gates = load_gates("DDR5 6400 64G")
    baseline = {"kit": {64: {"median": 6400, "count": 120}}, "unit": {32: {"median": 3600, "count": 20}}}
    title = "芝奇 64g（32g×2）ddr5 6400 c32 海力士 adie 个人自用 包邮 信用极好"

    cheap = {item.gate_id: item for item in evaluate_code_gates(build_facts(_record(title, "3800"), baseline), gates)}
    assert cheap["price_basis"].status == "needs_confirm"
    assert "单条基线" in cheap["price_basis"].detail

    kit_priced = {item.gate_id: item for item in evaluate_code_gates(build_facts(_record(title, "6300"), baseline), gates)}
    assert kit_priced["price_basis"].status == "pass"

    no_baseline = {item.gate_id: item for item in evaluate_code_gates(build_facts(_record(title, "6300")), gates)}
    assert no_baseline["price_basis"].status == "needs_confirm"


def test_price_basis_trusts_explicit_unit_or_kit_wording():
    """卖家写明按单条还是整套计价时，按文本判；没写明才用历史基线比较。"""
    gates = load_gates("DDR5 6400 64G")
    baseline = {"kit": {64: {"median": 6400, "count": 120}}, "unit": {32: {"median": 3600, "count": 20}}}
    title_base = "芝奇 64g（32g×2）ddr5 6400 c32 海力士 adie 包邮 信用极好"

    single_price = {item.gate_id: item for item in evaluate_code_gates(build_facts(_record(title_base + " 单条", "3000"), baseline), gates)}
    assert single_price["price_basis"].status == "fail"

    kit_price = {item.gate_id: item for item in evaluate_code_gates(build_facts(_record(title_base + " 套条", "4000"), baseline), gates)}
    assert kit_price["price_basis"].status == "pass"


def test_bare_module_count_in_title_counts_as_capacity():
    """标题只写 16x2 不带单位时也要读到规格，否则门禁只能判待确认。"""
    gates = load_gates("DDR5 6400 64G")
    assert _result_for(gates, _record("金百达 ddr5 6400 海力士 m cl32 16x2", "3000"), "capacity").status == "fail"


def test_price_basis_needs_confirm_when_text_has_no_spec():
    gates = load_gates("DDR5 6400 64G")
    assert _result_for(gates, _record("内存条 全新 包邮 喜欢直接拍", "3000"), "price_basis").status == "needs_confirm"


def test_gate_block_requires_verbatim_quote():
    gates = load_gates("DDR5 6400 64G")
    block = build_gate_block(gates)
    assert "gate_claims" in block
    assert "搜索关键词和商品链接里出现的关键词不能作为证据" in block


def test_gate_json_is_valid_json_and_loadable():
    gates = load_gates("4090 48G")
    assert gates
    gate_path = Path(__file__).resolve().parents[2] / "gates" / "4090_48g.json"
    loaded = json.loads(gate_path.read_text(encoding="utf-8"))
    assert loaded["task_name"] == "4090 48G"
    assert len(loaded["gates"]) == len(gates)
