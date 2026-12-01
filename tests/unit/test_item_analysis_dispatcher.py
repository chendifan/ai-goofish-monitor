import asyncio

from src.services.gate_engine import evaluate_title_stage
from src.services.gate_loader import load_gates, target_spec_from_gates
from src.services.spec_facts import build_title_facts

from src.services.item_analysis_dispatcher import (
    ItemAnalysisDispatcher,
    ItemAnalysisJob,
)


def test_item_analysis_dispatcher_uses_bounded_concurrency():
    active_ai_calls = 0
    max_active_ai_calls = 0
    saved_records = []
    notifications = []

    async def seller_loader(user_id: str):
        await asyncio.sleep(0.005)
        return {"卖家ID": user_id}

    async def image_downloader(product_id: str, image_urls: list[str], task_name: str):
        return []

    async def ai_analyzer(record: dict, image_paths: list[str], prompt_text: str):
        nonlocal active_ai_calls, max_active_ai_calls
        active_ai_calls += 1
        max_active_ai_calls = max(max_active_ai_calls, active_ai_calls)
        await asyncio.sleep(0.03)
        active_ai_calls -= 1
        return {
            "analysis_source": "ai",
            "is_recommended": True,
            "reason": f"推荐 {record['商品信息']['商品ID']}",
            "keyword_hit_count": 0,
        }

    async def notifier(item_data: dict, reason: str):
        notifications.append((item_data["商品ID"], reason))

    async def saver(record: dict, keyword: str):
        saved_records.append((keyword, record))
        return True

    async def run():
        dispatcher = ItemAnalysisDispatcher(
            concurrency=2,
            skip_ai_analysis=False,
            seller_loader=seller_loader,
            image_downloader=image_downloader,
            ai_analyzer=ai_analyzer,
            notifier=notifier,
            saver=saver,
        )
        for index in range(3):
            dispatcher.submit(
                ItemAnalysisJob(
                    keyword="demo",
                    task_name="Demo",
                    decision_mode="ai",
                    analyze_images=False,
                    prompt_text="prompt",
                    keyword_rules=(),
                    final_record={
                        "商品信息": {"商品ID": str(index), "商品图片列表": []},
                        "卖家信息": {},
                    },
                    seller_id=f"seller-{index}",
                    zhima_credit_text="优秀",
                    registration_duration_text="来闲鱼1年",
                )
            )
        await dispatcher.join()
        return dispatcher

    dispatcher = asyncio.run(run())
    assert dispatcher.completed_count == 3
    assert len(saved_records) == 3
    assert len(notifications) == 3
    assert max_active_ai_calls == 2
    assert saved_records[0][1]["卖家信息"]["卖家ID"].startswith("seller-")


def test_item_analysis_dispatcher_supports_keyword_mode_without_ai():
    saved_records = []

    async def seller_loader(user_id: str):
        return {"卖家标签": "个人闲置"}

    async def image_downloader(product_id: str, image_urls: list[str], task_name: str):
        raise AssertionError("关键词模式不应下载图片")

    async def ai_analyzer(record: dict, image_paths: list[str], prompt_text: str):
        raise AssertionError("关键词模式不应调用 AI")

    async def notifier(item_data: dict, reason: str):
        return None

    async def saver(record: dict, keyword: str):
        saved_records.append(record)
        return True

    async def run():
        dispatcher = ItemAnalysisDispatcher(
            concurrency=1,
            skip_ai_analysis=False,
            seller_loader=seller_loader,
            image_downloader=image_downloader,
            ai_analyzer=ai_analyzer,
            notifier=notifier,
            saver=saver,
        )
        dispatcher.submit(
            ItemAnalysisJob(
                keyword="demo",
                task_name="Demo",
                decision_mode="keyword",
                analyze_images=False,
                prompt_text="",
                keyword_rules=("个人闲置",),
                final_record={
                    "商品信息": {"商品ID": "1", "商品标题": "演示商品"},
                    "卖家信息": {},
                },
                seller_id="seller-1",
                zhima_credit_text="优秀",
                registration_duration_text="来闲鱼1年",
            )
        )
        await dispatcher.join()

    asyncio.run(run())
    assert saved_records[0]["ai_analysis"]["analysis_source"] == "keyword"
    assert saved_records[0]["ai_analysis"]["is_recommended"] is True


def test_item_analysis_dispatcher_records_missing_images():
    saved_records = []

    async def seller_loader(user_id: str):
        return {"卖家ID": user_id}

    async def image_downloader(product_id: str, image_urls: list[str], task_name: str):
        return image_urls[:1]

    async def ai_analyzer(record: dict, image_paths: list[str], prompt_text: str):
        return {
            "analysis_source": "ai",
            "is_recommended": False,
            "reason": "图片缺失",
            "keyword_hit_count": 0,
        }

    async def notifier(item_data: dict, reason: str):
        return None

    async def saver(record: dict, keyword: str):
        saved_records.append(record)
        return True

    async def run():
        dispatcher = ItemAnalysisDispatcher(
            concurrency=1,
            skip_ai_analysis=False,
            seller_loader=seller_loader,
            image_downloader=image_downloader,
            ai_analyzer=ai_analyzer,
            notifier=notifier,
            saver=saver,
        )
        dispatcher.submit(
            ItemAnalysisJob(
                keyword="demo",
                task_name="Demo",
                decision_mode="ai",
                analyze_images=True,
                prompt_text="prompt",
                keyword_rules=(),
                final_record={
                    "商品信息": {"商品ID": "1", "商品图片列表": ["a.jpg", "b.jpg"]},
                    "卖家信息": {},
                },
                seller_id="seller-1",
                zhima_credit_text="良好",
                registration_duration_text="来闲鱼1年",
            )
        )
        await dispatcher.join()

    asyncio.run(run())
    assert saved_records[0]["ai_analysis"]["image_missing_count"] == 1


def test_hard_gate_rejects_before_calling_ai():
    gates = tuple(load_gates("DDR5 6400 64G"))
    saved_records = []
    notifications = []

    async def seller_loader(user_id: str):
        return {"卖家信用等级": "卖家信用极好"}

    async def image_downloader(product_id: str, image_urls: list[str], task_name: str):
        return []

    async def ai_analyzer(record: dict, image_paths: list[str], prompt_text: str):
        raise AssertionError("硬门禁失败时不应调用 AI")

    async def notifier(item_data: dict, reason: str):
        notifications.append(reason)

    async def saver(record: dict, keyword: str):
        saved_records.append(record)
        return True

    async def run():
        dispatcher = ItemAnalysisDispatcher(
            concurrency=1,
            skip_ai_analysis=False,
            seller_loader=seller_loader,
            image_downloader=image_downloader,
            ai_analyzer=ai_analyzer,
            notifier=notifier,
            saver=saver,
        )
        dispatcher.submit(
            ItemAnalysisJob(
                keyword="demo",
                task_name="Demo",
                decision_mode="ai",
                analyze_images=False,
                prompt_text="prompt",
                keyword_rules=(),
                final_record={
                    "商品信息": {
                        "商品ID": "1",
                        "商品标题": "金士顿内存 16g×2 6400 c32 海力士 a die",
                        "当前售价": "5000",
                        "商品描述": "",
                        "商品图片列表": [],
                    },
                    "卖家信息": {},
                },
                seller_id="seller-1",
                zhima_credit_text="优秀",
                registration_duration_text="来闲鱼1年",
                gates=gates,
            )
        )
        await dispatcher.join()

    asyncio.run(run())
    analysis = saved_records[0]["ai_analysis"]
    assert analysis["decision"] == "reject"
    assert analysis["is_recommended"] is False
    assert "capacity" in {item["gate_id"] for item in analysis["gate_results"] if item["status"] == "fail"}
    assert notifications == []


def test_pending_gate_keeps_item_out_of_notifications():
    gates = tuple(load_gates("DDR5 6400 64G"))
    saved_records = []
    notifications = []

    async def seller_loader(user_id: str):
        return {"卖家信用等级": "卖家信用极好"}

    async def image_downloader(product_id: str, image_urls: list[str], task_name: str):
        return []

    async def ai_analyzer(record: dict, image_paths: list[str], prompt_text: str):
        return {
            "analysis_source": "ai",
            "is_recommended": True,
            "reason": "个人玩家",
            "keyword_hit_count": 0,
            "gate_claims": {"seller_type": {"status": "pass", "quote": "个人自用", "source": "text"}},
        }

    async def notifier(item_data: dict, reason: str):
        notifications.append(reason)

    async def saver(record: dict, keyword: str):
        saved_records.append(record)
        return True

    async def run():
        dispatcher = ItemAnalysisDispatcher(
            concurrency=1,
            skip_ai_analysis=False,
            seller_loader=seller_loader,
            image_downloader=image_downloader,
            ai_analyzer=ai_analyzer,
            notifier=notifier,
            saver=saver,
        )
        dispatcher.submit(
            ItemAnalysisJob(
                keyword="demo",
                task_name="Demo",
                decision_mode="ai",
                analyze_images=False,
                prompt_text="prompt",
                keyword_rules=(),
                final_record={
                    "商品信息": {
                        "商品ID": "2",
                        "商品标题": "芝奇内存 32g×2 6400 c32 海力士 个人自用 包邮",
                        "当前售价": "2400",
                        "商品描述": "",
                        "商品图片列表": [],
                    },
                    "卖家信息": {},
                },
                seller_id="seller-2",
                zhima_credit_text="优秀",
                registration_duration_text="来闲鱼1年",
                gates=gates,
            )
        )
        await dispatcher.join()

    asyncio.run(run())
    analysis = saved_records[0]["ai_analysis"]
    assert analysis["decision"] == "needs_confirm"
    assert analysis["is_recommended"] is False
    assert "标价必须是两条共64G的价格，不能是单条价" in analysis["open_questions"]
    assert notifications == []


def test_title_stage_rejection_skips_seller_lookup_and_ai():
    gates = tuple(load_gates("DDR5 6400 64G"))
    saved_records = []
    title_facts = build_title_facts(
        {"商品信息": {"商品标题": "光威龙武 DDR5 6400 海力士 M-die 只出一条！", "当前售价": "3666"}},
        target_spec=target_spec_from_gates(list(gates)),
    )
    rejections = tuple(evaluate_title_stage(title_facts, list(gates)))
    assert rejections

    async def seller_loader(user_id: str):
        raise AssertionError("标题初筛否决后不应再采集卖家信息")

    async def image_downloader(product_id: str, image_urls: list[str], task_name: str):
        raise AssertionError("标题初筛否决后不应下载图片")

    async def ai_analyzer(record: dict, image_paths: list[str], prompt_text: str):
        raise AssertionError("标题初筛否决后不应调用模型")

    async def notifier(item_data: dict, reason: str):
        return None

    async def saver(record: dict, keyword: str):
        saved_records.append(record)
        return True

    async def run():
        dispatcher = ItemAnalysisDispatcher(
            concurrency=1,
            skip_ai_analysis=False,
            seller_loader=seller_loader,
            image_downloader=image_downloader,
            ai_analyzer=ai_analyzer,
            notifier=notifier,
            saver=saver,
        )
        dispatcher.submit(
            ItemAnalysisJob(
                keyword="demo",
                task_name="Demo",
                decision_mode="ai",
                analyze_images=False,
                prompt_text="prompt",
                keyword_rules=(),
                final_record={
                    "商品信息": {"商品ID": "3", "商品标题": "光威龙武 DDR5 6400 只出一条！", "当前售价": "3666"},
                    "卖家信息": {},
                    "价格口径": title_facts["price_resolution"],
                },
                seller_id=None,
                zhima_credit_text=None,
                registration_duration_text="",
                gates=gates,
                target_spec=target_spec_from_gates(list(gates)),
                title_rejections=rejections,
            )
        )
        await dispatcher.join()

    asyncio.run(run())
    analysis = saved_records[0]["ai_analysis"]
    assert analysis["analysis_source"] == "title_stage"
    assert analysis["decision"] == "reject"
    assert "只出一条" in analysis["reason"]
    assert saved_records[0]["价格口径"]["basis"] == "quantity_mismatch"
