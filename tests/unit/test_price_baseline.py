from src.services.price_baseline import load_price_baseline
from src.services.price_history_service import record_market_snapshots


def _item(item_id: str, title: str, price: str) -> dict:
    return {
        "商品ID": item_id,
        "商品标题": title,
        "当前售价": price,
        "商品标签": [],
        "发货地区": "深圳",
        "卖家昵称": "卖家A",
        "商品链接": f"https://www.goofish.com/item?id={item_id}",
        "发布时间": "2026-01-01",
    }


def test_baseline_only_counts_single_spec_listings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    items = [
        _item("1", "芝奇 64g（32g×2）ddr5 6400 c32 套条", "6500"),
        _item("2", "芝奇 64g（32g×2）ddr5 6400 c32 套条", "6300"),
        _item("3", "芝奇 ddr5 6400 32g 单条", "3600"),
        _item("4", "芝奇 ddr5 6400 32g 单条", "3800"),
        _item("5", "芝奇 24g/48g 都有 6400 c32", "6200"),
    ]
    record_market_snapshots(
        keyword="ddr5",
        task_name="DDR5 6400 64G",
        items=items,
        run_id="run-1",
        snapshot_time="2026-01-01T12:00:00",
        seen_item_ids=set(),
    )

    baseline = load_price_baseline("DDR5 6400 64G", min_samples=2)
    assert baseline["kit"][64]["median"] == 6400.0
    assert baseline["unit"][32]["median"] == 3700.0
    assert 48 not in baseline["kit"]
    assert 48 not in baseline["unit"]
