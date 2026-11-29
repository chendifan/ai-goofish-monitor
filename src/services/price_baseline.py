"""
按规格分桶的历史价格基线，分整套价和单条价两组。
只统计规格唯一的商品，避免 "24G/48G都有" 这类多档商品把基线带偏。
"""
from __future__ import annotations

from statistics import median
from typing import Any

from src.infrastructure.persistence.sqlite_bootstrap import bootstrap_sqlite_storage
from src.infrastructure.persistence.sqlite_connection import sqlite_connection
from src.services.spec_facts import build_facts

DEFAULT_MIN_SAMPLES = 5


def load_price_baseline(
    task_name: str, min_samples: int = DEFAULT_MIN_SAMPLES
) -> dict[str, dict[int, dict[str, Any]]]:
    bootstrap_sqlite_storage()
    with sqlite_connection() as conn:
        rows = conn.execute(
            "SELECT title, price FROM price_snapshots WHERE task_name = ?",
            (task_name,),
        ).fetchall()

    buckets: dict[str, dict[int, list[float]]] = {"kit": {}, "unit": {}}
    for title, price in rows:
        facts = build_facts({"商品信息": {"商品标题": title or "", "当前售价": price}})
        value = facts["displayed_price"]
        totals = {group["total"] for group in facts["capacities"]}
        if not value or len(totals) != 1:
            continue
        groups = facts["capacities"]
        if facts["price_basis_words"]["unit"]:
            basis = "unit"
        elif any((group.get("quantity") or 1) > 1 for group in groups):
            basis = "kit"
        else:
            continue
        buckets[basis].setdefault(totals.pop(), []).append(value)

    return {
        basis: {
            capacity: {"median": round(median(values), 1), "count": len(values)}
            for capacity, values in group.items()
            if len(values) >= min_samples
        }
        for basis, group in buckets.items()
        if group
    }
