import json
from pathlib import Path

from src.domain.models.gate import Gate
from src.services.gate_engine import evaluate_code_gates
from src.services.gate_loader import load_gates, target_spec_from_gates
from src.services.spec_facts import build_facts

EVAL_PATH = Path(__file__).resolve().parents[2] / "evals" / "gate_cases.json"


def _record(title: str, price: str = "", description: str = "") -> dict:
    return {
        "商品信息": {
            "商品标题": title,
            "商品描述": description,
            "当前售价": price,
            "发货地区": "",
        },
        "卖家信息": {"卖家信用等级": ""},
    }


def test_labeled_cases_match_gate_results():
    cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))["cases"]
    failures = []
    for case in cases:
        task_gates = load_gates(case["task"])
        gates = [gate for gate in task_gates if gate.id == case["gate"]]
        facts = build_facts(
            _record(case["title"], case.get("price", ""), case.get("description", "")),
            target_spec=target_spec_from_gates(task_gates),
        )
        status = evaluate_code_gates(facts, gates)[0].status
        if status != case["expected"]:
            failures.append(f"{case['title'][:40]} 期望 {case['expected']} 实际 {status}")
    assert not failures, "\n".join(failures)
