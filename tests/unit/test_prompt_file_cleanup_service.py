from __future__ import annotations

from pathlib import Path

from src.services.prompt_file_cleanup_service import delete_prompt_file


def _write_prompt(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("criteria", encoding="utf-8")
    return path


def test_delete_prompt_file_removes_generated_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    generated = _write_prompt(tmp_path / "prompts" / "apple_watch_s10_criteria.txt")
    assert delete_prompt_file("prompts/apple_watch_s10_criteria.txt") is True
    assert not generated.exists()


def test_delete_prompt_file_keeps_reference_examples(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    reference = _write_prompt(tmp_path / "prompts" / "macbook_criteria.txt")
    assert delete_prompt_file("prompts/macbook_criteria.txt") is False
    assert reference.exists()


def test_delete_prompt_file_refuses_paths_outside_prompts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "prompts").mkdir()
    outside = _write_prompt(tmp_path / "config.json")
    assert delete_prompt_file(str(outside)) is False
    assert outside.exists()
    assert delete_prompt_file("") is False
