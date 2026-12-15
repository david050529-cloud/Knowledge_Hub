from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from kh.analysis import analyze_paper
from kh.config import Settings
from kh.errors import LLMError, LLMResponseError
from kh.llm import parse_json_object
from kh.pdf_parser import extract_pdf
from kh.prompts import build_analysis_messages, select_analysis_text


class FakeLLM:
    def __init__(self, payload=None, error=False):
        self.payload = payload or {}
        self.error = error
        self.calls = 0

    def chat_json(self, messages, **kwargs):
        self.calls += 1
        if self.error:
            raise LLMError("fake endpoint unavailable")
        return self.payload


def _paper(paper_a: Path):
    return extract_pdf(paper_a)


def test_parse_json_object_handles_fences_and_prose():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Here you go: {"a": {"b": 2}} trailing') == {"a": {"b": 2}}
    with pytest.raises(LLMResponseError):
        parse_json_object("not json")


def test_selection_respects_budget_and_prioritizes_sections(paper_a: Path):
    paper = _paper(paper_a)
    selected = select_analysis_text(paper, 700)
    assert len(selected.text) <= 700
    assert "## SECTION: method" in selected.text
    assert "## SECTION: references" not in selected.text
    assert selected.truncated


def test_prompt_includes_taxonomy_and_never_references(paper_a: Path):
    settings = load_settings_like()
    paper = _paper(paper_a)
    messages, selection = build_analysis_messages(
        paper, settings, ["机器学习", "自然语言处理", "其他"]
    )
    joined = "\n".join(message["content"] for message in messages)
    assert "机器学习" in joined
    assert "Sparse Attention for Climate Time Series" not in joined
    assert len(selection.text) <= settings.llm.max_input_chars


def load_settings_like() -> Settings:
    # The selector/prompt only needs the language and budget fields from settings;
    # use the project's default values without touching the user's filesystem.
    from kh.config import load_settings

    return load_settings(cwd=Path(__file__).resolve().parent)


def test_llm_payload_is_validated_and_mapped(paper_a: Path):
    settings = load_settings_like()
    payload = {
        "title": "Graph Attention for Molecule Property Prediction",
        "authors": ["Alice Zhang", "Bob Li"],
        "year": "2024",
        "venue": "Test Venue",
        "doi": "10.1000/example",
        "abstract": "A concise abstract.",
        "domain": "机器学习",
        "tags": ["graph neural network", "molecule", "attention"],
        "summary_markdown": "# Title\n\n## 一句话总结\nMolecule model.",
        "research_question": "How to predict molecular properties?",
        "methods": ["edge-aware attention", "sparsity gate"],
        "datasets": ["MoleculeNet", "QM9"],
        "metrics": ["RMSE", "ROC-AUC"],
        "experiments": ["Improves RMSE by 7%"],
        "novelty": ["edge-aware graph attention"],
        "research_gap": ["existing models ignore bonds"],
        "limitations": ["attention cost"],
        "future_work": ["scalable training"],
    }
    fake = FakeLLM(payload)
    result = analyze_paper(
        _paper(paper_a),
        settings,
        ["机器学习", "自然语言处理", "其他"],
        fake,
        use_llm=True,
    )
    assert result.status == "llm"
    assert result.domain == "机器学习"
    assert result.year == 2024
    assert result.tags == ["graph neural network", "molecule", "attention"]
    assert result.extraction["methods"] == ["edge-aware attention", "sparsity gate"]
    assert result.summary_markdown.startswith("# Title")
    assert fake.calls == 1


def test_invalid_domain_falls_back_to_other(paper_a: Path):
    settings = load_settings_like()
    fake = FakeLLM({"title": "x", "domain": "不存在的领域", "summary_markdown": "# x"})
    result = analyze_paper(
        _paper(paper_a),
        settings,
        ["机器学习", "其他"],
        fake,
        use_llm=True,
    )
    assert result.domain == "其他"


def test_llm_failure_falls_back_to_heuristic(paper_a: Path):
    settings = load_settings_like()
    fake = FakeLLM(error=True)
    result = analyze_paper(
        _paper(paper_a),
        settings,
        ["机器学习", "其他"],
        fake,
        use_llm=True,
    )
    assert result.status == "heuristic_fallback"
    assert "fake endpoint" in (result.error or "")
    assert result.summary_markdown
    assert result.title


def test_llm_failure_can_be_configured_to_fail(paper_a: Path):
    settings = load_settings_like()
    settings = dataclasses.replace(
        settings,
        llm=dataclasses.replace(settings.llm, on_error="fail"),
    )
    with pytest.raises(LLMError):
        analyze_paper(
            _paper(paper_a),
            settings,
            ["机器学习", "其他"],
            FakeLLM(error=True),
            use_llm=True,
        )
