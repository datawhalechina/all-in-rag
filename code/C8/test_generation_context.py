import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parent / "rag_modules"))
from generation_integration import GenerationIntegrationModule


@pytest.fixture
def generator():
    with patch.object(GenerationIntegrationModule, "setup_llm"):
        return GenerationIntegrationModule()


def test_long_first_recipe_keeps_content(generator):
    recipe = Document(page_content="准备材料。" * 500, metadata={"dish_name": "面包"})
    context = generator._build_context([recipe])
    assert "面包" in context and "准备材料。" in context
    assert "截断" in context
    assert len(context) <= 2000


def test_dividers_count_toward_budget(generator):
    recipes = [Document(page_content="材料"), Document(page_content="步骤")]
    complete = generator._build_context(recipes)
    assert "步骤" in complete
    assert generator._build_context(recipes, len(complete)) == complete
    assert generator._build_context(recipes, len(complete) - 1) == generator._build_context(recipes[:1])


def test_tiny_and_empty_context(generator):
    recipe = Document(page_content="准备材料。")
    assert generator._build_context([recipe], 2) == "准备"
    assert generator._build_context([recipe], 0) == ""
    assert generator._build_context([]) == "暂无相关食谱信息。"
