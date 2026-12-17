"""离线检查 CSV 映射和查询文本。设置了 HYDRADB_URI 才连真实节点。"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from graph_queries import (  # noqa: E402
    ingredients_of_recipe,
    recipes_by_category_and_difficulty,
    recipes_sharing_ingredient_node,
    sample_read_queries,
)
from load_graph import (  # noqa: E402
    REL_TYPE_BY_CODE,
    parse_relationship_token,
    read_graph,
    reset_graph,
    write_graph,
    write_statements,
)
from main import catalog_from_nodes, plan_question  # noqa: E402

REL_PATTERN = re.compile(
    r"(<-|-)\[(?:[A-Za-z_][A-Za-z0-9_]*\s*)?:([A-Za-z_][A-Za-z0-9_]*)"
    r"(?:\s*\{[^{}]*\})?\](->|-)"
)
CONTAINS_WORD = re.compile(r"\bCONTAINS\b")
ENDS_WITH_WORD = re.compile(r"\bENDS\s+WITH\b")

CURRY_ID = 201000001


def _assert_patterns_typed_and_directed(query: str) -> None:
    assert CONTAINS_WORD.search(query) is None
    assert ENDS_WITH_WORD.search(query) is None
    assert "RETURN *" not in query
    assert "|" not in query
    patterns = list(REL_PATTERN.finditer(query))
    assert patterns, query
    for match in patterns:
        left, _rel_type, right = match.group(1), match.group(2), match.group(3)
        directed = (left == "-" and right == "->") or (left == "<-" and right == "-")
        assert directed, query
    leftover = query
    for match in patterns:
        leftover = leftover.replace(match.group(0), "", 1)
    assert "[:" not in leftover


def test_node_ids_and_relationship_types_follow_the_csv():
    nodes, rels = read_graph()
    node_ids = [node["id"] for node in nodes]
    assert len(node_ids) == len(set(node_ids))
    assert all(node_id >= 0 for node_id in node_ids)
    assert any(node["id"] == CURRY_ID and node["label"] == "Recipe" for node in nodes)

    counts = {}
    for rel in rels:
        counts[rel["rel_type"]] = counts.get(rel["rel_type"], 0) + 1
    assert set(REL_TYPE_BY_CODE) == {
        "801000001",
        "801000003",
        "801000004",
        "801000005",
    }
    assert REL_TYPE_BY_CODE["801000001"][0] == "REQUIRES"
    assert REL_TYPE_BY_CODE["801000003"][0] == "CONTAINS_STEP"
    assert REL_TYPE_BY_CODE["801000004"][0] == "BELONGS_TO"
    assert REL_TYPE_BY_CODE["801000005"][0] == "DIFFICULTY_LEVEL"
    assert counts["REQUIRES"] > counts["BELONGS_TO"]
    assert parse_relationship_token("R_000001") == 1


def test_edge_ids_are_unique_even_though_csv_tokens_repeat():
    _nodes, rels = read_graph()
    tokens = [rel["props"]["source_rel"] for rel in rels]
    assert len(set(tokens)) < len(tokens)
    edge_ids = [rel["rel_id"] for rel in rels]
    assert edge_ids == list(range(1, len(rels) + 1))
    assert len(set(edge_ids)) == len(edge_ids)


def test_write_batches_stay_within_the_limit_and_skip_nulls():
    nodes, rels = read_graph()
    statements = write_statements(nodes, rels)
    assert statements
    saw_node_merge = False
    saw_edge_merge = False
    for query, batch in statements:
        assert 1 <= len(batch) <= 1024
        assert "UNWIND $rows AS row" in query
        for row in batch:
            assert all(value is not None for value in row.values())
        if query.startswith("UNWIND $rows AS row MERGE (n"):
            saw_node_merge = True
            assert "SET n:" in query
            assert "MERGE (n:" not in query
        if "MERGE (s)-[r:" in query:
            saw_edge_merge = True
            assert "CREATE " not in query
        if "-[" in query or "<-[" in query:
            _assert_patterns_typed_and_directed(query)
    assert saw_node_merge and saw_edge_merge


def test_read_queries_stay_inside_the_subset():
    queries = sample_read_queries()
    assert len(queries) >= 8
    for query in queries:
        if "-[" in query or "<-[" in query:
            _assert_patterns_typed_and_directed(query)
        else:
            assert CONTAINS_WORD.search(query) is None
            assert "RETURN *" not in query
        assert "count(DISTINCT" not in query


def test_curry_ingredient_count_comes_from_the_csv():
    nodes, rels = read_graph()
    name_by_id = {node["id"]: node["props"]["name"] for node in nodes}
    names = set()
    for rel in rels:
        if rel["rel_type"] == "REQUIRES" and rel["src"] == CURRY_ID:
            names.add(name_by_id[rel["dst"]])
    assert len(names) == 9
    assert "青蟹" in names
    assert "咖喱块" in names


def test_question_routing_picks_the_graph_step_that_fits():
    nodes, _rels = read_graph()
    catalog = catalog_from_nodes(nodes)
    ingredients = plan_question("咖喱炒蟹用哪些食材？", catalog)
    assert ingredients["kind"] == "ingredients"
    assert ingredients["recipes"] == [(CURRY_ID, "咖喱炒蟹")]

    steps = plan_question("咖喱炒蟹怎么做", catalog)
    assert steps["kind"] == "steps"

    shared = plan_question("还有哪些菜和咖喱炒蟹用到同样的食材", catalog)
    assert shared["kind"] == "shared_ingredients"

    both = plan_question("四星难度的水产有哪些", catalog)
    assert both["kind"] == "category_difficulty"
    assert both["categories"][0][1] == "水产"
    assert both["difficulties"][0][1] == "四星"

    longer = plan_question("红烧鱼头怎么做", catalog)
    assert longer["recipes"]
    assert all(name != "红烧鱼" for _recipe_id, name in longer["recipes"])


@pytest.mark.skipif(not os.getenv("HYDRADB_URI"), reason="设置 HYDRADB_URI 后才连接本地 HydraDB")
def test_live_reload_keeps_counts_and_known_answers():
    from config import load_config, open_driver
    from graph_queries import COUNT_BY_LABEL, COUNT_BY_REL, count_value

    nodes, rels = read_graph()
    expected_rel = {}
    for rel in rels:
        expected_rel[rel["rel_type"]] = expected_rel.get(rel["rel_type"], 0) + 1
    expected_label = {}
    for node in nodes:
        if node["label"] in COUNT_BY_LABEL:
            expected_label[node["label"]] = expected_label.get(node["label"], 0) + 1
    curry_names = {
        next(node["props"]["name"] for node in nodes if node["id"] == rel["dst"])
        for rel in rels
        if rel["rel_type"] == "REQUIRES" and rel["src"] == CURRY_ID
    }

    config = load_config()
    driver = open_driver(config)
    try:
        driver.verify_connectivity()
        with driver.session(database=config.database) as session:
            reset_graph(session, [node["id"] for node in nodes])
            write_graph(session, nodes, rels)
            first = {
                **{label: count_value(session, query) for label, query in COUNT_BY_LABEL.items()},
                **{rel_type: count_value(session, query) for rel_type, query in COUNT_BY_REL.items()},
            }
            write_graph(session, nodes, rels)
            second = {
                **{label: count_value(session, query) for label, query in COUNT_BY_LABEL.items()},
                **{rel_type: count_value(session, query) for rel_type, query in COUNT_BY_REL.items()},
            }
            assert first == second
            for label, total in expected_label.items():
                assert first[label] == total
            for rel_type, total in expected_rel.items():
                assert first[rel_type] == total

            loaded = run_live_ingredients(session)
            assert {row["name"] for row in loaded} == curry_names
            shared = session_run(session, *recipes_sharing_ingredient_node(CURRY_ID))
            assert shared == []
            aquatic = session_run(
                session, *recipes_by_category_and_difficulty("水产", "四星")
            )
            assert "咖喱炒蟹" in {row["name"] for row in aquatic}
    finally:
        driver.close()


def run_live_ingredients(session):
    from graph_queries import run_query

    return run_query(session, *ingredients_of_recipe(CURRY_ID))


def session_run(session, query, params):
    from graph_queries import run_query

    return run_query(session, query, params)
