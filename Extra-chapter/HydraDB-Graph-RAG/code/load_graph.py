"""把第九章的 nodes.csv / relationships.csv 写进 HydraDB。

节点 id 直接用 CSV 的 nodeId。关系上的 R_000001 会在不同菜谱之间重复，
不能当作边的 id，所以边 id 用文件里的行号（从 1 开始）。
先写带标签的节点，再按边 id MERGE，重复运行不会把同一条边写成多份。
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from config import load_config, open_driver
from graph_queries import COUNT_BY_LABEL, COUNT_BY_REL, count_value

# 单条 UNWIND 的上限是 1024。按 1000 切开，避免顶到准入限制。
BATCH_SIZE = 1000

# 具体菜谱从 201000000 起。200000000 是概念节点「菜谱」，不是一道菜。
INSTANCE_RECIPE_MIN = 201000000

LABEL_FIELDS: dict[str, dict[str, tuple[str, ...]]] = {
    "Recipe": {
        "strings": ("name", "category", "cuisineType", "prepTime", "cookTime", "servings", "tags"),
        "floats": ("difficulty",),
        "bools": (),
    },
    "Ingredient": {
        "strings": ("name", "category"),
        "floats": (),
        "bools": ("isMain",),
    },
    "CookingStep": {
        "strings": ("name", "description", "methods", "tools", "timeEstimate"),
        "floats": ("stepNumber",),
        "bools": (),
    },
    "RecipeCategory": {"strings": ("name",), "floats": (), "bools": ()},
    "DifficultyLevel": {"strings": ("name",), "floats": (), "bools": ()},
    "Root": {"strings": ("name",), "floats": (), "bools": ()},
    "CookingMethod": {"strings": ("name",), "floats": (), "bools": ()},
    "CookingTool": {"strings": ("name",), "floats": (), "bools": ()},
}

# 编码以 neo4j_import.cypher 和 CSV 为准，不是第二节正文那张写反了的表。
REL_TYPE_BY_CODE = {
    "801000001": ("REQUIRES", "Recipe", "Ingredient"),
    "801000003": ("CONTAINS_STEP", "Recipe", "CookingStep"),
    "801000004": ("BELONGS_TO", "Recipe", "RecipeCategory"),
    "801000005": ("DIFFICULTY_LEVEL", "Recipe", "DifficultyLevel"),
}

DELETE_NODES = "UNWIND $rows AS row MATCH (n {id: row.id}) DETACH DELETE n"


def default_csv_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "C9" / "cypher"


def parse_relationship_token(token: str) -> int:
    """R_000001 -> 1。这个整数不是全局唯一的。"""
    if not token.startswith("R_"):
        raise ValueError(f"无法解析 relationshipId: {token}")
    return int(token.split("_", 1)[1])


def chunked(rows: list, size: int = BATCH_SIZE):
    if size < 1 or size > 1024:
        raise ValueError("batch size 必须在 1 到 1024 之间")
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def _text(raw: dict, key: str) -> str:
    return (raw.get(key) or "").strip()


def build_node(raw: dict) -> dict:
    label = _text(raw, "labels")
    if label not in LABEL_FIELDS:
        raise ValueError(f"未知标签: {label}")
    spec = LABEL_FIELDS[label]
    props: dict = {}
    for key in spec["strings"]:
        value = _text(raw, key)
        if value:
            props[key] = value
    for key in spec["floats"]:
        value = _text(raw, key)
        if value:
            props[key] = float(value)
    for key in spec["bools"]:
        value = _text(raw, key)
        if value == "True":
            props[key] = True
        elif value == "False":
            props[key] = False
        elif value:
            raise ValueError(f"{raw.get('nodeId')} 的 {key} 不是 True/False: {value}")
    if "name" not in props:
        raise ValueError(f"节点 {raw.get('nodeId')} 没有 name")
    node_id = int(raw["nodeId"])
    if node_id < 0:
        raise ValueError(f"节点 id 不能为负: {node_id}")
    return {"id": node_id, "label": label, "props": props}


def build_relationship(raw: dict, row_number: int) -> dict:
    code = _text(raw, "relationshipType")
    if code not in REL_TYPE_BY_CODE:
        raise ValueError(f"未知关系编码: {code}")
    rel_type, src_label, dst_label = REL_TYPE_BY_CODE[code]
    # 解析只为了确认格式。R_000001 在多道菜里重复，不能用作边 id。
    parse_relationship_token(_text(raw, "relationshipId"))
    props: dict = {"source_rel": _text(raw, "relationshipId")}
    if rel_type == "REQUIRES":
        amount = _text(raw, "amount")
        unit = _text(raw, "unit")
        if amount:
            props["amount"] = amount
        if unit:
            props["unit"] = unit
    elif rel_type == "CONTAINS_STEP":
        props["step_order"] = float(_text(raw, "step_order"))
    return {
        "rel_id": row_number,
        "src": int(raw["startNodeId"]),
        "dst": int(raw["endNodeId"]),
        "rel_type": rel_type,
        "src_label": src_label,
        "dst_label": dst_label,
        "props": props,
    }


def read_graph(csv_dir: Path | None = None) -> tuple[list[dict], list[dict]]:
    folder = csv_dir or default_csv_dir()
    with (folder / "nodes.csv").open(newline="", encoding="utf-8") as handle:
        nodes = [build_node(row) for row in csv.DictReader(handle)]
    with (folder / "relationships.csv").open(newline="", encoding="utf-8") as handle:
        rels = [
            build_relationship(row, index)
            for index, row in enumerate(csv.DictReader(handle), start=1)
        ]
    return nodes, rels


def node_upsert_query(label: str, prop_names: tuple[str, ...]) -> str:
    if label not in LABEL_FIELDS:
        raise ValueError(label)
    assignments = ", ".join(f"n.{name} = row.{name}" for name in prop_names)
    return (
        "UNWIND $rows AS row "
        "MERGE (n {id: row.id}) "
        f"SET n:{label}, {assignments}"
    )


def edge_upsert_query(
    rel_type: str, src_label: str, dst_label: str, prop_names: tuple[str, ...]
) -> str:
    assignments = ", ".join(f"r.{name} = row.{name}" for name in prop_names)
    return (
        "UNWIND $rows AS row "
        f"MATCH (s:{src_label} {{id: row.src}}), (d:{dst_label} {{id: row.dst}}) "
        f"MERGE (s)-[r:{rel_type} {{id: row.rel_id}}]->(d) "
        f"SET {assignments}"
    )


def write_statements(nodes: list[dict], rels: list[dict]) -> list[tuple[str, list[dict]]]:
    """拼出要执行的语句和每批参数。不连接数据库。"""
    statements: list[tuple[str, list[dict]]] = []

    by_label: dict[str, list[dict]] = defaultdict(list)
    for node in nodes:
        by_label[node["label"]].append(node)
    for label, group in by_label.items():
        buckets: dict[tuple[str, ...], list[dict]] = defaultdict(list)
        for node in group:
            prop_names = tuple(sorted(node["props"]))
            buckets[prop_names].append({"id": node["id"], **node["props"]})
        for prop_names, rows in buckets.items():
            query = node_upsert_query(label, prop_names)
            for batch in chunked(rows):
                statements.append((query, batch))

    by_shape: dict[tuple, list[dict]] = defaultdict(list)
    for rel in rels:
        prop_names = tuple(sorted(rel["props"]))
        shape = (rel["rel_type"], rel["src_label"], rel["dst_label"], prop_names)
        row = {
            "rel_id": rel["rel_id"],
            "src": rel["src"],
            "dst": rel["dst"],
            **rel["props"],
        }
        by_shape[shape].append(row)
    for (rel_type, src_label, dst_label, prop_names), rows in by_shape.items():
        query = edge_upsert_query(rel_type, src_label, dst_label, prop_names)
        for batch in chunked(rows):
            statements.append((query, batch))
    return statements


def reset_graph(session, node_ids: list[int]) -> None:
    rows = [{"id": node_id} for node_id in node_ids]
    for batch in chunked(rows):
        session.run(DELETE_NODES, rows=batch).consume()


def write_graph(session, nodes: list[dict], rels: list[dict]) -> int:
    statements = write_statements(nodes, rels)
    for query, batch in statements:
        session.run(query, rows=batch).consume()
    return len(statements)


def print_counts(session) -> None:
    print("节点：")
    for label, query in COUNT_BY_LABEL.items():
        print(f"  {label} {count_value(session, query)}")
    print("关系：")
    for rel_type, query in COUNT_BY_REL.items():
        print(f"  {rel_type} {count_value(session, query)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把第九章菜谱图写入 HydraDB")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="先按 CSV 里的节点 id 删除，再导入",
    )
    parser.add_argument("--csv-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    nodes, rels = read_graph(args.csv_dir)
    tokens = [rel["props"]["source_rel"] for rel in rels]
    print(
        f"读入节点 {len(nodes)} 个，关系 {len(rels)} 条。"
        f"relationshipId 去重后 {len(set(tokens))} 个，边 id 使用行号 1..{len(rels)}。"
    )

    config = load_config()
    driver = open_driver(config)
    try:
        driver.verify_connectivity()
        with driver.session(database=config.database) as session:
            if args.reset:
                reset_graph(session, [node["id"] for node in nodes])
                print("已删除 CSV 中这些 id 上的旧节点。")
            batches = write_graph(session, nodes, rels)
            print(f"写入完成，语句批次数 {batches}。")
            print_counts(session)
    finally:
        driver.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
