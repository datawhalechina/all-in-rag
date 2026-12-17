"""问题先在 Python 里对上菜名，再拿 id 去图里走。

HydraDB 这一侧没有全文索引，子集里也没有 CONTAINS。
名字匹配留在内存里，图只回答「从这个点沿着某种边能走到什么」。
没配模型密钥时只打印上下文。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass

from openai import OpenAI

from config import AppConfig, load_config, open_driver
from graph_queries import (
    category_of_recipe,
    difficulty_of_recipe,
    ingredients_of_recipe,
    recipes_by_category_and_difficulty,
    recipes_sharing_ingredient_node,
    recipes_with_ingredient_names,
    run_query,
    steps_of_recipe,
)
from load_graph import INSTANCE_RECIPE_MIN, read_graph

SHARE_HINTS = ("同样的食材", "一样的食材", "共同食材", "还能做", "其他菜", "类似")
INGREDIENT_HINTS = ("食材", "原料", "用料", "需要什么", "用什么")
STEP_HINTS = ("步骤", "怎么做", "如何做", "做法", "制作方法")


@dataclass(frozen=True)
class Catalog:
    recipes: list[tuple[int, str]]
    categories: list[tuple[int, str]]
    difficulties: list[tuple[int, str]]


def catalog_from_nodes(nodes: list[dict]) -> Catalog:
    recipes = []
    categories = []
    difficulties = []
    for node in nodes:
        name = node["props"].get("name")
        if not name:
            continue
        if node["label"] == "Recipe" and node["id"] >= INSTANCE_RECIPE_MIN:
            recipes.append((node["id"], name))
        elif node["label"] == "RecipeCategory":
            categories.append((node["id"], name))
        elif node["label"] == "DifficultyLevel":
            difficulties.append((node["id"], name))
    return Catalog(recipes, categories, difficulties)


def find_mentions(question: str, entities: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """按名字长短占用问题里的字，避免「红烧鱼」再命中「红烧鱼头」里的那一段。"""
    by_name: dict[str, list[int]] = defaultdict(list)
    for entity_id, name in entities:
        if name:
            by_name[name].append(entity_id)
    occupied = [False] * len(question)
    found: list[tuple[int, str]] = []
    for name in sorted(by_name, key=len, reverse=True):
        start = 0
        while True:
            index = question.find(name, start)
            if index < 0:
                break
            end = index + len(name)
            if any(occupied[index:end]):
                start = index + 1
                continue
            for pos in range(index, end):
                occupied[pos] = True
            for entity_id in by_name[name]:
                found.append((entity_id, name))
            break
    return found


def _has_any(question: str, hints: tuple[str, ...]) -> bool:
    return any(hint in question for hint in hints)


def plan_question(question: str, catalog: Catalog) -> dict:
    recipes = find_mentions(question, catalog.recipes)
    categories = find_mentions(question, catalog.categories)
    difficulties = find_mentions(question, catalog.difficulties)
    if recipes and _has_any(question, SHARE_HINTS):
        kind = "shared_ingredients"
    elif recipes and _has_any(question, INGREDIENT_HINTS):
        kind = "ingredients"
    elif recipes and _has_any(question, STEP_HINTS):
        kind = "steps"
    elif categories and difficulties:
        kind = "category_difficulty"
    elif recipes:
        kind = "recipe_context"
    else:
        kind = "unresolved"
    return {
        "kind": kind,
        "recipes": recipes,
        "categories": categories,
        "difficulties": difficulties,
    }


def _print_table(rows: list[dict]) -> None:
    if not rows:
        print("（没有行）")
        return
    columns = list(rows[0].keys())
    print("\t".join(columns))
    for row in rows:
        cells = []
        for column in columns:
            value = row[column]
            cells.append("" if value is None else str(value))
        print("\t".join(cells))


def _one_name(session, query: str, params: dict) -> str | None:
    found = run_query(session, query, params)
    if not found:
        return None
    return found[0]["name"]


def format_recipe_block(
    name: str,
    category: str | None,
    difficulty: str | None,
    ingredients: list[dict],
    steps: list[dict],
) -> str:
    lines = [f"菜谱：{name}"]
    if category:
        lines.append(f"分类：{category}")
    if difficulty:
        lines.append(f"难度：{difficulty}")
    lines.append("食材：")
    for item in ingredients:
        amount = item.get("amount") or ""
        unit = item.get("unit") or ""
        lines.append(f"- {item['name']} {amount}{unit}".rstrip())
    if steps:
        lines.append("步骤：")
        for step in steps:
            lines.append(f"{step['step_order']}. {step['description']}")
    return "\n".join(lines)


def _generate(config: AppConfig, question: str, context: str) -> str | None:
    if not config.llm_enabled:
        print("没有配置模型密钥，到这里为止。上面是图里取出的上下文。")
        return None
    client = OpenAI(api_key=config.llm_api_key, base_url=config.llm_base_url)
    prompt = (
        "根据下面的菜谱图检索结果回答问题。只用这些内容，缺的就说图里没有。\n\n"
        f"{context}\n\n问题：{question}"
    )
    response = client.chat.completions.create(
        model=config.llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    answer = (response.choices[0].message.content or "").strip()
    print("模型回答：")
    print(answer)
    return answer


def answer_question(session, question: str, catalog: Catalog, config: AppConfig) -> str:
    plan = plan_question(question, catalog)
    kind = plan["kind"]
    print(f"问题：{question}")
    print(f"处理方式：{kind}")
    blocks: list[str] = []

    if kind == "unresolved":
        text = "问题里没有对上具体菜名、分类或难度。图这里不做模糊搜索。"
        print(text)
        return text

    if kind == "category_difficulty":
        category = plan["categories"][0][1]
        difficulty = plan["difficulties"][0][1]
        query, params = recipes_by_category_and_difficulty(category, difficulty)
        found = run_query(session, query, params)
        print(f"分类 {category}，难度 {difficulty}：")
        _print_table(found)
        lines = [f"分类：{category}", f"难度：{difficulty}", "菜谱："]
        lines.extend(row["name"] for row in found)
        blocks.append("\n".join(lines))

    for recipe_id, recipe_name in plan["recipes"]:
        print(f"菜谱：{recipe_name}（{recipe_id}）")
        if kind == "ingredients":
            query, params = ingredients_of_recipe(recipe_id)
            found = run_query(session, query, params)
            _print_table(found)
            blocks.append(format_recipe_block(recipe_name, None, None, found, []))
        elif kind == "steps":
            query, params = steps_of_recipe(recipe_id)
            found = run_query(session, query, params)
            _print_table(found)
            blocks.append(format_recipe_block(recipe_name, None, None, [], found))
        elif kind == "shared_ingredients":
            structural, structural_params = recipes_sharing_ingredient_node(recipe_id)
            same_node = run_query(session, structural, structural_params)
            print("沿同一个食材节点的两跳：")
            _print_table(same_node)
            ingredients = run_query(session, *ingredients_of_recipe(recipe_id))
            names = [row["name"] for row in ingredients]
            overlap = run_query(
                session, *recipes_with_ingredient_names(recipe_id, names)
            )
            print("按食材名字再查（最多 15 行）：")
            _print_table(overlap)
            lines = [
                f"菜谱：{recipe_name}",
                "食材节点不共用，所以同一节点的两跳没有其他菜。",
                "按食材名字能对上的其他菜：",
            ]
            for row in overlap:
                lines.append(f"- {row['recipe_name']} 也用了 {row['ingredient_name']}")
            blocks.append("\n".join(lines))
        elif kind == "recipe_context":
            ingredients = run_query(session, *ingredients_of_recipe(recipe_id))
            steps = run_query(session, *steps_of_recipe(recipe_id))
            category = _one_name(session, *category_of_recipe(recipe_id))
            difficulty = _one_name(session, *difficulty_of_recipe(recipe_id))
            text = format_recipe_block(
                recipe_name, category, difficulty, ingredients, steps
            )
            print(text)
            blocks.append(text)

    context = "\n\n".join(blocks)
    _generate(config, question, context)
    return context


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="用菜谱图回答一个问题")
    parser.add_argument("question", nargs="*", help="例如：咖喱炒蟹用哪些食材")
    args = parser.parse_args(argv)
    question = " ".join(args.question).strip() or "咖喱炒蟹用哪些食材？"

    nodes, _rels = read_graph()
    catalog = catalog_from_nodes(nodes)
    config = load_config()
    driver = open_driver(config)
    try:
        driver.verify_connectivity()
        with driver.session(database=config.database) as session:
            answer_question(session, question, catalog, config)
    finally:
        driver.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
