"""菜谱图上的只读查询。

语句都落在 HydraDB 文档写明的 legacy 子集里：每条边一种类型、一个方向，
RETURN 只投影属性或聚合，并带别名。名字的模糊匹配不在这里做。
"""

from __future__ import annotations

from typing import Any

INGREDIENTS_OF_RECIPE = """
MATCH (r:Recipe {id: $recipe_id})-[rel:REQUIRES]->(i:Ingredient)
RETURN i.name AS name, rel.amount AS amount, rel.unit AS unit
ORDER BY name
""".strip()

STEPS_OF_RECIPE = """
MATCH (r:Recipe {id: $recipe_id})-[rel:CONTAINS_STEP]->(s:CookingStep)
RETURN s.name AS step_name, s.description AS description, rel.step_order AS step_order
ORDER BY step_order
""".strip()

RECIPES_BY_CATEGORY_AND_DIFFICULTY = """
MATCH (r:Recipe)-[:BELONGS_TO]->(c:RecipeCategory),
      (r)-[:DIFFICULTY_LEVEL]->(d:DifficultyLevel)
WHERE c.name = $category AND d.name = $difficulty
RETURN r.id AS recipe_id, r.name AS name
ORDER BY name
""".strip()

# 两跳都是有向的 REQUIRES。只有两边指向同一个食材节点时才有行。
RECIPES_SHARING_INGREDIENT_NODE = """
MATCH (src:Recipe {id: $recipe_id})-[:REQUIRES]->(i:Ingredient),
      (other:Recipe)-[:REQUIRES]->(i)
WHERE other.id <> $recipe_id
RETURN other.id AS recipe_id, other.name AS recipe_name, i.name AS ingredient_name
ORDER BY recipe_name, ingredient_name
LIMIT 20
""".strip()

RECIPES_WITH_INGREDIENT_NAMES = """
MATCH (other:Recipe)-[:REQUIRES]->(i:Ingredient)
WHERE i.name IN $names AND other.id <> $recipe_id
RETURN other.name AS recipe_name, i.name AS ingredient_name
ORDER BY recipe_name, ingredient_name
LIMIT 15
""".strip()

RECIPE_PROFILE = """
MATCH (r:Recipe {id: $recipe_id})
RETURN r.id AS recipe_id, r.name AS name, r.category AS category,
       r.difficulty AS difficulty, r.cuisineType AS cuisine_type,
       r.prepTime AS prep_time, r.cookTime AS cook_time,
       r.servings AS servings, r.tags AS tags
""".strip()

CATEGORY_OF_RECIPE = """
MATCH (r:Recipe {id: $recipe_id})-[:BELONGS_TO]->(c:RecipeCategory)
RETURN c.name AS name
""".strip()

DIFFICULTY_OF_RECIPE = """
MATCH (r:Recipe {id: $recipe_id})-[:DIFFICULTY_LEVEL]->(d:DifficultyLevel)
RETURN d.name AS name
""".strip()

COUNT_BY_LABEL = {
    "Recipe": "MATCH (n:Recipe) RETURN count(*) AS total",
    "Ingredient": "MATCH (n:Ingredient) RETURN count(*) AS total",
    "CookingStep": "MATCH (n:CookingStep) RETURN count(*) AS total",
    "RecipeCategory": "MATCH (n:RecipeCategory) RETURN count(*) AS total",
    "DifficultyLevel": "MATCH (n:DifficultyLevel) RETURN count(*) AS total",
}

COUNT_BY_REL = {
    "REQUIRES": "MATCH ()-[r:REQUIRES]->() RETURN count(*) AS total",
    "CONTAINS_STEP": "MATCH ()-[r:CONTAINS_STEP]->() RETURN count(*) AS total",
    "BELONGS_TO": "MATCH ()-[r:BELONGS_TO]->() RETURN count(*) AS total",
    "DIFFICULTY_LEVEL": "MATCH ()-[r:DIFFICULTY_LEVEL]->() RETURN count(*) AS total",
}


def ingredients_of_recipe(recipe_id: int) -> tuple[str, dict[str, Any]]:
    return INGREDIENTS_OF_RECIPE, {"recipe_id": recipe_id}


def steps_of_recipe(recipe_id: int) -> tuple[str, dict[str, Any]]:
    return STEPS_OF_RECIPE, {"recipe_id": recipe_id}


def recipes_by_category_and_difficulty(
    category: str, difficulty: str
) -> tuple[str, dict[str, Any]]:
    return RECIPES_BY_CATEGORY_AND_DIFFICULTY, {
        "category": category,
        "difficulty": difficulty,
    }


def recipes_sharing_ingredient_node(recipe_id: int) -> tuple[str, dict[str, Any]]:
    return RECIPES_SHARING_INGREDIENT_NODE, {"recipe_id": recipe_id}


def recipes_with_ingredient_names(
    recipe_id: int, names: list[str]
) -> tuple[str, dict[str, Any]]:
    return RECIPES_WITH_INGREDIENT_NAMES, {
        "recipe_id": recipe_id,
        "names": list(names),
    }


def recipe_profile(recipe_id: int) -> tuple[str, dict[str, Any]]:
    return RECIPE_PROFILE, {"recipe_id": recipe_id}


def category_of_recipe(recipe_id: int) -> tuple[str, dict[str, Any]]:
    return CATEGORY_OF_RECIPE, {"recipe_id": recipe_id}


def difficulty_of_recipe(recipe_id: int) -> tuple[str, dict[str, Any]]:
    return DIFFICULTY_OF_RECIPE, {"recipe_id": recipe_id}


def sample_read_queries() -> list[str]:
    """测试用来检查的语句，参数只是占位。"""
    queries = [
        ingredients_of_recipe(1)[0],
        steps_of_recipe(1)[0],
        recipes_by_category_and_difficulty("水产", "四星")[0],
        recipes_sharing_ingredient_node(1)[0],
        recipes_with_ingredient_names(1, ["鸡蛋"])[0],
        recipe_profile(1)[0],
        category_of_recipe(1)[0],
        difficulty_of_recipe(1)[0],
        *COUNT_BY_LABEL.values(),
        *COUNT_BY_REL.values(),
    ]
    return queries


def run_query(session, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    result = session.run(query, params or {})
    return [record.data() for record in result]


def count_value(session, query: str) -> int:
    row = run_query(session, query)
    if not row:
        return 0
    return int(row[0]["total"])
