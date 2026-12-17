"""读取 HydraDB 连接和可选的生成模型配置。"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase

load_dotenv()


@dataclass(frozen=True)
class AppConfig:
    uri: str
    user: str
    token: str
    database: str
    llm_api_key: str
    llm_base_url: str
    llm_model: str

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key)


def load_config() -> AppConfig:
    moonshot = os.getenv("MOONSHOT_API_KEY", "").strip()
    aihub = os.getenv("AIHUBMIX_API_KEY", "").strip()
    explicit = os.getenv("LLM_API_KEY", "").strip()
    key = explicit or aihub or moonshot or os.getenv("OPENAI_API_KEY", "").strip()

    base = os.getenv("LLM_BASE_URL", "").strip()
    if not base:
        if moonshot and not (aihub or explicit):
            base = "https://api.moonshot.cn/v1"
        else:
            base = "https://aihubmix.com/v1"

    model = os.getenv("LLM_MODEL", "").strip()
    if not model:
        model = "kimi-k2-0711-preview" if "moonshot" in base else "gpt-4o-mini"

    user = os.getenv("HYDRADB_USER", "neo4j").strip() or "neo4j"
    database = os.getenv("HYDRADB_DATABASE", "default").strip() or "default"
    return AppConfig(
        uri=os.getenv("HYDRADB_URI", "neo4j://127.0.0.1:7687").strip(),
        user=user,
        token=os.getenv("HYDRADB_TOKEN", "local-development-token-32-bytes").strip(),
        database=database,
        llm_api_key=key,
        llm_base_url=base,
        llm_model=model,
    )


def open_driver(config: AppConfig) -> Driver:
    return GraphDatabase.driver(config.uri, auth=(config.user, config.token))
