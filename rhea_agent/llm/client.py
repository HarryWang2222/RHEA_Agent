"""LLM 接入层（可替换）。

唯一供应商感知点：``get_chat_model()`` 工厂返回 LangChain ChatModel。
当前实现为 DeepSeek（OpenAI 兼容 API，langchain-openai 的 ChatOpenAI）。
工具层与工作流只依赖返回的 ChatModel 接口，不含任何供应商逻辑。

密钥来源（按优先级）：
1. 环境变量 DEEPSEEK_API_KEY
2. 项目根 .env 文件（python-dotenv 加载，.env 不入库）
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"


def _load_api_key() -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "未找到 DEEPSEEK_API_KEY：请设置环境变量或在 RHEA_Agent/.env 中配置")
    return key


def get_chat_model(model: str | None = None, temperature: float = 0.0,
                   max_tokens: int | None = None, **kwargs):
    """返回配置好的 ChatModel（DeepSeek，OpenAI 兼容）。

    Parameters:
        model: 模型名，默认 deepseek-chat。
        temperature: 采样温度，默认 0.0（确定性优先）。
        max_tokens: 单次响应上限。
    """
    from langchain_openai import ChatOpenAI  # 延迟导入，未装依赖时模块仍可被引用

    return ChatOpenAI(
        model=model or DEFAULT_MODEL,
        api_key=_load_api_key(),
        base_url=os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL),
        temperature=temperature,
        max_tokens=max_tokens,
        **kwargs,
    )
