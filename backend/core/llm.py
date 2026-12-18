"""第 2 步：连接阿里云百炼对话大模型与向量模型。

在 VS Code 中配置好 backend/.env 后，可直接点击右上角 ▶ 运行本文件进行测试。
"""

import sys
from pathlib import Path

# 保证在任何目录（或点击 VS Code 运行按钮）执行本文件时都能正确导入 core.*
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from core.config import (
    DASHSCOPE_BASE_URL,
    EMBEDDING_MODEL,
    LLM_MODEL,
    VL_MODEL,
    check_api_key,
)


def get_llm(
    model_name: str | None = None,
    temperature: float = 0.2,
    enable_thinking: bool = False,
) -> ChatOpenAI:
    """获取阿里云百炼对话大模型实例（默认对 qwen3 系列关闭慢速思考模式以提速省 Token）。"""
    api_key = check_api_key()
    target_model = model_name or LLM_MODEL
    kwargs: dict = {
        "model": target_model,
        "api_key": api_key,
        "base_url": DASHSCOPE_BASE_URL,
        "temperature": temperature,
        "max_retries": 5,
    }
    lower_name = target_model.lower()
    if "qwen3" in lower_name and "vl" not in lower_name and "ocr" not in lower_name:
        kwargs["extra_body"] = {"enable_thinking": bool(enable_thinking)}
    return ChatOpenAI(**kwargs)


def get_embeddings() -> OpenAIEmbeddings:
    """获取阿里云百炼向量模型实例（用于将论文段落转为向量存入 ChromaDB）。"""
    api_key = check_api_key()
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=api_key,
        base_url=DASHSCOPE_BASE_URL,
        # 必加：阿里云百炼兼容接口要求传入原始文本字符串，不能先转成 token 数字数组
        check_embedding_ctx_length=False,
        # 必加：text-embedding-v3 单次请求最多批量处理 10 条文本，防止大批量入库报错
        chunk_size=10,
        max_retries=5,
    )


def get_vision_llm(model_name: str | None = None) -> ChatOpenAI:
    """获取阿里云百炼多模态视觉大模型实例（用于复杂 PDF 实验表格看图提取）。"""
    api_key = check_api_key()
    return ChatOpenAI(
        model=model_name or VL_MODEL,
        api_key=api_key,
        base_url=DASHSCOPE_BASE_URL,
        temperature=0.0,
        max_retries=3,
    )


if __name__ == "__main__":
    try:
        check_api_key()
    except ValueError as err:
        print(f"⚠️ 配置提示：\n{err}")
        sys.exit(1)

    print("1. 正在测试阿里云百炼对话大模型...")
    llm = get_llm()
    reply = llm.invoke("你好！请用一句话介绍什么是开放集识别（Open-Set Recognition）。")
    print("模型回复：", reply.content)

    print("\n2. 正在测试阿里云百炼向量模型...")
    emb = get_embeddings()
    vector = emb.embed_query("Hyperspherical feature learning for open-set recognition")
    print(f"向量生成成功！维度：{len(vector)}，前 5 位：{vector[:5]}")
