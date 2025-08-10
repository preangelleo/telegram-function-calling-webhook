#!/usr/bin/env python3
"""
RunPod LLM 大语言模型服务封装函数库 - Ollama 版本
基于 OpenAI API 设计风格，支持智能语言路由

使用方法:
    from runpod_llm_functions import runpod_llm_chat, runpod_llm_configure
    
    # 配置 RunPod 连接
    runpod_llm_configure(use_public=True, pod_id=POD_ID)
    
    # 智能路由：中文使用 Qwen，其他语言使用 Llama
    response = runpod_llm_chat(
        messages=[{"role": "user", "content": "你好，请介绍一下你自己"}],
        voice_language="chinese"  # 或 "english"、""
    )

语言路由规则:
    - voice_language = "chinese" → 使用 Qwen 2.5 3B
    - voice_language = "english" 或其他 → 使用 Llama 3.2 3B
    - voice_language = "" 或 None → 默认使用 Llama 3.2 3B
"""

import requests
import json
import time
import uuid
import os
from typing import Dict, List, Optional, Union, Any, Tuple
from datetime import datetime

# 配置
RUNPOD_HOST = os.getenv("RUNPOD_HOST", "localhost")
RUNPOD_PORT = int(os.getenv("RUNPOD_PORT", "22"))
RUNPOD_USER = "root" 
SSH_KEY_PATH = "~/.ssh/runpod/runpod_key"

# Get required environment variables
OLLAMA_ENGLISH_URL = os.getenv("OLLAMA_ENGLISH_URL")
OLLAMA_CHINESE_URL = os.getenv("OLLAMA_CHINESE_URL")
POD_ID = os.getenv("POD_ID")

# Validate required environment variables
if not OLLAMA_ENGLISH_URL:
    raise ValueError("OLLAMA_ENGLISH_URL environment variable must be set")
if not OLLAMA_CHINESE_URL:
    raise ValueError("OLLAMA_CHINESE_URL environment variable must be set")
if not POD_ID:
    raise ValueError("POD_ID environment variable must be set")

# Ollama 端点配置 - RunPod 可用端口
OLLAMA_PORTS = {
    "english": int(OLLAMA_ENGLISH_URL.split(":")[-1]),    # Llama 3.2 3B (英文/通用)
    "chinese": int(OLLAMA_CHINESE_URL.split(":")[-1]),    # Qwen 2.5 3B (中文)
}
USE_PUBLIC_URL = True  # 默认使用公网访问

# 模型配置
MODELS = {
    "chinese": "qwen2.5:3b",    # 中文模型
    "english": "llama3.2:3b",   # 英文/通用模型
    "default": "llama3.2:3b"    # 默认模型
}

# OpenAI 兼容默认参数
DEFAULT_MODEL = "gpt-3.5-turbo"  # 对外显示，内部会路由到对应模型
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 1.0
DEFAULT_STREAM = False


def _get_ollama_url(language: str = "english"):
    """获取当前使用的 Ollama URL - 根据语言选择不同端口"""
    port = OLLAMA_PORTS.get(language, OLLAMA_PORTS["english"])
    if USE_PUBLIC_URL:
        return f"https://{POD_ID}-{port}.proxy.runpod.net"
    return f"http://localhost:{port}"


def _detect_language(text: str) -> str:
    """
    检测文本语言
    
    Args:
        text: 输入文本
        
    Returns:
        "chinese" 或 "english"
    """
    # 简单的中文检测：包含中文字符则认为是中文
    chinese_chars = 0
    total_chars = len(text.replace(' ', '').replace('\n', ''))
    
    if total_chars == 0:
        return "english"
    
    for char in text:
        if '\u4e00' <= char <= '\u9fff':  # 中文字符范围
            chinese_chars += 1
    
    # 如果中文字符占比超过30%，认为是中文
    if chinese_chars / total_chars > 0.3:
        return "chinese"
    else:
        return "english"


def _select_model(voice_language: Optional[str] = None, content: str = "") -> str:
    """
    根据语言参数和内容选择合适的模型
    
    Args:
        voice_language: 语言标识
        content: 文本内容（用于自动检测）
        
    Returns:
        模型名称
    """
    # 优先使用显式指定的语言
    if voice_language and voice_language.lower() in ["chinese", "中文", "zh", "cn"]:
        return MODELS["chinese"]
    elif voice_language and voice_language.lower() in ["english", "英文", "en", "us"]:
        return MODELS["english"]
    elif voice_language:  # 其他语言都使用英文模型
        return MODELS["english"]
    
    # 如果没有指定语言，自动检测
    if content:
        detected = _detect_language(content)
        return MODELS[detected]
    
    # 默认情况
    return MODELS["default"]


def runpod_llm_configure(**kwargs) -> Dict[str, Any]:
    """
    配置 RunPod LLM 连接参数
    
    Args:
        use_public (bool): 是否使用公网访问
        pod_id (str): Pod ID (用于公网访问)
        
    Returns:
        Dict: 配置结果
    """
    global USE_PUBLIC_URL, POD_ID
    
    if 'use_public' in kwargs:
        USE_PUBLIC_URL = kwargs['use_public']
    
    if 'pod_id' in kwargs:
        POD_ID = kwargs['pod_id']
        
    return {
        "success": True,
        "use_public": USE_PUBLIC_URL,
        "english_url": _get_ollama_url("english"),
        "chinese_url": _get_ollama_url("chinese"),
        "ports": OLLAMA_PORTS,
        "models": MODELS
    }


def runpod_llm_test_connection(**kwargs) -> Dict[str, Any]:
    """
    测试与 Ollama 的连接（测试两个端口）
    
    Returns:
        Dict: 连接状态信息
    """
    results = {}
    
    # 测试两个语言的连接
    for language in ["english", "chinese"]:
        ollama_url = _get_ollama_url(language)
        
        try:
            # 检查 Ollama 服务状态
            response = requests.get(f"{ollama_url}/api/version", timeout=10)
            if response.status_code == 200:
                version_info = response.json()
                
                # 获取可用模型
                models_resp = requests.get(f"{ollama_url}/api/tags", timeout=10)
                models = []
                if models_resp.status_code == 200:
                    tags_data = models_resp.json()
                    for model in tags_data.get("models", []):
                        models.append({
                            "name": model["name"],
                            "size": model.get("size", 0),
                            "modified": model.get("modified_at", "")
                        })
                
                results[language] = {
                    "success": True,
                    "status": "connected",
                    "port": OLLAMA_PORTS[language],
                    "url": ollama_url,
                    "version": version_info.get("version", "unknown"),
                    "models": models
                }
            else:
                results[language] = {
                    "success": False,
                    "status": "error", 
                    "port": OLLAMA_PORTS[language],
                    "message": f"HTTP {response.status_code}",
                    "url": ollama_url
                }
        except Exception as e:
            results[language] = {
                "success": False,
                "status": "error",
                "port": OLLAMA_PORTS[language],
                "message": str(e),
                "url": ollama_url
            }
    
    # 汇总结果
    all_success = all(result["success"] for result in results.values())
    
    return {
        "success": all_success,
        "status": "connected" if all_success else "partial",
        "results": results,
        "available_models": MODELS
    }


def runpod_llm_chat(**kwargs) -> Dict[str, Any]:
    """
    OpenAI 风格的聊天完成接口，支持智能语言路由
    
    Args:
        messages (List[Dict]): 对话消息列表，格式：[{"role": "user", "content": "text"}]
        model (str): 模型名称，可选（会被语言路由覆盖）
        voice_language (str): 语言标识 - "chinese"/"english"/其他，可选
        max_tokens (int): 最大生成token数，默认1024
        temperature (float): 随机性控制，0-2，默认0.7
        top_p (float): 核采样参数，0-1，默认1.0
        stream (bool): 是否流式输出，默认False
        
    语言路由规则:
        - voice_language="chinese" → qwen2.5:3b
        - voice_language="english"或其他 → llama3.2:3b  
        - 未指定则自动检测内容语言
        
    Returns:
        Dict: OpenAI 风格的响应格式
    """
    # 提取参数
    messages = kwargs.get('messages', [])
    model = kwargs.get('model', DEFAULT_MODEL)
    voice_language = kwargs.get('voice_language')
    max_tokens = kwargs.get('max_tokens', DEFAULT_MAX_TOKENS)
    temperature = kwargs.get('temperature', DEFAULT_TEMPERATURE)
    top_p = kwargs.get('top_p', DEFAULT_TOP_P)
    stream = kwargs.get('stream', DEFAULT_STREAM)
    
    if not messages:
        return {
            "success": False,
            "error": "messages parameter is required",
            "code": "invalid_request"
        }
    
    # 提取最后一条用户消息用于语言检测
    user_content = ""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            user_content = msg.get("content", "")
            break
    
    # 选择合适的模型
    selected_model = _select_model(voice_language, user_content)
    
    # 构建 Ollama 请求格式
    ollama_messages = []
    for msg in messages:
        ollama_messages.append({
            "role": msg.get("role", "user"),
            "content": msg.get("content", "")
        })
    
    ollama_payload = {
        "model": selected_model,
        "messages": ollama_messages,
        "stream": stream,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": max_tokens
        }
    }
    
    # 根据选择的模型确定语言类型
    language_type = "chinese" if selected_model == MODELS["chinese"] else "english"
    ollama_url = _get_ollama_url(language_type)
    request_id = str(uuid.uuid4())
    
    try:
        start_time = time.time()
        
        # 发送请求到 Ollama
        response = requests.post(
            f"{ollama_url}/api/chat",
            json=ollama_payload,
            timeout=120,  # LLM 响应可能较慢
            stream=stream
        )
        
        if response.status_code == 200:
            if stream:
                # 流式输出处理
                return {
                    "success": True,
                    "stream": True,
                    "response": response,
                    "model_used": selected_model,
                    "language_detected": "chinese" if selected_model == MODELS["chinese"] else "english"
                }
            else:
                # 非流式输出
                result = response.json()
                elapsed_time = time.time() - start_time
                
                # 转换为 OpenAI 格式
                content = result.get("message", {}).get("content", "")
                
                return {
                    "success": True,
                    "id": f"chatcmpl-{request_id}",
                    "object": "chat.completion",
                    "created": int(start_time),
                    "model": model,  # 返回用户请求的模型名
                    "model_used": selected_model,  # 实际使用的模型
                    "language_detected": "chinese" if selected_model == MODELS["chinese"] else "english",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": content
                            },
                            "finish_reason": "stop"
                        }
                    ],
                    "usage": {
                        "prompt_tokens": result.get("prompt_eval_count", 0),
                        "completion_tokens": result.get("eval_count", 0),
                        "total_tokens": result.get("prompt_eval_count", 0) + result.get("eval_count", 0)
                    },
                    "response_time": elapsed_time
                }
        else:
            return {
                "success": False,
                "error": f"HTTP {response.status_code}",
                "message": response.text,
                "code": "api_error"
            }
            
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to connect to Ollama",
            "code": "connection_error"
        }


def runpod_llm_simple_chat(prompt: str, voice_language: str = None) -> str:
    """
    简化的聊天接口，直接返回文本响应 - 专为 Telegram Bot 设计
    
    Args:
        prompt (str): 用户输入
        voice_language (str): 语言标识，可选 ("chinese"/"english")
        
    Returns:
        str: AI 响应文本
    """
    if not prompt:
        return "Error: prompt is required"
    
    # 转换为消息格式
    messages = [{"role": "user", "content": prompt}]
    
    # 调用完整接口
    result = runpod_llm_chat(
        messages=messages,
        voice_language=voice_language,
        max_tokens=1024,
        temperature=0.7
    )
    
    if result.get('success'):
        return result['choices'][0]['message']['content']
    else:
        return f"Error: {result.get('error', 'Unknown error')}"


def runpod_llm_chat_with_auto_detect(prompt: str) -> str:
    """
    自动检测语言的简化聊天接口 - 专为 Telegram Bot 设计
    
    Args:
        prompt (str): 用户输入
        
    Returns:
        str: AI 响应文本
    """
    return runpod_llm_simple_chat(prompt, voice_language=None)


def runpod_llm_get_models(**kwargs) -> Dict[str, Any]:
    """
    获取可用模型列表 (OpenAI 格式)
    
    Returns:
        Dict: 模型列表
    """
    ollama_url = _get_ollama_url()
    
    try:
        response = requests.get(f"{ollama_url}/api/tags", timeout=10)
        if response.status_code == 200:
            data = response.json()
            models = []
            
            # 添加 OpenAI 兼容的模型名
            models.append({
                "id": "gpt-3.5-turbo",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "runpod-ollama",
                "description": "智能路由模型 (中文→Qwen, 英文→Llama)"
            })
            
            # 添加实际的 Ollama 模型
            for model in data.get("models", []):
                models.append({
                    "id": model["name"],
                    "object": "model", 
                    "created": int(time.time()),
                    "owned_by": "ollama",
                    "size": model.get("size", 0)
                })
            
            return {
                "success": True,
                "object": "list",
                "data": models
            }
    except:
        pass
    
    # 默认返回
    return {
        "success": True,
        "object": "list",
        "data": [
            {
                "id": "gpt-3.5-turbo",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "runpod-ollama",
                "description": "智能路由模型"
            }
        ]
    }


def runpod_llm_test_language_routing(**kwargs) -> Dict[str, Any]:
    """
    测试语言路由功能
    
    Returns:
        Dict: 测试结果
    """
    test_cases = [
        {
            "content": "你好，请介绍一下你自己",
            "voice_language": "chinese",
            "expected_model": MODELS["chinese"]
        },
        {
            "content": "Hello, please introduce yourself",
            "voice_language": "english", 
            "expected_model": MODELS["english"]
        },
        {
            "content": "What is artificial intelligence?",
            "voice_language": None,  # 自动检测
            "expected_model": MODELS["english"]
        },
        {
            "content": "人工智能是什么？",
            "voice_language": None,  # 自动检测
            "expected_model": MODELS["chinese"]
        }
    ]
    
    results = []
    
    for i, case in enumerate(test_cases):
        selected = _select_model(case["voice_language"], case["content"])
        success = selected == case["expected_model"]
        
        results.append({
            "test_case": i + 1,
            "content": case["content"],
            "voice_language": case["voice_language"],
            "expected_model": case["expected_model"],
            "selected_model": selected,
            "success": success
        })
    
    all_passed = all(r["success"] for r in results)
    
    return {
        "success": True,
        "all_tests_passed": all_passed,
        "test_results": results,
        "summary": f"Passed: {sum(r['success'] for r in results)}/{len(results)}"
    }


# 导出的函数列表
__all__ = [
    'runpod_llm_configure',
    'runpod_llm_test_connection',
    'runpod_llm_chat',
    'runpod_llm_simple_chat', 
    'runpod_llm_get_models',
    'runpod_llm_test_language_routing'
]


# 示例使用
if __name__ == "__main__":
    print("RunPod LLM Functions 测试")
    print("=" * 60)
    
    # 配置公网访问
    print("配置公网访问...")
    config = runpod_llm_configure(use_public=True, pod_id=POD_ID)
    print(json.dumps(config, indent=2, ensure_ascii=False))
    
    # 测试连接
    print("\n测试连接...")
    connection = runpod_llm_test_connection()
    print(json.dumps(connection, indent=2, ensure_ascii=False))
    
    # 测试语言路由
    print("\n测试语言路由...")
    routing_test = runpod_llm_test_language_routing()
    print(json.dumps(routing_test, indent=2, ensure_ascii=False))
    
    if connection['success']:
        # 测试中文对话
        print("\n测试中文对话...")
        result_zh = runpod_llm_chat(
            messages=[{"role": "user", "content": "你好，请用一句话介绍一下你自己"}],
            voice_language="chinese",
            max_tokens=100
        )
        print(json.dumps(result_zh, indent=2, ensure_ascii=False))
        
        # 测试英文对话
        print("\n测试英文对话...")
        result_en = runpod_llm_chat(
            messages=[{"role": "user", "content": "Hello, please introduce yourself in one sentence"}],
            voice_language="english",
            max_tokens=100
        )
        print(json.dumps(result_en, indent=2, ensure_ascii=False))
        
        # 测试自动检测
        print("\n测试自动语言检测...")
        result_auto = runpod_llm_simple_chat(
            prompt="人工智能的发展历史如何？",
            max_tokens=100
        )
        print(f"自动检测结果: {result_auto}")