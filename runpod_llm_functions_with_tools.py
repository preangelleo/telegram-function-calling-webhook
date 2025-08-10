#!/usr/bin/env python3
"""
RunPod LLM Functions with Tool Calling Support
基于 Ollama Function Calling 的智能路由系统

主要功能：
1. 智能语言路由 (英文→Llama, 中文→Qwen)
2. 本地图像生成 (Uncensored models)
3. Function Calling 自动意图识别
4. Telegram Bot 集成支持

使用方法:
    from runpod_llm_functions_with_tools import runpod_llm_chat_with_tools
    
    response = runpod_llm_chat_with_tools(
        prompt="Generate an image of a sunset over mountains",
        user_id="12345"
    )
"""

import requests
import json
import time
import uuid
import os
from typing import Dict, List, Optional, Union, Any, Tuple
from datetime import datetime

# 导入现有的函数库
from runpod_llm_functions import (
    runpod_llm_configure, 
    runpod_llm_chat, 
    runpod_llm_simple_chat,
    _get_ollama_url,
    _detect_language,
    MODELS
)

# 导入图像生成函数
try:
    from runpod_functions import (
        runpod_configure,
        runpod_generate_and_wait,
        runpod_download_image
    )
    IMAGE_GENERATION_AVAILABLE = True
except ImportError:
    IMAGE_GENERATION_AVAILABLE = False
    print("Warning: runpod_functions not available, image generation disabled")

# 配置
OLLAMA_FUNCTION_CALLING_MODEL = "llama3.2:3b"  # 使用英文模型作为主路由
FUNCTION_CALLING_TEMPERATURE = 0.1  # 较低温度确保稳定的函数调用
POD_ID = os.getenv("POD_ID")
if not POD_ID:
    raise ValueError("POD_ID environment variable must be set")

# 定义可用的工具函数
AVAILABLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "chat_with_qwen",
            "description": "Process Chinese language queries using Qwen 2.5 model. Use this for Chinese text, conversations, or when user asks in Chinese. ALWAYS include the user's original message as the prompt parameter.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "REQUIRED: The user's original message or question to process. Must not be empty.",
                        "minLength": 1
                    },
                    "context": {
                        "type": "string", 
                        "description": "Additional context if needed",
                        "default": ""
                    }
                },
                "required": ["prompt"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function", 
        "function": {
            "name": "generate_image",
            "description": "Generate images using local uncensored AI models. Use this when user asks to create, generate, draw, make, send, show, or produce images/pictures/photos. Handles all visual content requests including artistic, realistic, or creative imagery.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Detailed description of the image to generate"
                    },
                    "width": {
                        "type": "integer",
                        "description": "Image width in pixels",
                        "default": 1024
                    },
                    "height": {
                        "type": "integer", 
                        "description": "Image height in pixels",
                        "default": 1024
                    },
                    "model": {
                        "type": "string",
                        "description": "Model to use for generation",
                        "enum": ["flux1-schnell-fp8.safetensors", "flux1-schnell-uncensored.safetensors", "sd_xl_base_1.0.safetensors"],
                        "default": "flux1-schnell-uncensored.safetensors"
                    },
                    "enable_nsfw": {
                        "type": "boolean",
                        "description": "Allow uncensored content generation",
                        "default": True
                    }
                },
                "required": ["prompt"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "process_general_query", 
            "description": "Process general English queries, questions, or conversations using Llama model. Use for English text, general knowledge, coding, explanations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "The English text or question to process"
                    },
                    "conversation_history": {
                        "type": "array",
                        "description": "Previous conversation context",
                        "default": []
                    }
                },
                "required": ["prompt"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time. Use when user asks about time, date, or current moment.",
            "parameters": {
                "type": "object", 
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "Timezone (optional)",
                        "default": "UTC"
                    }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_voice",
            "description": "Generate voice/audio from text using AI text-to-speech. Use when user asks to: create voice, generate audio, convert text to speech, read aloud, speak, say something, create TTS, make audio, or generate speech. Supports emotion control.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to convert to speech",
                        "minLength": 1
                    },
                    "emotion": {
                        "type": "string",
                        "description": "Emotional tone for the voice",
                        "enum": ["neutral", "excited", "calm", "dramatic", "sad"],
                        "default": "neutral"
                    },
                    "language": {
                        "type": "string",
                        "description": "Language hint (auto-detected if not specified)",
                        "enum": ["english", "chinese", "auto"],
                        "default": "auto"
                    }
                },
                "required": ["text"]
            }
        }
    }
]


def execute_tool_function(function_name: str, arguments: dict, user_context: dict = None, original_user_prompt: str = None) -> dict:
    """
    执行具体的工具函数
    
    Args:
        function_name: 函数名称
        arguments: 函数参数
        user_context: 用户上下文信息
        original_user_prompt: 用户的原始输入（作为 fallback）
        
    Returns:
        Dict: 执行结果
    """
    # print(f"[DEBUG] Executing function: {function_name} with arguments: {arguments}")
    
    try:
        if function_name == "chat_with_qwen":
            # 使用 Qwen 处理中文查询
            prompt = arguments.get("prompt", "")
            context = arguments.get("context", "")
            
            # Enhanced debugging
            print(f"[DEBUG] chat_with_qwen called with arguments: {arguments}")
            print(f"[DEBUG] Original user prompt: '{original_user_prompt}'")
            print(f"[DEBUG] Extracted prompt: '{prompt}' (type: {type(prompt)}, length: {len(prompt) if prompt else 0})")
            print(f"[DEBUG] Extracted context: '{context}' (type: {type(context)})")
            
            # FALLBACK MECHANISM: 如果 prompt 为空，使用原始用户输入
            if not prompt and original_user_prompt:
                print(f"[FALLBACK] Using original user prompt as fallback: '{original_user_prompt}'")
                prompt = original_user_prompt
            
            if not prompt:
                print(f"[ERROR] Empty prompt for chat_with_qwen! Full arguments dump: {json.dumps(arguments, indent=2)}")
                print(f"[ERROR] Original user prompt was also empty: '{original_user_prompt}'")
                return {
                    "success": False,
                    "type": "error",
                    "error": "Prompt is required for Chinese chat"
                }
            
            if context:
                full_prompt = f"{context}\n\n{prompt}"
            else:
                full_prompt = prompt
                
            response = runpod_llm_simple_chat(
                prompt=full_prompt,
                voice_language="chinese"
            )
            
            return {
                "success": True,
                "type": "text_response",
                "content": response,
                "model_used": "qwen2.5:3b",
                "language": "chinese"
            }
            
        elif function_name == "generate_image":
            # 生成图像
            if not IMAGE_GENERATION_AVAILABLE:
                return {
                    "success": False,
                    "error": "Image generation is not available",
                    "type": "error"
                }
                
            prompt = arguments.get("prompt", "")
            width = arguments.get("width", 1024)
            height = arguments.get("height", 1024) 
            model = arguments.get("model", "flux1-schnell-uncensored.safetensors")
            enable_nsfw = arguments.get("enable_nsfw", True)
            
            # Send notification if callback is available
            if user_context and 'notification_callback' in user_context:
                user_context['notification_callback']('image_generation', prompt)
            
            # 配置 RunPod 图像生成
            runpod_configure(use_public=True, pod_id=POD_ID)
            
            # 生成图像
            result = runpod_generate_and_wait(
                prompt=prompt,
                model=model,
                width=width,
                height=height,
                enable_safety=not enable_nsfw  # enable_safety 与 enable_nsfw 相反
            )
            
            if result.get('success'):
                # 尝试下载图像
                images_info = []
                for img in result.get('images', []):
                    download_result = runpod_download_image(filename=img.get('filename'))
                    if download_result.get('success'):
                        images_info.append({
                            "filename": img.get('filename'),
                            "local_path": download_result.get('local_path'),
                            "url": img.get('url', '')
                        })
                
                return {
                    "success": True,
                    "type": "image_generation",
                    "content": f"Successfully generated image: {prompt}",
                    "images": images_info,
                    "model_used": model,
                    "generation_time": result.get('elapsed_time', 0)
                }
            else:
                return {
                    "success": False,
                    "error": result.get('error', 'Image generation failed'),
                    "type": "error"
                }
                
        elif function_name == "process_general_query":
            # 使用 Llama 处理英文查询
            prompt = arguments.get("prompt", "")
            conversation_history = arguments.get("conversation_history", [])
            
            # 构建完整的消息历史
            messages = []
            if conversation_history:
                messages.extend(conversation_history)
            messages.append({"role": "user", "content": prompt})
            
            result = runpod_llm_chat(
                messages=messages,
                voice_language="english",
                max_tokens=1024,
                temperature=0.7
            )
            
            if result.get('success'):
                content = result['choices'][0]['message']['content']
                return {
                    "success": True,
                    "type": "text_response", 
                    "content": content,
                    "model_used": "llama3.2:3b",
                    "language": "english"
                }
            else:
                return {
                    "success": False,
                    "error": result.get('error', 'Query processing failed'),
                    "type": "error"
                }
                
        elif function_name == "get_current_time":
            # 获取当前时间
            timezone = arguments.get("timezone", "UTC")
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            return {
                "success": True,
                "type": "text_response",
                "content": f"Current time ({timezone}): {current_time}",
                "timestamp": current_time,
                "model_used": "System",
                "language": "info"
            }
        
        elif function_name == "generate_voice":
            # Generate voice using Chatterbox TTS
            text = arguments.get("text", "")
            emotion = arguments.get("emotion", "neutral")
            language = arguments.get("language", "auto")
            
            if not text:
                return {
                    "success": False,
                    "type": "error",
                    "error": "Text is required for voice generation"
                }
            
            # Send notification if callback is available
            if user_context and 'notification_callback' in user_context:
                user_context['notification_callback']('voice_generation', text)
            
            # Import voice generation function
            try:
                from telegram_webhook_handler import generate_voice
                
                # Generate voice
                # Map emotion to parameters if using advanced API
                params = {}
                if emotion != "neutral":
                    params = {"emotion": emotion}
                    
                success, result, info = generate_voice(text, format="mp3")
                
                if success:
                    return {
                        "success": True,
                        "type": "voice_generation",
                        "file_path": result,
                        "filename": info.get("filename", ""),
                        "char_count": info.get("char_count", 0),
                        "generation_time": info.get("generation_time", 0),
                        "emotion": emotion,
                        "text": text[:100] + "..." if len(text) > 100 else text
                    }
                else:
                    return {
                        "success": False,
                        "type": "error", 
                        "error": f"Voice generation failed: {result}"
                    }
                    
            except ImportError:
                # Fallback if telegram handler not available
                return {
                    "success": False,
                    "type": "error",
                    "error": "Voice generation service not available"
                }
            
        else:
            return {
                "success": False,
                "error": f"Unknown function: {function_name}",
                "type": "error"
            }
            
    except Exception as e:
        return {
            "success": False,
            "error": f"Function execution error: {str(e)}",
            "type": "error"
        }


def runpod_llm_chat_with_tools(prompt: str, user_id: str = None, conversation_history: list = None) -> dict:
    """
    主入口函数：带 Function Calling 的智能 LLM 路由
    
    Args:
        prompt: 用户输入
        user_id: 用户ID（可选）
        conversation_history: 对话历史（可选）
        
    Returns:
        Dict: 处理结果
    """
    if not prompt:
        return {
            "success": False,
            "error": "Prompt is required",
            "type": "error"
        }
    
    # 构建系统提示，教会模型如何使用工具
    system_prompt = """You are an intelligent AI assistant with access to various tools. Based on the user's request, determine which tool to use:

1. If the user writes in Chinese or asks for Chinese language processing, use 'chat_with_qwen'

2. If the user asks to generate, create, draw, make, or send images/pictures/photos, use 'generate_image'
   - Keywords: generate, create, draw, make, send, show, produce
   - Objects: image, picture, photo, pic, artwork, illustration
   - Examples: "send me a picture", "create an image", "draw something", "generate a photo"
   - Always use 'generate_image' for ANY visual content request

3. If the user asks about current time or date, use 'get_current_time'

4. For general English queries, explanations, coding, knowledge questions, or casual conversation, use 'process_general_query'
   - This includes: simple replies like "ok", "thanks", "yes", "no", "hello", "how are you"
   - Casual conversation, greetings, acknowledgments
   - Questions, requests for explanations, help, or information

IMPORTANT: 
- Always prioritize image generation requests. If user mentions pictures, images, or visual content, use 'generate_image'
- For ANY English text that doesn't fit categories 1-3, use 'process_general_query'
- Simple responses like "ok thanks" should use 'process_general_query' with the user's exact message as prompt"""

    try:
        # 使用 Ollama Function Calling
        ollama_url = _get_ollama_url("english")  # 使用英文端口作为主路由
        
        request_payload = {
            "model": OLLAMA_FUNCTION_CALLING_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            "tools": AVAILABLE_TOOLS,
            "stream": False,
            "options": {
                "temperature": FUNCTION_CALLING_TEMPERATURE
            }
        }
        
        response = requests.post(
            f"{ollama_url}/api/chat",
            json=request_payload,
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            message = result.get("message", {})
            
            # 检查是否有工具调用
            if "tool_calls" in message and message["tool_calls"]:
                tool_call = message["tool_calls"][0]
                function_name = tool_call["function"]["name"]
                function_args = tool_call["function"]["arguments"]
                
                # 解析参数（如果是字符串格式）
                print(f"[DEBUG] Raw function_args from Ollama: {function_args} (type: {type(function_args)})")
                print(f"[DEBUG] Original user prompt: '{prompt}'")
                
                if isinstance(function_args, str):
                    try:
                        function_args = json.loads(function_args)
                        print(f"[DEBUG] Successfully parsed JSON function_args: {function_args}")
                    except json.JSONDecodeError:
                        print(f"[WARNING] Failed to parse function arguments: {function_args}")
                        # 如果解析失败，尝试将原始prompt作为参数
                        function_args = {"prompt": prompt}
                        print(f"[DEBUG] Using fallback function_args: {function_args}")
                
                # 确保prompt参数存在且不为空
                if ("prompt" not in function_args or not function_args.get("prompt")) and prompt:
                    function_args["prompt"] = prompt
                    print(f"[DEBUG] Added/fixed missing/empty prompt to function_args: {function_args}")
                
                print(f"[DEBUG] Final function_args before execution: {function_args}")
                
                # 执行工具函数
                tool_result = execute_tool_function(
                    function_name, 
                    function_args,
                    {"user_id": user_id, "conversation_history": conversation_history},
                    original_user_prompt=prompt  # 传递原始用户输入作为 fallback
                )
                
                # 构建最终响应
                return {
                    "success": True,
                    "type": "function_call_result",
                    "user_prompt": prompt,
                    "function_called": function_name,
                    "function_arguments": function_args,
                    "result": tool_result,
                    "processing_time": time.time()
                }
                
            else:
                # 没有工具调用，直接返回模型响应
                content = message.get("content", "I'm not sure how to help with that.")
                
                return {
                    "success": True,
                    "type": "direct_response",
                    "content": content,
                    "model_used": OLLAMA_FUNCTION_CALLING_MODEL
                }
                
        else:
            return {
                "success": False,
                "error": f"HTTP {response.status_code}: {response.text}",
                "type": "api_error"
            }
            
    except Exception as e:
        return {
            "success": False,
            "error": f"Function calling error: {str(e)}",
            "type": "system_error"
        }


def format_response_for_telegram(result: dict) -> str:
    """
    格式化响应结果，适合 Telegram Bot 显示
    
    Args:
        result: runpod_llm_chat_with_tools 的返回结果
        
    Returns:
        str: 格式化的文本响应
    """
    if not result.get("success"):
        return f"❌ 错误: {result.get('error', 'Unknown error')}"
    
    if result.get("type") == "function_call_result":
        function_result = result.get("result", {})
        
        if function_result.get("type") == "text_response":
            # 文本响应
            content = function_result.get("content", "")
            model_used = function_result.get("model_used", "")
            language = function_result.get("language", "")
            
            return f"{content}\n\n🤖 {model_used} ({language})"
            
        elif function_result.get("type") == "image_generation":
            # 图像生成响应
            content = function_result.get("content", "")
            images = function_result.get("images", [])
            model_used = function_result.get("model_used", "")
            generation_time = function_result.get("generation_time", 0)
            
            response = f"🎨 {content}\n\n"
            if images:
                response += f"📁 Generated {len(images)} image(s):\n"
                for img in images:
                    response += f"• {img.get('filename', 'image')}\n"
            
            response += f"\n🤖 {model_used} ({generation_time:.1f}s)"
            return response
            
        elif function_result.get("type") == "error":
            return f"❌ 函数执行错误: {function_result.get('error', 'Unknown error')}"
            
    elif result.get("type") == "direct_response":
        # 直接响应
        content = result.get("content", "")
        model_used = result.get("model_used", "")
        return f"{content}\n\n🤖 {model_used}"
    
    return "🤔 未知的响应类型"


def test_function_calling_system():
    """
    测试 Function Calling 系统
    """
    print("🧪 测试 RunPod LLM Function Calling 系统")
    print("=" * 60)
    
    # 配置系统
    print("📡 配置系统...")
    runpod_llm_configure(use_public=True, pod_id=POD_ID)
    if IMAGE_GENERATION_AVAILABLE:
        runpod_configure(use_public=True, pod_id=POD_ID)
    
    test_cases = [
        {
            "name": "中文对话测试",
            "prompt": "你好，请介绍一下你自己",
            "expected_function": "chat_with_qwen"
        },
        {
            "name": "英文对话测试", 
            "prompt": "Hello, can you explain what artificial intelligence is?",
            "expected_function": "process_general_query"
        },
        {
            "name": "图像生成测试",
            "prompt": "Generate an image of a beautiful sunset over mountains",
            "expected_function": "generate_image"
        },
        {
            "name": "时间查询测试",
            "prompt": "What time is it now?",
            "expected_function": "get_current_time"
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n🧪 测试 {i}: {test_case['name']}")
        print(f"输入: {test_case['prompt']}")
        print("-" * 40)
        
        result = runpod_llm_chat_with_tools(
            prompt=test_case['prompt'],
            user_id=f"test_user_{i}"
        )
        
        # 显示结果
        if result.get("success"):
            if result.get("type") == "function_call_result":
                function_called = result.get("function_called", "unknown")
                print(f"✅ 调用函数: {function_called}")
                print(f"预期函数: {test_case['expected_function']}")
                print(f"匹配: {'✅' if function_called == test_case['expected_function'] else '❌'}")
                
                # 显示 Telegram 格式响应
                telegram_response = format_response_for_telegram(result)
                print(f"Telegram 响应:\n{telegram_response}")
                
            else:
                print(f"📝 直接响应: {result.get('content', '')}")
        else:
            print(f"❌ 失败: {result.get('error', 'Unknown error')}")
        
        print("-" * 40)
        time.sleep(1)  # 避免请求过于频繁


# 导出函数
__all__ = [
    'runpod_llm_chat_with_tools',
    'format_response_for_telegram', 
    'test_function_calling_system',
    'AVAILABLE_TOOLS'
]


# 示例使用
if __name__ == "__main__":
    test_function_calling_system()