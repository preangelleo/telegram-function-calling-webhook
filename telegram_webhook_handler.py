#!/usr/bin/env python3
"""
Telegram Webhook 处理器 - 完整业务逻辑
包含 Function Calling、图片生成、多语言路由等所有功能
"""

import os
import sys
import logging
import time
import re
import requests
from datetime import datetime
from typing import Dict, List
from pathlib import Path

logger = logging.getLogger(__name__)

# 加载环境变量
try:
    from dotenv import load_dotenv
    env_paths = [
        '/workspace/Animation/runpod/.env',
        '/workspace/Animation/.env',
        os.path.join(os.path.dirname(__file__), '.env')
    ]
    for env_path in env_paths:
        if Path(env_path).exists():
            load_dotenv(env_path)
            if os.getenv("TELEGRAM_BOT_APIKEY_ANIMAGENT"):
                break
except ImportError:
    pass

# 导入新的 Function Calling 系统
sys.path.append('/workspace/Animation/runpod')
sys.path.append('/Users/lgg/coding/sumatman/runpod')

try:
    from runpod_llm_functions_with_tools import (
        runpod_llm_chat_with_tools,
        runpod_llm_configure
    )
    FUNCTION_CALLING_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Function calling not available: {e}")
    FUNCTION_CALLING_AVAILABLE = False

# 导入直接调用的函数
try:
    from runpod_llm_functions import (
        runpod_llm_simple_chat,
        runpod_llm_chat
    )
    from runpod_functions import (
        runpod_configure,
        runpod_generate_and_wait,
        runpod_download_image
    )
    DIRECT_FUNCTIONS_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Direct functions not available: {e}")
    DIRECT_FUNCTIONS_AVAILABLE = False

# Bot configuration
BOT_TOKEN = os.getenv("TELEGRAM_BOT_APIKEY_ANIMAGENT")

# Chatterbox voice generation functions (integrated)
CHATTERBOX_AVAILABLE = False
CHATTERBOX_API_URL = os.getenv("CHATTERBOX_API_URL")
if not CHATTERBOX_API_URL:
    raise ValueError("CHATTERBOX_API_URL environment variable must be set")

def check_chatterbox_health():
    """Check if Chatterbox API service is healthy"""
    try:
        import requests
        response = requests.get(f"{CHATTERBOX_API_URL}/health", timeout=2)
        return response.status_code == 200
    except:
        return False

def generate_voice(text, format="mp3"):
    """Generate voice using Chatterbox TTS"""
    try:
        import requests
        import os
        import time
        
        # Check service health first
        if not check_chatterbox_health():
            return False, "Chatterbox service is not available", {}
        
        # Prepare request data
        data = {
            "text": text,
            "format": format
        }
        
        # Send generation request
        response = requests.post(
            f"{CHATTERBOX_API_URL}/generate",
            json=data,
            timeout=30
        )
        
        if response.status_code != 200:
            return False, f"API error: {response.text}", {}
        
        result = response.json()
        if not result.get("success"):
            return False, result.get("error", "Unknown error"), {}
        
        # Download the generated file
        filename = result["filename"]
        download_response = requests.get(
            f"{CHATTERBOX_API_URL}/download/{filename}",
            timeout=10
        )
        
        if download_response.status_code != 200:
            return False, "Failed to download audio file", {}
        
        # Save to local file
        local_path = f"/tmp/{filename}"
        with open(local_path, "wb") as f:
            f.write(download_response.content)
        
        # Return success with file info
        return True, local_path, {
            "filename": filename,
            "char_count": result["char_count"],
            "generation_time": result["generation_time"],
            "format": result["format"],
            "parameters": result.get("parameters", {})
        }
        
    except Exception as e:
        return False, str(e), {}

def cleanup_audio_file(file_path):
    """Clean up temporary audio file"""
    try:
        import os
        if os.path.exists(file_path):
            os.remove(file_path)
    except:
        pass

# Check if Chatterbox is available at startup
try:
    if check_chatterbox_health():
        CHATTERBOX_AVAILABLE = True
        logger.info("Chatterbox TTS service is available")
    else:
        logger.warning("Chatterbox TTS service is not available")
except:
    pass

def send_telegram_message(chat_id, text):
    """发送消息到 Telegram"""
    if not BOT_TOKEN:
        logger.error("Bot token not configured")
        return False
        
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    data = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "Markdown"
    }
    
    try:
        response = requests.post(url, json=data)
        return response.ok
    except Exception as e:
        logger.error(f"Failed to send message: {e}")
        return False

def send_telegram_audio(chat_id, audio_path, caption=None):
    """发送音频文件到 Telegram"""
    if not BOT_TOKEN:
        logger.error("Bot token not configured")
        return False
        
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendAudio"
    
    try:
        with open(audio_path, "rb") as audio:
            files = {"audio": audio}
            data = {"chat_id": chat_id}
            if caption:
                data["caption"] = caption
            
            response = requests.post(url, files=files, data=data)
            return response.ok
    except Exception as e:
        logger.error(f"Failed to send audio: {e}")
        return False

POD_ID = os.getenv("POD_ID")
if not POD_ID:
    raise ValueError("POD_ID environment variable must be set")

# 对话历史策略配置
HISTORY_CONFIG = {
    'max_stored': 40,
    'image_request': 0,
    'chinese_chat': 8,
    'english_chat': 6,
    'time_request': 2,
    'default': 4
}

# Owner 访问控制
def load_owner_chat_id():
    """从环境变量或 .env 文件加载 Owner Chat ID"""
    owner_id = os.getenv('TELEGRAM_CHAT_ID_OWNER')
    
    if owner_id:
        try:
            return int(owner_id)
        except ValueError:
            logger.error(f"Invalid TELEGRAM_CHAT_ID_OWNER format: {owner_id}")
            return None
    
    # 如果环境变量没有，尝试从配置中读取
    return 2118900665  # 从原代码中的硬编码值

OWNER_CHAT_ID = load_owner_chat_id()

# 全局用户会话存储
user_sessions: Dict[int, dict] = {}

def is_owner(user_id: int) -> bool:
    """检查用户是否为 Owner"""
    if OWNER_CHAT_ID is None:
        logger.warning("Owner Chat ID 未配置，允许所有用户访问")
        return True
    return user_id == OWNER_CHAT_ID

def get_user_session(user_id: int) -> dict:
    """获取或创建用户会话"""
    if user_id not in user_sessions:
        user_sessions[user_id] = {
            'conversation_history': [],
            'message_count': 0,
            'session_start': time.time(),
            'last_function_call': None,
            'function_call_count': 0,
            'images_generated': 0,
            'total_processing_time': 0.0
        }
    return user_sessions[user_id]

def update_conversation_history(session: dict, user_message: str, ai_response: str, function_info: dict = None):
    """更新对话历史"""
    session['conversation_history'].append({
        "role": "user",
        "content": user_message,
        "timestamp": datetime.now().isoformat()
    })
    
    session['conversation_history'].append({
        "role": "assistant", 
        "content": ai_response,
        "timestamp": datetime.now().isoformat(),
        "function_info": function_info
    })
    
    # 溢出策略：限制历史长度
    max_stored = HISTORY_CONFIG['max_stored']
    if len(session['conversation_history']) > max_stored:
        session['conversation_history'] = session['conversation_history'][-max_stored:]

def classify_request_type(text: str) -> str:
    """分类请求类型"""
    text_lower = text.lower()
    
    # 图像生成请求检测
    image_keywords = ['picture', 'image', 'photo', 'pic', 'artwork', 'illustration']
    image_actions = ['draw', 'create', 'generate', 'make', 'send', 'show', 'produce']
    
    has_image_noun = any(keyword in text_lower for keyword in image_keywords)
    has_image_action = any(action in text_lower for action in image_actions)
    
    if has_image_noun and has_image_action:
        return 'image_request'
    
    # 时间查询检测
    time_keywords = ['time', 'date', 'now', 'current', 'today', 'clock']
    if any(keyword in text_lower for keyword in time_keywords):
        return 'time_request'
    
    # 中文检测
    chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)
    if len(chinese_chars) > 2:
        return 'chinese_chat'
    
    # 英文对话
    if re.search(r'[a-zA-Z]', text):
        return 'english_chat'
    
    return 'default'

def prepare_conversation_history(full_history: List[dict], current_prompt: str) -> List[dict]:
    """智能准备对话历史"""
    request_type = classify_request_type(current_prompt)
    history_limit = HISTORY_CONFIG.get(request_type, HISTORY_CONFIG['default'])
    
    if history_limit == 0:
        return []
    
    if len(full_history) > history_limit:
        return full_history[-history_limit:]
    else:
        return full_history

def send_photo_telegram(chat_id: int, photo_path: str, caption: str):
    """发送图片到 Telegram（通过 API）"""
    import requests
    
    if not BOT_TOKEN:
        logger.error("Bot token not configured")
        return False
        
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    
    try:
        with open(photo_path, 'rb') as photo:
            files = {'photo': photo}
            data = {
                'chat_id': chat_id,
                'caption': caption,
                'parse_mode': 'Markdown'
            }
            response = requests.post(url, files=files, data=data)
            return response.ok
    except Exception as e:
        logger.error(f"发送图片失败: {e}")
        return False

def send_chat_action(chat_id: int, action: str):
    """发送聊天动作（如 typing）"""
    import requests
    
    if not BOT_TOKEN:
        return False
        
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendChatAction"
    data = {
        'chat_id': chat_id,
        'action': action
    }
    
    try:
        response = requests.post(url, json=data)
        return response.ok
    except:
        return False

# 初始化 Function Calling 系统
def initialize_function_calling():
    """初始化 Function Calling 系统"""
    if FUNCTION_CALLING_AVAILABLE:
        try:
            config_result = runpod_llm_configure(use_public=True, pod_id=POD_ID)
            logger.info(f"Function Calling 系统配置成功: {config_result}")
            return True
        except Exception as e:
            logger.error(f"Function Calling 系统配置失败: {e}")
            return False
    return False

# 在模块加载时初始化
initialize_function_calling()

def handle_start_command(chat_id: int, user_id: int, first_name: str):
    """处理 /start 命令"""
    if not is_owner(user_id):
        send_telegram_message(
            chat_id,
            "🚫 Sorry, this bot only serves the owner.\n\n"
            "This is a private AI assistant bot. Access is restricted to authorized users only."
        )
        return
    
    # session = get_user_session(user_id)  # 暂时不需要会话信息
    
    welcome_message = f"""🤖 欢迎使用 AnimAgent 智能助手 v3 (Webhook Mode)！

你好 {first_name}！

✨ 我的能力:
• 🗣️ **智能语言路由** - 中文自动使用 Qwen 2.5，英文使用 Llama 3.2
• 🎨 **图片直接发送** - 生成的图片立即发送给你
• ⏰ **实时信息** - 获取当前时间等动态信息
• 💬 **上下文记忆** - 记住我们的对话历史

📋 **使用 /menu 查看所有可用命令**

💡 使用示例:
• "你好，请介绍一下你自己" → 中文智能对话
• "Send me a picture of a beautiful sunset" → 直接收到图片
• "What time is it?" → 实时信息查询
• /image a dragon → 直接生成图片
• /qwen 讲个笑话 → 直接与 Qwen 对话

现在就开始和我聊天吧！✨"""
    
    send_telegram_message(chat_id, welcome_message)
    logger.info(f"用户 {user_id} 启动了 Bot")

def handle_clear_command(chat_id: int, user_id: int):
    """处理 /clear 命令"""
    if not is_owner(user_id):
        send_telegram_message(chat_id, "🚫 Access denied.")
        return
    
    session = get_user_session(user_id)
    old_count = len(session['conversation_history'])
    session['conversation_history'] = []
    session['function_call_count'] = 0
    session['last_function_call'] = None
    
    send_telegram_message(
        chat_id,
        f"🧹 对话历史已清空\n\n清除了 {old_count} 条历史消息\n现在可以开始全新的会话了！✨"
    )
    logger.info(f"清空了用户 {user_id} 的对话历史")

def handle_menu_command(chat_id: int, user_id: int):
    """处理 /menu 命令"""
    if not is_owner(user_id):
        send_telegram_message(chat_id, "🚫 Access denied.")
        return
    
    menu_text = """📋 **AnimAgent Bot Command Menu**

**Basic Commands:**
• /start - Start bot and show welcome message
• /menu - Show this menu
• /clear - Clear conversation history

**Voice Generation:**
• /voice <text> - Generate voice (supports multiple languages)

**Direct Image Generation:**
• /image <description> - Generate image with default model
• /nsfw <description> - Generate image with uncensored model

**Direct Dialog Models:**
• /ollama <message> - Chat directly with Ollama (Llama 3.2)
• /qwen <message> - Chat directly with Qwen 2.5

**Smart Routing (default):**
• Send message directly - Automatically selects appropriate model or function

💡 **Usage Tips:**
- Chinese text automatically uses Qwen model
- English text automatically uses Llama model
- Mentioning image/picture triggers image generation
- Asking about time gets current time"""
    
    send_telegram_message(chat_id, menu_text)

def handle_image_command(chat_id: int, user_id: int, prompt: str):
    """处理 /image 命令"""
    if not is_owner(user_id):
        send_telegram_message(chat_id, "🚫 Access denied.")
        return
    
    if not prompt:
        send_telegram_message(
            chat_id,
            "❌ 请提供图片描述\n例如: /image a beautiful sunset over mountains"
        )
        return
    
    send_chat_action(chat_id, "upload_photo")
    
    try:
        # 配置图片生成
        runpod_configure(use_public=True, pod_id=POD_ID)
        
        # 生成图片
        result = runpod_generate_and_wait(
            prompt=prompt,
            model="flux1-schnell-fp8.safetensors",
            width=1024,
            height=1024,
            enable_safety=True
        )
        
        if result.get('success'):
            images = result.get('images', [])
            if images:
                for img in images:
                    download_result = runpod_download_image(filename=img.get('filename'))
                    if download_result.get('success'):
                        local_path = download_result.get('local_path')
                        if local_path and os.path.exists(local_path):
                            caption = f"🎨 {prompt}\n\n⚡ Model: flux1-schnell-fp8"
                            send_photo_telegram(chat_id, local_path, caption)
                            logger.info(f"✅ 发送图片成功: /image")
            else:
                send_telegram_message(chat_id, "❌ 图片生成失败：没有生成图片")
        else:
            send_telegram_message(chat_id, f"❌ 生成失败: {result.get('error', 'Unknown error')}")
            
    except Exception as e:
        send_telegram_message(chat_id, f"❌ 生成图片时出错: {str(e)}")
        logger.error(f"Image generation error: {e}")

def handle_nsfw_command(chat_id: int, user_id: int, prompt: str):
    """处理 /nsfw 命令"""
    if not is_owner(user_id):
        send_telegram_message(chat_id, "🚫 Access denied.")
        return
    
    if not prompt:
        send_telegram_message(
            chat_id,
            "❌ 请提供图片描述\n例如: /nsfw artistic portrait"
        )
        return
    
    send_chat_action(chat_id, "upload_photo")
    
    try:
        # 配置图片生成
        runpod_configure(use_public=True, pod_id=POD_ID)
        
        # 生成图片（无审查模式）
        result = runpod_generate_and_wait(
            prompt=prompt,
            model="flux1-schnell-uncensored.safetensors",
            width=1024,
            height=1024,
            enable_safety=False  # 关闭安全检查
        )
        
        if result.get('success'):
            images = result.get('images', [])
            if images:
                for img in images:
                    download_result = runpod_download_image(filename=img.get('filename'))
                    if download_result.get('success'):
                        local_path = download_result.get('local_path')
                        if local_path and os.path.exists(local_path):
                            caption = f"🎨 {prompt}\n\n🔓 Model: flux1-schnell-uncensored"
                            send_photo_telegram(chat_id, local_path, caption)
                            logger.info(f"✅ 发送图片成功: /nsfw")
            else:
                send_telegram_message(chat_id, "❌ 图片生成失败：没有生成图片")
        else:
            send_telegram_message(chat_id, f"❌ 生成失败: {result.get('error', 'Unknown error')}")
            
    except Exception as e:
        send_telegram_message(chat_id, f"❌ 生成图片时出错: {str(e)}")
        logger.error(f"NSFW generation error: {e}")

def handle_ollama_command(chat_id: int, user_id: int, prompt: str):
    """处理 /ollama 命令"""
    if not is_owner(user_id):
        send_telegram_message(chat_id, "🚫 Access denied.")
        return
    
    if not prompt:
        send_telegram_message(
            chat_id,
            "❌ 请提供消息内容\n例如: /ollama Hello, how are you?"
        )
        return
    
    send_chat_action(chat_id, "typing")
    
    try:
        # 获取用户会话历史
        session = get_user_session(user_id)
        conversation_history = prepare_conversation_history(
            session['conversation_history'], 
            prompt
        )
        
        # 构建消息历史
        messages = []
        if conversation_history:
            messages.extend(conversation_history)
        messages.append({"role": "user", "content": prompt})
        
        # 直接调用 Ollama
        result = runpod_llm_chat(
            messages=messages,
            voice_language="english",
            max_tokens=1024,
            temperature=0.7
        )
        
        if result.get('success'):
            content = result['choices'][0]['message']['content']
            response_text = f"{content}\n\n🤖 Llama 3.2:3b (direct)"
            send_telegram_message(chat_id, response_text)
            
            # 更新对话历史
            update_conversation_history(session, prompt, content)
        else:
            send_telegram_message(chat_id, f"❌ Ollama 响应失败: {result.get('error', 'Unknown error')}")
            
    except Exception as e:
        send_telegram_message(chat_id, f"❌ 调用 Ollama 时出错: {str(e)}")
        logger.error(f"Ollama direct call error: {e}")

def handle_qwen_command(chat_id: int, user_id: int, prompt: str):
    """处理 /qwen 命令"""
    if not is_owner(user_id):
        send_telegram_message(chat_id, "🚫 Access denied.")
        return
    
    if not prompt:
        send_telegram_message(
            chat_id,
            "❌ 请提供消息内容\n例如: /qwen 你好，今天天气怎么样？"
        )
        return
    
    send_chat_action(chat_id, "typing")
    
    try:
        # 获取用户会话历史
        session = get_user_session(user_id)
        conversation_history = prepare_conversation_history(
            session['conversation_history'], 
            prompt
        )
        
        # 构建完整提示
        if conversation_history:
            # 将历史转换为文本格式
            context_parts = []
            for msg in conversation_history[-4:]:  # 只取最近4条
                role = "用户" if msg["role"] == "user" else "助手"
                context_parts.append(f"{role}: {msg['content']}")
            context = "\n".join(context_parts)
            full_prompt = f"{context}\n\n用户: {prompt}"
        else:
            full_prompt = prompt
        
        # 直接调用 Qwen
        response = runpod_llm_simple_chat(
            prompt=full_prompt,
            voice_language="chinese"
        )
        
        if response:
            response_text = f"{response}\n\n🤖 Qwen 2.5:3b (direct)"
            send_telegram_message(chat_id, response_text)
            
            # 更新对话历史
            update_conversation_history(session, prompt, response)
        else:
            send_telegram_message(chat_id, "❌ Qwen 响应失败：未获得响应")
            
    except Exception as e:
        send_telegram_message(chat_id, f"❌ 调用 Qwen 时出错: {str(e)}")
        logger.error(f"Qwen direct call error: {e}")

def handle_voice_command(chat_id: int, user_id: int, text: str):
    """处理 /voice 命令 - 生成语音"""
    if not is_owner(user_id):
        send_telegram_message(chat_id, "🚫 Access denied.")
        return
    
    if not text:
        send_telegram_message(chat_id, "Please provide text to convert\nExample: /voice Hello world")
        return
    
    if not CHATTERBOX_AVAILABLE:
        send_telegram_message(chat_id, "❌ Voice generation service is not available")
        return
    
    # 发送处理中消息
    send_telegram_message(chat_id, "🎙️ Generating voice, please wait...")
    
    # 检查 Chatterbox 是否可用
    if not check_chatterbox_health():
        send_telegram_message(chat_id, "❌ Voice generation service is temporarily unavailable")
        return
    
    # 生成语音
    success, result, info = generate_voice(text, format="mp3")
    
    if success:
        # 发送音频文件
        char_count = info["char_count"]
        gen_time = info["generation_time"]
        caption = "🎵 Voice generated successfully\n📝 Characters: {}\n⏱️ Time: {:.1f}s".format(char_count, gen_time)
        
        if send_telegram_audio(chat_id, result, caption):
            logger.info("Sent audio to chat {}: {}".format(chat_id, info["filename"]))
            
            # 更新会话
            session = get_user_session(user_id)
            session['message_count'] += 1
            update_conversation_history(session, text, f"Generated voice: {info['filename']}", {
                'type': 'voice_generation',
                'char_count': char_count,
                'generation_time': gen_time
            })
        else:
            send_telegram_message(chat_id, "❌ Failed to send audio")
        
        # 清理临时文件
        cleanup_audio_file(result)
    else:
        send_telegram_message(chat_id, f"❌ Voice generation failed: {result}")

def handle_regular_message(chat_id: int, user_id: int, message_text: str):
    """处理普通消息（使用 Function Calling）"""
    if not is_owner(user_id):
        send_telegram_message(chat_id, "🚫 Sorry, this bot only serves the owner.")
        return
    
    # 获取用户会话
    session = get_user_session(user_id)
    session['message_count'] += 1
    
    # 发送"正在输入"状态
    send_chat_action(chat_id, "typing")
    
    try:
        if not FUNCTION_CALLING_AVAILABLE:
            send_telegram_message(
                chat_id,
                "⚠️ Function Calling 系统暂时不可用\n请联系管理员检查系统配置"
            )
            return
        
        # 智能准备对话历史
        prepared_history = prepare_conversation_history(
            session['conversation_history'], 
            message_text
        )
        
        start_time = time.time()
        
        # Check if message contains image generation keywords
        image_keywords = ['picture', 'image', 'photo', 'generate', 'draw', '图片', '照片', '生成', '画']
        is_image_request = any(keyword in message_text.lower() for keyword in image_keywords)
        
        # Send typing action first
        send_chat_action(chat_id, 'typing')
        
        result = runpod_llm_chat_with_tools(
            prompt=message_text,
            user_id=str(user_id),
            conversation_history=prepared_history
        )
        
        processing_time = time.time() - start_time
        session['total_processing_time'] += processing_time
        
        # 处理结果
        if result.get('success'):
            if result.get('type') == 'function_call_result':
                function_result = result.get('result', {})
                
                # 处理图像生成结果
                if function_result.get('type') == 'image_generation':
                    images = function_result.get('images', [])
                    if images:
                        session['images_generated'] += len(images)
                        
                        for img in images:
                            local_path = img.get('local_path')
                            if local_path and os.path.exists(local_path):
                                try:
                                    caption = f"🎨 Generated with {function_result.get('model_used', 'AI')}"
                                    send_photo_telegram(chat_id, local_path, caption)
                                    logger.info(f"✅ 成功发送图片")
                                except Exception as e:
                                    logger.error(f"❌ 发送图片失败: {e}")
                                    send_telegram_message(chat_id, f"❌ 发送图片时出错: {str(e)}")
                    else:
                        send_telegram_message(chat_id, "🎨 图像生成完成，但没有找到生成的图片文件。")
                
                # 处理语音生成结果
                elif function_result.get('type') == 'voice_generation':
                    file_path = function_result.get('file_path')
                    if file_path and os.path.exists(file_path):
                        try:
                            emotion = function_result.get('emotion', 'neutral')
                            char_count = function_result.get('char_count', 0)
                            gen_time = function_result.get('generation_time', 0)
                            
                            caption = f"🎵 Voice generated ({emotion})\n📝 Characters: {char_count}\n⏱️ Time: {gen_time:.1f}s"
                            
                            if send_telegram_audio(chat_id, file_path, caption):
                                logger.info(f"✅ Sent voice audio from function call")
                                # Clean up temp file
                                try:
                                    os.remove(file_path)
                                except:
                                    pass
                            else:
                                send_telegram_message(chat_id, "❌ Failed to send generated voice")
                        except Exception as e:
                            logger.error(f"❌ Error sending voice: {e}")
                            send_telegram_message(chat_id, f"❌ Error sending voice: {str(e)}")
                    else:
                        send_telegram_message(chat_id, "🎵 Voice generation completed but file not found")
                
                # 处理文本响应
                elif function_result.get('type') == 'text_response':
                    content = function_result.get('content', '')
                    model_used = function_result.get('model_used', '')
                    language = function_result.get('language', '')
                    response_text = f"{content}\n\n🤖 {model_used} ({language})"
                    send_telegram_message(chat_id, response_text)
                
                # 处理错误
                elif function_result.get('type') == 'error':
                    error_msg = f"❌ 函数执行错误: {function_result.get('error', 'Unknown error')}"
                    send_telegram_message(chat_id, error_msg)
                
                # 处理未知类型
                else:
                    logger.warning(f"Unknown function result type: {function_result.get('type')}")
                    send_telegram_message(chat_id, "🤔 Received unknown response type")
            
            elif result.get('type') == 'direct_response':
                content = result.get('content', '')
                model_used = result.get('model_used', '')
                response_text = f"{content}\n\n🤖 {model_used}"
                send_telegram_message(chat_id, response_text)
            
            # 更新对话历史
            history_response = "AI response"
            if result.get('type') == 'function_call_result':
                function_result = result.get('result', {})
                if function_result.get('type') == 'image_generation':
                    history_response = f"🎨 生成了 {len(function_result.get('images', []))} 张图片"
                elif function_result.get('type') == 'voice_generation':
                    history_response = f"🎵 生成了语音 ({function_result.get('emotion', 'neutral')})"
                else:
                    history_response = function_result.get('content', 'Function call completed')
            else:
                history_response = result.get('content', 'Response generated')
            
            update_conversation_history(session, message_text, history_response)
        
        else:
            error_message = f"🤖 抱歉，处理失败：\n\n{result.get('error', 'Unknown error')}"
            send_telegram_message(chat_id, error_message)
            logger.error(f"Function Calling 失败: {result.get('error')}")
    
    except Exception as e:
        error_message = "🤖 抱歉，处理您的消息时出现了系统错误。请稍后重试。"
        send_telegram_message(chat_id, error_message)
        logger.error(f"处理消息异常: {e}")

def handle_telegram_webhook(update: dict) -> tuple:
    """
    处理 Telegram webhook 更新（主入口）
    返回: (status_code, response_data)
    """
    try:
        # 检查更新类型
        if 'message' not in update:
            return 200, {"status": "no_message"}
            
        message = update['message']
        chat_id = message.get('chat', {}).get('id')
        user_id = message.get('from', {}).get('id')
        first_name = message.get('from', {}).get('first_name', 'User')
        
        # 获取消息文本
        text = message.get('text', '')
        logger.info(f"处理来自用户 {user_id} 的消息: {text}")
        
        # 处理命令
        if text.startswith('/'):
            command_parts = text.split()
            command = command_parts[0].lower()
            command_args = ' '.join(command_parts[1:]) if len(command_parts) > 1 else ''
            
            if command == '/start':
                handle_start_command(chat_id, user_id, first_name)
            elif command == '/clear':
                handle_clear_command(chat_id, user_id)
            elif command == '/menu':
                handle_menu_command(chat_id, user_id)
            elif command == '/image':
                handle_image_command(chat_id, user_id, command_args)
            elif command == '/nsfw':
                handle_nsfw_command(chat_id, user_id, command_args)
            elif command == '/ollama':
                handle_ollama_command(chat_id, user_id, command_args)
            elif command == '/qwen':
                handle_qwen_command(chat_id, user_id, command_args)
            elif command == '/voice' or command == '/tts' or command == '/chatterbox':
                handle_voice_command(chat_id, user_id, command_args)
            else:
                send_telegram_message(chat_id, f"❓ Unknown command: {command}")
        else:
            # 处理普通消息
            handle_regular_message(chat_id, user_id, text)
            
        return 200, {"status": "processed"}
        
    except Exception as e:
        logger.error(f"处理更新失败: {e}", exc_info=True)
        return 500, {"error": str(e)}