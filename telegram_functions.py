#!/usr/bin/env python3
"""
Telegram Functions Library - RunPod 版本
封装所有常用的 Telegram Bot 操作，支持多种消息类型

功能特点:
1. 📝 发送文本消息 (纯文本、Markdown、HTML)
2. 📁 发送文件 (任意文件类型)
3. 🖼️ 发送图片 (本地文件或URL)
4. 🎵 发送音频 (音乐、语音消息)
5. 🎬 发送视频 (本地文件或URL)
6. 📍 发送位置和联系人
7. ⚡ 发送操作状态 (typing, uploading等)

使用方法:
    from telegram_functions import TelegramSender
    
    sender = TelegramSender(bot_token="your_bot_token")
    sender.send_text(chat_id, "Hello World!")
    sender.send_image(chat_id, "/path/to/image.jpg", caption="Beautiful image")
"""

import os
import requests
import json
import mimetypes
from typing import Dict, List, Optional, Union, Any
from pathlib import Path
import logging

# 配置日志
logger = logging.getLogger(__name__)

class TelegramSender:
    """Telegram 消息发送器"""
    
    def __init__(self, bot_token: str):
        """
        初始化 Telegram 发送器
        
        Args:
            bot_token: Telegram Bot Token
        """
        self.bot_token = bot_token
        self.api_base = f"https://api.telegram.org/bot{bot_token}"
        
    def _make_request(self, method: str, data: dict = None, files: dict = None) -> dict:
        """
        发送 API 请求
        
        Args:
            method: API 方法名
            data: 请求数据
            files: 文件数据
            
        Returns:
            Dict: API 响应结果
        """
        url = f"{self.api_base}/{method}"
        
        try:
            if files:
                response = requests.post(url, data=data, files=files, timeout=30)
            else:
                response = requests.post(url, json=data, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                if result.get('ok'):
                    return {
                        "success": True,
                        "result": result.get('result'),
                        "message_id": result.get('result', {}).get('message_id')
                    }
                else:
                    return {
                        "success": False,
                        "error": result.get('description', 'Unknown error'),
                        "error_code": result.get('error_code', 0)
                    }
            else:
                return {
                    "success": False,
                    "error": f"HTTP {response.status_code}: {response.text}",
                    "error_code": response.status_code
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": f"Request failed: {str(e)}",
                "error_code": -1
            }
    
    # ============================================================================
    # 📝 文本消息发送
    # ============================================================================
    
    def send_text(self, chat_id: Union[int, str], text: str, 
                  parse_mode: str = None, reply_to_message_id: int = None,
                  disable_web_page_preview: bool = False,
                  disable_notification: bool = False) -> dict:
        """
        发送文本消息
        
        Args:
            chat_id: 聊天ID
            text: 消息文本
            parse_mode: 解析模式 ("Markdown", "MarkdownV2", "HTML", None)
            reply_to_message_id: 回复的消息ID
            disable_web_page_preview: 禁用网页预览
            disable_notification: 静音发送
            
        Returns:
            Dict: 发送结果
        """
        data = {
            "chat_id": chat_id,
            "text": text,
            "disable_web_page_preview": disable_web_page_preview,
            "disable_notification": disable_notification
        }
        
        if parse_mode:
            data["parse_mode"] = parse_mode
        if reply_to_message_id:  
            data["reply_to_message_id"] = reply_to_message_id
            
        return self._make_request("sendMessage", data)
    
    def send_markdown(self, chat_id: Union[int, str], text: str, **kwargs) -> dict:
        """发送 Markdown 格式文本"""
        return self.send_text(chat_id, text, parse_mode="Markdown", **kwargs)
    
    def send_html(self, chat_id: Union[int, str], text: str, **kwargs) -> dict:
        """发送 HTML 格式文本"""
        return self.send_text(chat_id, text, parse_mode="HTML", **kwargs)
    
    # ============================================================================
    # 🖼️ 图片发送
    # ============================================================================
    
    def send_image(self, chat_id: Union[int, str], 
                   image_path: str = None, image_url: str = None,
                   caption: str = None, parse_mode: str = None,
                   reply_to_message_id: int = None,
                   disable_notification: bool = False) -> dict:
        """
        发送图片
        
        Args:
            chat_id: 聊天ID
            image_path: 本地图片路径
            image_url: 图片URL
            caption: 图片说明
            parse_mode: 说明解析模式
            reply_to_message_id: 回复的消息ID
            disable_notification: 静音发送
            
        Returns:
            Dict: 发送结果
        """
        data = {
            "chat_id": chat_id,
            "disable_notification": disable_notification
        }
        
        if caption:
            data["caption"] = caption
        if parse_mode:
            data["parse_mode"] = parse_mode
        if reply_to_message_id:
            data["reply_to_message_id"] = reply_to_message_id
        
        # 发送本地文件
        if image_path and os.path.exists(image_path):
            try:
                with open(image_path, 'rb') as photo_file:
                    files = {"photo": photo_file}
                    return self._make_request("sendPhoto", data, files)
            except Exception as e:
                return {
                    "success": False,
                    "error": f"Failed to read image file: {str(e)}"
                }
        
        # 发送URL
        elif image_url:
            data["photo"] = image_url
            return self._make_request("sendPhoto", data)
        
        else:
            return {
                "success": False,
                "error": "Either image_path or image_url must be provided"
            }
    
    # ============================================================================
    # 📁 文件发送
    # ============================================================================
    
    def send_file(self, chat_id: Union[int, str], 
                  file_path: str = None, file_url: str = None,
                  caption: str = None, parse_mode: str = None,
                  reply_to_message_id: int = None,
                  disable_notification: bool = False,
                  custom_filename: str = None) -> dict:
        """
        发送文件
        
        Args:
            chat_id: 聊天ID
            file_path: 本地文件路径
            file_url: 文件URL
            caption: 文件说明
            parse_mode: 说明解析模式
            reply_to_message_id: 回复的消息ID
            disable_notification: 静音发送
            custom_filename: 自定义文件名
            
        Returns:
            Dict: 发送结果
        """
        data = {
            "chat_id": chat_id,
            "disable_notification": disable_notification
        }
        
        if caption:
            data["caption"] = caption
        if parse_mode:
            data["parse_mode"] = parse_mode
        if reply_to_message_id:
            data["reply_to_message_id"] = reply_to_message_id
        
        # 发送本地文件
        if file_path and os.path.exists(file_path):
            try:
                filename = custom_filename or os.path.basename(file_path)
                with open(file_path, 'rb') as file:
                    files = {"document": (filename, file)}
                    return self._make_request("sendDocument", data, files)
            except Exception as e:
                return {
                    "success": False,
                    "error": f"Failed to read file: {str(e)}"
                }
        
        # 发送URL
        elif file_url:
            data["document"] = file_url
            return self._make_request("sendDocument", data)
        
        else:
            return {
                "success": False,
                "error": "Either file_path or file_url must be provided"
            }
    
    # ============================================================================
    # 🎵 音频发送
    # ============================================================================
    
    def send_audio(self, chat_id: Union[int, str],
                   audio_path: str = None, audio_url: str = None,
                   caption: str = None, parse_mode: str = None,
                   duration: int = None, performer: str = None, title: str = None,
                   reply_to_message_id: int = None,
                   disable_notification: bool = False) -> dict:
        """
        发送音频文件
        
        Args:
            chat_id: 聊天ID
            audio_path: 本地音频路径
            audio_url: 音频URL
            caption: 音频说明
            parse_mode: 说明解析模式
            duration: 音频时长（秒）
            performer: 演奏者
            title: 音频标题
            reply_to_message_id: 回复的消息ID
            disable_notification: 静音发送
            
        Returns:
            Dict: 发送结果
        """
        data = {
            "chat_id": chat_id,
            "disable_notification": disable_notification
        }
        
        if caption:
            data["caption"] = caption
        if parse_mode:
            data["parse_mode"] = parse_mode
        if duration:
            data["duration"] = duration
        if performer:
            data["performer"] = performer
        if title:
            data["title"] = title
        if reply_to_message_id:
            data["reply_to_message_id"] = reply_to_message_id
        
        # 发送本地文件
        if audio_path and os.path.exists(audio_path):
            try:
                with open(audio_path, 'rb') as audio_file:
                    files = {"audio": audio_file}
                    return self._make_request("sendAudio", data, files)
            except Exception as e:
                return {
                    "success": False,
                    "error": f"Failed to read audio file: {str(e)}"
                }
        
        # 发送URL
        elif audio_url:
            data["audio"] = audio_url
            return self._make_request("sendAudio", data)
        
        else:
            return {
                "success": False,
                "error": "Either audio_path or audio_url must be provided"
            }
    
    def send_voice(self, chat_id: Union[int, str],
                   voice_path: str, caption: str = None,
                   parse_mode: str = None, duration: int = None,
                   reply_to_message_id: int = None,
                   disable_notification: bool = False) -> dict:
        """
        发送语音消息
        
        Args:
            chat_id: 聊天ID
            voice_path: 语音文件路径 (OGG格式)
            caption: 语音说明
            parse_mode: 说明解析模式
            duration: 语音时长（秒）
            reply_to_message_id: 回复的消息ID
            disable_notification: 静音发送
            
        Returns:
            Dict: 发送结果
        """
        if not os.path.exists(voice_path):
            return {
                "success": False,
                "error": f"Voice file not found: {voice_path}"
            }
        
        data = {
            "chat_id": chat_id,
            "disable_notification": disable_notification
        }
        
        if caption:
            data["caption"] = caption
        if parse_mode:
            data["parse_mode"] = parse_mode
        if duration:
            data["duration"] = duration
        if reply_to_message_id:
            data["reply_to_message_id"] = reply_to_message_id
        
        try:
            with open(voice_path, 'rb') as voice_file:
                files = {"voice": voice_file}
                return self._make_request("sendVoice", data, files)
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to read voice file: {str(e)}"
            }
    
    # ============================================================================
    # 🎬 视频发送
    # ============================================================================
    
    def send_video(self, chat_id: Union[int, str],
                   video_path: str = None, video_url: str = None,
                   caption: str = None, parse_mode: str = None,
                   duration: int = None, width: int = None, height: int = None,
                   thumb_path: str = None, supports_streaming: bool = True,
                   reply_to_message_id: int = None,
                   disable_notification: bool = False) -> dict:
        """
        发送视频文件
        
        Args:
            chat_id: 聊天ID
            video_path: 本地视频路径
            video_url: 视频URL
            caption: 视频说明
            parse_mode: 说明解析模式
            duration: 视频时长（秒）
            width: 视频宽度
            height: 视频高度
            thumb_path: 缩略图路径
            supports_streaming: 支持流式播放
            reply_to_message_id: 回复的消息ID
            disable_notification: 静音发送
            
        Returns:
            Dict: 发送结果
        """
        data = {
            "chat_id": chat_id,
            "disable_notification": disable_notification,
            "supports_streaming": supports_streaming
        }
        
        if caption:
            data["caption"] = caption
        if parse_mode:
            data["parse_mode"] = parse_mode
        if duration:
            data["duration"] = duration
        if width:
            data["width"] = width
        if height:
            data["height"] = height
        if reply_to_message_id:
            data["reply_to_message_id"] = reply_to_message_id
        
        # 发送本地文件
        if video_path and os.path.exists(video_path):
            try:
                files = {}
                
                # 视频文件
                with open(video_path, 'rb') as video_file:
                    files["video"] = video_file
                    
                    # 缩略图（如果提供）
                    if thumb_path and os.path.exists(thumb_path):
                        with open(thumb_path, 'rb') as thumb_file:
                            files["thumb"] = thumb_file
                    
                    return self._make_request("sendVideo", data, files)
            except Exception as e:
                return {
                    "success": False,
                    "error": f"Failed to read video file: {str(e)}"
                }
        
        # 发送URL
        elif video_url:
            data["video"] = video_url
            return self._make_request("sendVideo", data)
        
        else:
            return {
                "success": False,
                "error": "Either video_path or video_url must be provided"
            }
    
    def send_video_note(self, chat_id: Union[int, str], video_note_path: str,
                        duration: int = None, length: int = None,
                        thumb_path: str = None,
                        reply_to_message_id: int = None,
                        disable_notification: bool = False) -> dict:
        """
        发送视频消息（圆形视频）
        
        Args:
            chat_id: 聊天ID
            video_note_path: 视频消息文件路径
            duration: 视频时长（秒）
            length: 视频直径
            thumb_path: 缩略图路径
            reply_to_message_id: 回复的消息ID
            disable_notification: 静音发送
            
        Returns:
            Dict: 发送结果
        """
        if not os.path.exists(video_note_path):
            return {
                "success": False,
                "error": f"Video note file not found: {video_note_path}"
            }
        
        data = {
            "chat_id": chat_id,
            "disable_notification": disable_notification
        }
        
        if duration:
            data["duration"] = duration
        if length:
            data["length"] = length
        if reply_to_message_id:
            data["reply_to_message_id"] = reply_to_message_id
        
        try:
            files = {}
            
            with open(video_note_path, 'rb') as video_file:
                files["video_note"] = video_file
                
                if thumb_path and os.path.exists(thumb_path):
                    with open(thumb_path, 'rb') as thumb_file:
                        files["thumb"] = thumb_file
                
                return self._make_request("sendVideoNote", data, files)
                
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to read video note file: {str(e)}"
            }
    
    # ============================================================================
    # ⚡ 操作状态和其他功能
    # ============================================================================
    
    def send_chat_action(self, chat_id: Union[int, str], action: str) -> dict:
        """
        发送聊天操作状态
        
        Args:
            chat_id: 聊天ID
            action: 操作类型
                   - "typing" - 正在输入
                   - "upload_photo" - 正在上传图片
                   - "record_video" - 正在录制视频
                   - "upload_video" - 正在上传视频
                   - "record_voice" - 正在录制语音
                   - "upload_voice" - 正在上传语音
                   - "upload_document" - 正在上传文档
                   - "choose_sticker" - 正在选择贴纸
                   - "find_location" - 正在查找位置
                   - "record_video_note" - 正在录制视频消息
                   - "upload_video_note" - 正在上传视频消息
            
        Returns:
            Dict: 发送结果
        """
        data = {
            "chat_id": chat_id,
            "action": action
        }
        
        return self._make_request("sendChatAction", data)
    
    def send_location(self, chat_id: Union[int, str], latitude: float, longitude: float,
                      horizontal_accuracy: float = None, live_period: int = None,
                      heading: int = None, proximity_alert_radius: int = None,
                      reply_to_message_id: int = None,
                      disable_notification: bool = False) -> dict:
        """
        发送位置信息
        
        Args:
            chat_id: 聊天ID
            latitude: 纬度
            longitude: 经度
            horizontal_accuracy: 位置精度（米）
            live_period: 实时位置有效期（秒）
            heading: 移动方向（度）
            proximity_alert_radius: 接近提醒半径（米）
            reply_to_message_id: 回复的消息ID
            disable_notification: 静音发送
            
        Returns:
            Dict: 发送结果
        """
        data = {
            "chat_id": chat_id,
            "latitude": latitude,
            "longitude": longitude,
            "disable_notification": disable_notification
        }
        
        if horizontal_accuracy:
            data["horizontal_accuracy"] = horizontal_accuracy
        if live_period:
            data["live_period"] = live_period
        if heading:
            data["heading"] = heading
        if proximity_alert_radius:
            data["proximity_alert_radius"] = proximity_alert_radius
        if reply_to_message_id:
            data["reply_to_message_id"] = reply_to_message_id
        
        return self._make_request("sendLocation", data)
    
    # ============================================================================
    # 🛠️ 辅助功能
    # ============================================================================
    
    def delete_message(self, chat_id: Union[int, str], message_id: int) -> dict:
        """删除消息"""
        data = {
            "chat_id": chat_id,
            "message_id": message_id
        }
        return self._make_request("deleteMessage", data)
    
    def edit_message_text(self, chat_id: Union[int, str], message_id: int,
                          text: str, parse_mode: str = None) -> dict:
        """编辑消息文本"""
        data = {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text
        }
        if parse_mode:
            data["parse_mode"] = parse_mode
        return self._make_request("editMessageText", data)
    
    def get_file_info(self, file_id: str) -> dict:
        """获取文件信息"""
        data = {"file_id": file_id}
        return self._make_request("getFile", data)
    
    def download_file(self, file_path: str, local_path: str) -> bool:
        """
        下载文件
        
        Args:
            file_path: Telegram 文件路径
            local_path: 本地保存路径
            
        Returns:
            bool: 是否下载成功
        """
        download_url = f"https://api.telegram.org/file/bot{self.bot_token}/{file_path}"
        
        try:
            response = requests.get(download_url, timeout=30)
            if response.status_code == 200:
                with open(local_path, 'wb') as f:
                    f.write(response.content)
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to download file: {e}")
            return False


# ============================================================================
# 🎯 高级封装函数
# ============================================================================

def create_telegram_sender(bot_token: str) -> TelegramSender:
    """创建 Telegram 发送器实例"""
    return TelegramSender(bot_token)

def send_quick_text(bot_token: str, chat_id: Union[int, str], text: str) -> dict:
    """快速发送文本消息"""
    sender = TelegramSender(bot_token)
    return sender.send_text(chat_id, text)

def send_quick_image(bot_token: str, chat_id: Union[int, str], 
                     image_path: str, caption: str = None) -> dict:
    """快速发送图片"""
    sender = TelegramSender(bot_token)
    return sender.send_image(chat_id, image_path=image_path, caption=caption)

def send_typing_action(bot_token: str, chat_id: Union[int, str]) -> dict:
    """快速发送正在输入状态"""
    sender = TelegramSender(bot_token)
    return sender.send_chat_action(chat_id, "typing")


# ============================================================================
# 📋 导出函数列表
# ============================================================================

__all__ = [
    'TelegramSender',
    'create_telegram_sender',
    'send_quick_text',
    'send_quick_image', 
    'send_typing_action'
]


# ============================================================================
# 🧪 测试代码
# ============================================================================

if __name__ == "__main__":
    # 测试代码示例
    print("Telegram Functions Library 测试")
    print("=" * 50)
    
    # 注意：需要真实的 bot_token 和 chat_id 才能测试
    # sender = TelegramSender("your_bot_token")
    # result = sender.send_text("your_chat_id", "Hello from TelegramSender!")
    # print(json.dumps(result, indent=2))
    
    print("✅ 模块加载成功")
    print(f"📚 可用功能: {len(__all__)} 个")
    print(f"🔧 主要类: TelegramSender")
    print(f"📝 支持消息类型: 文本、图片、文件、音频、视频、位置等")