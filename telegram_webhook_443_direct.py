#!/usr/bin/env python3
"""
Telegram Webhook 服务 - 直接监听 443 端口
"""

import os
import sys
import json
import logging
from flask import Flask, request, jsonify
from pathlib import Path

# 加载环境变量
sys.path.append('/workspace/Animation/runpod')
from telegram_webhook_handler import handle_telegram_webhook

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Flask 应用
app = Flask(__name__)

@app.route('/', methods=['GET'])
def index():
    return jsonify({
        "service": "Telegram Bot Webhook",
        "status": "running",
        "port": 443
    })

@app.route('/', methods=['POST'])
def telegram_webhook():
    try:
        update = request.get_json()
        logger.info(f"收到 Webhook 更新: {update.get('update_id', 'unknown')}")
        status_code, response = handle_telegram_webhook(update)
        return jsonify(response), status_code
    except Exception as e:
        logger.error(f"Webhook 处理错误: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy"})

if __name__ == '__main__':
    logger.info("🚀 Telegram Webhook 服务启动在端口 443")
    # 直接监听 443，RunPod 代理会处理 SSL
    app.run(host='0.0.0.0', port=443, debug=False)