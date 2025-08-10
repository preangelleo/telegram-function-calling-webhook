#!/bin/bash
# Deployment script for Telegram Webhook Function Calling

REMOTE_HOST="${RUNPOD_USER:-root}@${RUNPOD_HOST:-localhost}"
REMOTE_PORT="${RUNPOD_PORT:-22}"
REMOTE_PATH="/workspace/Animation/telegram-webhook-function-calling"
SSH_KEY="~/.ssh/runpod/runpod_key"

echo "🚀 Deploying Telegram Webhook Function Calling to RunPod..."

# Pull latest changes on server
echo "📥 Pulling latest changes..."
ssh -p $REMOTE_PORT -i $SSH_KEY $REMOTE_HOST "cd $REMOTE_PATH && git pull"

# Copy specific files if needed
echo "📋 Syncing files..."
rsync -avz -e "ssh -p $REMOTE_PORT -i $SSH_KEY" \
    telegram_webhook_handler.py \
    telegram_webhook_443_direct.py \
    runpod_llm_functions_with_tools.py \
    $REMOTE_HOST:$REMOTE_PATH/

# Restart service
echo "🔄 Restarting Telegram webhook service..."
ssh -p $REMOTE_PORT -i $SSH_KEY $REMOTE_HOST "pm2 restart telegram-webhook"

# Check status
echo "✅ Checking service status..."
ssh -p $REMOTE_PORT -i $SSH_KEY $REMOTE_HOST "pm2 status telegram-webhook"

echo "🎉 Deployment complete!"