# Telegram Function Calling Webhook for RunPod

A sophisticated Telegram Bot designed specifically for developers using RunPod GPU servers with ComfyUI, Ollama (Llama & Qwen models), and Chatterbox TTS.

## 🎯 Target Audience

This project is specifically designed for developers who:
- Use **RunPod** as their GPU cloud infrastructure
- Run **ComfyUI** for AI image generation
- Deploy **Ollama** with Llama 3.2 and Qwen 2.5 models
- Utilize **Chatterbox TTS** (0.5B Llama-based voice synthesis)
- Want a production-ready Telegram bot with advanced AI capabilities

## 🚀 Features

- 🤖 **Intelligent Function Calling**: Natural language understanding with Llama 3.2
- 🎨 **Image Generation**: Uncensored image generation via ComfyUI with Flux models
- 🎵 **Voice Generation**: Emotion-controlled TTS using Chatterbox
- 🌏 **Multi-language Support**: Automatic routing between English (Llama) and Chinese (Qwen)
- 🔌 **Webhook Mode**: High-performance Flask server on port 443
- 📊 **Session Management**: User conversation tracking and history

## 🏗️ Architecture

### Core Components

1. **telegram_webhook_443_direct.py**: Main webhook server (Flask on port 443)
2. **telegram_webhook_handler.py**: Business logic and message handling
3. **runpod_llm_functions_with_tools.py**: Function calling system with tool definitions
4. **telegram_functions.py**: Telegram API helper functions
5. **runpod_llm_functions.py**: LLM integration (Ollama)
6. **runpod_functions.py**: Image generation functions

### Available Tools

- `chat_with_qwen`: Process Chinese language queries with Qwen 2.5
- `generate_image`: Generate images using ComfyUI with Flux models
- `generate_voice`: Generate voice with emotion control via Chatterbox
- `process_general_query`: Handle English queries with Llama 3.2
- `get_current_time`: Get current date/time information

## 📋 Prerequisites

### RunPod Setup Requirements

1. **GPU Pod**: A40 or better (48GB VRAM recommended)
2. **Persistent Storage**: 100GB+ for models and outputs
3. **Open Ports**: Configure your pod to expose required service ports

### Required Services on RunPod

1. **Ollama**
   - Llama 3.2 3B model (English/general purpose)
   - Qwen 2.5 3B model (Chinese language)
   
2. **ComfyUI**
   - Flux Dev/Schnell models
   - Custom workflow support
   
3. **Chatterbox TTS**
   - 0.5B Llama backbone
   - Zero-shot voice synthesis

## 🔧 Installation

### 1. Environment Setup

Copy `.env.example` to `.env` and configure all required variables:

```bash
# All environment variables are REQUIRED - the service will not start without them

# Telegram Bot Configuration
TELEGRAM_BOT_APIKEY_ANIMAGENT=your_telegram_bot_token

# API Endpoints (must include port)
CHATTERBOX_API_URL=http://localhost:YOUR_CHATTERBOX_PORT
OLLAMA_ENGLISH_URL=http://localhost:YOUR_OLLAMA_ENGLISH_PORT
OLLAMA_CHINESE_URL=http://localhost:YOUR_OLLAMA_CHINESE_PORT
COMFYUI_URL=http://localhost:YOUR_COMFYUI_PORT

# RunPod Configuration
POD_ID=your_runpod_pod_id
RUNPOD_HOST=your_runpod_public_ip
RUNPOD_PORT=your_ssh_port
```

⚠️ **Security Note**: Never commit your `.env` file. All variables are required for security.

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Deploy with PM2

```bash
pm2 start telegram_webhook_443_direct.py --name telegram-webhook
pm2 save
pm2 startup
```

## 🔌 API Integration

### Webhook Configuration

Configure your Telegram bot to use the webhook:

```bash
https://your-runpod-domain:443/
```

### Service Endpoints

- **Webhook**: Port 443 (HTTPS)
- **Chatterbox**: Configured via CHATTERBOX_API_URL
- **Ollama**: Configured via OLLAMA_ENGLISH_URL/OLLAMA_CHINESE_URL
- **ComfyUI**: Configured via COMFYUI_URL

## 💬 Usage Examples

The bot understands natural language requests:

- "Generate an image of a cyberpunk city"
- "Create a voice saying 'Welcome' in dramatic tone"
- "What time is it in Tokyo?"
- "你好，请生成一张山水画" (Chinese: Generate a landscape painting)

### Voice Generation Commands

```
/voice excited Hello world!
/voice calm Please relax and breathe deeply.
/voice dramatic The storm is coming!
```

### Emotion Parameters

- **neutral**: Balanced, default voice
- **excited**: High energy, enthusiastic
- **calm**: Relaxed, soothing
- **dramatic**: Theatrical, intense
- **sad**: Melancholic, subdued

## 🛠️ Development

### Git Workflow

1. Make changes locally
2. Test thoroughly
3. Commit to this repository
4. Deploy to RunPod server

### Monitoring

```bash
# Check service status
pm2 status telegram-webhook

# View logs
pm2 logs telegram-webhook --lines 50

# Monitor services
curl $CHATTERBOX_API_URL/health
```

### Deployment Script

Use the included `deploy.sh` script for quick deployment:

```bash
./deploy.sh
```

## 🔒 Security

- Owner-only access control
- Environment-based configuration
- No hardcoded credentials
- Webhook validation

## 🤝 Contributing

This project is designed for the RunPod + open-source AI stack community. Contributions are welcome!

### Prerequisites for Contributors

- Experience with RunPod GPU infrastructure
- Familiarity with ComfyUI workflows
- Understanding of Ollama model deployment
- Knowledge of Telegram Bot API

## 📝 License

MIT License - See LICENSE file for details

## 🙏 Acknowledgments

- RunPod for GPU infrastructure
- Ollama team for LLM deployment
- ComfyUI for flexible image generation
- Chatterbox for advanced TTS capabilities

---

**Note**: This project is specifically optimized for RunPod deployments. For other cloud providers or local setups, significant modifications may be required.