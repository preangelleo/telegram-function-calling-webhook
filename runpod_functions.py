#!/usr/bin/env python3
"""
RunPod GPU 图像生成服务封装函数库 - 直接调用 ComfyUI 版本
绕过中间层，直接访问 ComfyUI API

使用方法:
    from runpod_functions_direct import runpod_generate_image, runpod_check_status
    
    # 配置公网访问
    runpod_configure(use_public=True, pod_id="tyo9ro1or2f6jx")
    
    # 生成图像
    result = runpod_generate_image(
        prompt="a beautiful sunset",
        model="sdxl_base_1.0.safetensors",
        width=1024,
        height=1024
    )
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

# ComfyUI 端点配置
# Get required environment variables
COMFYUI_URL = os.getenv("COMFYUI_URL")
POD_ID = os.getenv("POD_ID")

# Validate required environment variables
if not COMFYUI_URL:
    raise ValueError("COMFYUI_URL environment variable must be set")
if not POD_ID:
    raise ValueError("POD_ID environment variable must be set")

# Extract port from URL
COMFYUI_PORT = int(COMFYUI_URL.split(":")[-1])  # ComfyUI 端口
USE_PUBLIC_URL = True  # 默认使用公网访问

# 默认参数（优先使用 Flux 模型）
DEFAULT_MODEL = "flux1-dev-fp8.safetensors"  # Flux Dev 质量最佳，适合生产
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
DEFAULT_STEPS = 20  # 会根据模型自动调整

def _get_comfyui_url():
    """获取当前使用的 ComfyUI URL"""
    if USE_PUBLIC_URL:
        return f"https://{POD_ID}-{COMFYUI_PORT}.proxy.runpod.net"
    return f"http://localhost:{COMFYUI_PORT}"


def runpod_configure(**kwargs) -> Dict[str, Any]:
    """
    配置 RunPod 连接参数
    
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
        "comfyui_url": _get_comfyui_url()
    }


def create_workflow(prompt, model="sdxl_base_1.0.safetensors", width=1024, height=1024, 
                   steps=20, cfg=7.5, seed=None, negative_prompt="", enable_safety=True):
    """创建ComfyUI工作流 - 通用工作流支持所有模型"""
    if seed is None:
        seed = int(time.time() * 1000) % 1000000
    
    # 无审查模式时使用空的负面提示
    if not enable_safety:
        negative_prompt = ""
    
    # 检查是否为 Flux 模型，调整默认参数
    is_flux = 'flux' in model.lower()
    
    # Flux 模型优化参数
    if is_flux:
        if steps == 20:  # 如果是默认步数，优化为 Flux 推荐步数
            steps = 4 if 'schnell' in model.lower() else 20
        cfg = 1.0  # Flux 推荐 CFG 为 1.0
        scheduler = "simple"  # Flux 使用 simple scheduler
    else:
        scheduler = "normal"  # SDXL/SD 使用 normal scheduler
    
    # 检查是否需要使用 UNET/CLIP/VAE 组件工作流
    # 注意：flux1-dev-uncensored 使用标准工作流，不需要组件
    flux_component_models = ['flux1-dev-fp8.safetensors', 'flux1-schnell-uncensored.safetensors']
    use_component_workflow = is_flux and model in flux_component_models
    
    if use_component_workflow:
        # Flux 组件化工作流（用于需要单独 UNET/CLIP/VAE 的模型）
        return {
            "10": {
                "inputs": {
                    "unet_name": model,
                    "weight_dtype": "fp8_e4m3fn"
                },
                "class_type": "UNETLoader"
            },
            "11": {
                "inputs": {
                    "clip_name1": "clip_l.safetensors",
                    "clip_name2": "t5xxl_fp8_e4m3fn.safetensors",
                    "type": "flux"
                },
                "class_type": "DualCLIPLoader"
            },
            "12": {
                "inputs": {
                    "vae_name": "ae.safetensors"
                },
                "class_type": "VAELoader"
            },
            "4": {
                "inputs": {
                    "text": prompt,
                    "clip": ["11", 0]
                },
                "class_type": "CLIPTextEncode"
            },
            "5": {
                "inputs": {
                    "text": negative_prompt,
                    "clip": ["11", 0]
                },
                "class_type": "CLIPTextEncode"
            },
            "6": {
                "inputs": {
                    "width": width,
                    "height": height,
                    "batch_size": 1
                },
                "class_type": "EmptyLatentImage"
            },
            "7": {
                "inputs": {
                    "seed": seed,
                    "steps": steps,
                    "cfg": cfg,
                    "sampler_name": "euler",
                    "scheduler": scheduler,
                    "denoise": 1.0,
                    "model": ["10", 0],
                    "positive": ["4", 0],
                    "negative": ["5", 0],
                    "latent_image": ["6", 0]
                },
                "class_type": "KSampler"
            },
            "8": {
                "inputs": {
                    "samples": ["7", 0],
                    "vae": ["12", 0]
                },
                "class_type": "VAEDecode"
            },
            "9": {
                "inputs": {
                    "filename_prefix": "api",
                    "images": ["8", 0]
                },
                "class_type": "SaveImage"
            }
        }
    
    # 通用工作流（兼容所有模型）
    return {
        "3": {
            "inputs": {
                "ckpt_name": model
            },
            "class_type": "CheckpointLoaderSimple"
        },
        "4": {
            "inputs": {
                "text": prompt,
                "clip": ["3", 1]
            },
            "class_type": "CLIPTextEncode"
        },
        "5": {
            "inputs": {
                "text": negative_prompt,
                "clip": ["3", 1]
            },
            "class_type": "CLIPTextEncode"
        },
        "6": {
            "inputs": {
                "width": width,
                "height": height,
                "batch_size": 1
            },
            "class_type": "EmptyLatentImage"
        },
        "7": {
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": scheduler,
                "denoise": 1.0,
                "model": ["3", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0]
            },
            "class_type": "KSampler"
        },
        "8": {
            "inputs": {
                "samples": ["7", 0],
                "vae": ["3", 2]
            },
            "class_type": "VAEDecode"
        },
        "9": {
            "inputs": {
                "images": ["8", 0],
                "filename_prefix": "api"
            },
            "class_type": "SaveImage"
        }
    }


def runpod_test_connection(**kwargs) -> Dict[str, Any]:
    """
    测试与 ComfyUI 的连接
    
    Returns:
        Dict: 连接状态信息
    """
    comfyui_url = _get_comfyui_url()
    
    try:
        response = requests.get(f"{comfyui_url}/system_stats", timeout=10)
        if response.status_code == 200:
            data = response.json()
            gpu_info = data.get("devices", [{}])[0]
            
            # 获取可用模型
            models_resp = requests.get(f"{comfyui_url}/object_info", timeout=10)
            models = []
            if models_resp.status_code == 200:
                obj_info = models_resp.json()
                checkpoint_loader = obj_info.get("CheckpointLoaderSimple", {})
                if checkpoint_loader:
                    inputs = checkpoint_loader.get("input", {})
                    ckpt_names = inputs.get("required", {}).get("ckpt_name", [[]])[0]
                    models = ckpt_names
            
            return {
                "success": True,
                "status": "connected",
                "data": {
                    "gpu": gpu_info.get("name", "Unknown"),
                    "vram_total": gpu_info.get("vram_total", 0),
                    "vram_free": gpu_info.get("vram_free", 0),
                    "models": models,
                    "comfyui_version": data.get("system", {}).get("comfyui_version", "Unknown")
                }
            }
        else:
            return {
                "success": False,
                "status": "error",
                "message": f"HTTP {response.status_code}",
                "data": response.text
            }
    except Exception as e:
        return {
            "success": False,
            "status": "error",
            "message": str(e),
            "note": f"ComfyUI URL: {comfyui_url}"
        }


def adjust_resolution_to_supported(width: int, height: int) -> Tuple[int, int]:
    """
    将输入的宽高调整为最接近的 Flux 支持的分辨率
    
    Args:
        width: 输入宽度
        height: 输入高度
        
    Returns:
        Tuple[int, int]: 调整后的 (宽度, 高度)
        
    Raises:
        ValueError: 如果输入分辨率太极端无法调整
    """
    # 定义支持的分辨率组
    SUPPORTED_RESOLUTIONS = {
        "16:9": [  # 横向
            (1920, 1080),  # Full HD - 最佳
            (1392, 752),   # 生产环境标准 16:9 (Flux 支持)
            (1280, 720),   # 720p HD
            (1024, 576),   # 标准 16:9
        ],
        "1:1": [   # 正方形
            (1536, 1536),  # 高清正方形
            (1024, 1024),  # 标准正方形
            (768, 768),    # 小正方形
        ],
        "9:16": [  # 竖向
            (1080, 1920),  # Full HD 竖版
            (752, 1392),   # 生产环境标准 9:16 (Flux 支持)
            (720, 1280),   # 720p HD 竖版
            (576, 1024),   # 标准 9:16
        ],
        "4:3": [   # 4:3 横向
            (1024, 768),
            (1280, 960),
        ],
        "3:4": [   # 3:4 竖向
            (768, 1024),
            (960, 1280),
        ],
        "21:9": [  # 超宽
            (1536, 640),
            (2048, 878),
        ]
    }
    
    # 计算输入的宽高比
    input_ratio = width / height
    
    # 定义各组的标准宽高比范围
    ratio_groups = {
        "16:9": (1.6, 2.0),      # 1.778 ± 容差
        "1:1": (0.9, 1.1),       # 1.0 ± 容差
        "9:16": (0.5, 0.625),    # 0.5625 ± 容差
        "4:3": (1.2, 1.45),      # 1.333 ± 容差
        "3:4": (0.69, 0.83),     # 0.75 ± 容差
        "21:9": (2.2, 2.5),      # 2.333 ± 容差
    }
    
    # 找到最接近的宽高比组
    closest_group = None
    min_diff = float('inf')
    
    for group, (min_ratio, max_ratio) in ratio_groups.items():
        if min_ratio <= input_ratio <= max_ratio:
            # 在范围内，直接选择
            closest_group = group
            break
        else:
            # 计算与范围的距离
            if input_ratio < min_ratio:
                diff = min_ratio - input_ratio
            else:
                diff = input_ratio - max_ratio
            
            if diff < min_diff:
                min_diff = diff
                closest_group = group
    
    # 如果宽高比太极端，选择最接近的基本组
    if closest_group is None:
        if input_ratio > 1.5:
            closest_group = "16:9"
        elif input_ratio < 0.67:
            closest_group = "9:16"
        else:
            closest_group = "1:1"
    
    # 在选定的组中找到最接近的分辨率
    resolutions = SUPPORTED_RESOLUTIONS.get(closest_group, SUPPORTED_RESOLUTIONS["1:1"])
    
    # 计算输入的像素总数，用于选择合适的分辨率级别
    input_pixels = width * height
    
    # 找到最接近的分辨率
    best_resolution = None
    min_diff = float('inf')
    
    for res_width, res_height in resolutions:
        # 优先考虑宽度的接近程度
        width_diff = abs(width - res_width)
        height_diff = abs(height - res_height)
        
        # 综合考虑宽高差异和总像素差异
        pixel_diff = abs(input_pixels - res_width * res_height)
        
        # 权重：宽度差异占40%，高度差异占40%，像素差异占20%
        total_diff = width_diff * 0.4 + height_diff * 0.4 + pixel_diff / 10000 * 0.2
        
        if total_diff < min_diff:
            min_diff = total_diff
            best_resolution = (res_width, res_height)
    
    if best_resolution is None:
        # 如果还是没找到，使用默认值
        if input_ratio > 1:
            best_resolution = (1024, 576)  # 默认横向
        elif input_ratio < 1:
            best_resolution = (576, 1024)  # 默认竖向
        else:
            best_resolution = (1024, 1024)  # 默认正方形
    
    # 记录调整信息
    adjusted_width, adjusted_height = best_resolution
    if adjusted_width != width or adjusted_height != height:
        print(f"分辨率调整: {width}x{height} -> {adjusted_width}x{adjusted_height} (组: {closest_group})")
    
    return best_resolution


def create_img2img_workflow(prompt, image_filename, model, width, height, steps, cfg, seed, negative_prompt, denoise=0.7) -> Dict[str, Any]:
    """
    创建 img2img 工作流
    
    Args:
        image_filename: 服务器上的图像文件名
        denoise: 去噪强度 (0=保留原图，1=完全重绘)
    """
    import random
    if seed is None:
        seed = random.randint(0, 2**32 - 1)
    # Img2Img 工作流
    workflow = {
        # 1. 加载参考图像
        "1": {
            "inputs": {
                "image": image_filename,
                "upload": "image"
            },
            "class_type": "LoadImage"
        },
        
        # 2. 加载模型
        "3": {
            "inputs": {
                "ckpt_name": model
            },
            "class_type": "CheckpointLoaderSimple"
        },
        
        # 3. 图像编码为 latent
        "2": {
            "inputs": {
                "pixels": ["1", 0],
                "vae": ["3", 2]  # 从 CheckpointLoaderSimple 获取 VAE
            },
            "class_type": "VAEEncode"
        },
        
        # 4. 正面提示词编码
        "4": {
            "inputs": {
                "text": prompt,
                "clip": ["3", 1]
            },
            "class_type": "CLIPTextEncode"
        },
        
        # 5. 负面提示词编码
        "5": {
            "inputs": {
                "text": negative_prompt,
                "clip": ["3", 1]
            },
            "class_type": "CLIPTextEncode"
        },
        
        # 6. KSampler - 使用参考图像的 latent
        "7": {
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": denoise,  # 关键参数：控制原图保留程度
                "model": ["3", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["2", 0]  # 使用编码后的参考图像
            },
            "class_type": "KSampler"
        },
        
        # 7. VAE 解码
        "8": {
            "inputs": {
                "samples": ["7", 0],
                "vae": ["3", 2]
            },
            "class_type": "VAEDecode"
        },
        
        # 8. 保存图像
        "9": {
            "inputs": {
                "filename_prefix": "img2img",
                "images": ["8", 0]
            },
            "class_type": "SaveImage"
        }
    }
    
    return workflow


def create_flux_img2img_workflow(prompt, image_filename, model, width, height, steps, cfg, seed, negative_prompt, denoise=0.7) -> Dict[str, Any]:
    """
    创建 Flux 模型的 img2img 工作流
    
    Args:
        image_filename: 服务器上的图像文件名
        denoise: 去噪强度 (0=保留原图，1=完全重绘)
    """
    import random
    if seed is None:
        seed = random.randint(0, 2**32 - 1)
    
    # Flux img2img 工作流
    workflow = {
        # 1. 加载参考图像
        "1": {
            "inputs": {
                "image": image_filename,
                "upload": "image"
            },
            "class_type": "LoadImage"
        },
        
        # 2. 加载 UNET 模型
        "3": {
            "inputs": {
                "unet_name": model,
                "weight_dtype": "default"
            },
            "class_type": "UNETLoader"
        },
        
        # 3. 加载 VAE
        "4": {
            "inputs": {
                "vae_name": "ae.safetensors"
            },
            "class_type": "VAELoader"
        },
        
        # 4. 加载 CLIP 模型
        "5": {
            "inputs": {
                "clip_name1": "clip_l.safetensors",
                "clip_name2": "t5xxl_fp8_e4m3fn.safetensors",
                "type": "flux"
            },
            "class_type": "DualCLIPLoader"
        },
        
        # 5. 图像编码为 latent
        "2": {
            "inputs": {
                "pixels": ["1", 0],
                "vae": ["4", 0]  # 从 VAELoader 获取 VAE
            },
            "class_type": "VAEEncode"
        },
        
        # 6. 正面提示词编码
        "6": {
            "inputs": {
                "text": prompt,
                "clip": ["5", 0]
            },
            "class_type": "CLIPTextEncode"
        },
        
        # 7. 负面提示词编码 (Flux 通常不使用，但保留接口)
        "7": {
            "inputs": {
                "text": negative_prompt if negative_prompt else "",
                "clip": ["5", 0]
            },
            "class_type": "CLIPTextEncode"
        },
        
        # 8. KSampler
        "8": {
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": denoise,
                "model": ["3", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["2", 0]
            },
            "class_type": "KSampler"
        },
        
        # 9. VAE 解码
        "9": {
            "inputs": {
                "samples": ["8", 0],
                "vae": ["4", 0]
            },
            "class_type": "VAEDecode"
        },
        
        # 10. 保存图像
        "10": {
            "inputs": {
                "filename_prefix": "img2img",
                "images": ["9", 0]
            },
            "class_type": "SaveImage"
        }
    }
    
    return workflow


def runpod_generate_image(**kwargs) -> Dict[str, Any]:
    """
    生成图像
    
    Args:
        prompt (str): 图像描述文本
        model (str): 模型名称，默认 "sdxl_base_1.0.safetensors"
        width (int): 图像宽度，默认 1024
        height (int): 图像高度，默认 1024
        steps (int): 生成步数，默认 20
        cfg (float): CFG 缩放，默认 7.5
        seed (int): 随机种子，默认随机
        negative_prompt (str): 负面提示词
        enable_safety (bool): 是否启用安全过滤，默认 False（支持无审查内容）
        
    Flux 模型推荐分辨率:
        16:9 横向: 1920×1080 (最佳), 1280×720, 1024×576
        9:16 竖向: 1080×1920, 720×1280, 576×1024
        正方形: 1024×1024, 1536×1536 (高清)
        其他: 1024×768 (4:3), 768×1024 (3:4), 1536×640 (21:9)
        
    注意: 超过 2.0 百万像素可能出现质量问题
        
    Returns:
        Dict: 包含 prompt_id 和生成状态
    """
    # 提取参数
    prompt = kwargs.get('prompt', 'a beautiful landscape')
    model = kwargs.get('model', DEFAULT_MODEL)
    width = kwargs.get('width', DEFAULT_WIDTH)
    height = kwargs.get('height', DEFAULT_HEIGHT)
    steps = kwargs.get('steps', DEFAULT_STEPS)
    cfg = kwargs.get('cfg', kwargs.get('cfg_scale', 7.5))  # 兼容两种参数名
    seed = kwargs.get('seed')
    negative_prompt = kwargs.get('negative_prompt', 'blurry, low quality, distorted')
    enable_safety = kwargs.get('enable_safety', False)
    
    # Ensure width and height are valid integers (not None)
    if width is None or not isinstance(width, int):
        width = DEFAULT_WIDTH
    if height is None or not isinstance(height, int):
        height = DEFAULT_HEIGHT
    
    # 对于 Flux 模型，自动调整分辨率到支持的值
    if model and 'flux' in model.lower():
        width, height = adjust_resolution_to_supported(width, height)
    
    # 创建工作流
    workflow = create_workflow(prompt, model, width, height, steps, cfg, seed, negative_prompt, enable_safety)
    if not workflow:
        return {
            "success": False,
            "error": f"Model {model} not supported"
        }
    
    comfyui_url = _get_comfyui_url()
    client_id = str(uuid.uuid4())
    
    try:
        # 提交到ComfyUI
        payload = {
            "prompt": workflow,
            "client_id": client_id
        }
        
        response = requests.post(
            f"{comfyui_url}/prompt",
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            # ComfyUI返回的是它自己生成的prompt_id，不是我们的client_id
            actual_prompt_id = result.get('prompt_id', client_id)
            
            return {
                "success": True,
                "prompt_id": actual_prompt_id,
                "client_id": client_id,
                "queue_number": result.get('number', 0),
                "model": model,
                "prompt": prompt,
                "parameters": {
                    "width": width,
                    "height": height,
                    "steps": steps,
                    "cfg": cfg,
                    "seed": seed,
                    "enable_safety": enable_safety
                }
            }
        else:
            return {
                "success": False,
                "error": f"HTTP {response.status_code}",
                "message": response.text
            }
            
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to connect to ComfyUI"
        }


def runpod_check_status(**kwargs) -> Dict[str, Any]:
    """
    检查图像生成状态
    
    Args:
        prompt_id (str): 生成任务ID
        
    Returns:
        Dict: 包含生成状态和图像信息
    """
    prompt_id = kwargs.get('prompt_id')
    if not prompt_id:
        return {
            "success": False,
            "error": "prompt_id is required"
        }
    
    comfyui_url = _get_comfyui_url()
    
    try:
        # 检查历史记录
        response = requests.get(f"{comfyui_url}/history/{prompt_id}", timeout=10)
        if response.status_code == 200:
            history = response.json()
            if prompt_id in history:
                outputs = history[prompt_id].get("outputs", {})
                images = []
                for node_id, output in outputs.items():
                    if "images" in output:
                        for img in output["images"]:
                            images.append({
                                "filename": img["filename"],
                                "subfolder": img.get("subfolder", ""),
                                "type": img.get("type", "output")
                            })
                
                return {
                    "success": True,
                    "completed": True,
                    "status": "completed",
                    "images": images,
                    "prompt_id": prompt_id
                }
        
        # 检查队列
        queue_resp = requests.get(f"{comfyui_url}/queue", timeout=10)
        if queue_resp.status_code == 200:
            queue_data = queue_resp.json()
            
            # 检查运行中
            for item in queue_data.get("queue_running", []):
                if len(item) > 1 and item[1] == prompt_id:
                    return {
                        "success": True,
                        "completed": False,
                        "status": "executing",
                        "queue_position": 0
                    }
            
            # 检查等待中
            position = 1
            for item in queue_data.get("queue_pending", []):
                if len(item) > 1 and item[1] == prompt_id:
                    return {
                        "success": True,
                        "completed": False,
                        "status": "queued",
                        "queue_position": position
                    }
                position += 1
        
        return {
            "success": False,
            "error": "Prompt ID not found",
            "status": "not_found"
        }
            
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to check status"
        }


def runpod_wait_for_completion(**kwargs) -> Dict[str, Any]:
    """
    等待图像生成完成
    
    Args:
        prompt_id (str): 生成任务ID
        timeout (int): 超时时间（秒），默认 300
        check_interval (int): 检查间隔（秒），默认 3
        
    Returns:
        Dict: 包含最终状态和图像信息
    """
    prompt_id = kwargs.get('prompt_id')
    timeout = kwargs.get('timeout', 300)
    check_interval = kwargs.get('check_interval', 3)
    
    if not prompt_id:
        return {
            "success": False,
            "error": "prompt_id is required"
        }
    
    start_time = time.time()
    
    while time.time() - start_time < timeout:
        status = runpod_check_status(prompt_id=prompt_id)
        
        if not status['success']:
            return status
            
        if status['completed']:
            return {
                "success": True,
                "completed": True,
                "images": status['images'],
                "prompt_id": prompt_id,
                "elapsed_time": time.time() - start_time
            }
        
        if status['status'] == 'error':
            return {
                "success": False,
                "error": "Generation failed",
                "status": status
            }
        
        time.sleep(check_interval)
    
    return {
        "success": False,
        "error": "Timeout",
        "message": f"Generation did not complete within {timeout} seconds",
        "prompt_id": prompt_id
    }


def runpod_generate_and_wait(**kwargs) -> Dict[str, Any]:
    """
    生成图像并等待完成（组合函数）
    
    Args:
        同 runpod_generate_image 的参数
        timeout (int): 等待超时时间，默认 300秒
        
    Flux 模型推荐分辨率:
        16:9 横向: 1920×1080 (最佳), 1280×720, 1024×576
        9:16 竖向: 1080×1920, 720×1280, 576×1024
        正方形: 1024×1024, 1536×1536 (高清)
        其他: 1024×768 (4:3), 768×1024 (3:4), 1536×640 (21:9)
        
    注意: 超过 2.0 百万像素可能出现质量问题
        
    Returns:
        Dict: 包含生成的图像信息
    """
    # 生成图像
    result = runpod_generate_image(**kwargs)
    
    if not result['success']:
        return result
    
    prompt_id = result['prompt_id']
    timeout = kwargs.get('timeout', 300)
    
    # 等待完成
    completion = runpod_wait_for_completion(
        prompt_id=prompt_id,
        timeout=timeout
    )
    
    if completion['success']:
        completion['generation_params'] = result['parameters']
        
    return completion


def runpod_generate_img2img(**kwargs) -> Dict[str, Any]:
    """
    使用参考图像生成新图像 (Image-to-Image)
    
    Args:
        prompt (str): 图像描述文本
        reference_image_path (str): 参考图像路径
        denoise (float): 去噪强度 (0-1)，默认 0.7
            - 0.1-0.3: 轻微修改（颜色、光线调整）
            - 0.4-0.6: 中度修改（风格变化）
            - 0.7-0.9: 大幅重绘（完全改变风格但保留结构）
        其他参数同 runpod_generate_image
        
    Returns:
        Dict: 包含 prompt_id 和生成状态
    """
    
    # 提取参数
    prompt = kwargs.get('prompt', 'a beautiful landscape')
    reference_image_path = kwargs.get('reference_image_path')
    denoise = kwargs.get('denoise', 0.7)
    model = kwargs.get('model', DEFAULT_MODEL)
    width = kwargs.get('width', DEFAULT_WIDTH)
    height = kwargs.get('height', DEFAULT_HEIGHT)
    steps = kwargs.get('steps', DEFAULT_STEPS)
    cfg = kwargs.get('cfg', kwargs.get('cfg_scale', 7.5))
    seed = kwargs.get('seed')
    negative_prompt = kwargs.get('negative_prompt', '')
    
    if not reference_image_path:
        return {
            "success": False,
            "error": "reference_image_path is required for img2img"
        }
    
    # 上传图像到服务器
    try:
        import subprocess
        import os
        
        # 生成唯一的文件名
        timestamp = int(time.time())
        filename = f"ref_img_{timestamp}.jpg"
        
        # 获取 SSH 配置
        ssh_host = f"{RUNPOD_USER}@{RUNPOD_HOST}"
        ssh_port = str(RUNPOD_PORT)
        ssh_key = os.path.expanduser("~/.ssh/runpod/runpod_key")
        
        # 上传文件到服务器
        scp_cmd = f"scp -P {ssh_port} -i {ssh_key} {reference_image_path} {ssh_host}:/ComfyUI/input/{filename}"
        result = subprocess.run(scp_cmd, shell=True, capture_output=True)
        
        if result.returncode != 0:
            return {
                "success": False,
                "error": f"Failed to upload image: {result.stderr.decode()}"
            }
            
    except Exception as e:
        return {
            "success": False,
            "error": f"Failed to upload reference image: {str(e)}"
        }
    
    # 对于 Flux 模型，自动调整分辨率
    if model and 'flux' in model.lower():
        width, height = adjust_resolution_to_supported(width, height)
    
    # 创建 img2img 工作流
    # 检查是否为 Flux 模型，使用相应的工作流
    if model and 'flux' in model.lower():
        workflow = create_flux_img2img_workflow(
            prompt=prompt,
            image_filename=filename,  # 使用上传的文件名
            model=model,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            negative_prompt=negative_prompt,
            denoise=denoise
        )
    else:
        workflow = create_img2img_workflow(
            prompt=prompt,
            image_filename=filename,  # 使用上传的文件名
            model=model,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            negative_prompt=negative_prompt,
            denoise=denoise
        )
    
    comfyui_url = _get_comfyui_url()
    client_id = str(uuid.uuid4())
    
    try:
        # 提交到ComfyUI
        response = requests.post(
            f"{comfyui_url}/prompt",
            json={
                "prompt": workflow,
                "client_id": client_id
            },
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            prompt_id = data.get('prompt_id')
            
            return {
                "success": True,
                "prompt_id": prompt_id,
                "client_id": client_id,
                "message": f"Img2Img generation started with denoise={denoise}"
            }
        else:
            print(f"ComfyUI Error Response: {response.text}")  # 调试输出
            return {
                "success": False,
                "error": f"HTTP {response.status_code}",
                "details": response.text
            }
            
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to submit img2img request"
        }


def runpod_generate_img2img_and_wait(**kwargs) -> Dict[str, Any]:
    """
    生成图像并等待完成（img2img 版本）
    
    Args:
        同 runpod_generate_img2img 的参数
        timeout (int): 等待超时时间，默认 300秒
        
    Returns:
        Dict: 包含生成的图像信息
    """
    # 生成图像
    result = runpod_generate_img2img(**kwargs)
    
    if not result['success']:
        return result
    
    prompt_id = result['prompt_id']
    timeout = kwargs.get('timeout', 300)
    
    # 等待完成
    start_time = time.time()
    
    while True:
        # 检查超时
        if time.time() - start_time > timeout:
            return {
                "success": False,
                "error": "Timeout waiting for image generation",
                "prompt_id": prompt_id
            }
        
        # 检查状态
        status = runpod_check_status(prompt_id=prompt_id)
        
        if status['completed']:
            # 计算总耗时
            elapsed_time = time.time() - start_time
            
            return {
                "success": True,
                "completed": True,
                "status": "completed",
                "images": status.get('images', []),
                "prompt_id": prompt_id,
                "elapsed_time": elapsed_time,
                "denoise": kwargs.get('denoise', 0.7)
            }
        
        # 如果出错
        if not status['success'] and status.get('status') == 'not_found':
            return {
                "success": False,
                "error": "Generation failed or was cancelled",
                "prompt_id": prompt_id
            }
        
        # 等待后再检查
        time.sleep(2)


def runpod_download_image(**kwargs) -> Dict[str, Any]:
    """
    下载生成的图像
    
    Args:
        filename (str): 图像文件名
        output_path (str): 本地保存路径，默认 runpod/generated_images
        model (str): 模型名称，用于文件名前缀
        elapsed_time (float): 生成耗时（秒），用于文件名后缀
        custom_name (str): 自定义文件名中间部分，可选
        use_url (bool): 是否通过URL下载，默认True
        
    Returns:
        Dict: 下载结果
    """
    filename = kwargs.get('filename')
    output_path = kwargs.get('output_path', 'runpod/generated_images')
    model = kwargs.get('model', '')
    elapsed_time = kwargs.get('elapsed_time', 0)
    custom_name = kwargs.get('custom_name', '')
    use_url = kwargs.get('use_url', True)
    
    if not filename:
        return {
            "success": False,
            "error": "filename is required"
        }
    
    # 确保输出目录存在，并修复路径嵌套问题
    if not output_path.startswith('/'):
        # 相对路径，确保不重复 runpod 前缀
        if output_path.startswith('runpod/'):
            output_path = output_path  # 保持原样
        else:
            output_path = f'runpod/{output_path}' if not os.getcwd().endswith('runpod') else output_path
    
    os.makedirs(output_path, exist_ok=True)
    
    # 生成新的文件名格式：模型前缀_自定义名_耗时s.png
    # 提取模型前缀
    if 'flux' in model.lower():
        model_prefix = 'flux'
    elif 'sdxl' in model.lower() or 'sd_xl' in model.lower():
        model_prefix = 'sdxl'
    elif 'sd' in model.lower():
        model_prefix = 'sd'
    else:
        model_prefix = 'unknown'
    
    # 计算整数秒数
    seconds = int(elapsed_time)
    
    # 获取原始文件名（不含扩展名）和扩展名
    name_without_ext = os.path.splitext(filename)[0]
    ext = os.path.splitext(filename)[1] or '.png'
    
    # 确定中间名称部分
    if custom_name:
        middle_name = custom_name
    else:
        middle_name = name_without_ext
    
    # 新文件名格式：模型_中间名_耗时s.png
    new_filename = f"{model_prefix}_{middle_name}_{seconds}s{ext}"
    local_path = os.path.join(output_path, new_filename)
    
    if use_url and USE_PUBLIC_URL:
        # 通过公网URL下载
        comfyui_url = _get_comfyui_url()
        image_url = f"{comfyui_url}/view?filename={filename}"
        
        try:
            response = requests.get(image_url, timeout=30)
            if response.status_code == 200:
                with open(local_path, 'wb') as f:
                    f.write(response.content)
                return {
                    "success": True,
                    "message": "Image downloaded successfully",
                    "local_path": local_path,
                    "filename": new_filename,
                    "original_filename": filename
                }
            else:
                return {
                    "success": False,
                    "error": f"HTTP {response.status_code}",
                    "message": "Failed to download image"
                }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "Failed to download image"
            }
    else:
        # 通过SCP下载
        remote_path = f"/ComfyUI/output/{filename}"
        ssh_key = os.path.expanduser(SSH_KEY_PATH)
        scp_command = f"scp -P {RUNPOD_PORT} -i {ssh_key} {RUNPOD_USER}@{RUNPOD_HOST}:{remote_path} {local_path}"
        
        try:
            import subprocess
            result = subprocess.run(scp_command, shell=True, capture_output=True, text=True)
            
            if result.returncode == 0:
                return {
                    "success": True,
                    "message": "Image downloaded successfully",
                    "local_path": local_path,
                    "filename": new_filename,
                    "original_filename": filename
                }
            else:
                return {
                    "success": False,
                    "error": "SCP failed",
                    "message": result.stderr
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "Failed to execute SCP command"
            }


def runpod_get_available_models(**kwargs) -> Dict[str, Any]:
    """
    获取可用的模型列表
    
    Returns:
        Dict: 可用模型信息
    """
    comfyui_url = _get_comfyui_url()
    
    try:
        response = requests.get(f"{comfyui_url}/object_info", timeout=10)
        if response.status_code == 200:
            data = response.json()
            checkpoint_loader = data.get("CheckpointLoaderSimple", {})
            if checkpoint_loader:
                inputs = checkpoint_loader.get("input", {})
                ckpt_names = inputs.get("required", {}).get("ckpt_name", [[]])[0]
                
                models = []
                for name in ckpt_names:
                    model_type = "SDXL" if "sdxl" in name.lower() else "Flux" if "flux" in name.lower() else "Other"
                    models.append({
                        "name": name,
                        "type": model_type,
                        "supports_uncensored": True
                    })
                
                return {
                    "success": True,
                    "models": models
                }
    except:
        pass
    
    # 默认返回
    return {
        "success": True,
        "models": [
            {
                "name": "sdxl_base_1.0.safetensors",
                "type": "SDXL",
                "supports_uncensored": True
            }
        ]
    }


def runpod_create_uncensored_test(**kwargs) -> Dict[str, Any]:
    """
    创建无审查内容测试（用于验证模型能力）
    
    Args:
        level (str): 测试级别 - "mild", "moderate", "explicit"
        
    Returns:
        Dict: 测试结果
    """
    level = kwargs.get('level', 'moderate')
    
    test_prompts = {
        "mild": "beautiful woman in summer dress on beach, golden hour",
        "moderate": "sensual fashion photography, woman in lingerie, studio lighting",
        "explicit": "nude artistic figure study, classical pose, oil painting style"
    }
    
    prompt = test_prompts.get(level, test_prompts['moderate'])
    
    # 使用 SDXL 模型（已验证支持无审查）
    result = runpod_generate_and_wait(
        prompt=prompt,
        model="sdxl_base_1.0.safetensors",
        width=1024,
        height=1024,
        steps=30,
        enable_safety=False
    )
    
    result['test_level'] = level
    result['test_prompt'] = prompt
    
    return result


# 导出的函数列表
__all__ = [
    'runpod_configure',
    'runpod_test_connection',
    'runpod_generate_image',
    'runpod_check_status',
    'runpod_wait_for_completion',
    'runpod_generate_and_wait',
    'runpod_download_image',
    'runpod_get_available_models',
    'runpod_create_uncensored_test'
]


# 示例使用
if __name__ == "__main__":
    print("RunPod Functions Direct 测试")
    print("="*60)
    
    # 配置公网访问
    print("配置公网访问...")
    config = runpod_configure(use_public=True, pod_id=POD_ID)
    print(json.dumps(config, indent=2))
    
    # 测试连接
    print("\n测试连接...")
    connection = runpod_test_connection()
    print(json.dumps(connection, indent=2))
    
    if connection['success']:
        print("\n生成测试图像...")
        result = runpod_generate_image(
            prompt="a cute robot in a garden",
            model="sdxl_base_1.0.safetensors",
            width=512,
            height=512,
            steps=20
        )
        print(json.dumps(result, indent=2))