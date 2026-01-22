from ast import Str
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # 解决内存问题

os.environ['HF_DATASETS_CACHE'] = '/home/huiwei/fy/gzx/models'
os.environ['HF_HOME'] = '/home/huiwei/fy/gzx/models'
os.environ['TRANSFORMERS_CACHE'] = '/home/huiwei/fy/gzx/models'
os.environ['TORCH_HOME'] = '/home/huiwei/fy/gzx/models'
os.environ['MODELSCOPE_CACHE'] = '/home/huiwei/fy/gzx/models'
os.environ["HF_TOKEN"] = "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"
os.environ["TORCH_USE_CUDA_DSA"] = "1"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

# os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'
# os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'

import torch
import torchvision

import json
import shutil
import glob
import pandas as pd
from pathlib import Path
from PIL import Image

from collections import defaultdict
import time
from datetime import datetime
import requests
from tqdm import tqdm
import hashlib
import argparse
import random
import base64
from openai import OpenAI

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.cuda.empty_cache()

from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
class Qwen2_5_vl:
    def __init__(self):
        # self.API_URL = "http://0.0.0.0:8001/v1/chat/completions"
        # self.headers = {"Content-Type": "application/json"}
        # self.model = "qwen2_5vl"
        # self.client = OpenAI(
        #     base_url="http://localhost:8000/v1",
        #     api_key="EMPTY"  # LLaMA-Factory 默认不会校验，可以随便写
        # )
        # self.client = OpenAI(
        #     base_url='https://api-inference.modelscope.cn/v1',
        #     api_key='ms-636645ce-74be-4bd8-8ca3-02509d836010', # ModelScope Token
        # )
        self.model_path = "../models/Qwen2.5-VL-7B-Instruct"
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_path, torch_dtype=torch.bfloat16, device_map={"":self.device}
        )
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        # 移除 self.model.to(self.device) 因为已经通过device_map指定了设备
    
    def call_api(self, prompt, text, image_path):
        # 检查图像文件大小（API可能有大小限制）
        file_size = os.path.getsize(image_path)
        if file_size > 10 * 1024 * 1024:  # 10MB限制
            print(f"Warning: Image file too large ({file_size} bytes), skipping...")
            return None

        # 将本地图像转换为base64
        with open(image_path, "rb") as image_file:
            base64_image = base64.b64encode(image_file.read()).decode('utf-8')
                
        max_retries = 20  # 增加重试次数

        messages=[{
            'role':
                'system',
            'content': [{
                'type': 'text',
                'text': "You are a detection expert. We will give you an (image, text) pair to detect if it is AI generated. Follow *exactly* our steps and output in ONLY JSON format each time.",
            }],}, {
            'role':
                'user',
            'content': [{
                'type': 'text',
                'text': f"{prompt}",
            }, {
                'type': 'image_url',  # 修复：使用 image_url
                'image_url': {
                    'url': f"data:image/jpeg;base64,{base64_image}"
                }
            }],
        }]
        
        for attempt in range(max_retries):
            try:
                # 增加指数退避延迟
                if attempt > 0:
                    delay = min(2 ** attempt, 60)  # 最大延迟60秒
                    print(f"Retry attempt {attempt}, waiting {delay}s...")
                    time.sleep(delay)
                
                response = self.client.chat.completions.create(
                    model="qwen2_5vl",
                    messages=messages,
                )
                result = response.choices[0].message.content
                print(result)
                return result
                result = response.json()["choices"][0]["message"]["content"]
                print(result)
                return result
            except requests.exceptions.Timeout:
                print(f"Timeout on attempt {attempt + 1}/{max_retries}")
                if attempt == max_retries - 1:
                    print("All retry attempts failed due to timeout")
                    return None
            except requests.exceptions.HTTPError as e:
                if response.status_code == 500:
                    print(f"Server error (500) on attempt {attempt + 1}/{max_retries}")
                    if attempt == max_retries - 1:
                        print("All retry attempts failed due to server error")
                        return None
                else:
                    print(f"HTTP error {response.status_code}: {e}")
                    return None
            except requests.exceptions.RequestException as e:
                print(f"Request failed on attempt {attempt + 1}/{max_retries}: {e}")
                if attempt == max_retries - 1:
                    return None
            except Exception as e:
                error_msg = str(e)
                print(f"Error in Qwen2-VL caption generation: {error_msg}")
                
                # 检查是否是内容安全问题
                if "inappropriate content" in error_msg or "data_inspection_failed" in error_msg:
                    print("Content safety filter triggered, skipping this image...")
                    return None
                elif "400" in error_msg:
                    wait_time = (2 ** attempt) + random.uniform(1, 3)  # 指数退避 + 随机延时
                    print(f"API request error, waiting {wait_time:.1f}s before retry {attempt+1}/{max_retries}")
                    time.sleep(wait_time)
                    continue
                elif "429" in error_msg:  # Rate limit error
                    wait_time = min(60, (3 ** attempt) + random.uniform(5, 15))  # 更长的指数退避
                    print(f"Rate limit hit, waiting {wait_time:.1f}s before retry {attempt+1}/{max_retries}")
                    time.sleep(wait_time)
                    continue
                else:
                    wait_time = (2 ** attempt) + random.uniform(2, 5)  # 更长的等待时间
                    print(f"Error: {error_msg}")
                    if attempt == max_retries - 1:
                        return None
                    continue
        
        return "Error: Max retries exceeded due to rate limiting"

    def call(self, prompt, text, image_path):
        # 检查图像文件大小（API可能有大小限制）
        file_size = os.path.getsize(image_path)
        if file_size > 10 * 1024 * 1024:  # 10MB限制
            print(f"Warning: Image file too large ({file_size} bytes), skipping...")
            return None
        
        # 修复：使用正确的messages格式，直接传递图像路径
        messages=[
            {
                'role': 'system',
                'content': "You are a detection expert. We will give you an (image, text) pair to detect if it is AI generated. Follow *exactly* our steps and output in JSON each time."
            },
            {
                'role': 'user',
                'content': [
                    {
                        'type': 'text',
                        'text': f"{prompt}"
                    },
                    {
                        'type': 'image',
                        'image': image_path  # 直接使用图像路径
                    }
                ]
            }
        ]
                
        try:
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(self.device)
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=4096,  # 增加输出长度限制，避免JSON被截断
            )
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            
            return output_text[0] if output_text else ""
        
        except Exception as e:
            error_msg = str(e)
            print(f"Error in Qwen2.5-VL: {error_msg}")

            import traceback
            traceback.print_exc()
            
            return None
   

from transformers import AutoProcessor, Llama4ForConditionalGeneration
# from http import HTTPStatus
# import dashscope
class Llama4:
    def __init__(self):
        # self.client = OpenAI(
        #     base_url="http://localhost:8001/v1",
        #     api_key="EMPTY"  # LLaMA-Factory 默认不会校验，可以随便写
        # )
        # self.headers = {"Content-Type": "application/json"}
        
        # # 修复：启用本地模型支持
        self.model_id = "../models/models--meta-llama--Llama-4-Scout-17B-16E-Instruct/snapshots/92f3b1597a195b523d8d9e5700e57e4fbb8f20d3"
        # self.model_id = "../models/models--meta-llama--Llama-4-Scout-17B-16E-Instruct"  # 使用可用的模型
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.device = device
        # 注释掉模型加载以避免内存问题，优先使用API
        self.model = Llama4ForConditionalGeneration.from_pretrained(
            self.model_id,
            attn_implementation="flex_attention",
            device_map={"": self.device},  # 直接指定设备而不是使用auto
            # device_map="auto",  # 注释掉auto模式，避免多GPU设备冲突
            torch_dtype=torch.bfloat16,
        )
    
    def call_api(self, prompt, text, image_path):
        # 检查图像文件大小（API可能有大小限制）
        file_size = os.path.getsize(image_path)
        if file_size > 10 * 1024 * 1024:  # 10MB限制
            print(f"Warning: Image file too large ({file_size} bytes), skipping...")
            return None

        # 将本地图像转换为base64
        with open(image_path, "rb") as image_file:
            base64_image = base64.b64encode(image_file.read()).decode('utf-8')
                
        max_retries = 20  # 增加重试次数

        messages=[
            {
                'role':
                    'system',
                'content': [{
                    'type': 'text',
                    'text': "You are a detection expert. We will give you an (image, text) pair to detect if it is AI generated. Follow *exactly* our steps and output ONLY in JSON format each time.",
                }],
            },
            {
                'role':
                    'user',
                'content': [{
                    'type': 'text',
                    'text': f"{prompt}",
                }, {
                    'type': 'image_url',  # 修复：使用 image_url
                    'image_url': {
                        'url': f"data:image/jpeg;base64,{base64_image}"
                    }
                }],
            }
        ]
        
        for attempt in range(max_retries):
            try:
                # 增加指数退避延迟
                if attempt > 0:
                    delay = min(2 ** attempt, 60)  # 最大延迟60秒
                    print(f"Llama4 retry attempt {attempt}, waiting {delay}s...")
                    time.sleep(delay)
                
                response = self.client.chat.completions.create(
                    model="llama4",
                    messages=messages
                )
                result = response.choices[0].message.content
                print(result)
                return result
                """
                response = self.client.chat.completions.create(
                    # model='LLM-Research/Llama-4-Scout-17B-16E-Instruct',
                    model='gemini-2.5-pro',
                    # model="meta-llama/Llama-4-Scout-17B-16E-Instruct:cerebras",
                    # model="meta-llama/Llama-4-Scout-17B-16E-Instruct:together", # ModelScope Model-Id, required
                    messages=[
                        {
                            'role':
                                'system',
                            'content': [{
                                'type': 'text',
                                'text': "You are a detection expert. We will give you an (image, text) pair to detect if it is AI generated. Follow *exactly* our steps and output ONLY in JSON format each time.",
                            }],
                        },
                        {
                            'role':
                                'user',
                            'content': [{
                                'type': 'text',
                                'text': f"{prompt}",
                            }, {
                                'type': 'image_url',  # 修复：使用 image_url
                                'image_url': {
                                    'url': f"data:image/jpeg;base64,{base64_image}"
                                }
                            }],
                        }
                    ],

                    # 添加参数来减少幻觉和提高准确性
                    temperature=0.1,  # 降低随机性，提高准确性
                    max_tokens=1024,  # 增加输出长度限制以处理更复杂的分析，避免JSON被截断
                    top_p=0.8,        # 减少词汇选择范围，提高一致性
                    frequency_penalty=0.2,  # 减少重复
                    presence_penalty=0.1,   # 鼓励多样性但不过度
                    stream=False  # 改为非流式，便于处理完整响应
                )
                # print("API生成的描述：")
                # print(response)
                # return response
                content = response.choices[0].message.content
                """
                
            
            except requests.exceptions.RequestException as e:
                print(f"Llama4 request failed on attempt {attempt + 1}/{max_retries}: {e}")
                if attempt == max_retries - 1:
                    return None
            except Exception as e:
                print(f"Llama4 unexpected error on attempt {attempt + 1}/{max_retries}: {e}")
                if attempt == max_retries - 1:
                    return None
         
        return None

    def call(self, prompt, text, image_path):
        # 检查图像文件大小（API可能有大小限制）
        file_size = os.path.getsize(image_path)
        if file_size > 10 * 1024 * 1024:  # 10MB限制
            print(f"Warning: Image file too large ({file_size} bytes), skipping...")
            return None

        # 将本地图像转换为base64
        with open(image_path, "rb") as image_file:
            base64_image = base64.b64encode(image_file.read()).decode('utf-8')

        messages = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "You are a detection expert. We will give you an (image, text) pair to detect if it is AI generated. Follow *exactly* our steps and output in JSON each time."},
                ]
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": f"data:image/jpeg;base64,{base64_image}"},
                    {"type": "text", "text": "Can you describe how these two images are similar, and how they differ?"},
                ]
            },
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=256,
        )
        response = self.processor.batch_decode(outputs[:, inputs["input_ids"].shape[-1]:])[0]
        print(response)
        print(outputs[0])
        return response
            
from transformers import AutoProcessor, LlavaForConditionalGeneration
import requests
class Llava_1_5_7b_hf:
    def __init__(self):
        # self.client = OpenAI(
        #     base_url="http://localhost:8002/v1",
        #     api_key="EMPTY"  # LLaMA-Factory 默认不会校验，可以随便写
        # )
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model_path = "../models/llava-1.5-7b-hf"
        self.model = LlavaForConditionalGeneration.from_pretrained(
            self.model_path, 
            torch_dtype=torch.float16, 
            low_cpu_mem_usage=True, 
        ).to(self.device)
        self.processor = AutoProcessor.from_pretrained(self.model_path)

    def call_api(self, prompt, text, image_path):
        # 检查图像文件大小（API可能有大小限制）
        file_size = os.path.getsize(image_path)
        if file_size > 10 * 1024 * 1024:  # 10MB限制
            print(f"Warning: Image file too large ({file_size} bytes), skipping...")
            return None

        # 将本地图像转换为base64
        with open(image_path, "rb") as image_file:
            base64_image = base64.b64encode(image_file.read()).decode('utf-8')
                
        max_retries = 20  # 增加重试次数

        messages=[{
            'role':
                'system',
            'content': [{
                'type': 'text',
                'text': "You are a detection expert. We will give you an (image, text) pair to detect if it is AI generated. Follow *exactly* our steps and output in JSON each time.",
            }],}, {
            'role':
                'user',
            'content': [{
                'type': 'text',
                'text': f"{prompt}",
            }, {
                'type': 'image_url',  # 修复：使用 image_url
                'image_url': {
                    'url': f"data:image/jpeg;base64,{base64_image}"
                }
            }],
        }]
        
        for attempt in range(max_retries):
            try:
                # 增加指数退避延迟
                if attempt > 0:
                    delay = min(2 ** attempt, 60)  # 最大延迟60秒
                    print(f"Retry attempt {attempt}, waiting {delay}s...")
                    time.sleep(delay)
                
                response = self.client.chat.completions.create(
                    model="llava",
                    messages=messages,
                )
                result = response.choices[0].message.content
                print(result)
                return result
            except requests.exceptions.Timeout:
                print(f"Timeout on attempt {attempt + 1}/{max_retries}")
                if attempt == max_retries - 1:
                    print("All retry attempts failed due to timeout")
                    return None
            except requests.exceptions.HTTPError as e:
                if response.status_code == 500:
                    print(f"Server error (500) on attempt {attempt + 1}/{max_retries}")
                    if attempt == max_retries - 1:
                        print("All retry attempts failed due to server error")
                        return None
                else:
                    print(f"HTTP error {response.status_code}: {e}")
                    return None
            except requests.exceptions.RequestException as e:
                print(f"Request failed on attempt {attempt + 1}/{max_retries}: {e}")
                if attempt == max_retries - 1:
                    return None
            except Exception as e:
                error_msg = str(e)
                print(f"Error in Llava caption generation: {error_msg}")
                
                # 检查是否是内容安全问题
                if "inappropriate content" in error_msg or "data_inspection_failed" in error_msg:
                    print("Content safety filter triggered, skipping this image...")
                    return None
                elif "400" in error_msg:
                    wait_time = (2 ** attempt) + random.uniform(1, 3)  # 指数退避 + 随机延时
                    print(f"API request error, waiting {wait_time:.1f}s before retry {attempt+1}/{max_retries}")
                    time.sleep(wait_time)
                    continue
                elif "429" in error_msg:  # Rate limit error
                    wait_time = min(60, (3 ** attempt) + random.uniform(5, 15))  # 更长的指数退避
                    print(f"Rate limit hit, waiting {wait_time:.1f}s before retry {attempt+1}/{max_retries}")
                    time.sleep(wait_time)
                    continue
                else:
                    wait_time = (2 ** attempt) + random.uniform(2, 5)  # 更长的等待时间
                    print(f"Error: {error_msg}")
                    if attempt == max_retries - 1:
                        return None
                    continue
        
        return "Error: Max retries exceeded due to rate limiting"

    def call(self, prompt, text, image_path):
        # 检查图像文件大小（API可能有大小限制）
        file_size = os.path.getsize(image_path)
        if file_size > 10 * 1024 * 1024:  # 10MB限制
            print(f"Warning: Image file too large ({file_size} bytes), skipping...")
            return None

        # # 将本地图像转换为base64
        # with open(image_path, "rb") as image_file:
        #     base64_image = base64.b64encode(image_file.read()).decode('utf-8')
                
        # max_retries = 20  # 增加重试次数

        messages=[{
            'role':
                'system',
            'content': [{
                'type': 'text',
                'text': "You are a detection expert. We will give you an (image, text) pair to detect if it is AI generated. Follow *exactly* our steps and output in JSON each time.",
            }],}, {
            'role':
                'user',
            'content': [{
                'type': 'text',
                'text': f"{prompt}",
            }, {
                'type': 'image',  # 修复：使用 image_url
            }],
        }]

        new_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        raw_image = Image.open(image_path)
        inputs = self.processor(images=raw_image, text=new_prompt, return_tensors='pt').to(self.device, torch.float16)

        output = self.model.generate(**inputs, max_new_tokens=4096, do_sample=False)
        result = self.processor.decode(output[0][2:], skip_special_tokens=True)
        print(result)
        
        return result


# from transformers import AutoModelForCausalLM
# from janus.models import MultiModalityCausalLM, VLChatProcessor
# from janus.utils.io import load_pil_images
class DeepseekJanusPro:
    def __init__(self):
        self.model_path = "deepseek-ai/Janus-Pro-7B"
        self.vl_chat_processor: VLChatProcessor = VLChatProcessor.from_pretrained(self.model_path)
        self.tokenizer = self.vl_chat_processor.tokenizer
        self.vl_gpt: MultiModalityCausalLM = AutoModelForCausalLM.from_pretrained(
            self.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16
        )
        self.device = device
        self.vl_gpt.to(self.device)
    
    def call(self, prompt, text, image_path):
        max_retries = 3  # 本地模型重试次数较少
        
        for attempt in range(max_retries):
            try:
                conversation = [
                    {
                        "role": "System", 
                        "content": "You are a detection expert. We will give you an (image, text) pair to detect if it is AI generated. Follow *exactly* our steps and MUST output in JSON format."
                    },
                    {
                        "role": "User",
                        "content": f"{prompt}",
                        "images": [image_path],
                    },
                ]
                # load images and prepare for inputs
                pil_images = load_pil_images(conversation)
                prepare_inputs = self.vl_chat_processor(
                    conversations=conversation, images=pil_images, force_batchify=True
                ).to(self.vl_gpt.device)
                # run image encoder to get the image embeddings
                inputs_embeds = self.vl_gpt.prepare_inputs_embeds(**prepare_inputs)
                # run the model
                outputs = self.vl_gpt.language_model.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=prepare_inputs.attention_mask,
                    pad_token_id=self.tokenizer.eos_token_id,
                    bos_token_id=self.tokenizer.bos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    max_new_tokens=512,
                    do_sample=False,
                    use_cache=True,
                )
                answer = self.tokenizer.decode(outputs[0].cpu().tolist(), skip_special_tokens=True)
                
                # 提取纯净的Assistant回复，去除System和User的prompt内容
                # DeepSeek模型返回完整对话，需要提取Assistant的回复部分
                
                # 首先尝试找到Assistant标识
                if "Assistant:" in answer:
                    assistant_start = answer.find("Assistant:")
                    clean_answer = answer[assistant_start + len("Assistant:"):].strip()
                    return clean_answer
                elif "assistant" in answer.lower():
                    # 尝试其他可能的标识符
                    lines = answer.split('\n')
                    for i, line in enumerate(lines):
                        if 'assistant' in line.lower() and i + 1 < len(lines):
                            return '\n'.join(lines[i+1:]).strip()
                
                # 如果没有找到Assistant标识，尝试提取JSON内容
                import re
                
                # 查找JSON代码块
                json_patterns = [
                    r'```json\s*({.*?})\s*```',
                    r'```\s*({.*?})\s*```',
                    r'({\s*"[^"]+"\s*:[^}]+})',  # 匹配JSON对象
                ]
                
                for pattern in json_patterns:
                    matches = re.findall(pattern, answer, re.DOTALL)
                    if matches:
                        return matches[0].strip()
                
                # 查找完整的JSON对象（平衡大括号）
                start_idx = answer.find('{')
                if start_idx != -1:
                    brace_count = 0
                    end_idx = start_idx
                    for i, char in enumerate(answer[start_idx:], start_idx):
                        if char == '{':
                            brace_count += 1
                        elif char == '}':
                            brace_count -= 1
                            if brace_count == 0:
                                end_idx = i + 1
                                break
                    
                    if brace_count == 0:
                        json_str = answer[start_idx:end_idx]
                        return json_str
                
                # 如果都没找到，返回原始回复
                print(f"DeepSeek原始回复: {answer[:200]}...")
                
                # print(f"{prepare_inputs['sft_format'][0]}", answer)
                # print("Deepseek生成结果：")
                # print(answer)
                return answer
            except Exception as e:
                error_msg = str(e)
                print(f"DeepseekJanusPro call error (attempt {attempt+1}/{max_retries}): {error_msg}")
                
                # 检查是否是CUDA内存不足
                if "out of memory" in error_msg.lower() or "cuda" in error_msg.lower():
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()  # 清理GPU缓存
                    wait_time = 2 + attempt  # 短暂等待
                    print(f"GPU memory issue, clearing cache and waiting {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                elif attempt < max_retries - 1:  # 不是最后一次尝试
                    wait_time = 1 + attempt
                    print(f"Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                else:
                    return f"Error: {error_msg}"
        
        return "Error: Max retries exceeded"

from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig
class Molmo7BD:
    def __init__(self):
        self.processor = AutoProcessor.from_pretrained(
            'allenai/Molmo-7B-D-0924',
            trust_remote_code=True,
            torch_dtype='auto',
            device_map='auto'
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            'allenai/Molmo-7B-D-0924',
            trust_remote_code=True,
            torch_dtype='auto',
            device_map='auto'
        )
        self.model.to(dtype=torch.bfloat16)
    
    def call(self, prompt, text, image_path):
        try:
            # 验证图片路径
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            # 加载并验证图片
            image = Image.open(image_path)
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            inputs = self.processor.process(
                images=[image],
                text=prompt,
            )

            # 打印调试信息
            print(f"Input keys: {inputs.keys()}")
            print(f"Input_ids shape: {inputs['input_ids'].shape}")
            print(f"Input_ids min/max: {inputs['input_ids'].min()}/{inputs['input_ids'].max()}")
            print(f"Vocab size: {self.processor.tokenizer.vocab_size}")
            
            # 验证token索引是否在有效范围内
            vocab_size = self.processor.tokenizer.vocab_size
            max_token_id = inputs['input_ids'].max().item()
            if max_token_id >= vocab_size:
                print(f"Warning: Found token index {max_token_id} >= vocab_size {vocab_size}")
                # 找到超出范围的token位置并替换为eos_token_id
                eos_token_id = self.processor.tokenizer.eos_token_id if self.processor.tokenizer.eos_token_id is not None else vocab_size - 1
                mask = inputs['input_ids'] >= vocab_size
                inputs['input_ids'][mask] = eos_token_id
                print(f"Replaced {mask.sum().item()} out-of-bounds tokens with eos_token_id {eos_token_id}")

            # 确保所有输入都正确移动到设备
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            # 检查并处理batch维度
            if len(inputs['input_ids'].shape) == 1:
                inputs = {k: v.unsqueeze(0) for k, v in inputs.items()}
            
            # 确保images tensor的数据类型正确
            if "images" in inputs:
                inputs["images"] = inputs["images"].to(torch.bfloat16)
            
            # 创建GenerationConfig
            eos_token_id = self.processor.tokenizer.eos_token_id if self.processor.tokenizer.eos_token_id is not None else vocab_size - 1
            generation_config = GenerationConfig(
                max_new_tokens=1024,  # 增加输出长度限制，避免JSON被截断
                stop_strings="<|endoftext|>",
                use_cache=False,
                do_sample=False,
                temperature=1.0,
                pad_token_id=eos_token_id,
                eos_token_id=eos_token_id,
                repetition_penalty=1.0,
                length_penalty=1.0
            )
            
            # 打印更多调试信息
            print(f"Device: {self.model.device}")
            for key, value in inputs.items():
                if isinstance(value, torch.Tensor):
                    print(f"{key} shape: {value.shape}, dtype: {value.dtype}, device: {value.device}")
                    if key == 'input_ids':
                        print(f"{key} content: {value}")
            
            # 清理CUDA缓存
            torch.cuda.empty_cache()
            
            # 验证所有输入张量的索引范围
            if 'image_input_idx' in inputs:
                max_img_idx = inputs['image_input_idx'].max().item()
                input_seq_len = inputs['input_ids'].size(-1)
                if max_img_idx >= input_seq_len:
                    print(f"Warning: image_input_idx max {max_img_idx} >= input sequence length {input_seq_len}")
                    # 将超出范围的图像索引设置为序列长度-1
                    inputs['image_input_idx'] = torch.clamp(inputs['image_input_idx'], 0, input_seq_len - 1)
            
            with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
                try:
                    # 使用更安全的参数调用
                    output = self.model.generate(
                        input_ids=inputs['input_ids'],
                        images=inputs.get('images'),
                        image_masks=inputs.get('image_masks'),
                        image_input_idx=inputs.get('image_input_idx'),
                        generation_config=generation_config,
                        tokenizer=self.processor.tokenizer,
                        return_dict_in_generate=True,
                        output_scores=False,
                        attention_mask=None  # 明确设置attention_mask为None
                    )
                    
                    # 检查输出格式
                    if hasattr(output, 'sequences'):
                        sequences = output.sequences
                    else:
                        sequences = output
                    
                    print(f"Generated sequences shape: {sequences.shape}")
                    print(f"Input length: {inputs['input_ids'].size(1)}")
                    
                    # only get generated tokens; decode them to text
                    generated_tokens = sequences[0, inputs['input_ids'].size(1):]
                    print(f"Generated tokens: {generated_tokens}")
                    
                    generated_text = self.processor.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                    
                except RuntimeError as cuda_error:
                    if "CUDA" in str(cuda_error) or "index" in str(cuda_error).lower():
                        print(f"CUDA/Index error detected: {cuda_error}")
                        # 尝试使用CPU进行推理
                        print("Attempting CPU fallback...")
                        
                        # 移动到CPU
                        cpu_inputs = {k: v.cpu() for k, v in inputs.items()}
                        self.model = self.model.cpu()
                        
                        output = self.model.generate(
                            input_ids=cpu_inputs['input_ids'],
                            images=cpu_inputs.get('images'),
                            image_masks=cpu_inputs.get('image_masks'),
                            image_input_idx=cpu_inputs.get('image_input_idx'),
                            generation_config=generation_config,
                            tokenizer=self.processor.tokenizer
                        )
                        
                        generated_tokens = output[0, cpu_inputs['input_ids'].size(1):]
                        generated_text = self.processor.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                        
                        # 移回GPU
                        self.model = self.model.cuda()
                    else:
                        raise cuda_error

            # print the generated text
            print("Molmo", generated_text)
            return generated_text
            
        except Exception as e:
            print(f"Error in Molmo model: {str(e)}")
            print(f"Error type: {type(e).__name__}")
            import traceback
            traceback.print_exc()
            return f"Error: {str(e)}"

# from google import genai
# from google.genai import types
from pydantic import BaseModel
from PIL import Image

# setup
# import google.generativeai as genai
# genai.configure(api_key="AIzaSyAEEMNGEwFLo3WDgTxeglk8hx8Fek7WKDc")  # 填入自己的api_key
# # genai.configure(api_key="sk-3QmVozjJE6FR8GCr3jObAItgHmkLEXa5NE8zlkaDHrI3lnhp")
# # # 初始化模型并生成内容
# # model = genai.GenerativeModel("gemini-2.0-flash")
# # response = model.generate_content("请使用中文，解释你是谁")
# # print(response.text)
# # 查询模型
# for m in genai.list_models():
#     print(m.name)
#     print(m.supported_generation_methods)

class Gemini_2_5_pro:
    def __init__(self):
        # self.client = genai.Client(
        #     # api_key=os.environ.get("GEMINI_API_KEY"),
        #     api_key="AIzaSyB26Oou_joA-Y-3Vp0hBEaap2OAKaPXQ1A"
        # )
        # self.model = "gemini-2.5-pro"
        self.model = genai.GenerativeModel("gemini-2.5-pro")
        self.tools = [
            types.Tool(googleSearch=types.GoogleSearch(
            )),
        ]
        # self.generate_content_config = types.GenerateContentConfig(
        #     thinking_config = types.ThinkingConfig(
        #         thinking_budget=0,
        #     ),
        #     tools=self.tools,
        #     system_instruction="You are a detection expert. We will give you an (image, text) pair to detect if it is AI generated. Follow *exactly* our steps.",
        #     response_mime_type='application/json',
        # )
    
    def call(self, prompt, text, image_path, json_schema):
        image = Image.open(image_path)
        contents = [
            image,
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=prompt)
                ],
            ),
        ]

        generate_content_config = types.GenerateContentConfig(
            thinking_config = types.ThinkingConfig(
                thinking_budget=0,
            ),
            tools=self.tools,
            system_instruction="You are a detection expert. We will give you an (image, text) pair to detect if it is AI generated. Follow *exactly* our steps.",
            response_mime_type='application/json',
            response_schema = json_schema
        )

        # response = self.client.models.generate_content(
        #     model=self.model,
        #     contents=contents,
        #     config=generate_content_config,
        # )

        response = model.generate_content(
            contents=contents,
            config=generate_content_config,
        )
        
        print(response)
        return response

from torchvision.transforms.functional import InterpolationMode
from modelscope import AutoModel, AutoTokenizer
import torchvision.transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images

def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform

class InternVL3_5:
    def __init__(self):
        self.path = '/home/huiwei/fy/gzx/models/models/OpenGVLab/InternVL3_5-8B'
        # self.device = device
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(
            self.path,
            torch_dtype=torch.bfloat16,
            load_in_8bit=False,
            low_cpu_mem_usage=True,
            use_flash_attn=True,
            trust_remote_code=True,).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True, use_fast=False)
    
    
    def load_image(self, image_file, input_size=448, max_num=12):
        image = Image.open(image_file).convert('RGB')
        transform = build_transform(input_size=input_size)
        images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
        pixel_values = [transform(image) for image in images]
        pixel_values = torch.stack(pixel_values)
        return pixel_values

    def call(self, prompt, text, image_path):
        # set the max number of tiles in `max_num`
        pixel_values = self.load_image(image_path, max_num=12).to(torch.bfloat16).to(self.device)
        generation_config = dict(max_new_tokens=4096, do_sample=True)

        prompt += "image in the image-text pair: <image>\n"

        response, history = self.model.chat(
            self.tokenizer, 
            pixel_values, 
            prompt, 
            generation_config,
            history=None,
            return_history=True
        )

        return response

# from transformers import AutoModelForCausalLM
# from deepseek_vl2.models import DeepseekVLV2Processor, DeepseekVLV2ForCausalLM
# from deepseek_vl2.utils.io import load_pil_images
# class Deepseek_vl_2:
#     def __init__(self):
#         self.model_path = "deepseek-ai/deepseek-vl2-small"
#         self.vl_chat_processor: DeepseekVLV2Processor = DeepseekVLV2Processor.from_pretrained(self.model_path)
#         self.tokenizer = self.vl_chat_processor.tokenizer

#         self.vl_gpt: DeepseekVLV2ForCausalLM = AutoModelForCausalLM.from_pretrained(self.model_path, trust_remote_code=True)
#         self.vl_gpt = self.vl_gpt.to(torch.bfloat16).cuda().eval()
    
#     def call(self, prompt, text, image_path):
#         conversation = [
#             {
#                 "role": "<|User|>",
#                 "content": f"<|ref|>{prompt}<|/ref|>\n<image>.",
#                 "images": [image_path],
#             },
#             {"role": "<|Assistant|>", "content": ""},
#         ]
        
#         # load images and prepare for inputs
#         pil_images = load_pil_images(conversation)
#         prepare_inputs = self.vl_chat_processor(
#             conversations=conversation,
#             images=pil_images,
#             force_batchify=True,
#             system_prompt="You are a detection expert. We will give you an (image, text) pair to detect if it is AI generated. Follow *exactly* our steps and MUST output in JSON format."
#         ).to(self.vl_gpt.device)

#         # run image encoder to get the image embeddings
#         inputs_embeds = self.vl_gpt.prepare_inputs_embeds(**prepare_inputs) 
#         # run the model to get the response
#         outputs = self.vl_gpt.language.generate(
#             inputs_embeds=inputs_embeds,
#             attention_mask=prepare_inputs.attention_mask,
#             pad_token_id=self.tokenizer.eos_token_id,
#             bos_token_id=self.tokenizer.bos_token_id,
#             eos_token_id=self.tokenizer.eos_token_id,
#             max_new_tokens=512,
#             do_sample=False,
#             use_cache=True
#         )
#         answer = self.tokenizer.decode(outputs[0].cpu().tolist(), skip_special_tokens=False)
#         print(f"{prepare_inputs['sft_format'][0]}", answer)

#         return answer

# class Detection(BaseModel):
#     detailed_label: str
#     is_generated: bool
#     confidence: float
#     reasoning: str
#     evidence: list[str]

def test():
    text = "a living room with a view of mountains and a mountain range in the background, with couches, a coffee table, and an ottoman"
    image_path = "../data/dataset/general/image/fake/general_AA_05960.jpg"
    # deepseek = DeepseekJanusPro()
    # model = Llama4()
    # model = Llava_1_5_7b_hf()
    # model = Molmo7BD()
    # model = Gemini_2_5_pro()
    # model = Qwen2_5_vl()  # ok
    model = InternVL3_5()  # ok
    # model = Deepseek_vl_2()
    answer = model.call(
        prompt=f"请分析这张图片和文本对。这是一张真实的图片吗？并给出理由。要求输出用json格式！\n 文本对标题：{text}",
        text=text,
        image_path=image_path,
        # json_schema=list[Detection]
    )
    print("answer:", answer)

import requests
if __name__ == "__main__":
    # from openai import OpenAI
    # client = OpenAI(api_key="1",base_url="http://0.0.0.0:8000/v1")
    # messages = [
    #     {
    #         "role": "user",
    #         "content": [
    #             {
    #                 "type": "text",
    #                 "text": "Tell me who you are."
    #             }
    #         ]
    #     }
    # ]
    # result = client.chat.completions.create(messages=messages, model="llama4")
    # print(result.choices[0].message)
    """
    API_URL = "http://0.0.0.0:8000/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    payload = {
        "model": "llama4",
        # "model": "qwen2_5vl",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Tell me who you are."
                    }
                ]
            }
        ],
        "max_tokens": 1024,
        "temperature": 0.7,
        "stream": False
    }

    try:
        response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()["choices"][0]["message"]["content"]
        print(result)
    except requests.exceptions.RequestException as e:
        print(f"API call failed: {e}")
    """
    test()