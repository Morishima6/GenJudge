#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chain-of-Discussion AI生成图文对检测系统
基于多模型讨论机制的检测框架
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # 解决内存问题

os.environ['HF_HOME'] = '/home/huiwei/fy/gzx/models'
os.environ['TORCH_HOME'] = '/home/huiwei/fy/gzx/models'
os.environ['MODELSCOPE_CACHE'] = '/home/huiwei/fy/gzx/models'
os.environ["HF_TOKEN"] = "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"


import json
import time
import base64
import random
import logging
from typing import Dict, List, Tuple, Any
from concurrent.futures import ThreadPoolExecutor
import itertools
from dataclasses import dataclass
from pathlib import Path
import logging
import VLM_call
from VLM_call import Qwen2_5_vl, Llava_1_5_7b_hf, InternVL3_5
from evidence_expansion import EvidenceExpansionManager, TextEvidence, CrossModalEvidence

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 获取一个字符串中另一个字符串最后出现的位置
def last_index_of(string, substr):
    last_index = -1
    idx = 0
    while True:
        try:
            index = string.index(substr, idx)
            last_index = index
            idx = index + len(substr)
        except ValueError:
            return last_index

# 获取一个字符串中另一个字符串第一次出现的位置
def first_index_of(string, substr):
    try:
        return string.index(substr)
    except ValueError:
        return -1

@dataclass
class DetectionResult:
    """检测结果数据类"""
    detailed_label: str  # HH, AH, HA, AA
    label: bool  # 整体标签, True if either image or text is AI-generated
    confidence: float  # 0-1
    reasoning: str
    evidence: List[str]
    model_name: str

@dataclass
class DiscussionResult:
    """Discussion result data class"""
    final_detailed_label: str  # HH/AH/HA/AA
    final_is_generated: bool   # True if either image or text is AI-generated
    final_confidence: float
    evidence_summary: List[str]
    discussion_log: List[Dict]
    consensus_score: float

class ChainOfDiscussionDetector:
    """Chain-of-Discussion检测器主类"""
    
    def __init__(self, evidence_db_path: str = None):
        """初始化检测器"""
        self.models = {
            'qwen': Qwen2_5_vl(),
            # 'llama': Llama4(),
            'llava': Llava_1_5_7b_hf(),
            # 'deepseek': DeepseekJanusPro()  # 本地模型，可选
            'internvl': InternVL3_5()
        }
        
        # 加载证据数据库
        self.evidence_db = []
        if evidence_db_path and os.path.exists(evidence_db_path):
            with open(evidence_db_path, 'r', encoding='utf-8') as f:
                self.evidence_db = json.load(f)
        
        # 初始化证据扩展管理器
        self.evidence_manager = EvidenceExpansionManager(evidence_db_path)
        
        # # 检测提示模板
        # self.detection_prompt = self._create_detection_prompt()   # 初始检测
        # self.discussion_prompt = self._create_discussion_prompt()  # 讨论
        # self.arbiter_prompt = self._create_arbiter_prompt()   # 仲裁者提示？
    
    def _format_evidence(self, evidence_dict: Dict, evidence_type: str, max_items: int, max_desc_len: int) -> str:
        """Format evidence for inclusion in prompts."""
        if not evidence_dict:
            return ""
            
        title = evidence_type.replace('_', ' ').title()
        evidence_info = f"{title} Analysis:\n"
        
        sorted_evidences = sorted(evidence_dict, key=lambda x: x.get('confidence', 0), reverse=True)[:max_items]
        
        for ev in sorted_evidences:
            desc = ev['description'][:max_desc_len] + "..." if len(ev['description']) > max_desc_len else ev['description']
            evidence_info += f"- {ev['type']}: {desc} (conf: {ev['confidence']:.2f})\n"
            
        return evidence_info

    # 初始检测提示
    def _create_detection_prompt(self, text: str, expanded_evidence: Dict = None) -> str:
        """Create initial detection prompt"""
        evidence_info = ""
        if expanded_evidence:
            evidence_info += "\n\nReference Evidence:\n"
            
            # # 图像证据 - 限制数量和长度
            # if expanded_evidence.get('image_evidences'):
            #     evidence_info += "Image Evidence Analysis:\n"
            #     # 只取前5个最高置信度的证据
            #     sorted_evidences = sorted(expanded_evidence['image_evidences'], 
            #                             key=lambda x: x.get('confidence', 0), reverse=True)[:5]
            #     for ev in sorted_evidences:
            #         # 限制描述长度为100字符
            #         desc = ev['description'][:100] + "..." if len(ev['description']) > 100 else ev['description']
            #         evidence_info += f"- {ev['type']}: {desc} (conf: {ev['confidence']:.2f})\n"
            
            # # 文本证据 - 限制数量和长度
            # if expanded_evidence.get('text_evidences'):
            #     evidence_info += "Text Evidence Analysis:\n"
            #     sorted_evidences = sorted(expanded_evidence['text_evidences'], 
            #                             key=lambda x: x.get('confidence', 0), reverse=True)[:5]
            #     for ev in sorted_evidences:
            #         desc = ev['description'][:100] + "..." if len(ev['description']) > 100 else ev['description']
            #         evidence_info += f"- {ev['type']}: {desc} (conf: {ev['confidence']:.2f})\n"
            
            # # 跨模态证据 - 限制数量和长度
            # if expanded_evidence.get('cross_modal_evidences'):
            #     evidence_info += "Cross-modal Evidence Analysis:\n"
            #     sorted_evidences = sorted(expanded_evidence['cross_modal_evidences'], 
            #                             key=lambda x: x.get('confidence', 0), reverse=True)[:5]
            #     for ev in sorted_evidences:
            #         desc = ev['description'][:100] + "..." if len(ev['description']) > 100 else ev['description']
            #         evidence_info += f"- {ev['type']}: {desc} (conf: {ev['confidence']:.2f})\n"
            
            evidence_info += self._format_evidence(expanded_evidence.get('image_evidences'), 'Image Evidence', 5, 100)
            evidence_info += self._format_evidence(expanded_evidence.get('text_evidences'), 'Text Evidence', 5, 100)
            evidence_info += self._format_evidence(expanded_evidence.get('cross_modal_evidences'), 'Cross-modal Evidence', 5, 100)
        return f"""
        You are an AI-generated content detection expert. Please analyze the given image-text pair and determine if it is AI-generated.

        Classification Standards (READ CAREFULLY):
        - HH: Both image AND text are human-created
        - AH: Image is AI-generated, text is human-created  
        - HA: Image is human-created, text is AI-generated
        - AA: Both image AND text are AI-generated

        Examples to clarify:
        - If you determine "image is human-created" and "text is AI-generated" → detailed_label should be "HA"
        - If you determine "image is AI-generated" and "text is human-created" → detailed_label should be "AH"
        - If you determine "image is human-created" and "text is human-created" → detailed_label should be "HH"
        - If you determine "image is AI-generated" and "text is AI-generated" → detailed_label should be "AA"
        
        {evidence_info}

        CRITICAL: You MUST respond with ONLY a valid JSON object. Do not include any text before or after the JSON.
        
        Required JSON format:
        {{
        "detailed_label": "HH/AH/HA/AA",
        "is_generated": true/false,
        "confidence": 0.85,  # 0-1
        "reasoning": "Detailed analysis including image and text features",
        "evidence": ["specific evidence 1", "specific evidence 2"]
        }}

        CRITICAL: Your detailed_label MUST match your reasoning. If your reasoning says \"image is human-created, text is AI-generated\", then detailed_label MUST be \"HA\".

        Key Focus Areas:
        1. Image Features: skin texture, facial details, lighting consistency, background harmony
        2. Text Features: language style, logical coherence, technical terminology usage
        3. Cross-modal Consistency: image-text content matching, temporal logic, physical plausibility

        Note: If either the image OR text is AI-generated (AH, HA, AA), set is_generated to true, otherwise set it to false.

        Input image-text pair's text: {text}
        """
    
    # 讨论提示
    def _create_discussion_prompt(self, text: str, expanded_evidence: Dict = None) -> str:
        """Create discussion phase prompt"""
        evidence_info = ""
        if expanded_evidence:
            evidence_info += "\n\nExtended Evidence Reference:\n"
            
            # # 图像证据 - 限制数量和长度
            # if expanded_evidence.get('image_evidences'):
            #     evidence_info += "Image Evidence:\n"
            #     sorted_evidences = sorted(expanded_evidence['image_evidences'], 
            #                             key=lambda x: x.get('confidence', 0), reverse=True)[:3]
            #     for ev in sorted_evidences:
            #         desc = ev['description'][:80] + "..." if len(ev['description']) > 80 else ev['description']
            #         evidence_info += f"  - {ev['type']}: {desc} (conf: {ev['confidence']:.2f})\n"
            
            # # 文本证据 - 限制数量和长度
            # if expanded_evidence.get('text_evidences'):
            #     evidence_info += "Text Evidence:\n"
            #     sorted_evidences = sorted(expanded_evidence['text_evidences'], 
            #                             key=lambda x: x.get('confidence', 0), reverse=True)[:3]
            #     for ev in sorted_evidences:
            #         desc = ev['description'][:80] + "..." if len(ev['description']) > 80 else ev['description']
            #         evidence_info += f"  - {desc} (conf: {ev['confidence']:.2f})\n"
            
            # # 跨模态证据 - 限制数量和长度
            # if expanded_evidence.get('cross_modal_evidences'):
            #     evidence_info += "Cross-modal Evidence:\n"
            #     sorted_evidences = sorted(expanded_evidence['cross_modal_evidences'], 
            #                             key=lambda x: x.get('confidence', 0), reverse=True)[:3]
            #     for ev in sorted_evidences:
            #         desc = ev['description'][:80] + "..." if len(ev['description']) > 80 else ev['description']
            #         evidence_info += f"  - {desc} (conf: {ev['confidence']:.2f})\n"

            evidence_info += self._format_evidence(expanded_evidence.get('image_evidences'), 'Image Evidence', 5, 100)
            evidence_info += self._format_evidence(expanded_evidence.get('text_evidences'), 'Text Evidence', 5, 100)
            evidence_info += self._format_evidence(expanded_evidence.get('cross_modal_evidences'), 'Cross-modal Evidence', 5, 100)
        
        return f"""
        You are now evaluating and discussing the detection results from other models.

        Classification Standards (READ CAREFULLY):
        - HH: Both image AND text are human-created
        - AH: Image is AI-generated, text is human-created  
        - HA: Image is human-created, text is AI-generated
        - AA: Both image AND text are AI-generated
        
        {evidence_info}

        Please carefully read the analysis results from other models, then:
        1. Point out the viewpoints you agree with
        2. Point out the viewpoints you disagree with and explain why
        3. Supplement important evidence missed by other models
        4. Give your final judgment combining the extended evidence

        Please output in the following JSON format:
        {{
        "agreement": ["list of agreed viewpoints"],
        "disagreement": ["disagreed viewpoints and reasons"],
        "additional_evidence": ["supplementary evidence"],
        "final_judgment": {{
            "detailed_label": "HH/AH/HA/AA",
            "is_generated": true/false,
            "confidence": 0.85, # 0-1
            "reasoning": "reasoning after comprehensive analysis"
        }}
        }}

        CRITICAL: Your detailed_label MUST match your reasoning. If your reasoning says \"image is human-created, text is AI-generated\", then detailed_label MUST be \"HA\".

        Remember: If either the image OR text is AI-generated (AH, HA, AA), set is_generated to true.

        Input image-text pair's text: {text}
        """
    
    # target model的提示
    def _create_arbiter_prompt(self, stage1_analyzes: Dict) -> str:
        """Create arbiter prompt with analysis from stage 1."""
        
        analysis_summary = "\n\nInitial Analyses Summary:\n"
        for model, analysis in stage1_analyzes.items():
            if analysis and isinstance(analysis, dict):
                label = analysis.get('detailed_label', 'N/A')
                conf = analysis.get('confidence', 0)
                reason = analysis.get('reasoning', 'No reasoning provided.')[:150] # 截断理由
                analysis_summary += f"- {model}: Label={label}, Conf={conf:.2f}, Reasoning: {reason}...\n"

        return f"""
        You are the final arbiter. Synthesize all model analyses and discussions to make the final judgment.

        {analysis_summary}

        Please consider:
        1. Consensus among models.
        2. Reliability and importance of evidence.
        3. Logic and completeness of analysis from all stages.

        Output the final result in JSON format:
        {{
        "final_detailed_label": "HH/AH/HA/AA",
        "final_is_generated": true/false,
        "final_confidence": 0.9, # 0-1
        "evidence_summary": ["key evidence summary"],
        "consensus_score": 0.8, # 0-1
        "reasoning": "Detailed reasoning for your final judgment, referencing initial analyses and discussions."
        }}

        CRITICAL: If either image or text is AI-generated (AH, HA, AA), set final_is_generated to true.
        """
    
    def _safe_json_parse(self, text: str) -> Dict:
        """安全解析JSON响应，特别针对deepseek模型的输出格式进行优化"""
        if not text:
            return None

        # 记录原始输入用于调试
        logger.debug(f"JSON解析输入: {text[:200]}...")
        
        # 检查是否是速率限制错误响应
        if "rate limit" in text.lower() or "too many requests" in text.lower() or "quota exceeded" in text.lower():
            logger.warning(f"检测到速率限制错误: {text[:100]}...")
            return None
            
        # 检查是否是HTML错误页面
        if text.strip().startswith('<') and 'html' in text.lower():
            logger.warning(f"检测到HTML错误页面: {text[:100]}...")
            return None
            
        # 检查是否是纯文本错误消息
        error_indicators = ['error', 'failed', 'exception', 'timeout', 'connection']
        if any(indicator in text.lower() for indicator in error_indicators) and '{' not in text:
            logger.warning(f"检测到错误消息: {text[:100]}...")
            return None

        # 首先尝试直接解析原始文本（不做任何预处理）
        try:
            result = json.loads(text)
            logger.debug(f"直接JSON解析成功: {result}")
            return result
        except:
            pass

        # 处理转义字符和注释问题
        try:
            # 修复常见的转义字符问题
            cleaned_text = text.replace('\\_', '_').replace('\\"', '"').replace('\\/', '/')
            # 移除JSON中的注释（// 开头的行内注释）
            import re
            cleaned_text = re.sub(r'//.*?(?=\n|$)', '', cleaned_text)
            # 移除多余的逗号（如对象末尾的逗号）
            cleaned_text = re.sub(r',\s*}', '}', cleaned_text)
            cleaned_text = re.sub(r',\s*]', ']', cleaned_text)
            result = json.loads(cleaned_text)
            logger.debug(f"转义字符和注释修复后JSON解析成功: {result}")
            return result
        except:
            pass

        # 只保留"ASSISTANT"后的内容
        try:
            # 只保留"ASSISTANT"后的内容
            if "ASSISTANT:" in text:
                text = text.split("ASSISTANT:")[-1].strip()
        except:
            pass

        try:
            # 查找完整的JSON对象（平衡大括号）
            start_idx = text.find('{')
            if start_idx != -1:
                brace_count = 0
                end_idx = start_idx
                for i, char in enumerate(text[start_idx:], start_idx):
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            end_idx = i + 1
                            break
                
                if brace_count == 0:
                    json_str = text[start_idx:end_idx]
                    # 处理转义字符和注释
                    json_str = json_str.replace('\\_', '_').replace('\\"', '"').replace('\\/', '/')
                    import re
                    json_str = re.sub(r'//.*?(?=\n|$)', '', json_str)
                    json_str = re.sub(r',\s*}', '}', json_str)
                    json_str = re.sub(r',\s*]', ']', json_str)
                    return json.loads(json_str)
        except:
            pass

        # 参考之前实习的代码，但保留换行符以避免破坏JSON格式
        try:
            # json字符串的预处理，但保留换行符
            response_json_text = text.replace("}}", "}").replace("{{", "{").replace(",}", "}")
            if "```json" in response_json_text:  # 首尾```json, ```
                start_index = last_index_of(response_json_text, "```json")
                if "```" in response_json_text.replace("```json", ""):
                    end_index = last_index_of(response_json_text, "```") + 3
                else:
                    end_index = len(response_json_text)
                json_content = response_json_text[start_index:end_index].replace("```json", "").replace("```", "")
                result = json.loads(json_content)
            elif "```" in response_json_text:   # 首尾都只是```
                start_index = first_index_of(response_json_text, "```")
                # 删掉这个第一次出现的"```"
                response_json_text = response_json_text.replace("```", "", 1)
                # 再找结尾的"```"
                if "```" in response_json_text:
                    end_index = last_index_of(response_json_text, "```") + 3
                else:
                    end_index = len(response_json_text)
                json_content = response_json_text[start_index:end_index].replace("```", "")
                result = json.loads(json_content)
            else:
                result = json.loads(response_json_text)
            logger.debug(f"预处理后JSON解析成功: {result}")
            return result
        except Exception as e:
            logger.debug(f"预处理JSON解析失败: {e}")
            pass

        text = text.strip()
            
        try:
            # 尝试提取JSON代码块
            import re
            json_block_patterns = [
                r'```json\s*({.*?})\s*```',
                r'```\s*({.*?})\s*```',
            ]
            
            for pattern in json_block_patterns:
                matches = re.findall(pattern, text, re.DOTALL)
                for match in matches:
                    try:
                        # 处理转义字符和注释
                        cleaned_match = match.replace('\\_', '_').replace('\\"', '"').replace('\\/', '/')
                        cleaned_match = re.sub(r'//.*?(?=\n|$)', '', cleaned_match)
                        cleaned_match = re.sub(r',\s*}', '}', cleaned_match)
                        cleaned_match = re.sub(r',\s*]', ']', cleaned_match)
                        return json.loads(cleaned_match)
                    except:
                        continue
        except:
            pass
            
        try:
            # 尝试查找多个JSON块
            import re
            json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
            matches = re.findall(json_pattern, text)
            for match in matches:
                try:
                    parsed = json.loads(match)
                    if isinstance(parsed, dict) and ('support_scores' in parsed or 'label' in parsed):
                        return parsed
                except:
                    continue
        except:
            pass
            
        # 针对deepseek模型的特殊处理
        try:
            # deepseek可能在回复前后包含额外文本，尝试提取纯JSON部分
            lines = text.split('\n')
            json_candidates = []
            
            # 寻找可能的JSON行
            for line in lines:
                line = line.strip()
                if line.startswith('{') and line.endswith('}'):
                    json_candidates.append(line)
                elif '{' in line and '}' in line:
                    # 提取行中的JSON部分
                    start = line.find('{')
                    end = line.rfind('}') + 1
                    if start < end:
                        json_candidates.append(line[start:end])
            
            # 尝试解析候选JSON
            for candidate in json_candidates:
                try:
                    # 处理转义字符和注释
                    cleaned_candidate = candidate.replace('\\_', '_').replace('\\"', '"').replace('\\/', '/')
                    cleaned_candidate = re.sub(r'//.*?(?=\n|$)', '', cleaned_candidate)
                    cleaned_candidate = re.sub(r',\s*}', '}', cleaned_candidate)
                    cleaned_candidate = re.sub(r',\s*]', ']', cleaned_candidate)
                    parsed = json.loads(cleaned_candidate)
                    if isinstance(parsed, dict):
                        logger.info(f"deepseek特殊处理成功解析JSON: {parsed}")
                        return parsed
                except:
                    continue
        except Exception as e:
            logger.warning(f"deepseek特殊处理失败: {e}")
            pass

        # 最后尝试：移除所有非JSON字符，只保留大括号内容
        try:
            import re
            # 使用正则表达式提取最完整的JSON对象
            json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
            matches = re.findall(json_pattern, text, re.DOTALL)
            
            for match in matches:
                try:
                    # 清理可能的格式问题
                    clean_match = re.sub(r'\s+', ' ', match.strip())
                    # 处理转义字符和注释
                    clean_match = clean_match.replace('\\_', '_').replace('\\"', '"').replace('\\/', '/')
                    clean_match = re.sub(r'//.*?(?=\n|$)', '', clean_match)
                    clean_match = re.sub(r',\s*}', '}', clean_match)
                    clean_match = re.sub(r',\s*]', ']', clean_match)
                    parsed = json.loads(clean_match)
                    if isinstance(parsed, dict) and len(parsed) > 0:
                        logger.info(f"正则表达式解析成功: {parsed}")
                        return parsed
                except:
                    continue
        except Exception as e:
            logger.warning(f"正则表达式解析失败: {e}")
            pass

        # 新增：处理Markdown格式的分析报告（特别是目标模型的汇总分析）
        try:
            markdown_result = self._parse_markdown_analysis("summary", text)
            if markdown_result:
                logger.info(f"Markdown格式解析成功: {markdown_result}")
                return markdown_result
        except Exception as e:
            logger.warning(f"Markdown格式解析失败: {e}")
            pass

        # 解析失败，记录详细错误信息并返回None
        logger.error(f"所有JSON解析方法都失败，原始文本: {text}...")
        return None
    
    def _parse_markdown_analysis(self, task:str, text: str) -> Dict:
        """解析Markdown格式的分析报告，提取关键信息构造JSON"""
        if not text or not isinstance(text, str):
            return None
            
        # 检查是否是Markdown格式的分析报告
        if not ("##" in text or "## Step" in text or "**Detection Result**" in text or "**Confidence**" in text):
            return None
            
        import re
        
        # 提取检测结果信息
        detection_results = []
        confidence_scores = []
        reasoning_parts = []
        evidence_list = []
        
        # 解析各个模型的分析结果
        model_sections = re.findall(r'## Step \d+: Evaluate Model (\w+)\'s Analysis\s*([\s\S]*?)(?=## Step|$)', text)
        
        for model_name, section in model_sections:
            # 提取Detection Result
            detection_match = re.search(r'\*\*Detection Result\*\*: (\w+)', section)
            if detection_match:
                detection_results.append(detection_match.group(1))
                
            # 提取Confidence
            confidence_match = re.search(r'\*\*Confidence\*\*: ([0-9.]+)', section)
            if confidence_match:
                confidence_scores.append(float(confidence_match.group(1)))
                
            # 提取Reasoning
            reasoning_match = re.search(r'\*\*Reasoning\*\*: ([^*]+)', section)
            if reasoning_match:
                reasoning_parts.append(reasoning_match.group(1).strip())
                
            # 提取Key Evidence
            evidence_match = re.search(r'\*\*Key Evidence\*\*: ([^*]+)', section)
            if evidence_match:
                evidence_list.append(evidence_match.group(1).strip())
        
        # 查找最终分类结果
        final_classification = None
        final_confidence = 0.8  # 默认置信度
        
        # 尝试从"Final Classification"部分提取
        final_match = re.search(r'## Step \d+: Final Classification\s*([\s\S]*?)$', text)
        if final_match:
            final_section = final_match.group(1)
            
            # 查找明确的分类结果
            classification_patterns = [
                r'detailed_label.*?["\']?(HH|AH|HA|AA)["\']?',
                r'classification.*?["\']?(HH|AH|HA|AA)["\']?',
                r'final.*?label.*?["\']?(HH|AH|HA|AA)["\']?',
                r'(HH|AH|HA|AA)(?=\s|\.|,|$)'
            ]
            
            for pattern in classification_patterns:
                match = re.search(pattern, final_section, re.IGNORECASE)
                if match:
                    final_classification = match.group(1).upper()
                    break
        
        # 如果没有找到最终分类，使用多数投票
        if not final_classification and detection_results:
            from collections import Counter
            vote_count = Counter(detection_results)
            final_classification = vote_count.most_common(1)[0][0]
            
        # 如果仍然没有分类结果，尝试从整个文本中查找
        if not final_classification:
            classification_patterns = [
                r'detailed_label.*?["\']?(HH|AH|HA|AA)["\']?',
                r'classification.*?["\']?(HH|AH|HA|AA)["\']?',
                r'final.*?["\']?(HH|AH|HA|AA)["\']?'
            ]
            
            for pattern in classification_patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    final_classification = match.group(1).upper()
                    break
        
        # 计算平均置信度
        if confidence_scores:
            final_confidence = sum(confidence_scores) / len(confidence_scores)
            
        # 合并推理内容
        combined_reasoning = " ".join(reasoning_parts) if reasoning_parts else "Analysis based on multiple model evaluations."
        
        # 合并证据
        combined_evidence = evidence_list if evidence_list else ["Multiple model analysis results"]
        
        # 如果没有找到有效的分类结果，返回None
        if not final_classification:
            logger.warning("无法从Markdown分析中提取有效的分类结果")
            return None
            
        # 构造JSON结果
        result = {
            "final_detailed_label": final_classification,
            "final_is_generated": final_classification in ['AH', 'HA', 'AA'],
            "final_confidence": final_confidence,
            "evidence_summary": combined_evidence,
            "consensus_score": 0.8,  # 默认共识分数
            "reasoning": combined_reasoning
        }
        
        logger.info(f"从Markdown分析中提取的结果: {result}")
        return result
    
    def detect_single_model(self, model_name: str, image_path: str, text: str) -> DetectionResult:
        """单个模型检测，增强了对deepseek模型的调试和错误处理"""
        logger.info(f"开始使用模型 {model_name} 进行检测")
        
        try:
            model = self.models[model_name]
            logger.debug(f"模型 {model_name} 加载成功，开始调用")
            
            # if model_name == "llava":
            #     response = model.call_api(self.detection_prompt, text, image_path)
            # else:
            response = model.call(self.detection_prompt, text, image_path)
            
            if not response:
                raise Exception("模型返回空响应")
            
            logger.info(f"模型 {model_name} 返回响应长度: {len(response)}")
            
            # 特别针对deepseek模型记录原始响应
            if 'deepseek' in model_name.lower():
                logger.info(f"Deepseek模型原始响应: {response[:300]}...")
            
            result_dict = self._safe_json_parse(response)
            
            # 检查JSON解析是否成功
            if result_dict is None:
                logger.error(f"模型 {model_name} JSON解析失败")
                logger.error(f"原始响应内容: {response}")
                raise Exception(f"JSON解析失败，原始响应: {response[:200]}...")
            
            logger.info(f"模型 {model_name} JSON解析成功: {result_dict}")
            
            # Convert detailed label to simple binary classification
            detailed_label = result_dict.get('detailed_label', 'AA')
            is_generated = result_dict.get('is_generated', True)
            
            # Fallback: if is_generated not provided, infer from detailed_label
            if 'is_generated' not in result_dict:
                is_generated = detailed_label in ['AH', 'HA', 'AA']
                logger.debug(f"从detailed_label推断is_generated: {detailed_label} -> {is_generated}")
            
            detection_result = DetectionResult(
                detailed_label=detailed_label,
                label=is_generated,
                confidence=float(result_dict.get('confidence', 0.5)),
                reasoning=result_dict.get('reasoning', ''),
                evidence=result_dict.get('evidence', []),
                model_name=model_name
            )
            
            logger.info(f"模型 {model_name} 检测完成: {detailed_label}, 置信度: {detection_result.confidence}")
            return detection_result
            
        except Exception as e:
            logger.error(f"模型 {model_name} 检测失败: {e}")
            logger.error(f"错误详情: {type(e).__name__}: {str(e)}")
            
            # 针对deepseek模型的特殊错误处理
            if 'deepseek' in model_name.lower():
                logger.error(f"Deepseek模型特殊错误处理，可能是JSON格式问题")
            
            return DetectionResult(
                detailed_label="AA",
                label=True,
                confidence=0.5,
                reasoning=f"检测失败: {str(e)}",
                evidence=["模型调用错误"],
                model_name=model_name
            )
    
    def stage1_question_analysis(self, image_path: str, text: str, expanded_evidence: Dict = None) -> List[DetectionResult]:
        """阶段1：问题分析 - 所有模型独立分析 (并行化)"""
        logger.info("开始阶段1：问题分析 (并行)")

        detection_prompt = self._create_detection_prompt(text, expanded_evidence)

        def analyze_model(model_name):
            model = self.models[model_name]
            logger.info(f"使用模型 {model_name} 进行检测")
            try:
                # if model_name == "llava":
                #     response = model.call_api(detection_prompt, text, image_path)
                # else:
                response = model.call(detection_prompt, text, image_path)
                print("response: ", response)

                if not response:
                    raise Exception("模型返回空响应")

                if model_name == "deepseek":
                    result_dict = self._parse_markdown_analysis("detection", response)
                else:
                    result_dict = self._safe_json_parse(response)

                if not result_dict:
                    print(f"模型{model_name}解析失败!")
                    logger.error(f"模型 {model_name} JSON解析失败，原始响应: {response[:200]}...")
                    # Return a default result on failure to avoid losing a result
                    return DetectionResult(
                        detailed_label="AA", label=True, confidence=0.5,
                        reasoning="JSON parsing failed", evidence=["Parsing Error"], model_name=model_name
                    )

                detailed_label = result_dict.get('detailed_label', 'AA')
                is_generated = result_dict.get('is_generated', True)

                if 'is_generated' not in result_dict:
                    is_generated = detailed_label in ['AH', 'HA', 'AA']

                result = DetectionResult(
                    detailed_label=detailed_label,
                    label=is_generated,
                    confidence=float(result_dict.get('confidence', 0.5)),
                    reasoning=result_dict.get('reasoning', ''),
                    evidence=result_dict.get('evidence', []),
                    model_name=model_name
                )
                print(f"模型 {model_name} 检测结果: ", result)
                return result

            except Exception as e:
                logger.error(f"模型 {model_name} 检测失败: {e}")
                result = DetectionResult(
                    detailed_label="AA", label=True, confidence=0.5,
                    reasoning=f"检测失败: {str(e)}", evidence=["模型调用错误"], model_name=model_name
                )
                print(f"模型 {model_name} 检测结果(异常): ", result)
                return result

        with ThreadPoolExecutor(max_workers=len(self.models)) as executor:
            results = list(executor.map(analyze_model, self.models.keys()))

        return [res for res in results if res is not None]
    
    # def stage1_summary_analysis_vlm(self, image_path: str, text: str, initial_results: List[DetectionResult], expanded_evidence: Dict = None, target_model_name: str = 'llama') -> Dict:
    #     """阶段1汇总：目标模型$M_k$汇总所有模型的分析结果"""
    #     logger.info("开始阶段1汇总：目标模型汇总所有分析结果")
    #     
    #     # 选择目标模型（这里选择第一个VLM模型作为目标模型）
    #     # target_model_name = list(self.models.keys())[0]
    #     target_model = self.models[target_model_name]
    #     
    #     # 创建汇总提示
    #     summary_prompt = self._create_summary_prompt(text, initial_results, expanded_evidence)
    #     
    #     try:
    #         if target_model_name == "llama" or target_model_name == "qwen":
    #             response = target_model.call_api(summary_prompt, text, image_path)
    #         else:
    #             response = target_model.call(summary_prompt, text, image_path)
    #         print("目标模型汇总输出: ", response)
    #         if not response:
    #             raise Exception("目标模型返回空响应")
    #         
    #         # 解析汇总结果
    #         summary_result = self._safe_json_parse(response)
    #         print("目标模型汇总结果：", summary_result)
    #         if not summary_result:
    #             logger.error("目标模型汇总结果解析失败")   # 这里总是有问题
    #             # 返回默认汇总结果
    #             return self._create_default_summary(initial_results)
    #         
    #         logger.info(f"阶段1汇总完成，一致性评分: {summary_result.get('consensus_score', 0.0)}")
    #         return summary_result
    #         
    #     except Exception as e:
    #         logger.error(f"阶段1汇总失败: {e}")
    #         return self._create_default_summary(initial_results)
    
    def stage1_summary_analysis(self, image_path: str, text: str, initial_results: List[DetectionResult], expanded_evidence: Dict = None, target_model_name: str = 'llava') -> Dict:
        """阶段1汇总：采用多数投票机制汇总所有模型的分析结果"""
        logger.info("开始阶段1汇总：采用多数投票机制汇总所有分析结果")
        
        if not initial_results:
            logger.warning("没有初始分析结果，返回默认结果")
            return self._create_default_summary(initial_results)
        
        # 1. 多数投票决定最终分类
        classifications = [result.detailed_label for result in initial_results]
        from collections import Counter
        label_counts = Counter(classifications)
        most_common_label = label_counts.most_common(1)[0][0]
        consensus_score = label_counts[most_common_label] / len(classifications)
        
        # 2. 计算平均置信度（只考虑投票给最终结果的模型）
        relevant_confidences = [result.confidence for result in initial_results 
                              if result.detailed_label == most_common_label]
        avg_confidence = sum(relevant_confidences) / len(relevant_confidences) if relevant_confidences else 0.5
        
        # 3. 收集并排序证据
        key_evidence = self._extract_top_evidence(initial_results, expanded_evidence)
        
        # 4. 生成一致性分析
        consensus_analysis = self._generate_consensus_analysis(initial_results, most_common_label, consensus_score)
        
        result = {
            "consensus_analysis": consensus_analysis,
            "key_evidence": key_evidence,
            "consensus_score": consensus_score,
            "summary_detailed_label": most_common_label,
            "summary_is_generated": False if most_common_label == "HH" else True,
            "summary_confidence": avg_confidence
        }
        
        logger.info(f"阶段1汇总完成，最终分类: {most_common_label}, 一致性评分: {consensus_score:.3f}")
        return result
    
    def _extract_top_evidence(self, initial_results: List[DetectionResult], expanded_evidence: Dict = None) -> List[str]:
        """提取置信度排名靠前的重要证据"""
        evidence_list = []
        
        # 从模型结果中收集证据
        for result in initial_results:
            for evidence in result.evidence:
                evidence_list.append({
                    'text': evidence,
                    'confidence': result.confidence,
                    'source': f"model_{result.model_name}"
                })
        
        # 从扩展证据中收集高置信度证据
        if expanded_evidence:
            # 图像证据
            if expanded_evidence.get('image_evidences'):
                sorted_image_evidences = sorted(expanded_evidence['image_evidences'], 
                                               key=lambda x: x.get('confidence', 0), reverse=True)[:3]
                for ev in sorted_image_evidences:
                    evidence_list.append({
                        'text': f"图像证据: {ev['description'][:100]}",
                        'confidence': ev.get('confidence', 0.5),
                        'source': 'image_analysis'
                    })
            
            # 文本证据
            if expanded_evidence.get('text_evidences'):
                sorted_text_evidences = sorted(expanded_evidence['text_evidences'], 
                                              key=lambda x: x.get('confidence', 0), reverse=True)[:3]
                for ev in sorted_text_evidences:
                    evidence_list.append({
                        'text': f"文本证据: {ev['description'][:100]}",
                        'confidence': ev.get('confidence', 0.5),
                        'source': 'text_analysis'
                    })
            
            # 跨模态证据
            if expanded_evidence.get('cross_modal_evidences'):
                sorted_cross_evidences = sorted(expanded_evidence['cross_modal_evidences'], 
                                               key=lambda x: x.get('confidence', 0), reverse=True)[:3]
                for ev in sorted_cross_evidences:
                    evidence_list.append({
                        'text': f"跨模态证据: {ev['description'][:100]}",
                        'confidence': ev.get('confidence', 0.5),
                        'source': 'cross_modal_analysis'
                    })
        
        # 按置信度排序并去重
        evidence_list.sort(key=lambda x: x['confidence'], reverse=True)
        seen_texts = set()
        unique_evidence = []
        
        for ev in evidence_list:
            if ev['text'] not in seen_texts:
                seen_texts.add(ev['text'])
                unique_evidence.append(ev['text'])
                if len(unique_evidence) >= 8:  # 限制证据数量
                    break
        
        return unique_evidence
    
    def _generate_consensus_analysis(self, initial_results: List[DetectionResult], final_label: str, consensus_score: float) -> str:
        """生成一致性分析文本"""
        model_count = len(initial_results)
        agreeing_count = sum(1 for result in initial_results if result.detailed_label == final_label)
        
        analysis = f"基于{model_count}个模型的多数投票分析，{agreeing_count}个模型认为结果为{final_label}。"
        
        if consensus_score >= 0.8:
            analysis += "模型间达成高度一致。"
        elif consensus_score >= 0.6:
            analysis += "模型间达成基本一致。"
        else:
            analysis += "模型间存在分歧，需要进一步分析。"
        
        # 添加分类说明
        label_descriptions = {
            "HH": "图像和文本均为人类创作",
            "AH": "图像为AI生成，文本为人类创作", 
            "HA": "图像为人类创作，文本为AI生成",
            "AA": "图像和文本均为AI生成"
        }
        
        if final_label in label_descriptions:
            analysis += f" 最终判定：{label_descriptions[final_label]}。"
        
        return analysis
    
    def _create_default_summary(self, initial_results: List[DetectionResult]) -> Dict:
        """创建默认汇总结果，当JSON解析失败时使用"""
        if not initial_results:
            return {
                "consensus_analysis": "没有有效的分析结果",
                "key_evidence": [],
                "consensus_score": 0.0,
                "summary_detailed_label": "AA",
                "summary_is_generated": True,
                "summary_confidence": 0.5
            }
        
        # 统计各模型的结果
        labels = [result.detailed_label for result in initial_results]
        confidences = [result.confidence for result in initial_results]
        all_evidence = []
        for result in initial_results:
            all_evidence.extend(result.evidence)
        
        # 简单的多数投票
        from collections import Counter
        label_counts = Counter(labels)
        most_common_label = label_counts.most_common(1)[0][0]
        
        # 平均置信度
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.5
        
        # 一致性评分（相同标签的比例）
        consensus_score = label_counts[most_common_label] / len(labels) if labels else 0.5
        
        return {
            "consensus_analysis": f"基于{len(initial_results)}个模型的分析，多数认为结果为{most_common_label}",
            "key_evidence": list(set(all_evidence))[:5],  # 取前5个去重的证据
            "consensus_score": consensus_score,
            "summary_detailed_label": most_common_label,
            "summary_is_generated": False if most_common_label == "HH" else True,
            "summary_confidence": avg_confidence
        }
    
    def _create_summary_prompt(self, text: str, initial_results: List[DetectionResult], expanded_evidence: Dict = None) -> str:
        """创建阶段1汇总提示"""
        model_analyses = []
        for result in initial_results:
            key_evidence = result.evidence[:5]  # Limit to 3 to keep it concise
            analysis = (
                f"- Model: {result.model_name}\n"
                f"  - Classification: {result.detailed_label}\n"
                f"  - Confidence: {result.confidence:.2f}\n"
                f"  - Reasoning: {result.reasoning}"
            )
            model_analyses.append(analysis)
        analyses_text = "\n".join(model_analyses)

        prompt = f"""As an expert analyst, summarize the following multi-model analysis for content detection.

        **Analysis from Models:**
        {analyses_text}

        **Your Task:**
        1.  **Summarize Findings**: Synthesize the analyses above.
        2.  **Majority Vote**: The final classification MUST be the majority vote of `Classification`.
        3.  **Output JSON**: Provide your summary in the specified JSON format.

        **JSON Output Format:**
        ```json
        {{
            "consensus_analysis": "Your summary of the models\' consensus.",
            "key_evidence": ["List of key evidence."],
            "consensus_score": <0.0-1.0>,
            "summary_detailed_label": "<HH/AH/HA/AA>",
            "summary_confidence": <0.0-1.0>
        }}
        ```

        **CRITICAL**: Your `summary_detailed_label` must reflect the majority vote from the models. Do not introduce your own judgment.
        """
        return prompt
    




    def stage2_evidence_analysis(self, image_path: str, text: str,
                                   initial_results: List[DetectionResult],
                                   summary_analysis: Dict = None,
                                   target_model_name: str = 'llava',
                                   revision_threshold: float = 0.66) -> Dict:
        """阶段2：证据分析 - 只使用阶段1汇总的关键证据 (并行化)"""
        logger.info("开始阶段2：证据分析 (并行)")

        key_evidences = self._extract_key_evidences_from_summary(summary_analysis)
        target_model = self.models[target_model_name]

        def process_evidence(evidence_item):
            evidence_id, evidence_info = evidence_item
            logger.info(f"分析证据: {evidence_id}")

            try:
                # 步骤1: 目标模型基于q和整体分析对证据进行分析
                target_analysis = self._target_model_evidence_analysis(
                    target_model_name, image_path, text, evidence_info, summary_analysis
                )

                # 步骤2: 其他模型进行批评
                criticisms = self._collect_model_criticisms(
                    image_path, text, evidence_info, target_analysis, target_model_name
                )

                # 步骤3: 修正机制
                final_analysis = self._apply_revision_mechanism(
                    target_model_name, image_path, text, evidence_info, target_analysis,
                    criticisms, revision_threshold, summary_analysis
                )

                return evidence_id, {
                    'evidence_info': evidence_info,
                    'target_analysis': target_analysis,
                    'criticisms': criticisms,
                    'final_analysis': final_analysis,
                    'revision_applied': final_analysis != target_analysis
                }
            except Exception as e:
                logger.error(f"处理证据 {evidence_id} 时出错: {e}")
                return evidence_id, None

        with ThreadPoolExecutor(max_workers=min(len(key_evidences), 8)) as executor:
            results = list(executor.map(process_evidence, key_evidences.items()))

        evidence_analyses = {eid: analysis for eid, analysis in results if eid and analysis}

        # 步骤4: 证据聚合
        aggregated_result = self._aggregate_evidence_analyses(evidence_analyses, summary_analysis)

        return {
            'evidence_analyses': evidence_analyses,
            'aggregated_result': aggregated_result,
            'total_evidences': len(key_evidences),
            'revised_evidences': sum(1 for ea in evidence_analyses.values() if ea['revision_applied'])
        }
    
    def _extract_key_evidences_from_summary(self, summary_analysis: Dict) -> Dict:
        """从阶段1汇总结果中提取关键证据"""
        key_evidences = {}
        
        if not summary_analysis:
            return key_evidences
        
        # 从汇总分析中提取关键证据
        key_evidence_list = summary_analysis.get('key_evidence', [])
        
        for i, evidence in enumerate(key_evidence_list):
            key_evidences[f"key_ev_{i}"] = {
                'type': 'summary_evidence',
                'category': 'key_evidence',
                'description': evidence,
                'confidence': 0.8,  # 关键证据默认高置信度
                'source': 'stage1_summary'
            }
        
        return key_evidences
    

    
    def _collect_model_criticisms(self, image_path: str, text: str, evidence_info: Dict, 
                                target_analysis: Dict, target_model_name: str) -> List[Dict]:
        """收集其他模型对目标模型分析的批评 (并行化)"""
        criticism_prompt = self._create_criticism_prompt(text, evidence_info, target_analysis)
        other_models = {name: model for name, model in self.models.items() if name != target_model_name}

        def get_criticism(model_name_and_model):
            model_name, model = model_name_and_model
            try:
                # if model_name == "llava":
                #     response = model.call_api(criticism_prompt, text, image_path)
                # else:
                response = model.call(criticism_prompt, text, image_path)
                
                if response:
                    criticism = self._safe_json_parse(response)
                    if criticism and isinstance(criticism, dict):
                        criticism['model_name'] = model_name
                        return criticism
                    else:
                        logger.warning(f"Model {model_name} returned invalid criticism response")
                return None
                        
            except Exception as e:
                logger.error(f"Model {model_name} criticism failed: {e}")
                return None

        with ThreadPoolExecutor(max_workers=len(other_models)) as executor:
            results = list(executor.map(get_criticism, other_models.items()))

        return [res for res in results if res]
    
    def _apply_revision_mechanism(self, target_model_name, image_path: str, text: str, 
                                evidence_info: Dict, target_analysis: Dict, 
                                criticisms: List[Dict], threshold: float, 
                                summary_analysis: Dict) -> Dict:
        """应用修正机制"""
        if not criticisms:
            return target_analysis
        
        # 计算反对比例
        total_critics = len(criticisms)
        opposition_count = sum(1 for c in criticisms if c.get('disagrees', False))
        opposition_ratio = opposition_count / total_critics if total_critics > 0 else 0
        
        logger.info(f"Opposition ratio: {opposition_ratio:.3f}, threshold: {threshold}")
        
        # 如果反对比例超过阈值，进行修正
        if opposition_ratio > threshold:
            logger.info("Applying revision mechanism")
            revision_prompt = self._create_revision_prompt(text, evidence_info, target_analysis, 
                                                         criticisms, summary_analysis)
            
            try:
                target_model = self.models[target_model_name]
                # if target_model_name == "llava":
                #     response = target_model.call_api(revision_prompt, text, image_path)
                # else:
                response = target_model.call(revision_prompt, text, image_path)
                if response:
                    revised_analysis = self._safe_json_parse(response)
                    if revised_analysis and isinstance(revised_analysis, dict):
                        revised_analysis['revised'] = True
                        revised_analysis['original_analysis'] = target_analysis
                        revised_analysis['opposition_ratio'] = opposition_ratio
                        return revised_analysis
                    else:
                        logger.warning("Target model returned invalid revision response")
            except Exception as e:
                logger.error(f"Revision failed: {e}")
        
        # 保留原判断
        target_analysis['revised'] = False
        target_analysis['opposition_ratio'] = opposition_ratio
        return target_analysis
    
    def _aggregate_evidence_analyses_old(self, evidence_analyses: Dict, summary_analysis: Dict) -> Dict:
        """聚合所有证据分析结果 - 原始版本（已注释保留）"""
        # 初始化各假设的支持度
        hypothesis_scores = {'HH': 0.0, 'AH': 0.0, 'HA': 0.0, 'AA': 0.0}
        evidence_weights = {'necessary': 1.0, 'optional': 0.5, 'irrelevant': -0.2}
        
        total_weight = 0.0
        evidence_summary = []
        
        for evidence_id, analysis in evidence_analyses.items():
            final_analysis = analysis['final_analysis']
            evidence_info = analysis['evidence_info']
            
            # 获取证据重要性和权重
            importance = final_analysis.get('evidence_importance', 'optional')
            weight = evidence_weights.get(importance, 0.5)
            
            # 获取支持度分数
            support_scores = final_analysis.get('support_scores', {})
            confidence = final_analysis.get('confidence', 0.5)
            
            # 加权累加
            for hypothesis in hypothesis_scores:
                score = support_scores.get(hypothesis, 0.25)
                weighted_score = score * weight * confidence
                hypothesis_scores[hypothesis] += weighted_score
            
            total_weight += abs(weight) * confidence
            
            # 收集重要证据
            if importance in ['necessary', 'optional'] and weight > 0:
                evidence_summary.append({
                    'evidence_id': evidence_id,
                    'description': evidence_info['description'][:100] + '...',
                    'importance': importance,
                    'confidence': confidence,
                    'support_scores': support_scores
                })
        
        # 归一化分数
        if total_weight > 0:
            for hypothesis in hypothesis_scores:
                hypothesis_scores[hypothesis] /= total_weight
        
        # 确定最终分类
        final_hypothesis = max(hypothesis_scores, key=hypothesis_scores.get)
        final_confidence = hypothesis_scores[final_hypothesis]
        final_is_generated = final_hypothesis in ['AH', 'HA', 'AA']
        
        return {
            'final_detailed_label': final_hypothesis,
            'final_is_generated': final_is_generated,
            'final_confidence': final_confidence,
            'hypothesis_scores': hypothesis_scores,
            'evidence_summary': evidence_summary,
            'total_evidences_used': len([e for e in evidence_summary if e['importance'] != 'irrelevant']),
            'aggregation_method': 'weighted_scoring'
        }
    
    def _aggregate_evidence_analyses(self, evidence_analyses: Dict, summary_analysis: Dict) -> Dict:
        """聚合所有证据分析结果 - 改进版本（文本/图像/跨模态分组 + 模糊逻辑）"""
        # 按证据类型分组
        text_evidences = {}
        image_evidences = {}
        cross_modal_evidences = {}
        
        for evidence_id, analysis in evidence_analyses.items():
            evidence_info = analysis['evidence_info']
            evidence_type = evidence_info.get('type', 'unknown')
            evidence_category = evidence_info.get('category', 'unknown')
            
            # 根据证据类型和类别进行分组
            if 'text' in evidence_type.lower() or 'linguistic' in evidence_category.lower():
                text_evidences[evidence_id] = analysis
            elif 'image' in evidence_type.lower() or 'visual' in evidence_category.lower():
                image_evidences[evidence_id] = analysis
            elif 'cross' in evidence_type.lower() or 'modal' in evidence_type.lower():
                cross_modal_evidences[evidence_id] = analysis
            else:
                # 默认归类为跨模态证据
                cross_modal_evidences[evidence_id] = analysis
        
        # 分别聚合三大类证据
        text_scores = self._aggregate_evidence_group(text_evidences, 'text')
        image_scores = self._aggregate_evidence_group(image_evidences, 'image')
        cross_modal_scores = self._aggregate_evidence_group(cross_modal_evidences, 'cross_modal')
        
        # 使用模糊逻辑进行最终聚合
        final_scores = self._fuzzy_logic_aggregation(text_scores, image_scores, cross_modal_scores)
        
        # 确定最终分类
        final_hypothesis = max(final_scores['hypothesis_scores'], key=final_scores['hypothesis_scores'].get)
        final_confidence = final_scores['hypothesis_scores'][final_hypothesis]
        final_is_generated = final_hypothesis in ['AH', 'HA', 'AA']
        
        # 收集证据摘要
        evidence_summary = []
        for group_name, evidences in [('text', text_evidences), ('image', image_evidences), ('cross_modal', cross_modal_evidences)]:
            for evidence_id, analysis in evidences.items():
                final_analysis = analysis['final_analysis']
                evidence_info = analysis['evidence_info']
                importance = final_analysis.get('evidence_importance', 'optional')
                
                if importance in ['necessary', 'optional']:
                    evidence_summary.append({
                        'evidence_id': evidence_id,
                        'group': group_name,
                        'description': evidence_info['description'][:100] + '...',
                        'importance': importance,
                        'confidence': final_analysis.get('confidence', 0.5),
                        'support_scores': final_analysis.get('support_scores', {})
                    })
        
        return {
            'final_detailed_label': final_hypothesis,
            'final_is_generated': final_is_generated,
            'final_confidence': final_confidence,
            'hypothesis_scores': final_scores['hypothesis_scores'],
            'evidence_summary': evidence_summary,
            'group_scores': {
                'text': text_scores,
                'image': image_scores,
                'cross_modal': cross_modal_scores
            },
            'total_evidences_used': len([e for e in evidence_summary if e['importance'] != 'irrelevant']),
            'aggregation_method': 'fuzzy_logic_with_grouping'
        }
    
    def _aggregate_evidence_group(self, evidences: Dict, group_name: str) -> Dict:
        """聚合单个证据组（文本/图像/跨模态）内的证据"""
        if not evidences:
            return {
                'hypothesis_scores': {'HH': 0.25, 'AH': 0.25, 'HA': 0.25, 'AA': 0.25},
                'confidence': 0.0,
                'evidence_count': 0,
                'group_weight': 0.0
            }
        
        hypothesis_scores = {'HH': 0.0, 'AH': 0.0, 'HA': 0.0, 'AA': 0.0}
        evidence_weights = {'necessary': 1.0, 'optional': 0.5, 'irrelevant': 0.0}
        
        total_weight = 0.0
        valid_evidences = 0
        
        for evidence_id, analysis in evidences.items():
            final_analysis = analysis['final_analysis']
            
            # 获取证据重要性和权重
            importance = final_analysis.get('evidence_importance', 'optional')
            weight = evidence_weights.get(importance, 0.5)
            
            if weight <= 0:  # 跳过不相关证据
                continue
            
            # 获取支持度分数和置信度
            support_scores = final_analysis.get('support_scores', {})
            confidence = final_analysis.get('confidence', 0.5)
            
            # 加权累加
            effective_weight = weight * confidence
            for hypothesis in hypothesis_scores:
                score = support_scores.get(hypothesis, 0.25)
                hypothesis_scores[hypothesis] += score * effective_weight
            
            total_weight += effective_weight
            valid_evidences += 1
        
        # 归一化分数
        if total_weight > 0:
            for hypothesis in hypothesis_scores:
                hypothesis_scores[hypothesis] /= total_weight
        else:
            # 如果没有有效证据，使用均匀分布
            for hypothesis in hypothesis_scores:
                hypothesis_scores[hypothesis] = 0.25
        
        # 计算组的整体置信度和权重
        group_confidence = min(total_weight / max(valid_evidences, 1), 1.0) if valid_evidences > 0 else 0.0
        group_weight = min(valid_evidences / 3.0, 1.0)  # 假设每组最多3个证据为满权重
        
        return {
            'hypothesis_scores': hypothesis_scores,
            'confidence': group_confidence,
            'evidence_count': valid_evidences,
            'group_weight': group_weight
        }
    
    def _fuzzy_logic_aggregation(self, text_scores: Dict, image_scores: Dict, cross_modal_scores: Dict) -> Dict:
        """使用模糊逻辑聚合三大类证据的结果"""
        # 定义各组的基础权重
        base_weights = {
            'text': 0.3,
            'image': 0.3, 
            'cross_modal': 0.4  # 跨模态证据权重稍高，因为它综合了两种模态
        }
        
        # 根据各组的置信度和证据数量调整权重
        groups = {
            'text': text_scores,
            'image': image_scores,
            'cross_modal': cross_modal_scores
        }
        
        adjusted_weights = {}
        total_adjusted_weight = 0.0
        
        for group_name, scores in groups.items():
            base_weight = base_weights[group_name]
            confidence = scores['confidence']
            group_weight = scores['group_weight']
            
            # 使用模糊逻辑调整权重：权重 = 基础权重 × 置信度 × 组权重
            adjusted_weight = base_weight * confidence * group_weight
            adjusted_weights[group_name] = adjusted_weight
            total_adjusted_weight += adjusted_weight
        
        # 归一化权重
        if total_adjusted_weight > 0:
            for group_name in adjusted_weights:
                adjusted_weights[group_name] /= total_adjusted_weight
        else:
            # 如果所有权重都为0，使用均匀分布
            for group_name in adjusted_weights:
                adjusted_weights[group_name] = 1.0 / len(adjusted_weights)
        
        # 聚合假设分数
        final_hypothesis_scores = {'HH': 0.0, 'AH': 0.0, 'HA': 0.0, 'AA': 0.0}
        
        for group_name, scores in groups.items():
            weight = adjusted_weights[group_name]
            for hypothesis in final_hypothesis_scores:
                score = scores['hypothesis_scores'][hypothesis]
                final_hypothesis_scores[hypothesis] += score * weight
        
        # 应用模糊逻辑规则进行后处理
        final_hypothesis_scores = self._apply_fuzzy_rules(final_hypothesis_scores, groups)
        
        return {
            'hypothesis_scores': final_hypothesis_scores,
            'group_weights': adjusted_weights,
            'aggregation_confidence': min(sum(scores['confidence'] for scores in groups.values()) / 3.0, 1.0)
        }
    
    def _apply_fuzzy_rules(self, hypothesis_scores: Dict, groups: Dict) -> Dict:
        """应用模糊逻辑规则进行后处理"""
        # 规则1：如果文本和图像证据都强烈支持某个假设，增强该假设
        text_max = max(groups['text']['hypothesis_scores'], key=groups['text']['hypothesis_scores'].get)
        image_max = max(groups['image']['hypothesis_scores'], key=groups['image']['hypothesis_scores'].get)
        
        if text_max == image_max and groups['text']['confidence'] > 0.7 and groups['image']['confidence'] > 0.7:
            # 如果文本和图像都强烈支持同一假设，增强该假设
            boost_factor = 1.2
            hypothesis_scores[text_max] *= boost_factor
        
        # 规则2：如果跨模态证据与单模态证据冲突，降低置信度
        cross_modal_max = max(groups['cross_modal']['hypothesis_scores'], key=groups['cross_modal']['hypothesis_scores'].get)
        if cross_modal_max != text_max and cross_modal_max != image_max and groups['cross_modal']['confidence'] > 0.6:
            # 跨模态证据与单模态证据冲突，适度降低所有分数
            damping_factor = 0.9
            for hypothesis in hypothesis_scores:
                hypothesis_scores[hypothesis] *= damping_factor
        
        # 规则3：确保分数和为1
        total_score = sum(hypothesis_scores.values())
        if total_score > 0:
            for hypothesis in hypothesis_scores:
                hypothesis_scores[hypothesis] /= total_score
        
        return hypothesis_scores
    
    def _create_evidence_analysis_prompt(self, text: str, evidence_info: Dict, summary_analysis: Dict) -> str:
        """
        Create a prompt for the model to analyze a single piece of evidence.
        """
        summary_context = ""
        if summary_analysis:
            key_evidence_str = ', '.join(summary_analysis.get('key_evidence', []))
            summary_context = f"""
        Stage 1 Summary:
        - Consensus: {summary_analysis.get('consensus_analysis', 'N/A')}
        - Detailed Label: {summary_analysis.get('summary_detailed_label', 'N/A')}
        - Key Evidence: {key_evidence_str}
        """

        return f"""
    As an AI detection model, analyze the provided evidence concerning an image-text pair.

    **Input Text:** "{text}"

    **Evidence to Analyze:**
    - Type: {evidence_info.get('type', 'unknown')}
    - Category: {evidence_info.get('category', 'unknown')}
    - Description: {evidence_info['description']}
    - Source Confidence: {evidence_info.get('confidence', 0.5):.3f}
    {summary_context}

    **Task:**
    Analyze the evidence and provide support scores for each hypothesis (HH, AH, HA, AA).

    **Output Format (JSON only):**
    {{
        "support_scores": {{
            "HH": <float>, // Support for Human-Human
            "AH": <float>, // Support for AI-Human
            "HA": <float>, // Support for Human-AI
            "AA": <float>  // Support for AI-AI
        }},
        "reasoning": "<Your detailed analysis>",
        "evidence_importance": "<necessary/optional/irrelevant>",
        "confidence": <float> // Your confidence in this analysis (0.0 to 1.0)
    }}

    **Instructions:**
    - `support_scores` must sum to 1.0.
    - `evidence_importance` indicates the evidence's value.
    - Provide your analysis in the `reasoning` field.
    """
    
    def _target_model_evidence_analysis(self, target_model_name, image_path: str, text: str, 
                                       evidence_info: Dict, summary_analysis: Dict) -> Dict:
        """目标模型对单个证据进行分析"""
        try:
            analysis_prompt = self._create_evidence_analysis_prompt(text, evidence_info, summary_analysis)
            
            target_model = self.models[target_model_name]
            # if target_model_name == "llava":
            #     response = target_model.call_api(analysis_prompt, text, image_path)
            # else:
            response = target_model.call(analysis_prompt, text, image_path)
            
            if response:
                print("response", response)
                analysis = self._safe_json_parse(response)
                if analysis and isinstance(analysis, dict):
                    return analysis
                else:
                    logger.warning("Target model returned invalid evidence analysis response")
            
            # 返回默认分析结果
            return {
                'support_scores': {'HH': 0.25, 'AH': 0.25, 'HA': 0.25, 'AA': 0.25},
                'reasoning': 'Failed to parse target model response',
                'evidence_importance': 'optional',
                'confidence': 0.1
            }
            
        except Exception as e:
            logger.error(f"Target model evidence analysis failed: {e}")
            return {
                'support_scores': {'HH': 0.25, 'AH': 0.25, 'HA': 0.25, 'AA': 0.25},
                'reasoning': f'Analysis failed: {str(e)}',
                'evidence_importance': 'optional',
                'confidence': 0.1
            }
    
    def _create_criticism_prompt(self, text: str, evidence_info: Dict, target_analysis: Dict) -> str:
        """
        Create a prompt for a critic model to evaluate an evidence analysis.
        """
        return f"""
    As a critic model, your task is to evaluate an analysis of evidence for AI-generated content detection.

    **Input Text:** "{text}"

    **Evidence Analyzed:**
    - Type: {evidence_info.get('type', 'unknown')}
    - Description: {evidence_info['description']}

    **Target Model's Analysis to Critique:**
    - Support Scores: {target_analysis.get('support_scores', {})}
    - Reasoning: {target_analysis.get('reasoning', 'No reasoning provided')}
    - Evidence Importance: {target_analysis.get('evidence_importance', 'unknown')}
    - Confidence: {target_analysis.get('confidence', 0.5):.3f}

    **Task:**
    Critically evaluate the target model's analysis. Do you disagree with it?

    **Output Format (JSON only):**
    {{
        "disagrees": <boolean>,
        "criticism_points": ["<List of specific disagreements>"],
        "alternative_reasoning": "<Your alternative interpretation>",
        "suggested_scores": {{
            "HH": <float>, "AH": <float>, "HA": <float>, "AA": <float>
        }},
        "confidence": <float> // Your confidence in this critique (0.0 to 1.0)
    }}

    **Instructions:**
    - Set `disagrees` to `true` if you find flaws in the analysis.
    - If you disagree, provide `criticism_points` and `alternative_reasoning`.
    - `suggested_scores` should sum to 1.0.
    - Focus on logical consistency, evidence interpretation, and potential biases.
    """
    
    def _create_revision_prompt(self, text: str, evidence_info: Dict, target_analysis: Dict, 
                              criticisms: List[Dict], summary_analysis: Dict) -> str:
        """
        Create a prompt for a model to revise its analysis based on criticism.
        """
        criticism_summary = "\n".join([
            f"- **{c.get('model_name', 'Unknown')}**: {', '.join(c.get('criticism_points', []))}"
            for c in criticisms if c.get('disagrees', False)
        ])

        summary_context = ""
        if summary_analysis:
            key_evidence_str = ', '.join(summary_analysis.get('key_evidence', []))
            summary_context = f"""
        **Stage 1 Summary:**
        - Consensus: {summary_analysis.get('consensus_analysis', 'N/A')}
        - Key Evidence: {key_evidence_str}
        """

        return f"""
    You must revise your evidence analysis based on criticisms from other models.

    **Input Text:** "{text}"

    **Evidence:** {evidence_info['description']}

    **Your Original Analysis:**
    - Support Scores: {target_analysis.get('support_scores', {})}
    - Reasoning: {target_analysis.get('reasoning', '')}
    - Importance: {target_analysis.get('evidence_importance', 'unknown')}

    **Criticisms Received:**
    {criticism_summary}
    {summary_context}

    **Task:**
    Re-evaluate your analysis based on the criticisms and provide a revised JSON output.

    **Output Format (JSON only):**
    {{
        "support_scores": {{
            "HH": <float>, "AH": <float>, "HA": <float>, "AA": <float>
        }},
        "reasoning": "<Your revised reasoning>",
        "evidence_importance": "<necessary/optional/irrelevant>",
        "confidence": <float>,
        "revision_notes": "<Explain what changed and why>"
    }}

    **Instructions:**
    - Address the criticisms in your `revision_notes`.
    - Adjust `support_scores`, `reasoning`, and `confidence` as needed.
    - Maintain objectivity and justify your final assessment.
    """
    
    # def stage3_final_arbitration(self, image_path: str, text: str,
    #                            initial_results: List[DetectionResult],
    #                            discussion_results: List[Dict]) -> DiscussionResult:
    #     """阶段3：最终仲裁"""
    #     logger.info("开始阶段3：最终仲裁")
    #     
    #     # 选择一个模型作为仲裁者（这里选择第一个可用模型）
    #     arbiter_model_name = list(self.models.keys())[0]
    #     arbiter_model = self.models[arbiter_model_name]
    #     
    #     # 构建完整的讨论历史
    #     full_context = "\n\n=== 初始分析结果 ===\n"
    #     for result in initial_results:
    #         full_context += f"\n{result.model_name}: {result.label} ({result.confidence}) - {result.reasoning}\n"
    #     
    #     full_context += "\n\n=== 讨论结果 ===\n"
    #     for discussion in discussion_results:
    #         model_name = discussion.get('model_name', 'unknown')
    #         final_judgment = discussion.get('final_judgment', {})
    #         full_context += f"\n{model_name} 最终判断: {final_judgment.get('label', 'unknown')} "
    #         full_context += f"({final_judgment.get('confidence', 0.5)})\n"
    #         full_context += f"同意观点: {discussion.get('agreement', [])}\n"
    #         full_context += f"不同意观点: {discussion.get('disagreement', [])}\n"
    #     
    #     try:
    #         arbiter_prompt = self.arbiter_prompt + full_context
    #         response = arbiter_model.call(arbiter_prompt, text, image_path)
    #         
    #         if response:
    #             final_dict = self._safe_json_parse(response)
    #             
    #             # Extract final results
    #             final_detailed_label = final_dict.get('final_detailed_label', 'AA')
    #             final_is_generated = final_dict.get('final_is_generated', True)
    #             
    #             # Fallback: if final_is_generated not provided, infer from final_detailed_label
    #             if 'final_is_generated' not in final_dict:
    #                 final_is_generated = final_detailed_label in ['AH', 'HA', 'AA']
    #             
    #             return DiscussionResult(
    #                 final_detailed_label=final_detailed_label,
    #                 final_is_generated=final_is_generated,
    #                 final_confidence=float(final_dict.get('final_confidence', 0.5)),
    #                 evidence_summary=final_dict.get('evidence_summary', []),
    #                 discussion_log=discussion_results,
    #                 consensus_score=float(final_dict.get('consensus_score', 0.5))
    #             )
    #     
    #     except Exception as e:
    #         logger.error(f"最终仲裁失败: {e}")
    #     
    #     # 如果仲裁失败，使用简单投票机制
    #     return self._fallback_voting(initial_results, discussion_results)
    
    # 备用：如果讨论仲裁失败时，使用投票
    # def _fallback_voting(self, initial_results: List[DetectionResult],
    #                     discussion_results: List[Dict]) -> DiscussionResult:
    #     """Fallback voting mechanism"""
    #     label_votes = {}
    #     generated_votes = 0  # votes for "is_generated = True"
    #     total_votes = 0
    #     total_confidence = 0
    #     
    #     # Count initial results votes
    #     for result in initial_results:
    #         label = result.label
    #         label_votes[label] = label_votes.get(label, 0) + result.confidence
    #         total_confidence += result.confidence
    #         total_votes += 1
    #         
    #         # Count votes for binary classification
    #         if label in ['AH', 'HA', 'AA']:
    #             generated_votes += result.confidence
    #     
    #     # Count discussion results votes
    #     for discussion in discussion_results:
    #         final_judgment = discussion.get('final_judgment', {})
    #         label = final_judgment.get('detailed_label', 'AA')
    #         confidence = final_judgment.get('confidence', 0.5)
    #         is_generated = final_judgment.get('is_generated', True)
    #         
    #         label_votes[label] = label_votes.get(label, 0) + confidence
    #         total_confidence += confidence
    #         total_votes += 1
    #         
    #         # Count votes for binary classification
    #         if is_generated or label in ['AH', 'HA', 'AA']:
    #             generated_votes += confidence
    #     
    #     # Choose the label with highest votes
    #     final_detailed_label = max(label_votes.keys(), key=lambda k: label_votes[k]) if label_votes else 'AA'
    #     final_confidence = label_votes.get(final_detailed_label, 0.5) / max(total_confidence, 1)
    #     
    #     # Determine binary classification based on votes
    #     final_is_generated = (generated_votes / max(total_confidence, 1)) > 0.5
    #     
    #     return DiscussionResult(
    #         final_detailed_label=final_detailed_label,
    #         final_is_generated=final_is_generated,
    #         final_confidence=min(final_confidence, 1.0),
    #         evidence_summary=["Result based on voting mechanism"],
    #         discussion_log=discussion_results,
    #         consensus_score=0.5
    #     )
    
    def _create_final_result_from_stage2(self, stage2_result: Dict, initial_results: List[DetectionResult], discussion_results: List[Dict]) -> DiscussionResult:
        """基于Stage2结果直接生成最终结果（跳过Stage3）"""
        logger.info("基于Stage2结果生成最终检测结果")
        
        # 从Stage2聚合结果中提取信息
        aggregated_result = stage2_result.get('aggregated_result', {})
        
        # 提取最终分类和置信度
        # final_detailed_label = aggregated_result.get('final_classification', 'AA')
        final_detailed_label = aggregated_result.get('final_detailed_label', 'AA')
        final_confidence = float(aggregated_result.get('final_confidence', 0.5))
        
        # 根据详细标签确定是否为AI生成
        final_is_generated = final_detailed_label in ['AH', 'HA', 'AA']
        
        # 收集证据摘要
        evidence_summary = []
        if 'evidence_summary' in aggregated_result:
            evidence_summary = aggregated_result['evidence_summary']
        else:
            # 从各个证据组中提取关键证据
            for group_name, group_result in aggregated_result.items():
                if isinstance(group_result, dict) and 'key_evidence' in group_result:
                    evidence_summary.extend(group_result['key_evidence'][:2])  # 每组取前2个证据
        
        # 计算一致性分数（基于模糊逻辑结果的置信度）
        consensus_score = final_confidence
        
        return DiscussionResult(
            final_detailed_label=final_detailed_label,
            final_is_generated=final_is_generated,
            final_confidence=final_confidence,
            evidence_summary=evidence_summary[:10],  # 限制证据数量
            discussion_log=discussion_results,
            consensus_score=consensus_score
        )
    
    def detect_fast(self, image_path: str, text: str, target_model_name: str='llava') -> DiscussionResult:
        """快速检测模式，跳过复杂的阶段2"""
        logger.info(f"开始快速检测: {image_path}")

        # 阶段 0：扩展证据库
        text_evidences, image_evidences, cross_modal_evidences = self.evidence_manager.get_separated_evidences(image_path, text)
        separated_evidence = {
            "text_evidences": text_evidences,
            "image_evidences": image_evidences,
            "cross_modal_evidences": cross_modal_evidences
        }

        # 阶段 1：问题分析 (并行)
        initial_results = self.stage1_question_analysis(image_path, text, separated_evidence)

        # 使用默认的简单汇总/投票方法
        summary_analysis = self._create_default_summary(initial_results)

        final_detailed_label = summary_analysis.get('summary_detailed_label', 'AA')
        final_is_generated = summary_analysis.get('summary_is_generated', True)
        final_confidence = summary_analysis.get('summary_confidence', 0.5)
        consensus_score = summary_analysis.get('consensus_score', 0.0)
        evidence_summary = summary_analysis.get('evidence_summary', [])

        final_result = DiscussionResult(
            final_detailed_label=final_detailed_label,
            final_is_generated=final_is_generated,
            final_confidence=float(final_confidence),
            evidence_summary=evidence_summary,
            discussion_log=[summary_analysis],
            consensus_score=float(consensus_score)
        )

        logger.info(f"快速检测完成, result: {final_result.final_detailed_label} -> Generated: {final_result.final_is_generated} (confidence: {final_result.final_confidence:.3f})")
        return final_result

    def detect(self, image_path: str, text: str, target_model_name: str='llava', fast_mode: bool = False) -> DiscussionResult:
        """完整的检测流程"""
        if fast_mode:
            return self.detect_fast(image_path, text, target_model_name)
            
        logger.info(f"开始检测图文对: {image_path}，文本: {text}")
        start_time = time.time()

        # 阶段 0：扩展证据库
        s0_time = time.time()
        text_evidences, image_evidences, cross_modal_evidences = self.evidence_manager.get_separated_evidences(image_path, text)
        separated_evidence = {
            "text_evidences": text_evidences,
            "image_evidences": image_evidences,
            "cross_modal_evidences": cross_modal_evidences
        }
        logger.info(f"阶段 0 完成, 耗时: {time.time() - s0_time:.2f}s")

        # 阶段1：问题分析
        s1_time = time.time()
        """特别针对no_evidence_expansion模式，三类evidences数组都是空"""
        if text_evidences == [] and image_evidences == [] and cross_modal_evidences == []:
            initial_results = self.stage1_no_evidence(image_path, text)
        else:
            initial_results = self.stage1_question_analysis(image_path, text, separated_evidence)
        logger.info(f"阶段 1 (问题分析) 完成, 耗时: {time.time() - s1_time:.2f}s")
        
        # 阶段1汇总
        s1_summary_time = time.time()
        summary_analysis = self.stage1_summary_analysis(image_path, text, initial_results, separated_evidence, target_model_name)
        logger.info(f"阶段 1 (汇总) 完成, 耗时: {time.time() - s1_summary_time:.2f}s")
        
        # 阶段2：证据分析
        s2_time = time.time()
        stage2_result = self.stage2_evidence_analysis(image_path, text, initial_results, summary_analysis, target_model_name)
        logger.info(f"阶段 2 完成, 耗时: {time.time() - s2_time:.2f}s")
        
        # 最终结果生成
        s_final_time = time.time()
        discussion_results = [stage2_result.get('aggregated_result', {})]
        final_result = self._create_final_result_from_stage2(stage2_result, initial_results, discussion_results)
        logger.info(f"最终结果生成完成, 耗时: {time.time() - s_final_time:.2f}s")
        
        total_time = time.time() - start_time
        logger.info(f"检测全流程完成, 总耗时: {total_time:.2f}s, result: {final_result.final_detailed_label} -> Generated: {final_result.final_is_generated} (confidence: {final_result.final_confidence:.3f})")
        
        return final_result

if __name__ == "__main__":
    # 测试代码
    image_evidence_path = "evidence_database.json"
    detector = ChainOfDiscussionDetector(image_evidence_path)
    
    # 示例测试 AH
    test_image = "../data/dataset/general/image/fake/general_AH_00000.png"
    test_text = "a portrait of a female robot made from code, very intricate details, octane render, 8 k, trending on artstation "
    
    if os.path.exists(test_image):
        print(f"\n开始检测测试图像: {test_image}")
        print(f"测试文本: {test_text}")
        result = detector.detect(test_image, test_text)
        print(f"\n=== 最终检测结果 ===")
        print(f"Detailed Classification: {result.final_detailed_label}")
        print(f"Is Generated: {result.final_is_generated}")
        print(f"Confidence: {result.final_confidence:.3f}")
        print(f"Evidence Summary: {result.evidence_summary}")
        print(f"Consensus Score: {result.consensus_score:.3f}")
    else:
        print(f"Test image does not exist: {test_image}")