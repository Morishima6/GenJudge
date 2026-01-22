import json
import re
import hashlib
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from pathlib import Path
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ImageEvidence:
    """单个图像证据条目"""
    id: str                    # 图像唯一标识
    image_path: str           # 原始图像路径
    evidence_type: str        # 证据类型
    value: Any               # 证据值 (bool/float/str)
    confidence: float        # 置信度 0-1
    source: str              # 证据来源
    raw_reasoning: str       # 原始推理文本
    
class EvidenceExtractor:
    """从GPT理由文本中提取结构化证据"""
    
    def __init__(self):
        # 定义证据类型和对应的关键词模式
        self.evidence_patterns = {
            'watermark_present': {
                'keywords': [r'watermark', r'logo', r'signature', r'brand mark'],
                'negative_keywords': [r'no watermark', r'without watermark']
            },
            'checkerboard_noise': {
                'keywords': [r'checkerboard', r'grid pattern', r'grid noise', r'tiling'],
                'negative_keywords': [r'no grid', r'smooth']
            },
            'over_smooth_texture': {
                'keywords': [r'over.?smooth', r'too smooth', r'plastic.?like', r'artificial.?smooth'],
                'negative_keywords': [r'natural texture', r'realistic texture']
            },
            'lighting_inconsistent': {
                'keywords': [r'lighting.*(inconsistent|wrong|unnatural)', r'shadow.*(wrong|inconsistent)', r'illumination.*problem'],
                'negative_keywords': [r'consistent lighting', r'natural lighting']
            },
            'anatomy_error': {
                'keywords': [r'anatomy.*wrong', r'body.*proportion', r'limb.*distort', r'face.*distort', r'hand.*wrong'],
                'negative_keywords': [r'correct anatomy', r'natural proportions']
            },
            'perspective_error': {
                'keywords': [r'perspective.*wrong', r'depth.*inconsistent', r'scale.*problem', r'proportion.*off'],
                'negative_keywords': [r'correct perspective', r'natural depth']
            },
            'unnatural_boundary': {
                'keywords': [r'edge.*sharp', r'boundary.*artificial', r'cut.*paste', r'composite'],
                'negative_keywords': [r'natural edge', r'seamless']
            },
            'color_banding': {
                'keywords': [r'color.*band', r'posteriz', r'gradient.*step', r'color.*artifact'],
                'negative_keywords': [r'smooth gradient', r'natural color']
            },
            'text_rendering_error': {
                'keywords': [r'text.*garbled', r'letter.*distort', r'font.*weird', r'text.*unreadable'],
                'negative_keywords': [r'clear text', r'readable text']
            },
            'repetitive_pattern': {
                'keywords': [r'repetitive', r'pattern.*repeat', r'tile.*repeat', r'copy.*paste'],
                'negative_keywords': [r'unique', r'varied']
            }
        }
        
        # 置信度关键词
        self.confidence_patterns = {
            0.95: [r'definitely', r'certainly', r'clearly', r'obviously', r'undoubtedly'],
            0.85: [r'very likely', r'highly probable', r'strong indication'],
            0.75: [r'likely', r'probably', r'appears to be', r'seems to be'],
            0.6: [r'possibly', r'might be', r'could be', r'suggests'],
            0.4: [r'maybe', r'perhaps', r'uncertain', r'unclear']
        }

    def extract_from_reasoning(self, reasoning: str) -> Dict[str, Dict]:
        """从推理文本中提取证据"""
        reasoning_lower = reasoning.lower()
        extracted_evidence = {}
        
        for evidence_type, patterns in self.evidence_patterns.items():
            # 检查是否存在相关关键词
            found_positive = any(re.search(pattern, reasoning_lower, re.IGNORECASE) 
                               for pattern in patterns['keywords'])
            found_negative = any(re.search(pattern, reasoning_lower, re.IGNORECASE) 
                               for pattern in patterns['negative_keywords'])
            
            if found_positive and not found_negative:
                confidence = self._extract_confidence(reasoning, evidence_type)
                extracted_evidence[evidence_type] = {
                    'value': True,
                    'confidence': confidence,
                    'context': self._extract_context(reasoning, patterns['keywords'])
                }
            elif found_negative:
                extracted_evidence[evidence_type] = {
                    'value': False,
                    'confidence': 0.8,
                    'context': self._extract_context(reasoning, patterns['negative_keywords'])
                }
                
        return extracted_evidence

    def _extract_confidence(self, text: str, evidence_type: str) -> float:
        """从文本中提取置信度"""
        text_lower = text.lower()
        
        # 按置信度从高到低检查
        for confidence, patterns in sorted(self.confidence_patterns.items(), reverse=True):
            if any(re.search(pattern, text_lower, re.IGNORECASE) for pattern in patterns):
                return confidence
        
        # 默认置信度
        return 0.7

    def _extract_context(self, text: str, patterns: List[str]) -> str:
        """提取相关上下文句子"""
        sentences = re.split(r'[.!?]+', text)
        relevant_sentences = []
        
        for sentence in sentences:
            if any(re.search(pattern, sentence, re.IGNORECASE) for pattern in patterns):
                relevant_sentences.append(sentence.strip())
        
        return ' '.join(relevant_sentences[:2])  # 最多返回2个相关句子

class FakeClueProcessor:
    """处理FakeClue数据集"""
    
    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        self.extractor = EvidenceExtractor()
        self.evidence_db = []
        
    def _get_image_id(self, image_path: str) -> str:
        """生成图像唯一ID"""
        return hashlib.sha1(image_path.encode()).hexdigest()[:16]
    
    def process_json_file(self, json_file: str) -> List[ImageEvidence]:
        """处理单个JSON文件"""
        json_path = self.data_path / json_file
        
        if not json_path.exists():
            logger.error(f"文件不存在: {json_path}")
            return []
        
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            logger.error(f"JSON解析错误: {e}")
            return []
        
        evidence_list = []
        
        # 处理每个数据项
        for item in data:
            if item.get('category', '') == "deepfake":
                continue

            image_id = self._get_image_id(item.get('image', ''))
            # reasoning = item.get('gpt_reasoning', '') or item.get('reasoning', '') or item.get('response', '')
            reasoning = item.get('conversations', '')[1]['value']
            
            if not reasoning:
                logger.warning(f"缺少推理文本: {item}")
                continue
            
            # 提取证据
            extracted = self.extractor.extract_from_reasoning(reasoning)
            
            # 为每个证据类型创建Evidence对象
            for evidence_type, evidence_data in extracted.items():
                evidence = ImageEvidence(
                    id=image_id,
                    image_path=item.get('image', ''),
                    evidence_type=evidence_type,
                    value=evidence_data['value'],
                    confidence=evidence_data['confidence'],
                    source="FakeClue-GPT4",
                    raw_reasoning=reasoning
                )
                evidence_list.append(evidence)
        
        logger.info(f"从 {json_file} 提取了 {len(evidence_list)} 条证据")
        return evidence_list
    
    def _validate_item(self, item: Dict) -> bool:
        """验证数据项格式"""
        required_fields = ['image_path']
        reasoning_fields = ['gpt_reasoning', 'reasoning', 'response']
        
        if not all(field in item for field in required_fields):
            return False
        
        if not any(field in item for field in reasoning_fields):
            return False
            
        return True
    
    def process_all_files(self) -> List[ImageEvidence]:
        """处理所有JSON文件"""
        json_files = list(self.data_path.glob('*.json'))
        all_evidence = []
        
        for json_file in json_files:
            evidence_list = self.process_json_file(json_file.name)
            all_evidence.extend(evidence_list)
        
        self.evidence_db = all_evidence
        return all_evidence
    
    def save_evidence_db(self, output_path: str):
        """保存证据数据库"""
        output_data = []
        
        for evidence in self.evidence_db:
            output_data.append({
                'id': evidence.id,
                'image_path': evidence.image_path,
                'evidence_type': evidence.evidence_type,
                'value': evidence.value,
                'confidence': evidence.confidence,
                'source': evidence.source,
                'raw_reasoning': evidence.raw_reasoning
            })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"证据数据库已保存到: {output_path}")
    
    def get_evidence_for_llm(self, image_id: str) -> str:
        """获取指定图像的证据，格式化为LLM可读文本"""
        image_evidence = [e for e in self.evidence_db if e.id == image_id]
        
        if not image_evidence:
            return "No evidence found for this image."
        
        evidence_text = f"Evidence for image {image_id}:\n"
        
        for evidence in image_evidence:
            status = "DETECTED" if evidence.value else "NOT_DETECTED"
            evidence_text += f"- {evidence.evidence_type}: {status} (confidence: {evidence.confidence:.2f})\n"
        
        return evidence_text
    
    def get_statistics(self) -> Dict:
        """获取证据统计信息"""
        if not self.evidence_db:
            return {}
        
        stats = {
            'total_evidence': len(self.evidence_db),
            'unique_images': len(set(e.id for e in self.evidence_db)),
            'evidence_types': {},
            'confidence_distribution': {'high': 0, 'medium': 0, 'low': 0}
        }
        
        for evidence in self.evidence_db:
            # 证据类型统计
            if evidence.evidence_type not in stats['evidence_types']:
                stats['evidence_types'][evidence.evidence_type] = {'detected': 0, 'not_detected': 0}
            
            if evidence.value:
                stats['evidence_types'][evidence.evidence_type]['detected'] += 1
            else:
                stats['evidence_types'][evidence.evidence_type]['not_detected'] += 1
            
            # 置信度分布
            if evidence.confidence >= 0.8:
                stats['confidence_distribution']['high'] += 1
            elif evidence.confidence >= 0.6:
                stats['confidence_distribution']['medium'] += 1
            else:
                stats['confidence_distribution']['low'] += 1
        
        return stats

def main():
    """主函数示例"""
    # 初始化处理器
    processor = FakeClueProcessor("../data/FakeClue/data_json")
    
    # 处理所有文件
    evidence_list = processor.process_all_files()
    
    # 保存证据数据库
    processor.save_evidence_db("evidence_database.json")
    
    # 打印统计信息
    stats = processor.get_statistics()
    print("=== 证据提取统计 ===")
    print(f"总证据数: {stats['total_evidence']}")
    print(f"涉及图像数: {stats['unique_images']}")
    print("\n证据类型分布:")
    for evidence_type, counts in stats['evidence_types'].items():
        total = counts['detected'] + counts['not_detected']
        print(f"  {evidence_type}: {total} (检测到: {counts['detected']}, 未检测到: {counts['not_detected']})")
    
    print(f"\n置信度分布:")
    print(f"  高置信度 (≥0.8): {stats['confidence_distribution']['high']}")
    print(f"  中置信度 (0.6-0.8): {stats['confidence_distribution']['medium']}")
    print(f"  低置信度 (<0.6): {stats['confidence_distribution']['low']}")
    
    # 示例：获取某个图像的证据用于LLM
    if evidence_list:
        sample_id = evidence_list[0].id
        llm_evidence = processor.get_evidence_for_llm(sample_id)
        print(f"\n=== LLM格式证据示例 ===")
        print(llm_evidence)

if __name__ == "__main__":
    main()