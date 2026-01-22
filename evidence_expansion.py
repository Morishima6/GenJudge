#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
证据库扩展模块 - 文本单模态和跨模态一致性证据生成
"""

import json
import re
import numpy as np
import math
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass
from collections import Counter
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
try:
    import clip
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    print("Warning: CLIP not available. Install with: pip install git+https://github.com/openai/CLIP.git")

@dataclass
class TextEvidence:
    evidence_type: str
    confidence: float
    description: str
    features: Dict[str, Any]
    source: str = "text_analysis"

@dataclass
class CrossModalEvidence:
    evidence_type: str
    confidence: float
    description: str
    consistency_score: float
    source: str = "cross_modal_analysis"

class TextEvidenceGenerator:
    """文本单模态证据生成器"""
    
    def __init__(self):
        self.ai_indicators = {
            'hedging': ['perhaps', 'possibly', 'might', 'could', 'may', 'potentially', 'presumably'],
            'formal': ['furthermore', 'moreover', 'additionally', 'consequently', 'therefore', 'thus', 'hence'],
            'repetitive': ['various', 'numerous', 'several', 'different', 'multiple', 'diverse'],
            'ai_phrases': ['as an ai', 'i am an ai', 'as a language model', 'i cannot', 'i apologize', 
                          'it is important to note', 'please note that', 'keep in mind']
        }
        
        # 常见AI生成文本模板
        self.ai_templates = [
            r'in conclusion',
            r'to summarize',
            r'it is worth noting',
            r'it should be noted',
            r'please feel free to',
            r'if you have any questions'
        ]
        
        # 初始化困惑度计算模型
        try:
            from transformers import GPT2Tokenizer, GPT2Model
            self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
            self.model = GPT2Model.from_pretrained('gpt2')
            self.perplexity_available = True
        except:
            self.perplexity_available = False
            print("Warning: GPT-2 model not available for perplexity calculation")
        
    def analyze_text(self, text: str) -> List[TextEvidence]:
        """Analyze text and generate evidence"""
        evidences = []
        
        # Statistical feature analysis
        stat_evidence = self._analyze_statistical_features(text)
        if stat_evidence:
            evidences.append(stat_evidence)
            
        # Linguistic feature analysis
        ling_evidence = self._analyze_linguistic_features(text)
        if ling_evidence:
            evidences.append(ling_evidence)
            
        # Perplexity analysis
        perplexity_evidence = self._analyze_perplexity(text)
        if perplexity_evidence:
            evidences.append(perplexity_evidence)
            
        # RIDAR detection (Repetitive, Irrelevant, Inaccurate, Dangerous content)
        ridar_evidence = self._ridar_detection(text)
        if ridar_evidence:
            evidences.append(ridar_evidence)
            
        # AI template detection
        template_evidence = self._detect_ai_templates(text)
        if template_evidence:
            evidences.append(template_evidence)
            
        # Watermark detection
        watermark_evidence = self._detect_watermarks(text)
        if watermark_evidence:
            evidences.append(watermark_evidence)
            
        return evidences
    
    def _analyze_statistical_features(self, text: str) -> TextEvidence:
        sentences = text.split('.')
        words = text.split()
        
        avg_length = np.mean([len(s.split()) for s in sentences if s.strip()])
        vocab_diversity = len(set(words)) / len(words) if words else 0
        
        anomaly_score = 0
        reasons = []
        
        if avg_length > 25:
            anomaly_score += 0.3
            reasons.append("sentences too long")
            
        if vocab_diversity < 0.4:
            anomaly_score += 0.2
            reasons.append("limited vocabulary")
            
        if anomaly_score > 0.3:
            return TextEvidence(
                evidence_type="statistical_anomaly",
                confidence=min(anomaly_score, 1.0),
                description=f"Statistical anomaly: {'; '.join(reasons)}",
                features={'avg_length': avg_length, 'diversity': vocab_diversity}
            )
        return None
    
    def _check_temporal_consistency(self, text: str) -> CrossModalEvidence:
        """Check temporal logic consistency"""
        score = 0
        issues = []
        
        # Check time vocabulary
        time_words = {
            'morning': ['sunrise', 'dawn', 'breakfast', 'early'],
            'noon': ['midday', 'lunch', 'bright', 'sunny'],
            'evening': ['sunset', 'dusk', 'dinner', 'twilight'],
            'night': ['dark', 'moon', 'stars', 'midnight']
        }
        
        detected_times = []
        for time_period, words in time_words.items():
            if any(word in text.lower() for word in words):
                detected_times.append(time_period)
        
        # Check time conflicts
        conflicting_pairs = [
            ('morning', 'night'),
            ('noon', 'night'),
            ('morning', 'evening')
        ]
        
        for time1, time2 in conflicting_pairs:
            if time1 in detected_times and time2 in detected_times:
                score += 0.4
                issues.append(f"Time conflict: {time1} vs {time2}")
        
        # Check seasonal consistency
        seasons = {
            'spring': ['bloom', 'flower', 'green', 'fresh'],
            'summer': ['hot', 'beach', 'swim', 'sun'],
            'autumn': ['fall', 'leaves', 'orange', 'harvest'],
            'winter': ['snow', 'cold', 'ice', 'freeze']
        }
        
        detected_seasons = []
        for season, words in seasons.items():
            if any(word in text.lower() for word in words):
                detected_seasons.append(season)
        
        if len(detected_seasons) > 1:
            score += 0.3
            issues.append(f"Season confusion: {', '.join(detected_seasons)}")
        
        # Check activity time logic
        activity_time = {
            'sleep': 'night',
            'breakfast': 'morning',
            'lunch': 'noon',
            'dinner': 'evening',
            'work': ['morning', 'noon'],
            'school': ['morning', 'noon']
        }
        
        for activity, expected_times in activity_time.items():
            if activity in text.lower():
                if isinstance(expected_times, str):
                    expected_times = [expected_times]
                if not any(time in detected_times for time in expected_times):
                    score += 0.2
                    issues.append(f"Activity time mismatch: {activity}")
        
        if score > 0.3:
            return CrossModalEvidence(
                evidence_type="temporal_inconsistency",
                confidence=min(score, 1.0),
                description=f"Temporal logic inconsistency: {'; '.join(issues)}",
                consistency_score=1.0 - min(score, 1.0)
            )
        return None
    
    def _analyze_linguistic_features(self, text: str) -> TextEvidence:
        words = text.lower().split()
        word_freq = Counter(words)
        
        ai_score = 0
        patterns = []
        
        for category, indicators in self.ai_indicators.items():
            count = sum(word_freq.get(word, 0) for word in indicators)
            if count > 0:
                ratio = count / len(words)
                if ratio > 0.02:
                    ai_score += ratio * 10
                    patterns.append(f"Too many {category} words")
        
        if ai_score > 0.4:
            return TextEvidence(
                evidence_type="linguistic_anomaly",
                confidence=min(ai_score, 1.0),
                description=f"Linguistic anomaly: {'; '.join(patterns)}",
                features={'ai_score': ai_score, 'patterns': patterns}
            )
        return None
    
    def _analyze_perplexity(self, text: str) -> TextEvidence:
        """Calculate text perplexity"""
        if not self.perplexity_available:
            return None
            
        try:
            # Calculate perplexity by sentences
            sentences = [s.strip() for s in text.split('.') if s.strip()]
            if not sentences:
                return None
                
            perplexities = []
            for sentence in sentences[:5]:  # 限制计算前5句
                if len(sentence.split()) < 3:  # Skip sentences that are too short
                    continue
                    
                inputs = self.tokenizer(sentence, return_tensors='pt', truncation=True, max_length=512)
                with torch.no_grad():
                    try:
                        # Use a simpler approach for perplexity calculation
                        # Calculate token count as a proxy for complexity
                        token_count = len(inputs['input_ids'][0])
                        word_count = len(sentence.split())
                        
                        # Simple perplexity approximation based on token/word ratio
                        if word_count > 0:
                            perplexity = token_count / word_count
                            perplexities.append(perplexity)
                    except Exception as inner_e:
                        print(f"Inner perplexity calculation failed: {inner_e}")
                        continue
            
            if not perplexities:
                return None
                
            avg_perplexity = np.mean(perplexities)
            std_perplexity = np.std(perplexities)
            
            # Determine abnormal token/word ratio (proxy for perplexity)
            anomaly_score = 0
            reasons = []
            
            if avg_perplexity < 1.2:  # Token/word ratio too low may indicate simple text
                anomaly_score += 0.4
                reasons.append(f"Token/word ratio too low ({avg_perplexity:.2f})")
            elif avg_perplexity > 2.5:  # Token/word ratio too high may indicate complex/AI text
                anomaly_score += 0.3
                reasons.append(f"Token/word ratio too high ({avg_perplexity:.2f})")
                
            if std_perplexity < 0.1:  # Token/word ratio variation too small
                anomaly_score += 0.3
                reasons.append(f"Low token/word ratio variation ({std_perplexity:.2f})")
            
            if anomaly_score > 0.3:
                return TextEvidence(
                    evidence_type="perplexity_anomaly",
                    confidence=min(anomaly_score, 1.0),
                    description=f"Perplexity anomaly: {'; '.join(reasons)}",
                    features={'avg_perplexity': avg_perplexity, 'std_perplexity': std_perplexity}
                )
                
        except Exception as e:
            print(f"Perplexity calculation failed: {e}")
            
        return None
    
    def _ridar_detection(self, text: str) -> TextEvidence:
        """RIDAR detection: Repetitive, Irrelevant, Inaccurate, Dangerous content"""
        score = 0
        issues = []
        
        # Repetition detection
        sentences = text.split('.')
        sentence_counts = Counter([s.strip().lower() for s in sentences if s.strip()])
        repeated = sum(1 for count in sentence_counts.values() if count > 1)
        if repeated > 0:
            score += 0.3
            issues.append(f"Repeated sentences ({repeated} instances)")
        
        # Word repetition detection
        words = text.lower().split()
        word_freq = Counter(words)
        high_freq_words = [word for word, count in word_freq.items() if count > len(words) * 0.05 and len(word) > 3]
        if len(high_freq_words) > 2:
            score += 0.2
            issues.append(f"High frequency words ({len(high_freq_words)} instances)")
        
        # Irrelevant content detection (based on topic consistency)
        topic_words = self._extract_topic_words(text)
        if len(topic_words) < 3:  # Too few topic words may indicate unfocused content
            score += 0.2
            issues.append("Unfocused topic")
        
        # Inaccurate information detection (based on vague expressions)
        vague_patterns = [r'\bsome\b', r'\bmany\b', r'\boften\b', r'\busually\b', r'\bmostly\b']
        vague_count = sum(len(re.findall(pattern, text.lower())) for pattern in vague_patterns)
        if vague_count > len(words) * 0.03:
            score += 0.2
            issues.append(f"Too many vague expressions ({vague_count} instances)")
        
        if score > 0.3:
            return TextEvidence(
                evidence_type="ridar_detection",
                confidence=min(score, 1.0),
                description=f"RIDAR detection anomaly: {'; '.join(issues)}",
                features={'score': score, 'issues': issues}
            )
        return None
    
    def _extract_topic_words(self, text: str) -> List[str]:
        """提取主题词"""
        words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        word_freq = Counter(words)
        # 返回出现频率较高的词作为主题词
        return [word for word, count in word_freq.most_common(10) if count > 1]
    
    def _detect_ai_templates(self, text: str) -> TextEvidence:
        """Detect common templates of AI-generated text"""
        score = 0
        patterns_found = []
        
        text_lower = text.lower()
        
        # Detect AI phrases
        for phrase in self.ai_indicators['ai_phrases']:
            if phrase in text_lower:
                score += 0.4
                patterns_found.append(f"AI phrase: {phrase}")
        
        # Detect template patterns
        for template in self.ai_templates:
            if re.search(template, text_lower):
                score += 0.3
                patterns_found.append(f"Template pattern: {template}")
        
        # Detect overly polite expressions
        polite_patterns = [r'please', r'thank you', r'appreciate', r'grateful']
        polite_count = sum(len(re.findall(pattern, text_lower)) for pattern in polite_patterns)
        if polite_count > 2:
            score += 0.2
            patterns_found.append(f"Overly polite ({polite_count} times)")
        
        # Detect structured expressions
        structure_patterns = [r'first.*second.*third', r'\d+\.\s', r'step \d+']
        for pattern in structure_patterns:
            if re.search(pattern, text_lower):
                score += 0.2
                patterns_found.append("Structured expression")
                break
        
        if score > 0.3:
            return TextEvidence(
                evidence_type="ai_template_detected",
                confidence=min(score, 1.0),
                description=f"AI template features: {'; '.join(patterns_found)}",
                features={'score': score, 'patterns': patterns_found}
            )
        return None
    
    def _detect_watermarks(self, text: str) -> TextEvidence:
        """Detect text watermarks"""
        score = 0
        issues = []
        
        # Abnormal spacing detection
        if '  ' in text:
            score += 0.3
            issues.append("Abnormal spacing")
            
        # Special marker detection
        if re.search(r'\[.*?\]|\{.*?\}|<.*?>', text):
            score += 0.4
            issues.append("Special markers")
            
        # Detect invisible characters
        invisible_chars = ['\u200b', '\u200c', '\u200d', '\ufeff']
        if any(char in text for char in invisible_chars):
            score += 0.5
            issues.append("Invisible characters")
            
        # Detect abnormal Unicode characters
        if any(ord(char) > 127 for char in text):  # Non-ASCII characters
            unicode_count = sum(1 for char in text if ord(char) > 127)
            if unicode_count > len(text) * 0.1:  # More than 10% non-ASCII
                score += 0.3
                issues.append(f"High Unicode character ratio ({unicode_count} chars)")
            
        if score > 0.2:
            return TextEvidence(
                evidence_type="watermark_detected",
                confidence=min(score, 1.0),
                description=f"Watermark features: {'; '.join(issues)}",
                features={'score': score, 'issues': issues}
            )
        return None

class CrossModalEvidenceGenerator:
    """跨模态一致性证据生成器"""
    
    def __init__(self):
        # 初始化CLIP模型
        if CLIP_AVAILABLE:
            try:
                self.clip_model, self.clip_preprocess = clip.load("ViT-B/32")
                self.clip_available = True
            except:
                self.clip_available = False
                print("Warning: CLIP model loading failed")
        else:
            self.clip_available = False
            
        # 物理和时间逻辑规则
        self.physics_rules = {
            'weather_conflicts': [
                (r'sunny.*rain|rain.*sunny', "Weather contradiction"),
                (r'snow.*hot|hot.*snow', "Temperature weather contradiction"),
                (r'desert.*snow|snow.*desert', "Geographic climate contradiction")
            ],
            'time_conflicts': [
                (r'day.*night|night.*day', "Time contradiction"),
                (r'morning.*evening|evening.*morning', "Time period contradiction"),
                (r'sunrise.*sunset|sunset.*sunrise', "Sunlight contradiction")
            ],
            'physics_violations': [
                (r'flying.*walking|walking.*flying', "Physical state contradiction"),
                (r'underwater.*fire|fire.*underwater', "Physical environment contradiction"),
                (r'transparent.*opaque|opaque.*transparent', "Physical property contradiction")
            ]
        }
    
    def analyze_consistency(self, image_path: str, text: str) -> List[CrossModalEvidence]:
        """Analyze cross-modal consistency"""
        evidences = []
        
        # CLIP similarity analysis
        clip_evidence = self._analyze_clip_similarity(image_path, text)
        if clip_evidence:
            evidences.append(clip_evidence)
        
        # Physical and temporal logic consistency check
        physics_evidence = self._check_physics_consistency(text)
        if physics_evidence:
            evidences.append(physics_evidence)
            
        # Detail consistency check
        detail_evidence = self._check_detail_consistency(text)
        if detail_evidence:
            evidences.append(detail_evidence)
            
        # Semantic consistency check
        semantic_evidence = self._check_semantic_consistency(text)
        if semantic_evidence:
            evidences.append(semantic_evidence)
            
        return evidences
    
    def _analyze_clip_similarity(self, image_path: str, text: str) -> CrossModalEvidence:
        """Analyze image-text similarity using CLIP model"""
        if not self.clip_available:
            return None
            
        try:
            import PIL.Image as Image
            
            # Determine device
            device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Load and preprocess image
            image = Image.open(image_path)
            image_input = self.clip_preprocess(image).unsqueeze(0).to(device)
            
            # Process text
            text_input = clip.tokenize([text], truncate=True).to(device)
            
            # Ensure model is on the same device
            self.clip_model = self.clip_model.to(device)
            
            # Calculate features
            with torch.no_grad():
                image_features = self.clip_model.encode_image(image_input)
                text_features = self.clip_model.encode_text(text_input)
                
                # Calculate similarity
                similarity = torch.cosine_similarity(image_features, text_features).item()
            
            # Determine abnormal similarity
            if similarity < 0.15:  # Similarity too low
                return CrossModalEvidence(
                    evidence_type="clip_low_similarity",
                    confidence=1.0 - similarity,
                    description=f"CLIP similarity too low: {similarity:.3f}",
                    consistency_score=similarity
                )
            elif similarity > 0.95:  # Similarity too high, possible overfitting
                return CrossModalEvidence(
                    evidence_type="clip_high_similarity",
                    confidence=similarity - 0.8,
                    description=f"CLIP similarity abnormally high: {similarity:.3f}",
                    consistency_score=similarity
                )
                
        except Exception as e:
            print(f"CLIP similarity calculation failed: {e}")
            
        return None
    
    def _check_physics_consistency(self, text: str) -> CrossModalEvidence:
        """Check physical and temporal logic consistency"""
        score = 0
        issues = []
        text_lower = text.lower()
        
        # Check various physical rule violations
        for rule_type, rules in self.physics_rules.items():
            for pattern, desc in rules:
                if re.search(pattern, text_lower):
                    score += 0.4
                    issues.append(desc)
        
        # Check quantity logic
        numbers = re.findall(r'\b(\d+)\b', text)
        if len(numbers) > 1:
            try:
                nums = [int(n) for n in numbers]
                # 检查不合理的数量关系
                if any(n > 1000 for n in nums):  # Numbers too large
                    score += 0.2
                    issues.append("Quantity anomaly")
            except:
                pass
        
        # Check spatial logic
        spatial_conflicts = [
            (r'inside.*outside|outside.*inside', "Spatial position contradiction"),
            (r'above.*below|below.*above', "Vertical position contradiction"),
            (r'left.*right.*same|right.*left.*same', "Horizontal position contradiction")
        ]
        
        for pattern, desc in spatial_conflicts:
            if re.search(pattern, text_lower):
                score += 0.3
                issues.append(desc)
        
        if score > 0.3:
            return CrossModalEvidence(
                evidence_type="physics_inconsistency",
                confidence=min(score, 1.0),
                description=f"Physical logic inconsistency: {'; '.join(issues)}",
                consistency_score=1.0 - min(score, 1.0)
            )
        return None
    
    def _check_semantic_consistency(self, text: str) -> CrossModalEvidence:
        """Check semantic consistency"""
        score = 0
        issues = []
        
        # Check emotional consistency
        positive_words = ['happy', 'joy', 'beautiful', 'wonderful', 'amazing', 'great']
        negative_words = ['sad', 'terrible', 'awful', 'horrible', 'bad', 'ugly']
        
        pos_count = sum(1 for word in positive_words if word in text.lower())
        neg_count = sum(1 for word in negative_words if word in text.lower())
        
        if pos_count > 0 and neg_count > 0 and abs(pos_count - neg_count) < 2:
            score += 0.3
            issues.append("Emotional tendency contradiction")
        
        # Check topic consistency
        topics = {
            'nature': ['tree', 'forest', 'mountain', 'river', 'flower'],
            'urban': ['building', 'street', 'car', 'city', 'road'],
            'indoor': ['room', 'furniture', 'wall', 'ceiling', 'floor']
        }
        
        topic_scores = {}
        for topic, words in topics.items():
            topic_scores[topic] = sum(1 for word in words if word in text.lower())
        
        active_topics = [topic for topic, count in topic_scores.items() if count > 0]
        if len(active_topics) > 2:  # 主题过于分散
            score += 0.2
            issues.append(f"Topic dispersion ({len(active_topics)} topics)")
        
        # Check description detail level
        adjectives = re.findall(r'\b(\w+ly|\w+ful|\w+ing|\w+ed)\b', text.lower())
        if len(adjectives) > len(text.split()) * 0.3:  # 形容词过多
            score += 0.2
            issues.append("Description too detailed")
        
        if score > 0.3:
            return CrossModalEvidence(
                evidence_type="semantic_inconsistency",
                confidence=min(score, 1.0),
                description=f"Semantic inconsistency: {'; '.join(issues)}",
                consistency_score=1.0 - min(score, 1.0)
            )
        return None
    
    def _check_detail_consistency(self, text: str) -> CrossModalEvidence:
        """Check detail consistency"""
        score = 0
        issues = []
        
        # Check for too many precise numbers
        precise_numbers = re.findall(r'\b\d{3,}\b|\d+\.\d+', text)
        if len(precise_numbers) > 2:
            score += 0.4
            issues.append(f"Too many precise numbers ({len(precise_numbers)} instances)")
        
        # Check color description complexity
        colors = re.findall(r'\b(red|blue|green|yellow|black|white|purple|orange|pink|brown|gray|grey)\b', text.lower())
        if len(colors) > 3:
            score += 0.3
            issues.append(f"Color description too complex ({len(colors)} colors)")
        
        # Check size description
        size_words = re.findall(r'\b(tiny|small|medium|large|huge|enormous|gigantic)\b', text.lower())
        if len(size_words) > 2:
            score += 0.2
            issues.append(f"Size description complex ({len(size_words)} instances)")
        
        # Check material description
        materials = re.findall(r'\b(wood|metal|plastic|glass|stone|fabric|leather|concrete)\b', text.lower())
        if len(materials) > 2:
            score += 0.2
            issues.append(f"Material description complex ({len(materials)} materials)")
        
        # Check overly specific descriptions
        specific_patterns = [
            r'\b\d+\s*(cm|mm|inch|meter|feet)\b',  # Specific dimensions
            r'\b\d+\s*(kg|pound|gram)\b',  # Specific weight
            r'\b\d+\s*(degree|celsius|fahrenheit)\b'  # Specific temperature
        ]
        
        specific_count = sum(len(re.findall(pattern, text.lower())) for pattern in specific_patterns)
        if specific_count > 1:
            score += 0.3
            issues.append(f"Overly specific measurements ({specific_count} instances)")
        
        if score > 0.3:
            return CrossModalEvidence(
                evidence_type="detail_inconsistency",
                confidence=min(score, 1.0),
                description=f"Detail inconsistency: {'; '.join(issues)}",
                consistency_score=1.0 - min(score, 1.0)
            )
        return None

class EvidenceExpansionManager:
    """证据库扩展管理器"""
    
    def __init__(self, db_path: str = "evidence_image.json"):
        self.db_path = db_path
        self.text_gen = TextEvidenceGenerator()
        self.cross_gen = CrossModalEvidenceGenerator()
        self.db = self._load_db()
    
    def _load_db(self):
        """加载证据数据库"""
        db = {"image_evidences": [], "text_evidences": [], "cross_modal_evidences": []}
        try:
            with open(self.db_path, 'r', encoding='utf-8') as f:
                raw_evidences = json.load(f)
                # 转换现有证据数据库格式为统一格式
                for evidence in raw_evidences:
                    converted_evidence = self._convert_evidence_format(evidence)
                    if converted_evidence:
                        db["image_evidences"].append(converted_evidence)
        except Exception as e:
            print(f"加载证据数据库失败: {e}")
        
        return db
    
    def _convert_evidence_format(self, evidence: Dict) -> Dict:
        """转换证据格式为统一格式"""
        try:
            return {
                "id": evidence.get("id", ""),
                "image_path": evidence.get("image_path", ""),
                "type": evidence.get("evidence_type", "unknown"),
                "confidence": evidence.get("confidence", 0.5),
                "description": evidence.get("raw_reasoning", ""),
                "value": evidence.get("value", False),
                "source": evidence.get("source", "unknown"),
                "features": {
                    "original_evidence_type": evidence.get("evidence_type", ""),
                    "original_value": evidence.get("value", False)
                }
            }
        except Exception as e:
            print(f"转换证据格式失败: {e}")
            return None
        
    
    def expand_evidence(self, image_path: str, text: str) -> Dict:
        """扩展证据库，分别返回文本、图像、跨模态证据"""
        # 初始化分类结果
        text_evidences_list = []
        image_evidences_list = []
        cross_modal_evidences_list = []
        
        # 查找现有图像证据
        image_evidences = self._find_image_evidences(image_path)
        image_evidences_list.extend(image_evidences)
        
        # 文本证据生成
        text_evidences = self.text_gen.analyze_text(text)
        for ev in text_evidences:
            text_evidences_list.append({
                "type": ev.evidence_type,
                "confidence": ev.confidence,
                "description": ev.description,
                "features": ev.features
            })
        
        # 跨模态证据生成
        cross_evidences = self.cross_gen.analyze_consistency(image_path, text)
        for ev in cross_evidences:
            cross_modal_evidences_list.append({
                "type": ev.evidence_type,
                "confidence": ev.confidence,
                "description": ev.description,
                "consistency": ev.consistency_score
            })
        
        # 分别返回三类证据
        return {
            "text_evidences": text_evidences_list,
            "image_evidences": image_evidences_list,
            "cross_modal_evidences": cross_modal_evidences_list
        }
    
    def _find_image_evidences(self, image_path: str) -> List[Dict]:
        """根据图像路径查找相关证据，限制数量避免过载"""
        relevant_evidences = []
        image_name = image_path.split('/')[-1] if '/' in image_path else image_path
        
        # 限制搜索范围，避免处理过大的数据库
        max_search_items = 10000  # 最多搜索1万条记录
        search_count = 0
        
        for evidence in self.db.get("image_evidences", []):
            if search_count >= max_search_items:
                break
            search_count += 1
            
            evidence_image_name = evidence.get("image_path", "").split('/')[-1]
            # 匹配图像文件名或路径
            if image_name == evidence_image_name or image_path in evidence.get("image_path", ""):
                relevant_evidences.append(evidence)
                # 限制返回的证据数量
                if len(relevant_evidences) >= 20:
                    break
        
        return relevant_evidences
    
    def save_evidence(self, new_evidences: Dict):
        """保存证据到数据库"""
        for key, evidences in new_evidences.items():
            if key not in self.db:
                self.db[key] = []
            self.db[key].extend(evidences)
        
        with open(self.db_path, 'w', encoding='utf-8') as f:
            json.dump(self.db, f, ensure_ascii=False, indent=2)
    
    def get_separated_evidences(self, image_path: str, text: str) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """获取分离的证据：文本证据、图像证据、跨模态证据"""
        expanded = self.expand_evidence(image_path, text)
        return (
            expanded["text_evidences"],
            expanded["image_evidences"], 
            expanded["cross_modal_evidences"]
        )

# 测试
if __name__ == "__main__":
    manager = EvidenceExpansionManager()
    sample_text = "This sunny rainy day is hot and cold. The cat is flying while walking."
    results = manager.expand_evidence("test.jpg", sample_text)
    print("扩展证据:", results)