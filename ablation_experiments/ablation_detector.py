#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chain-of-Discussion 消融实验检测器
基于原始检测器的包装器，支持各种消融实验配置
"""

import os
import sys
import json
import time
import logging
from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path
from dataclasses import dataclass
from enum import Enum

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

# 导入原始检测器
from chain_of_discussion_detector import ChainOfDiscussionDetector, DetectionResult, DiscussionResult

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AblationMode(Enum):
    """消融实验模式枚举"""
    FULL_CHAIN = "full_chain"                    # 完整Chain-of-Discussion流程
    SINGLE_MODEL_BASELINE = "single_model"       # 单模型基线
    MAJORITY_VOTE_BASELINE = "majority_vote"     # 多数投票基线
    NO_EVIDENCE_EXPANSION = "no_evidence"        # 无证据扩展
    SKIP_STAGE2 = "skip_stage2"                  # 跳过阶段2
    NO_CRITICISM = "no_criticism"                # 无批评机制
    SIMPLE_AGGREGATION = "simple_aggregation"   # 简单聚合
    TEXT_ONLY_EVIDENCE = "text_only"             # 仅文本证据
    IMAGE_ONLY_EVIDENCE = "image_only"           # 仅图像证据
    CROSS_MODAL_ONLY_EVIDENCE = "cross_modal_only"  # 仅跨模态证据
    LIMITED_MODELS = "limited_models"            # 有限模型数量
    NO_JSON_CONSTRAINT = "no_json_constraint"    # 无JSON约束
    SEQUENTIAL_EXECUTION = "sequential"          # 顺序执行（无并行）


@dataclass
class AblationConfig:
    """消融实验配置"""
    mode: AblationMode
    model_subset: Optional[List[str]] = None  # 用于limited_models模式
    num_models: int = 1  # 用于limited_models模式
    revision_threshold: float = 0.66  # 修正阈值
    enable_parallel: bool = True  # 是否启用并行
    save_intermediates: bool = True  # 是否保存中间结果
    output_dir: str = "results"  # 输出目录


@dataclass
class AblationResult:
    """消融实验结果"""
    config: AblationConfig
    final_result: DiscussionResult
    execution_time: float
    intermediate_results: Dict[str, Any]
    ablation_metrics: Dict[str, float]


class AblationDetector:
    """消融实验检测器包装器"""

    def __init__(self, evidence_db_path: str = None, ablation_config: AblationConfig = None):
        """初始化消融实验检测器"""
        self.base_detector = ChainOfDiscussionDetector(evidence_db_path)
        self.config = ablation_config or AblationConfig(AblationMode.FULL_CHAIN)

        # 创建输出目录
        self.output_dir = Path("ablation_experiments") / self.config.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"初始化消融实验检测器，模式: {self.config.mode.value}")

    def _filter_models(self, available_models: List[str]) -> List[str]:
        """根据配置过滤模型列表"""
        if self.config.mode == AblationMode.LIMITED_MODELS and self.config.model_subset:
            return self.config.model_subset
        elif self.config.mode == AblationMode.LIMITED_MODELS and self.config.num_models:
            return available_models[:self.config.num_models]
        return available_models

    def _modify_prompt_for_no_json_constraint(self, prompt: str) -> str:
        """移除提示中的JSON约束"""
        if self.config.mode == AblationMode.NO_JSON_CONSTRAINT:
            # 移除强制JSON要求
            prompt = prompt.replace("CRITICAL: You MUST respond with ONLY a valid JSON object.", "")
            prompt = prompt.replace("Required JSON format:", "")
            prompt = prompt.replace("```json", "")
            prompt = prompt.replace("```", "")
            prompt = prompt.replace('"detailed_label": "HH/AH/HA/AA",', '"detailed_label": "HH/AH/HA/AA" (or other format),')
            prompt = prompt.replace('"is_generated": true/false,', '"is_generated": true/false (or other format),')
        return prompt

    def _get_evidence_filter(self) -> Dict[str, bool]:
        """获取证据类型过滤配置"""
        filters = {
            'text_evidences': True,
            'image_evidences': True,
            'cross_modal_evidences': True
        }

        if self.config.mode == AblationMode.TEXT_ONLY_EVIDENCE:
            filters['image_evidences'] = False
            filters['cross_modal_evidences'] = False
        elif self.config.mode == AblationMode.IMAGE_ONLY_EVIDENCE:
            filters['text_evidences'] = False
            filters['cross_modal_evidences'] = False
        elif self.config.mode == AblationMode.CROSS_MODAL_ONLY_EVIDENCE:
            filters['text_evidences'] = False
            filters['image_evidences'] = False
        elif self.config.mode == AblationMode.NO_EVIDENCE_EXPANSION:
            filters['text_evidences'] = False
            filters['image_evidences'] = False
            filters['cross_modal_evidences'] = False

        return filters

    def _run_single_model_baseline(self, image_path: str, text: str) -> List[AblationResult]:
        """运行单模型基线实验"""
        results = []

        for model_name in self.base_detector.models.keys():
            config = AblationConfig(AblationMode.SINGLE_MODEL_BASELINE, model_subset=[model_name])
            detector = AblationDetector(ablation_config=config)

            start_time = time.time()
            try:
                # 使用单模型检测
                result = self.base_detector.detect_single_model(model_name, image_path, text)

                # 转换为DiscussionResult格式
                discussion_result = DiscussionResult(
                    final_detailed_label=result.detailed_label,
                    final_is_generated=result.label,
                    final_confidence=result.confidence,
                    evidence_summary=result.evidence,
                    discussion_log=[{"model": model_name, "result": result.__dict__}],
                    consensus_score=1.0  # 单模型，一致性为1
                )

                execution_time = time.time() - start_time
                ablation_result = AblationResult(
                    config=config,
                    final_result=discussion_result,
                    execution_time=execution_time,
                    intermediate_results={"single_model_result": result.__dict__},
                    ablation_metrics={"model_name": model_name}
                )
                results.append(ablation_result)

            except Exception as e:
                logger.error(f"单模型基线 {model_name} 失败: {e}")

        return results

    def _run_majority_vote_baseline(self, image_path: str, text: str) -> AblationResult:
        """运行多数投票基线实验"""
        config = AblationConfig(AblationMode.MAJORITY_VOTE_BASELINE)

        start_time = time.time()

        # 阶段0：获取证据（可选择跳过）
        if self.config.mode != AblationMode.NO_EVIDENCE_EXPANSION:
            text_evidences, image_evidences, cross_modal_evidences = self.base_detector.evidence_manager.get_separated_evidences(image_path, text)
            separated_evidence = {
                "text_evidences": text_evidences,
                "image_evidences": image_evidences,
                "cross_modal_evidences": cross_modal_evidences
            }
        else:
            separated_evidence = {
                "text_evidences": [],
                "image_evidences": [],
                "cross_modal_evidences": []
            }

        # 阶段1：问题分析
        initial_results = self.base_detector.stage1_question_analysis(image_path, text, separated_evidence)

        # 直接使用默认汇总（多数投票）
        summary_analysis = self.base_detector._create_default_summary(initial_results)

        # 转换为最终结果
        final_result = DiscussionResult(
            final_detailed_label=summary_analysis.get('summary_detailed_label', 'AA'),
            final_is_generated=summary_analysis.get('summary_is_generated', True),
            final_confidence=summary_analysis.get('summary_confidence', 0.5),
            evidence_summary=summary_analysis.get('key_evidence', []),
            discussion_log=[summary_analysis],
            consensus_score=summary_analysis.get('consensus_score', 0.0)
        )

        execution_time = time.time() - start_time

        return AblationResult(
            config=config,
            final_result=final_result,
            execution_time=execution_time,
            intermediate_results={
                "initial_results": [r.__dict__ for r in initial_results],
                "summary_analysis": summary_analysis
            },
            ablation_metrics={"num_models_used": len(initial_results)}
        )

    def _run_ablation_detection(self, image_path: str, text: str) -> AblationResult:
        """运行消融实验检测"""
        config = self.config
        start_time = time.time()

        # 根据配置调整检测流程
        try:
            if self.config.mode == AblationMode.FULL_CHAIN:
                # 完整流程
                result = self.base_detector.detect(image_path, text, fast_mode=False)

            elif config.mode == AblationMode.SKIP_STAGE2:
                # 跳过阶段2，直接使用fast_mode
                result = self.base_detector.detect_fast(image_path, text)

            elif self.config.mode in [AblationMode.NO_EVIDENCE_EXPANSION, AblationMode.TEXT_ONLY_EVIDENCE,
                               AblationMode.IMAGE_ONLY_EVIDENCE, AblationMode.CROSS_MODAL_ONLY_EVIDENCE]:
                # 修改证据获取
                evidence_filters = self._get_evidence_filter(self.config.mode)
                original_get_separated_evidences = self.base_detector.evidence_manager.get_separated_evidences

                def filtered_get_separated_evidences(self.config.mode, img_path, txt):
                    text_evidences, image_evidences, cross_modal_evidences = original_get_separated_evidences(img_path, txt)
                    if not evidence_filters['text_evidences']:
                        text_evidences = []
                    if not evidence_filters['image_evidences']:
                        image_evidences = []
                    if not evidence_filters['cross_modal_evidences']:
                        cross_modal_evidences = []
                    return text_evidences, image_evidences, cross_modal_evidences

                # 临时替换方法
                self.base_detector.evidence_manager.get_separated_evidences = filtered_get_separated_evidences

                try:
                    result = self.base_detector.detect(image_path, text, fast_mode=False)
                finally:
                    # 恢复原始方法
                    self.base_detector.evidence_manager.get_separated_evidences = original_get_separated_evidences

            elif config.mode == AblationMode.NO_CRITICISM:
                # 禁用批评机制 - 修改revision_threshold为1.0（永不触发修正）
                original_threshold = self.base_detector.revision_threshold
                self.base_detector.revision_threshold = 1.0
                try:
                    result = self.base_detector.detect(image_path, text, fast_mode=False)
                finally:
                    self.base_detector.revision_threshold = original_threshold

            elif config.mode == AblationMode.SIMPLE_AGGREGATION:
                # 使用简单聚合 - 临时替换聚合方法
                original_aggregate = self.base_detector._aggregate_evidence_analyses

                def simple_aggregate(evidence_analyses, summary_analysis):
                    # 简单平均聚合所有支持分数
                    all_scores = {'HH': [], 'AH': [], 'HA': [], 'AA': []}
                    for analysis in evidence_analyses.values():
                        final_analysis = analysis['final_analysis']
                        support_scores = final_analysis.get('support_scores', {})
                        for label in all_scores:
                            score = support_scores.get(label, 0.25)
                            all_scores[label].append(score)

                    # 计算平均值
                    avg_scores = {}
                    for label in all_scores:
                        avg_scores[label] = sum(all_scores[label]) / len(all_scores[label]) if all_scores[label] else 0.25

                    # 确定最终标签
                    final_label = max(avg_scores, key=avg_scores.get)
                    final_confidence = avg_scores[final_label]

                    return {
                        'final_detailed_label': final_label,
                        'final_is_generated': final_label in ['AH', 'HA', 'AA'],
                        'final_confidence': final_confidence,
                        'hypothesis_scores': avg_scores,
                        'evidence_summary': [],
                        'total_evidences_used': len(evidence_analyses),
                        'aggregation_method': 'simple_average'
                    }

                self.base_detector._aggregate_evidence_analyses = simple_aggregate
                try:
                    result = self.base_detector.detect(image_path, text, fast_mode=False)
                finally:
                    self.base_detector._aggregate_evidence_analyses = original_aggregate

            elif config.mode == AblationMode.SEQUENTIAL_EXECUTION:
                # 顺序执行 - 修改ThreadPoolExecutor为单线程
                # 这需要在base_detector中添加相应的开关，这里暂时使用完整流程
                result = self.base_detector.detect(image_path, text, fast_mode=False)

            else:
                # 默认使用完整流程
                result = self.base_detector.detect(image_path, text, fast_mode=False)

            execution_time = time.time() - start_time

            return AblationResult(
                config=config,
                final_result=result,
                execution_time=execution_time,
                intermediate_results={},  # 可以后续填充
                ablation_metrics={}
            )

        except Exception as e:
            logger.error(f"消融实验 {config.mode.value} 失败: {e}")
            execution_time = time.time() - start_time

            # 返回失败结果
            failed_result = DiscussionResult(
                final_detailed_label="AA",
                final_is_generated=True,
                final_confidence=0.0,
                evidence_summary=["实验失败"],
                discussion_log=[{"error": str(e)}],
                consensus_score=0.0
            )

            return AblationResult(
                config=config,
                final_result=failed_result,
                execution_time=execution_time,
                intermediate_results={"error": str(e)},
                ablation_metrics={"failed": True}
            )

    def detect(self, image_path: str, text: str) -> List[AblationResult]:
        """运行消融实验检测"""
        logger.info(f"开始消融实验检测: {self.config.mode.value}")

        if self.config.mode == AblationMode.SINGLE_MODEL_BASELINE:
            return self._run_single_model_baseline(image_path, text)
        elif self.config.mode == AblationMode.MAJORITY_VOTE_BASELINE:
            return [self._run_majority_vote_baseline(image_path, text)]
        else:
            return [self._run_ablation_detection(image_path, text)]

    def save_results(self, results: List[AblationResult], filename: str):
        """保存实验结果"""
        output_file = self.output_dir / filename

        # 转换为可序列化格式
        serializable_results = []
        for result in results:
            serializable_result = {
                "config": {
                    "mode": result.config.mode.value,
                    "model_subset": result.config.model_subset,
                    "num_models": result.config.num_models,
                    "revision_threshold": result.config.revision_threshold,
                    "enable_parallel": result.config.enable_parallel
                },
                "final_result": {
                    "final_detailed_label": result.final_result.final_detailed_label,
                    "final_is_generated": result.final_result.final_is_generated,
                    "final_confidence": result.final_result.final_confidence,
                    "evidence_summary": result.final_result.evidence_summary,
                    "consensus_score": result.final_result.consensus_score
                },
                "execution_time": result.execution_time,
                "ablation_metrics": result.ablation_metrics
            }
            serializable_results.append(serializable_result)

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)

        logger.info(f"结果已保存到: {output_file}")


# 便捷函数
def create_ablation_config(mode: str, **kwargs) -> AblationConfig:
    """创建消融实验配置的便捷函数"""
    mode_enum = AblationMode(mode)
    return AblationConfig(mode_enum, **kwargs)


def run_ablation_experiment(image_path: str, text: str, mode: str,
                          evidence_db_path: str = None, **kwargs) -> List[AblationResult]:
    """运行单个消融实验的便捷函数"""
    config = create_ablation_config(mode, **kwargs)
    detector = AblationDetector(evidence_db_path, config)
    results = detector.detect(image_path, text)
    return results


if __name__ == "__main__":
    # 测试代码
    image_path = "../data/dataset/general/image/fake/general_AH_00000.png"
    text = "a portrait of a female robot made from code, very intricate details, octane render, 8 k, trending on artstation"
    evidence_db_path = "evidence_database.json"

    # 测试不同消融实验
    test_configs = [
        AblationMode.FULL_CHAIN,
        AblationMode.MAJORITY_VOTE_BASELINE,
        AblationMode.NO_EVIDENCE_EXPANSION,
        AblationMode.SKIP_STAGE2,
        AblationMode.NO_CRITICISM,
        AblationMode.SIMPLE_AGGREGATION
    ]

    for mode in test_configs:
        print(f"\n=== 测试消融实验: {mode.value} ===")
        config = AblationConfig(mode)
        detector = AblationDetector(evidence_db_path, config)
        results = detector.detect(image_path, text)

        for result in results:
            print(f"结果: {result.final_result.final_detailed_label}, 置信度: {result.final_result.final_confidence:.3f}, 时间: {result.execution_time:.2f}s")
            # 移除自动保存，测试代码只打印结果
