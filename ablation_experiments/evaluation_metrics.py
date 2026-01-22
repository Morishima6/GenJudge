#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
消融实验评估指标计算
计算各种分类指标、置信度校准、稳定性等评估指标
"""

import json
import numpy as np
from typing import Dict, List, Tuple, Any
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
from pathlib import Path


class AblationEvaluator:
    """消融实验评估器"""

    def __init__(self, results_dir: str = "ablation_experiments/results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def calculate_classification_metrics(self, predictions: List[str], ground_truths: List[str],
                                       confidences: List[float]) -> Dict[str, float]:
        """计算分类指标"""
        # 四分类指标
        accuracy = accuracy_score(ground_truths, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(ground_truths, predictions, average='macro')

        # 二分类指标（是否有AI成分）
        binary_preds = [1 if pred in ['AH', 'HA', 'AA'] else 0 for pred in predictions]
        binary_truths = [1 if gt in ['AH', 'HA', 'AA'] else 0 for gt in ground_truths]
        binary_precision, binary_recall, binary_f1, _ = precision_recall_fscore_support(
            binary_truths, binary_preds, average='binary')

        # 置信度校准 - Expected Calibration Error (ECE)
        ece = self._calculate_ece(confidences, binary_preds, binary_truths)

        return {
            'accuracy': accuracy,
            'macro_precision': precision,
            'macro_recall': recall,
            'macro_f1': f1,
            'binary_precision': binary_precision,
            'binary_recall': binary_recall,
            'binary_f1': binary_f1,
            'ece': ece
        }

    def _calculate_ece(self, confidences: List[float], predictions: List[int],
                      ground_truths: List[int], num_bins: int = 10) -> float:
        """计算Expected Calibration Error"""
        if len(confidences) == 0:
            return 0.0

        # 转换为numpy数组
        confidences = np.array(confidences)
        predictions = np.array(predictions)
        ground_truths = np.array(ground_truths)
        """计算Expected Calibration Error"""
        if len(confidences) == 0:
            return 0.0

        # 创建置信度区间
        bins = np.linspace(0, 1, num_bins + 1)
        bin_indices = np.digitize(confidences, bins) - 1
        bin_indices = np.clip(bin_indices, 0, num_bins - 1)

        ece = 0.0
        total_samples = len(confidences)

        for bin_idx in range(num_bins):
            bin_mask = bin_indices == bin_idx
            bin_size = np.sum(bin_mask)

            if bin_size > 0:
                bin_conf = np.mean(confidences[bin_mask])
                bin_acc = np.mean(predictions[bin_mask] == ground_truths[bin_mask])
                ece += (bin_size / total_samples) * abs(bin_conf - bin_acc)

        return ece

    def calculate_consistency_metrics(self, results_list: List[List[Dict]]) -> Dict[str, float]:
        """计算一致性指标"""
        if not results_list or len(results_list) < 2:
            return {'consistency_score': 0.0, 'agreement_rate': 0.0}

        # 收集所有预测
        all_predictions = []
        for results in results_list:
            preds = [r['final_result']['final_detailed_label'] for r in results]
            all_predictions.append(preds)

        # 计算样本级别的一致性
        num_samples = len(all_predictions[0])
        agreement_count = 0

        for sample_idx in range(num_samples):
            predictions_for_sample = [preds[sample_idx] for preds in all_predictions if sample_idx < len(preds)]
            if len(predictions_for_sample) > 1:
                # 计算这个样本的多数投票一致性
                from collections import Counter
                vote_counts = Counter(predictions_for_sample)
                max_votes = max(vote_counts.values())
                agreement_count += max_votes / len(predictions_for_sample)

        agreement_rate = agreement_count / num_samples if num_samples > 0 else 0.0

        # 计算整体一致性得分（平均共识分数）
        consensus_scores = []
        for results in results_list:
            for r in results:
                consensus_scores.append(r['final_result'].get('consensus_score', 0.0))

        avg_consensus = np.mean(consensus_scores) if consensus_scores else 0.0

        return {
            'consistency_score': agreement_rate,
            'avg_consensus_score': avg_consensus,
            'std_consensus_score': np.std(consensus_scores) if consensus_scores else 0.0
        }

    def calculate_evidence_quality_metrics(self, results: List[Dict],
                                         ground_truth_evidences: List[List[str]] = None) -> Dict[str, float]:
        """计算证据质量指标"""
        evidence_counts = []
        evidence_precisions = []

        for result in results:
            evidence_summary = result['final_result'].get('evidence_summary', [])
            evidence_counts.append(len(evidence_summary))

            # 如果有ground truth证据，计算precision
            if ground_truth_evidences:
                # 这里需要实现证据匹配逻辑
                # 暂时返回0，需要具体实现
                precision = 0.0
                evidence_precisions.append(precision)

        avg_evidence_count = np.mean(evidence_counts) if evidence_counts else 0.0

        return {
            'avg_evidence_count': avg_evidence_count,
            'evidence_precision@3': np.mean(evidence_precisions[:3]) if evidence_precisions else 0.0
        }

    def calculate_performance_metrics(self, execution_times: List[float]) -> Dict[str, float]:
        """计算性能指标"""
        if not execution_times:
            return {'avg_time': 0.0, 'std_time': 0.0, 'min_time': 0.0, 'max_time': 0.0}

        return {
            'avg_time': np.mean(execution_times),
            'std_time': np.std(execution_times),
            'min_time': np.min(execution_times),
            'max_time': np.max(execution_times),
            'median_time': np.median(execution_times)
        }

    def evaluate_experiment_set(self, experiment_results: Dict[str, List[Dict]],
                              ground_truths: Dict[str, Any] = None) -> Dict[str, Dict[str, float]]:
        """评估一组实验结果"""
        evaluation_results = {}

        for exp_name, results in experiment_results.items():
            # 提取预测和置信度
            predictions = [r['final_result']['final_detailed_label'] for r in results]
            confidences = [r['final_result']['final_confidence'] for r in results]
            execution_times = [r['execution_time'] for r in results]

            # 如果有ground truth，进行分类评估
            if ground_truths and exp_name in ground_truths:
                gt_labels = ground_truths[exp_name]
                classification_metrics = self.calculate_classification_metrics(
                    predictions, gt_labels, confidences)
            else:
                classification_metrics = {}

            # 计算其他指标
            consistency_metrics = self.calculate_consistency_metrics([results])
            evidence_metrics = self.calculate_evidence_quality_metrics(results)
            performance_metrics = self.calculate_performance_metrics(execution_times)

            # 合并所有指标
            evaluation_results[exp_name] = {
                **classification_metrics,
                **consistency_metrics,
                **evidence_metrics,
                **performance_metrics
            }

        return evaluation_results

    def create_comparison_table(self, evaluation_results: Dict[str, Dict[str, float]],
                              metrics: List[str] = None) -> str:
        """创建比较表格"""
        if not metrics:
            metrics = ['accuracy', 'macro_f1', 'binary_f1', 'ece', 'avg_time', 'consistency_score']

        # 表头
        table = "| Experiment | " + " | ".join(metrics) + " |\n"
        table += "|" + "|".join(["-" * (len(m) + 2) for m in ["Experiment"] + metrics]) + "|\n"

        # 表内容
        for exp_name, exp_metrics in evaluation_results.items():
            row = f"| {exp_name} |"
            for metric in metrics:
                value = exp_metrics.get(metric, 0.0)
                if isinstance(value, float):
                    if metric in ['accuracy', 'macro_f1', 'binary_f1', 'ece', 'consistency_score']:
                        row += f" {value:.4f} |"
                    elif metric == 'avg_time':
                        row += f" {value:.2f}s |"
                    else:
                        row += f" {value:.3f} |"
                else:
                    row += f" {value} |"
            table += row + "\n"

        return table

    def save_evaluation_results(self, evaluation_results: Dict[str, Dict[str, float]],
                              filename: str = "evaluation_results.json"):
        """保存评估结果"""
        output_file = self.results_dir / filename
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(evaluation_results, f, indent=2, ensure_ascii=False)

    def plot_calibration_curve(self, confidences: List[float], predictions: List[int],
                             ground_truths: List[int], exp_name: str):
        """绘制校准曲线"""
        plt.figure(figsize=(8, 6))

        # 计算校准曲线
        prob_true, prob_pred = calibration_curve(ground_truths, confidences, n_bins=10)

        # 绘制完美校准线
        plt.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')

        # 绘制实际校准曲线
        plt.plot(prob_pred, prob_true, 's-', label=exp_name)

        plt.xlabel('Predicted probability')
        plt.ylabel('True probability')
        plt.title(f'Calibration curve for {exp_name}')
        plt.legend()
        plt.grid(True)

        # 保存图像
        plt.savefig(self.results_dir / f'calibration_{exp_name}.png', dpi=150, bbox_inches='tight')
        plt.close()


def load_experiment_results(results_dir: str) -> Dict[str, List[Dict]]:
    """加载实验结果"""
    results_dir = Path(results_dir)
    experiment_results = {}

    if not results_dir.exists():
        return experiment_results

    for result_file in results_dir.glob("*.json"):
        if result_file.name.startswith("evaluation_"):
            continue  # 跳过评估结果文件

        exp_name = result_file.stem
        with open(result_file, 'r', encoding='utf-8') as f:
            results = json.load(f)
            experiment_results[exp_name] = results

    return experiment_results


def run_evaluation_pipeline(results_dir: str = "ablation_experiments/results",
                          ground_truth_file: str = None):
    """运行完整的评估流程"""
    evaluator = AblationEvaluator(results_dir)

    # 加载实验结果
    experiment_results = load_experiment_results(results_dir)

    # 加载ground truth（如果有）
    ground_truths = None
    if ground_truth_file and Path(ground_truth_file).exists():
        with open(ground_truth_file, 'r', encoding='utf-8') as f:
            ground_truths = json.load(f)

    # 评估所有实验
    evaluation_results = evaluator.evaluate_experiment_set(experiment_results, ground_truths)

    # 保存评估结果
    evaluator.save_evaluation_results(evaluation_results)

    # 创建比较表格
    comparison_table = evaluator.create_comparison_table(evaluation_results)

    # 打印结果
    print("=== 消融实验评估结果 ===")
    print(comparison_table)

    # 保存表格
    with open(evaluator.results_dir / "comparison_table.md", 'w', encoding='utf-8') as f:
        f.write("# 消融实验比较结果\n\n")
        f.write(comparison_table)

    return evaluation_results


if __name__ == "__main__":
    # 测试评估功能
    evaluator = AblationEvaluator()

    # 示例数据
    predictions = ['HH', 'AH', 'HA', 'AA', 'HH', 'AH']
    ground_truths = ['HH', 'AH', 'HA', 'AA', 'AH', 'AH']
    confidences = [0.9, 0.8, 0.7, 0.95, 0.6, 0.85]

    metrics = evaluator.calculate_classification_metrics(predictions, ground_truths, confidences)
    print("分类指标:", json.dumps(metrics, indent=2))

    # 运行完整评估流程
    run_evaluation_pipeline()
