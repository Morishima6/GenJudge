#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
消融实验结果分析和可视化
生成图表、统计分析和详细报告
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Any, Tuple
from scipy import stats
import warnings

from evaluation_metrics import AblationEvaluator, load_experiment_results

# 设置matplotlib支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置seaborn样式
sns.set_style("whitegrid")
sns.set_palette("husl")

warnings.filterwarnings('ignore')


class AblationResultAnalyzer:
    """消融实验结果分析器"""

    def __init__(self, results_dir: str = "ablation_experiments/results"):
        self.results_dir = Path(results_dir)
        self.evaluator = AblationEvaluator(str(self.results_dir))
        self.analysis_dir = self.results_dir / "analysis"
        self.analysis_dir.mkdir(parents=True, exist_ok=True)

    def load_all_results(self) -> Dict[str, List[Dict]]:
        """加载所有实验结果"""
        return load_experiment_results(str(self.results_dir))

    def create_summary_dataframe(self, experiment_results: Dict[str, List[Dict]],
                               evaluation_results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
        """创建汇总数据框"""
        rows = []

        for exp_name in experiment_results.keys():
            exp_data = experiment_results[exp_name]
            eval_data = evaluation_results.get(exp_name, {})

            # 基础统计
            num_samples = len(exp_data)
            avg_time = np.mean([r.get('execution_time', 0) for r in exp_data])
            std_time = np.std([r.get('execution_time', 0) for r in exp_data])

            # 预测分布
            predictions = [r['final_result']['final_detailed_label'] for r in exp_data]
            pred_counts = pd.Series(predictions).value_counts()

            # 置信度统计
            confidences = [r['final_result']['final_confidence'] for r in exp_data]
            avg_confidence = np.mean(confidences)
            std_confidence = np.std(confidences)

            row = {
                'experiment': exp_name,
                'num_samples': num_samples,
                'avg_time': avg_time,
                'std_time': std_time,
                'avg_confidence': avg_confidence,
                'std_confidence': std_confidence,
                'pred_HH': pred_counts.get('HH', 0),
                'pred_AH': pred_counts.get('AH', 0),
                'pred_HA': pred_counts.get('HA', 0),
                'pred_AA': pred_counts.get('AA', 0),
            }

            # 添加评估指标
            for metric, value in eval_data.items():
                row[metric] = value

            rows.append(row)

        df = pd.DataFrame(rows)
        return df

    def plot_performance_comparison(self, df: pd.DataFrame, metrics: List[str] = None,
                                  save_path: str = None):
        """绘制性能对比图"""
        if metrics is None:
            metrics = ['accuracy', 'macro_f1', 'binary_f1', 'ece']

        # 只选择有这些指标的实验
        available_metrics = [m for m in metrics if m in df.columns]
        if not available_metrics:
            print("没有找到指定的评估指标")
            return

        plot_df = df[['experiment'] + available_metrics].copy()

        # 转成长格式便于绘图
        plot_df = plot_df.melt(id_vars='experiment', var_name='metric', value_name='value')

        # 创建子图
        n_metrics = len(available_metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=(6*n_metrics, 6))

        if n_metrics == 1:
            axes = [axes]

        for i, metric in enumerate(available_metrics):
            metric_data = plot_df[plot_df['metric'] == metric]
            ax = axes[i]

            # 绘制柱状图
            bars = ax.bar(range(len(metric_data)), metric_data['value'],
                         color=sns.color_palette("husl", len(metric_data)))

            # 添加数值标签
            for bar, value in zip(bars, metric_data['value']):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       '.3f', ha='center', va='bottom', fontsize=10)

            ax.set_title(f'{metric.upper()} Comparison')
            ax.set_ylabel(metric.replace('_', ' ').title())
            ax.set_xticks(range(len(metric_data)))
            ax.set_xticklabels(metric_data['experiment'], rotation=45, ha='right')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.savefig(self.analysis_dir / 'performance_comparison.png', dpi=150, bbox_inches='tight')

        plt.close()

    def plot_execution_time_analysis(self, df: pd.DataFrame, save_path: str = None):
        """绘制执行时间分析图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # 执行时间对比
        ax1.bar(range(len(df)), df['avg_time'], yerr=df['std_time'],
               capsize=5, color=sns.color_palette("Set2"))
        ax1.set_title('Average Execution Time by Experiment')
        ax1.set_ylabel('Time (seconds)')
        ax1.set_xticks(range(len(df)))
        ax1.set_xticklabels(df['experiment'], rotation=45, ha='right')

        # 添加数值标签
        for i, (avg, std) in enumerate(zip(df['avg_time'], df['std_time'])):
            ax1.text(i, avg + std + 0.1, '.2f', ha='center', va='bottom')

        # 预测分布堆叠图
        pred_cols = ['pred_HH', 'pred_AH', 'pred_HA', 'pred_AA']
        pred_data = df[pred_cols].T
        pred_data.columns = df['experiment']

        pred_data.plot(kind='bar', stacked=True, ax=ax2,
                      color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D'])
        ax2.set_title('Prediction Distribution by Experiment')
        ax2.set_ylabel('Number of Samples')
        ax2.set_xticklabels(pred_data.index, rotation=0)
        ax2.legend(title='Prediction', bbox_to_anchor=(1.05, 1), loc='upper left')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.savefig(self.analysis_dir / 'execution_time_analysis.png', dpi=150, bbox_inches='tight')

        plt.close()

    def plot_confidence_analysis(self, experiment_results: Dict[str, List[Dict]],
                               save_path: str = None):
        """绘制置信度分析图"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()

        experiments_to_plot = list(experiment_results.keys())[:4]  # 只显示前4个实验

        for i, exp_name in enumerate(experiments_to_plot):
            ax = axes[i]
            exp_data = experiment_results[exp_name]

            confidences = [r['final_result']['final_confidence'] for r in exp_data]

            # 置信度分布直方图
            ax.hist(confidences, bins=20, alpha=0.7, edgecolor='black')
            ax.axvline(np.mean(confidences), color='red', linestyle='--',
                      label='.3f')
            ax.set_title(f'Confidence Distribution: {exp_name}')
            ax.set_xlabel('Confidence')
            ax.set_ylabel('Frequency')
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.savefig(self.analysis_dir / 'confidence_analysis.png', dpi=150, bbox_inches='tight')

        plt.close()

    def statistical_significance_test(self, df: pd.DataFrame, baseline_exp: str = 'full_chain',
                                    metrics: List[str] = None) -> Dict[str, Any]:
        """统计显著性检验"""
        if metrics is None:
            metrics = ['accuracy', 'macro_f1', 'binary_f1']

        if baseline_exp not in df['experiment'].values:
            return {"error": f"Baseline experiment '{baseline_exp}' not found"}

        results = {}

        for metric in metrics:
            if metric not in df.columns:
                continue

            baseline_value = df[df['experiment'] == baseline_exp][metric].iloc[0]
            other_experiments = df[df['experiment'] != baseline_exp]

            significance_results = []

            for _, row in other_experiments.iterrows():
                exp_value = row[metric]

                # 简单的差异检验（在实际中应该使用配对检验）
                diff = exp_value - baseline_value
                significance_results.append({
                    'experiment': row['experiment'],
                    'baseline_value': baseline_value,
                    'experiment_value': exp_value,
                    'difference': diff,
                    'improvement': diff > 0
                })

            results[metric] = significance_results

        return results

    def generate_detailed_report(self, df: pd.DataFrame,
                               experiment_results: Dict[str, List[Dict]],
                               evaluation_results: Dict[str, Dict[str, float]],
                               save_path: str = None) -> str:
        """生成详细分析报告"""
        report = []
        report.append("# Chain-of-Discussion 消融实验分析报告")
        report.append("")

        # 概述
        report.append("## 概述")
        report.append(f"- 总实验数量: {len(df)}")
        report.append(f"- 样本数量: {df['num_samples'].max()}")
        report.append(f"- 评估指标: Accuracy, Macro-F1, Binary-F1, ECE, 执行时间等")
        report.append("")

        # 性能对比
        report.append("## 主要发现")
        report.append("")

        # 找出最佳和最差的实验
        if 'accuracy' in df.columns:
            best_acc = df.loc[df['accuracy'].idxmax()]
            worst_acc = df.loc[df['accuracy'].idxmin()]

            report.append("### 准确率表现")
            report.append(".4f")
            report.append(".4f")
            report.append("")

        # 执行时间分析
        report.append("### 执行时间分析")
        fastest = df.loc[df['avg_time'].idxmin()]
        slowest = df.loc[df['avg_time'].idxmax()]

        report.append(".2f")
        report.append(".2f")
        report.append("")

        # 置信度分析
        if 'ece' in df.columns:
            report.append("### 置信度校准分析")
            best_calibrated = df.loc[df['ece'].idxmin()]
            worst_calibrated = df.loc[df['ece'].idxmax()]

            report.append(".4f")
            report.append(".4f")
            report.append("")

        # 详细结果表格
        report.append("## 详细结果表格")
        report.append("")
        report.append(df.to_markdown(index=False))
        report.append("")

        # 实验配置说明
        report.append("## 实验配置说明")
        report.append("")
        experiment_descriptions = {
            'full_chain': '完整Chain-of-Discussion流程',
            'majority_vote_baseline': '多数投票基线',
            'single_model_baselines': '单模型基线（每个模型单独运行）',
            'no_evidence_expansion': '无证据扩展',
            'skip_stage2': '跳过阶段2（证据分析）',
            'no_criticism': '无批评机制',
            'simple_aggregation': '简单聚合策略',
            'text_only_evidence': '仅文本证据',
            'image_only_evidence': '仅图像证据',
            'cross_modal_only_evidence': '仅跨模态证据',
            'limited_models_2': '仅使用2个模型',
            'limited_models_1': '仅使用1个模型',
            'no_json_constraint': '无JSON约束',
            'sequential_execution': '顺序执行（无并行）'
        }

        for exp_name, description in experiment_descriptions.items():
            if exp_name in df['experiment'].values:
                report.append(f"- **{exp_name}**: {description}")
        report.append("")

        # 结论和建议
        report.append("## 结论和建议")
        report.append("")
        report.append("### 关键洞察")
        report.append("1. **完整流程的价值**: 比较完整流程与简化版本的性能差异")
        report.append("2. **证据扩展的重要性**: 观察有/无证据扩展的性能变化")
        report.append("3. **批评机制的作用**: 分析有/无批评机制对结果的影响")
        report.append("4. **聚合策略的影响**: 比较不同聚合方法的效果")
        report.append("5. **模态贡献**: 分析文本、图像、跨模态证据各自的贡献")
        report.append("")
        report.append("### 改进建议")
        report.append("基于实验结果，提出系统改进的方向和优先级")
        report.append("")

        full_report = "\n".join(report)

        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(full_report)
        else:
            report_path = self.analysis_dir / 'detailed_report.md'
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(full_report)

        return full_report

    def run_complete_analysis(self):
        """运行完整分析流程"""
        print("开始消融实验结果分析...")

        # 加载数据
        experiment_results = self.load_all_results()
        evaluation_results = self.evaluator.evaluate_experiment_set(experiment_results)

        if not experiment_results:
            print("没有找到实验结果文件")
            return

        # 创建汇总数据框
        df = self.create_summary_dataframe(experiment_results, evaluation_results)

        # 生成可视化
        print("生成性能对比图...")
        self.plot_performance_comparison(df)

        print("生成执行时间分析图...")
        self.plot_execution_time_analysis(df)

        print("生成置信度分析图...")
        self.plot_confidence_analysis(experiment_results)

        # 统计显著性检验
        print("进行统计显著性检验...")
        significance_results = self.statistical_significance_test(df)

        # 生成详细报告
        print("生成详细分析报告...")
        report = self.generate_detailed_report(df, experiment_results, evaluation_results)

        # 保存分析结果
        analysis_summary = {
            'summary_dataframe': df.to_dict('records'),
            'significance_tests': significance_results,
            'num_experiments': len(experiment_results),
            'total_samples': len(list(experiment_results.values())[0]) if experiment_results else 0
        }

        with open(self.analysis_dir / 'analysis_summary.json', 'w', encoding='utf-8') as f:
            json.dump(analysis_summary, f, indent=2, ensure_ascii=False)

        print("分析完成！结果保存在 ablation_experiments/results/analysis/ 目录")

        return df, evaluation_results, significance_results


def main():
    """主函数"""
    analyzer = AblationResultAnalyzer()
    analyzer.run_complete_analysis()


if __name__ == "__main__":
    main()
