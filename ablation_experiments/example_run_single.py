#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单个消融实验运行示例
演示如何使用Python API运行单个消融实验
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from run_ablation_experiments import run_single_ablation_experiment, create_default_config


def run_example_experiment(experiment_name: str = "full_chain"):
    """运行示例实验"""
    print(f"🎯 运行示例消融实验: {experiment_name}")
    print("=" * 60)

    # 创建默认配置
    config = create_default_config()
    print("📋 配置信息:"    print(f"  数据集路径: {config['dataset_path']}")
    print(f"  数据集类型: {config['domains']}")
    print(f"  最大样本数: {config['max_samples']}")
    print(f"  并行执行: {config['parallel_execution']}")
    print()

    # 运行实验
    try:
        print(f"🚀 开始运行实验: {experiment_name}")
        experiment_result, evaluation_results = run_single_ablation_experiment(experiment_name, config)

        if experiment_result is None:
            print(f"❌ 实验运行失败")
            return

        # 显示详细结果
        print("
✅ 实验完成!"        print(f"实验名称: {experiment_result.get('experiment_name', 'unknown')}")
        print(f"状态: {experiment_result.get('status', 'unknown')}")
        print(".2f")
        print(f"处理样本数: {experiment_result.get('num_samples', 0)}")

        if experiment_result.get('status') == 'success':
            print("
📊 评估指标:"            if evaluation_results and experiment_name in evaluation_results:
                exp_eval = evaluation_results[experiment_name]
                print(".4f"                print(".4f"                print(".4f"                if 'ece' in exp_eval:
                    print(".4f"                if 'avg_time' in exp_eval:
                    print(".2f"            else:
                print("  (评估结果暂未生成)")
        else:
            print(f"\n❌ 错误信息: {experiment_result.get('error', '未知错误')}")

        # 显示文件路径
        print("
📁 输出文件:"        print(f"  实验结果: ablation_experiments/results/{experiment_name}_complete.json")
        print(f"  评估结果: ablation_experiments/results/evaluation_results.json")

    except KeyboardInterrupt:
        print("\n⚠️  实验被用户中断")
    except Exception as e:
        print(f"\n❌ 运行出错: {e}")
        import traceback
        traceback.print_exc()


def main():
    """主函数"""
    # 可以指定实验名称作为命令行参数
    experiment_name = sys.argv[1] if len(sys.argv) > 1 else "full_chain"

    print("Chain-of-Discussion 消融实验示例")
    print("=================================")

    # 显示可用实验
    print("可用实验列表:")
    experiments = [
        "full_chain", "majority_vote_baseline", "single_model_baselines",
        "no_evidence_expansion", "skip_stage2", "no_criticism",
        "simple_aggregation", "text_only_evidence", "image_only_evidence",
        "cross_modal_only_evidence", "limited_models_2", "limited_models_1",
        "no_json_constraint", "sequential_execution"
    ]

    for i, exp in enumerate(experiments, 1):
        print(f"{i:2d}. {exp}")

    print(f"\n当前运行实验: {experiment_name}")
    print("如需运行其他实验，请使用: python example_run_single.py <experiment_name>")
    print()

    run_example_experiment(experiment_name)


if __name__ == "__main__":
    main()
