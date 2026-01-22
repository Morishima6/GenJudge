#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行单个消融实验的便捷脚本
"""

import sys
import json
from pathlib import Path

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from run_ablation_experiments import run_single_ablation_experiment, create_default_config


def main():
    """主函数"""
    if len(sys.argv) != 2:
        print("用法: python run_single_experiment.py <experiment_name>")
        print("例如: python run_single_experiment.py full_chain")
        print("\n运行 'python run_ablation_experiments.py --list_experiments' 查看所有可用实验")
        sys.exit(1)

    experiment_name = sys.argv[1]

    print(f"开始运行消融实验: {experiment_name}")

    # 创建配置
    config = create_default_config()

    # 运行实验
    try:
        experiment_result, evaluation_results = run_single_ablation_experiment(experiment_name, config)

        if experiment_result is None:
            print(f"实验 '{experiment_name}' 运行失败")
            sys.exit(1)

        # 显示结果
        print(f"\n=== 实验结果: {experiment_name} ===")
        print(f"状态: {experiment_result.get('status', 'unknown')}")
        print(".2f")
        print(f"样本数: {experiment_result.get('num_samples', 0)}")

        if experiment_result.get('status') == 'failed':
            print(f"错误: {experiment_result.get('error', '未知错误')}")
            sys.exit(1)

        # 显示评估结果（如果有）
        if evaluation_results and experiment_name in evaluation_results:
            exp_eval = evaluation_results[experiment_name]
            print("
评估指标:"            print(".4f"            print(".4f"            if 'ece' in exp_eval:
                print(".4f"
        print(f"\n详细结果已保存到 ablation_experiments/results/{experiment_name}_complete.json")

    except KeyboardInterrupt:
        print("\n实验被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"实验运行出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
