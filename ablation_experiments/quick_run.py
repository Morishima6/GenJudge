#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速运行常用消融实验的脚本
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from run_ablation_experiments import run_single_ablation_experiment, create_default_config


def run_quick_experiment(experiment_name: str):
    """运行单个实验并显示结果"""
    print(f"🚀 快速运行实验: {experiment_name}")
    print("=" * 50)

    config = create_default_config()
    experiment_result, evaluation_results = run_single_ablation_experiment(experiment_name, config)

    if experiment_result is None:
        print(f"❌ 实验 '{experiment_name}' 运行失败")
        return False

    # 显示结果
    print(f"\n✅ 实验完成!")
    print(f"状态: {experiment_result.get('status', 'unknown')}")
    print(".2f")
    print(f"样本数: {experiment_result.get('num_samples', 0)}")

    if experiment_result.get('status') == 'failed':
        print(f"❌ 错误: {experiment_result.get('error', '未知错误')}")
        return False
    else:
        # 显示评估结果
        if evaluation_results and experiment_name in evaluation_results:
            exp_eval = evaluation_results[experiment_name]
            print("
📊 评估指标:"            print(".4f"            print(".4f"            if 'ece' in exp_eval:
                print(".4f"
        print(f"\n📁 详细结果: ablation_experiments/results/{experiment_name}_complete.json")
        return True


def main():
    """主函数"""
    if len(sys.argv) < 2:
        print("用法: python quick_run.py <experiment_name>")
        print("\n常用实验:")
        print("  full_chain           - 完整Chain-of-Discussion流程")
        print("  majority_vote_baseline - 多数投票基线")
        print("  no_evidence_expansion - 无证据扩展")
        print("  skip_stage2          - 跳过阶段2")
        print("  no_criticism         - 无批评机制")
        print("  simple_aggregation   - 简单聚合策略")
        print("\n运行 'python run_ablation_experiments.py --list_experiments' 查看所有实验")
        sys.exit(1)

    experiment_name = sys.argv[1]

    try:
        success = run_quick_experiment(experiment_name)
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n⚠️  实验被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"❌ 实验运行出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
