#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试数据集加载和路径问题
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from ablation_experiments.run_ablation_experiments import AblationExperimentRunner, create_default_config


def debug_dataset_loading():
    """调试数据集加载"""
    print("=== 调试数据集加载 ===")

    # 创建配置
    config = create_default_config()
    print(f"数据集路径: {config['dataset_path']}")
    print(f"数据集类型: {config['domains']}")

    # 创建运行器
    runner = AblationExperimentRunner(
        data_config=config,
        evidence_db_path=config['evidence_db_path']
    )

    # 加载数据集
    print("\n加载数据集...")
    test_samples = runner.load_dataset()

    print(f"加载了 {len(test_samples)} 个样本")

    if test_samples:
        # 检查前几个样本
        for i, sample in enumerate(test_samples[:3]):
            print(f"\n样本 {i+1}:")
            print(f"  图像路径: {sample['image_path']}")
            print(f"  文本长度: {len(sample['text'])}")
            print(f"  标签: {sample['ground_truth']}")
            print(f"  域: {sample.get('domain', 'unknown')}")

            # 检查路径是否存在
            image_path = Path(sample['image_path'])
            print(f"  路径存在: {image_path.exists()}")
            if image_path.exists():
                print(f"  文件大小: {image_path.stat().st_size} bytes")
            else:
                print(f"  路径不存在！")

            # 显示文本开头
            text_preview = sample['text'][:100] + "..." if len(sample['text']) > 100 else sample['text']
            print(f"  文本预览: {text_preview}")

    else:
        print("❌ 没有加载到任何样本")

    print("\n=== 调试完成 ===")


if __name__ == "__main__":
    debug_dataset_loading()
