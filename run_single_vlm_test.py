#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单VLM测试运行脚本
演示如何使用single_vlm_test.py进行模型评测
"""

import os
import sys
import subprocess
from pathlib import Path

def run_test(model_name, max_samples=100, domains=None):
    """
    运行单VLM测试
    
    Args:
        model_name: 模型名称 ('qwen', 'llama', 'deepseek')
        max_samples: 最大测试样本数
        domains: 测试域列表
    """
    print(f"\n{'='*60}")
    print(f"  开始测试 {model_name.upper()} 模型")
    print(f"{'='*60}")
    
    # 构建命令
    cmd = [
        'python', 'single_vlm_test.py',
        '--model', model_name,
        '--max_samples', str(max_samples),
        '--output_dir', f'single_vlm_results_{model_name}'
    ]
    
    if domains:
        cmd.extend(['--domains'] + domains)
    
    print(f"执行命令: {' '.join(cmd)}")
    
    try:
        # 运行测试
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=os.getcwd())
        
        if result.returncode == 0:
            print(f"\n✅ {model_name} 模型测试完成")
            print("输出:")
            print(result.stdout)
        else:
            print(f"\n❌ {model_name} 模型测试失败")
            print("错误信息:")
            print(result.stderr)
            
    except Exception as e:
        print(f"\n❌ 运行测试时出错: {e}")

def main():
    """主函数 - 运行所有模型的测试"""
    print("单VLM模型检测性能测试")
    print("=" * 60)
    
    # 测试配置
    models_to_test = ['qwen', 'deepseek']  # 可以根据需要调整
    max_samples = 50  # 测试样本数，可以根据需要调整
    test_domains = ['general', 'doc']  # 测试域，可以根据需要调整
    
    print(f"测试配置:")
    print(f"  模型: {', '.join(models_to_test)}")
    print(f"  最大样本数: {max_samples}")
    print(f"  测试域: {', '.join(test_domains) if test_domains else '所有域'}")
    
    # 检查数据集是否存在
    dataset_path = '/home/huiwei/fy/gzx/data/dataset/merged_dataset.json'
    if not os.path.exists(dataset_path):
        print(f"\n❌ 数据集文件不存在: {dataset_path}")
        return
    
    # 逐个测试模型
    for model_name in models_to_test:
        try:
            run_test(model_name, max_samples, test_domains)
        except KeyboardInterrupt:
            print(f"\n⚠️  用户中断了 {model_name} 模型的测试")
            break
        except Exception as e:
            print(f"\n❌ 测试 {model_name} 模型时出错: {e}")
            continue
    
    print("\n" + "="*60)
    print("  所有测试完成")
    print("="*60)
    print("\n结果文件保存在以下目录:")
    for model_name in models_to_test:
        result_dir = f'single_vlm_results_{model_name}'
        if os.path.exists(result_dir):
            print(f"  {model_name}: {result_dir}/")

if __name__ == "__main__":
    main()