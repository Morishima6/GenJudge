#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
断点保存功能使用示例
演示如何使用改进后的single_vlm_test.py进行可恢复的测试
"""

import os
import subprocess
import time
import signal
from pathlib import Path

def simulate_interrupted_test():
    """
    模拟测试过程中的中断和恢复
    """
    print("=" * 60)
    print("断点保存功能演示")
    print("=" * 60)
    
    # 测试参数
    model = "qwen"
    max_samples = 20
    checkpoint_interval = 5
    output_dir = "checkpoint_demo_results"
    
    # 清理之前的结果
    output_path = Path(output_dir)
    if output_path.exists():
        import shutil
        shutil.rmtree(output_path)
        print(f"清理之前的结果目录: {output_dir}")
    
    # 构建命令
    cmd = [
        "python", "single_vlm_test.py",
        "--model", model,
        "--max_samples", str(max_samples),
        "--checkpoint_interval", str(checkpoint_interval),
        "--output_dir", output_dir,
        "--domains", "general"
    ]
    
    print(f"\n1. 开始测试（将在处理几个样本后模拟中断）")
    print(f"命令: {' '.join(cmd)}")
    
    # 启动测试进程
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    
    # 等待一段时间后中断
    time.sleep(15)  # 等待15秒
    
    print("\n2. 模拟中断（Ctrl+C）...")
    process.send_signal(signal.SIGINT)
    
    # 等待进程结束
    stdout, stderr = process.communicate()
    
    print("\n3. 检查断点文件...")
    checkpoint_file = output_path / f"{model}_checkpoint.json"
    if checkpoint_file.exists():
        print(f"✅ 断点文件已保存: {checkpoint_file}")
        
        # 读取断点信息
        import json
        with open(checkpoint_file, 'r', encoding='utf-8') as f:
            checkpoint_data = json.load(f)
        
        print(f"   - 已处理样本数: {checkpoint_data['total_processed']}")
        print(f"   - 保存时间: {checkpoint_data['timestamp']}")
    else:
        print("❌ 断点文件未找到")
        return
    
    print("\n4. 恢复测试...")
    resume_cmd = cmd + ["--resume"]
    print(f"命令: {' '.join(resume_cmd)}")
    
    # 恢复测试
    result = subprocess.run(resume_cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        print("✅ 测试成功恢复并完成")
        
        # 检查断点文件是否被清理
        if not checkpoint_file.exists():
            print("✅ 断点文件已自动清理")
        
        # 检查结果文件
        result_files = list(output_path.glob(f"{model}_*.json"))
        if result_files:
            print(f"✅ 结果文件已生成: {len(result_files)} 个文件")
            for file in result_files:
                print(f"   - {file.name}")
    else:
        print("❌ 恢复测试失败")
        print(f"错误输出: {result.stderr}")
    
    print("\n" + "=" * 60)
    print("演示完成")
    print("=" * 60)

def show_usage_examples():
    """
    显示使用示例
    """
    print("\n断点保存功能使用方法:")
    print("-" * 40)
    
    print("\n1. 基本使用（默认每10个样本保存一次）:")
    print("   python single_vlm_test.py --model qwen --max_samples 100")
    
    print("\n2. 自定义断点保存间隔:")
    print("   python single_vlm_test.py --model qwen --max_samples 100 --checkpoint_interval 5")
    
    print("\n3. 从断点恢复:")
    print("   python single_vlm_test.py --model qwen --max_samples 100 --resume")
    
    print("\n4. 查看断点文件位置:")
    print("   断点文件保存在: {output_dir}/{model_name}_checkpoint.json")
    
    print("\n5. 手动清理断点文件:")
    print("   rm {output_dir}/{model_name}_checkpoint.json")
    
    print("\n特性说明:")
    print("- 自动保存: 每处理N个样本自动保存进度")
    print("- 异常恢复: 程序崩溃或中断后可从断点恢复")
    print("- 智能跳过: 恢复时自动跳过已处理的样本")
    print("- 自动清理: 测试完成后自动删除断点文件")
    print("- 错误处理: 单个样本错误不影响整体进度")

def check_checkpoint_status(model_name: str, output_dir: str = "single_vlm_results"):
    """
    检查断点状态
    """
    checkpoint_file = Path(output_dir) / f"{model_name}_checkpoint.json"
    
    if checkpoint_file.exists():
        import json
        with open(checkpoint_file, 'r', encoding='utf-8') as f:
            checkpoint_data = json.load(f)
        
        print(f"\n断点状态 - {model_name}:")
        print(f"  文件: {checkpoint_file}")
        print(f"  已处理样本: {checkpoint_data['total_processed']}")
        print(f"  保存时间: {checkpoint_data['timestamp']}")
        print(f"  可以使用 --resume 参数恢复")
        return True
    else:
        print(f"\n无断点文件 - {model_name}")
        return False

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='断点保存功能演示和管理')
    parser.add_argument('--demo', action='store_true', help='运行完整演示')
    parser.add_argument('--usage', action='store_true', help='显示使用示例')
    parser.add_argument('--check', type=str, help='检查指定模型的断点状态')
    parser.add_argument('--output_dir', type=str, default='single_vlm_results', help='输出目录')
    
    args = parser.parse_args()
    
    if args.demo:
        simulate_interrupted_test()
    elif args.usage:
        show_usage_examples()
    elif args.check:
        check_checkpoint_status(args.check, args.output_dir)
    else:
        print("断点保存功能管理工具")
        print("\n可用选项:")
        print("  --demo     运行完整演示")
        print("  --usage    显示使用示例")
        print("  --check MODEL  检查模型断点状态")
        print("\n示例:")
        print("  python checkpoint_example.py --demo")
        print("  python checkpoint_example.py --usage")
        print("  python checkpoint_example.py --check qwen")

if __name__ == "__main__":
    main()