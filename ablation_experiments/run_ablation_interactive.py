#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
交互式消融实验运行器
提供友好的命令行界面来运行单个或多个消融实验
"""

import sys
import os
import json
from pathlib import Path

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from run_ablation_experiments import run_single_ablation_experiment, run_ablation_pipeline, create_default_config


def show_menu():
    """显示主菜单"""
    print("\n🎯 Chain-of-Discussion 消融实验框架")
    print("=" * 50)
    print("1. 列出所有可用实验")
    print("2. 运行单个实验")
    print("3. 运行所有实验")
    print("4. 查看实验结果")
    print("5. 清理结果文件")
    print("0. 退出")
    print("=" * 50)


def list_experiments():
    """列出所有可用实验"""
    from run_ablation_experiments import AblationExperimentRunner

    config = create_default_config()
    runner = AblationExperimentRunner(data_config=config)

    print("\n📋 可用的消融实验:")
    print("-" * 50)

    experiments = list(runner.experiments_config.keys())
    for i, exp in enumerate(experiments, 1):
        print(f"{i:2d}. {exp}")

    print(f"\n总计: {len(experiments)} 个实验")
    return experiments


def run_single_experiment_interactive():
    """交互式运行单个实验"""
    experiments = list_experiments()

    while True:
        try:
            choice = input("\n请输入实验编号(1-14)或名称 (或 'back' 返回): ").strip()

            if choice.lower() == 'back':
                return

            # 处理数字输入
            if choice.isdigit():
                exp_index = int(choice) - 1  # 转换为0-based索引
                if 0 <= exp_index < len(experiments):
                    choice = experiments[exp_index]
            else:
                    print(f"❌ 无效的实验编号: {choice}")
                    print(f"请输入1-{len(experiments)}之间的数字")
                    continue
            elif choice not in experiments:
                print(f"❌ 无效的实验名称: {choice}")
                print("请从上面的列表中选择或输入对应的编号")
                continue

            # 确认运行
            confirm = input(f"\n确定运行实验 '{choice}' 吗? (y/n): ").strip().lower()
            if confirm != 'y':
                continue

            print(f"\n🚀 开始运行实验: {choice}")
            print("=" * 50)

    # 运行实验
            config = create_default_config()
            experiment_result, evaluation_results = run_single_ablation_experiment(choice, config)

            if experiment_result is None:
                print(f"❌ 实验 '{choice}' 运行失败")
                return

            # 显示结果
            print(f"\n✅ 实验完成!")
            print(f"状态: {experiment_result.get('status', 'unknown')}")
            print(".2f")
            print(f"样本数: {experiment_result.get('num_samples', 0)}")

            if experiment_result.get('status') == 'failed':
                print(f"错误: {experiment_result.get('error', '未知错误')}")
            else:
                print("\n评估指标:")
                if evaluation_results and choice in evaluation_results:
                    exp_eval = evaluation_results[choice]
                    print(".4f")
                    print(".4f")
                    print(".4f")
                    if 'ece' in exp_eval:
                        print(".4f")
            input("\n按Enter键继续...")

        except KeyboardInterrupt:
            print("\n\n用户中断")
            return
        except Exception as e:
            print(f"\n❌ 运行出错: {e}")
            input("按Enter键继续...")


def run_all_experiments_interactive():
    """交互式运行所有实验"""
    confirm = input("\n⚠️  运行所有实验将需要很长时间，确定要继续吗? (y/n): ").strip().lower()

    if confirm != 'y':
        return

    print("\n🚀 开始运行所有消融实验")
    print("=" * 50)
    print("这可能需要几分钟到几小时，取决于数据集大小和模型数量...")
    print("您可以随时按 Ctrl+C 中断")
    print("=" * 50)

    try:
        config = create_default_config()
        experiment_results, evaluation_results = run_ablation_pipeline(config)

        print("\n✅ 所有实验完成!")
        print("\n=== 实验执行汇总 ===")
        for exp_name, result in experiment_results.items():
            status = result.get('status', 'unknown')
            time_taken = result.get('total_time', 0)
            num_samples = result.get('num_samples', 0)
            status_icon = "✅" if status == 'success' else "❌"
            print(".2f")

    except KeyboardInterrupt:
        print("\n\n⚠️  实验被用户中断")
    except Exception as e:
        print(f"\n❌ 运行出错: {e}")

    input("\n按Enter键继续...")


def view_results():
    """查看实验结果"""
    results_dir = Path("ablation_experiments/results")

    if not results_dir.exists():
        print("\n❌ 结果目录不存在，请先运行实验")
        input("按Enter键继续...")
        return

    # 检查实验汇总文件
    summary_file = results_dir / "experiment_summary.json"
    if summary_file.exists():
        print("\n📊 实验汇总:")
        print("-" * 50)

        with open(summary_file, 'r') as f:
            summary = json.load(f)

        total = summary['total_experiments']
        successful = summary['successful_experiments']
        failed = summary['failed_experiments']

        print(f"总实验数: {total}")
        print(f"成功: {successful}")
        print(f"失败: {failed}")

        print("\n详细结果:")
        for exp_name, exp_data in summary['experiments'].items():
            status = exp_data['status']
            time_taken = exp_data.get('total_time', 0)
            num_samples = exp_data.get('num_samples', 0)

            status_icon = "✅" if status == 'success' else "❌"
            print(".2f")

    # 检查评估结果
    eval_file = results_dir / "evaluation_results.json"
    if eval_file.exists():
        print("\n📈 评估结果已生成")
        print(f"📁 查看详细结果: {eval_file}")

    # 列出所有结果文件
    json_files = list(results_dir.glob("*.json"))
    if json_files:
        print("\n📁 结果文件:")
        for f in json_files:
            size = f.stat().st_size / 1024  # KB
            print(".1f")
    input("\n按Enter键继续...")


def cleanup_results():
    """清理结果文件"""
    results_dir = Path("ablation_experiments/results")

    if not results_dir.exists():
        print("\n❌ 结果目录不存在，无需清理")
        input("按Enter键继续...")
        return

    # 统计文件
    json_files = list(results_dir.glob("*.json"))
    png_files = list(results_dir.glob("*.png"))
    md_files = list(results_dir.glob("*.md"))

    total_files = len(json_files) + len(png_files) + len(md_files)

    if total_files == 0:
        print("\n📁 结果目录为空，无需清理")
        input("按Enter键继续...")
        return

    print("\n🗑️  发现以下文件:")
    print(f"JSON文件: {len(json_files)} 个")
    print(f"图片文件: {len(png_files)} 个")
    print(f"文档文件: {len(md_files)} 个")

    confirm = input(f"\n确定要删除所有 {total_files} 个结果文件吗? (y/n): ").strip().lower()

    if confirm == 'y':
        import shutil
        shutil.rmtree(results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)
        print("✅ 结果文件已清理")
    else:
        print("❌ 取消清理")

    input("按Enter键继续...")


def main():
    """主函数"""
    # 检查是否在TTY环境中运行（交互式终端）
    import sys
    if not sys.stdin.isatty():
        print("❌ 错误：此脚本需要交互式终端运行")
        print("💡 请直接运行脚本或使用命令行参数：")
        print("   python run_ablation_interactive.py")
        print("")
        print("📋 或者使用命令行方式运行实验：")
        print("   python run_ablation_experiments.py --experiment <experiment_name>")
        print("   python run_ablation_experiments.py --list_experiments")
        print("   python run_ablation_experiments.py --all")
        sys.exit(1)

    print("🎯 Chain-of-Discussion 消融实验框架")
    print("=" * 50)
    print("📖 使用此工具来运行和管理消融实验")
    print("⚠️  确保数据集路径正确配置")

    while True:
        try:
        show_menu()
            choice = input("请选择操作 (0-5): ").strip()

        if choice == '0':
                print("\n👋 再见!")
            break
        elif choice == '1':
                list_experiments()
        elif choice == '2':
            run_single_experiment_interactive()
        elif choice == '3':
                run_all_experiments_interactive()
        elif choice == '4':
                view_results()
        elif choice == '5':
                cleanup_results()
            else:
                print("❌ 无效选择，请重新输入")

        except KeyboardInterrupt:
            print("\n\n👋 用户中断，再见!")
            break
        except Exception as e:
            print(f"\n❌ 发生错误: {e}")
            import traceback
            traceback.print_exc()
            input("按Enter键继续...")


if __name__ == "__main__":
    main()