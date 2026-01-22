#!/bin/bash
# Chain-of-Discussion 消融实验快速启动脚本

echo "🎯 Chain-of-Discussion 消融实验框架"
echo "=================================="

# # 使用平衡采样的示例
# python ablation_experiments/run_ablation_experiments.py --experiment majority_vote_baseline --samples_per_domain 800
# 每个domain选择20个样本，并在HH/HA/AH/AA间平衡分配

# 使用平衡采样的示例
python ablation_experiments/run_ablation_experiments.py --experiment no_evidence_expansion --samples_per_domain 600

exit 0

"""
# 检查是否有命令行参数（用于后台运行）
if [ $# -gt 0 ]; then
    echo "📋 后台运行模式: $@"
    echo ""

    case "$1" in
        --experiment)
            if [ -z "$2" ]; then
                echo "❌ 请指定实验名称"
                echo "用法: bash run_ablation.sh --experiment <experiment_name>"
                exit 1
            fi
            echo "🚀 运行实验: $2"
            python ablation_experiments/run_ablation_experiments.py --experiment "$2"
            ;;
        --all)
            echo "🚀 运行所有实验"
            python ablation_experiments/run_ablation_experiments.py --all
            ;;
        --list)
            echo "📋 可用实验列表:"
            python ablation_experiments/run_ablation_experiments.py --list_experiments
            ;;
        *)
            echo "❌ 未知参数: $1"
            echo "用法:"
            echo "  bash run_ablation.sh --experiment <name>  # 运行单个实验"
            echo "  bash run_ablation.sh --all                 # 运行所有实验"
            echo "  bash run_ablation.sh --list                # 列出实验"
            exit 1
            ;;
    esac
    exit 0
fi

# 检查Python环境
if ! command -v python &> /dev/null; then
    echo "❌ 未找到Python，请确保Python已安装"
    exit 1
fi

# 检查必要的依赖
echo "🔍 检查依赖..."
python -c "import torch, numpy, pandas, matplotlib" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  某些依赖可能缺失，但框架仍可运行基础功能"
fi

echo ""
echo "🚀 启动交互式实验运行器..."
echo ""

# 检查是否在后台运行
if [ -n "$TERM" ] && [ -t 0 ]; then
    echo "✅ 检测到交互式终端，开始运行..."
    echo ""
    # 运行交互式界面
    python /home/huiwei/fy/gzx/GenJudge/ablation_experiments/run_ablation_interactive.py
else
    echo "❌ 此脚本需要在交互式终端中运行，不能在后台使用nohup"
    echo ""
    echo "💡 正确的使用方式："
    echo "   # 交互式运行"
    echo "   bash run_ablation.sh"
    echo "   或"
    echo "   ./run_ablation.sh"
    echo ""
    echo "📋 命令行方式运行实验："
    echo "   # 列出所有实验"
    echo "   python ablation_experiments/run_ablation_experiments.py --list_experiments"
    echo ""
    echo "   # 运行单个实验"
    echo "   python ablation_experiments/run_ablation_experiments.py --experiment majority_vote_baseline"
    echo ""
    echo "   # 运行所有实验"
    echo "   python ablation_experiments/run_ablation_experiments.py --all"
    echo ""
    exit 1
fi

echo ""
echo "👋 感谢使用Chain-of-Discussion消融实验框架!"
"""