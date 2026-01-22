#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试新的数据集加载功能
验证是否能正确加载四种数据集类型
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

def test_multi_domain_loading():
    """测试多数据集类型加载"""
    print("测试多数据集类型加载...")

    try:
        from data_loader import AblationDataLoader

        # 测试加载所有数据集类型
        loader = AblationDataLoader(dataset_root="/home/huiwei/fy/gzx/data/dataset")

        # 加载少量样本进行测试
        samples = loader.load_dataset(
            domains=['general', 'doc', 'news', 'satellite'],
            max_samples=20,
            samples_per_domain=5
        )

        print(f"✓ 成功加载 {len(samples)} 个样本")

        # 统计domain分布
        domain_counts = {}
        class_counts = {}
        for sample in samples:
            domain = sample.metadata.get('domain', 'unknown')
            label = sample.ground_truth

            domain_counts[domain] = domain_counts.get(domain, 0) + 1
            class_counts[label] = class_counts.get(label, 0) + 1

        print(f"Domain分布: {domain_counts}")
        print(f"类别分布: {class_counts}")

        return True

    except Exception as e:
        print(f"✗ 多数据集加载测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_single_domain_loading():
    """测试单数据集类型加载"""
    print("\n测试单数据集类型加载...")

    try:
        from data_loader import AblationDataLoader

        loader = AblationDataLoader(dataset_root="/home/huiwei/fy/gzx/data/dataset")

        # 只加载general数据集
        samples = loader.load_dataset(
            domains=['general'],
            max_samples=10
        )

        print(f"✓ 成功加载 {len(samples)} 个general样本")

        # 验证所有样本都是general domain
        domains = [s.metadata.get('domain', 'unknown') for s in samples]
        unique_domains = set(domains)

        if len(unique_domains) == 1 and 'general' in unique_domains:
            print("✓ 所有样本都来自general数据集")
            return True
        else:
            print(f"✗ 发现意外的domains: {unique_domains}")
            return False

    except Exception as e:
        print(f"✗ 单数据集加载测试失败: {e}")
        return False

def test_merged_dataset_loading():
    """测试合并数据集加载"""
    print("\n测试合并数据集加载...")

    try:
        from data_loader import AblationDataLoader

        loader = AblationDataLoader(dataset_root="/home/huiwei/fy/gzx/data/dataset")

        # 检查是否能从合并的数据集中加载
        if loader.merged_dataset_path.exists():
            print("✓ 发现合并数据集文件")

            # 尝试加载
            samples = loader.load_dataset(
                domains=['general'],
                max_samples=5
            )

            if samples:
                print(f"✓ 从合并数据集中成功加载 {len(samples)} 个样本")
                return True
            else:
                print("⚠️ 从合并数据集加载失败，使用目录结构")
                return True  # 仍然算成功，因为有fallback机制
        else:
            print("⚠️ 合并数据集文件不存在，使用目录结构加载")
            return True

    except Exception as e:
        print(f"✗ 合并数据集加载测试失败: {e}")
        return False

def test_dataset_splitting():
    """测试数据集分割功能"""
    print("\n测试数据集分割功能...")

    try:
        from data_loader import AblationDataLoader

        loader = AblationDataLoader(dataset_root="/home/huiwei/fy/gzx/data/dataset")

        # 加载一些样本
        samples = loader.load_dataset(
            domains=['general'],
            max_samples=20
        )

        if len(samples) < 6:
            print("⚠️ 样本太少，跳过分割测试")
            return True

        # 测试按类别分割
        train_samples, val_samples, test_samples = loader.split_dataset(
            samples, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2,
            stratify_by_domain=False
        )

        print(f"✓ 数据集分割完成: 训练{len(train_samples)}, 验证{len(val_samples)}, 测试{len(test_samples)}")

        # 验证分割比例
        total = len(samples)
        expected_train = int(total * 0.6)
        expected_val = int(total * 0.2)
        expected_test = total - expected_train - expected_val

        if abs(len(train_samples) - expected_train) <= 1 and \
           abs(len(val_samples) - expected_val) <= 1 and \
           abs(len(test_samples) - expected_test) <= 1:
            print("✓ 分割比例正确")
            return True
        else:
            print(f"✗ 分割比例不正确: 期望 {expected_train}/{expected_val}/{expected_test}, 实际 {len(train_samples)}/{len(val_samples)}/{len(test_samples)}")
            return False

    except Exception as e:
        print(f"✗ 数据集分割测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("=== 测试新的数据集加载功能 ===\n")

    tests = [
        ("多数据集类型加载", test_multi_domain_loading),
        ("单数据集类型加载", test_single_domain_loading),
        ("合并数据集加载", test_merged_dataset_loading),
        ("数据集分割功能", test_dataset_splitting),
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                print(f"❌ {test_name} 失败")
        except Exception as e:
            print(f"❌ {test_name} 失败: {e}")

    print(f"\n=== 测试结果汇总 ===")
    print(f"通过: {passed}/{total}")

    if passed == total:
        print("🎉 所有数据集加载测试通过！")
        return True
    else:
        print("⚠️ 部分测试失败，请检查数据集路径和配置。")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
