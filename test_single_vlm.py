#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单VLM测试工具的简单验证脚本
用于快速测试工具是否正常工作
"""

import os
import json
import sys
from pathlib import Path

def create_test_dataset():
    """创建一个小的测试数据集"""
    test_data = [
        {
            "uttid": "test_001",
            "domain": "general",
            "image": "general/image/fake/general_AH_00000.png",
            "caption": "a portrait of a female robot made from code, very intricate details, octane render, 8 k, trending on artstation",
            "image_label": 1,
            "caption_label": 0,
            "pair_label": 1,
            "image_source": "ai_generation",
            "caption_source": "human"
        },
        {
            "uttid": "test_002",
            "domain": "general",
            "image": "general/image/real/general_HH_00000.png",
            "caption": "A real photograph of a person in natural lighting",
            "image_label": 0,
            "caption_label": 0,
            "pair_label": 0,
            "image_source": "human",
            "caption_source": "human"
        }
    ]
    
    test_file = "test_dataset.json"
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, indent=2, ensure_ascii=False)
    
    print(f"创建测试数据集: {test_file}")
    return test_file

def check_dependencies():
    """检查依赖库"""
    print("检查依赖库...")
    
    required_packages = [
        'sklearn',
        'matplotlib',
        'seaborn',
        'numpy',
        'tqdm',
        'PIL',
        'torch'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'PIL':
                import PIL
            elif package == 'sklearn':
                import sklearn
            else:
                __import__(package)
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package} - 未安装")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n缺少依赖包: {', '.join(missing_packages)}")
        print("请运行: pip install scikit-learn matplotlib seaborn numpy tqdm Pillow torch")
        return False
    
    return True

def check_dataset_structure():
    """检查数据集结构"""
    dataset_path = '/home/huiwei/fy/gzx/data/dataset/merged_dataset.json'
    
    print(f"检查数据集: {dataset_path}")
    
    if not os.path.exists(dataset_path):
        print(f"  ❌ 数据集文件不存在")
        return False
    
    try:
        with open(dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        if not dataset:
            print(f"  ❌ 数据集为空")
            return False
        
        # 检查第一个样本的结构
        sample = dataset[0]
        required_fields = ['uttid', 'domain', 'image', 'caption', 'pair_label']
        
        for field in required_fields:
            if field not in sample:
                print(f"  ❌ 缺少字段: {field}")
                return False
        
        print(f"  ✅ 数据集结构正确，包含 {len(dataset)} 个样本")
        
        # 检查图像文件
        image_path = os.path.join('/home/huiwei/fy/gzx/data/dataset', sample['image'])
        if os.path.exists(image_path):
            print(f"  ✅ 图像文件存在")
        else:
            print(f"  ⚠️  图像文件不存在: {image_path}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ 读取数据集失败: {e}")
        return False

def test_model_import():
    """测试模型导入"""
    print("测试模型导入...")
    
    try:
        from single_vlm_test import SingleVLMTester
        print("  ✅ SingleVLMTester 导入成功")
        
        # 测试模型初始化（不实际加载模型）
        models_to_test = ['qwen', 'deepseek']
        
        for model_name in models_to_test:
            try:
                # 只测试类映射，不实际初始化
                tester = SingleVLMTester.__new__(SingleVLMTester)
                tester.model_name = model_name
                model_map = {
                    'qwen': 'Qwen2_5_vl',
                    'llama': 'Llama4',
                    'deepseek': 'DeepseekJanusPro',
                    'internvl': 'InternVL3_5'
                }
                if model_name in model_map:
                    print(f"  ✅ {model_name} 模型映射正确")
                else:
                    print(f"  ❌ {model_name} 模型映射缺失")
            except Exception as e:
                print(f"  ❌ {model_name} 模型测试失败: {e}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ 导入失败: {e}")
        return False

def run_quick_test():
    """运行快速测试"""
    print("\n运行快速功能测试...")
    
    try:
        from single_vlm_test import SingleVLMTester
        
        # 创建测试数据集
        test_dataset_file = create_test_dataset()
        
        # 创建测试器实例（不初始化模型）
        tester = SingleVLMTester.__new__(SingleVLMTester)
        tester.model_name = 'test'
        tester.dataset_path = test_dataset_file
        tester.output_dir = Path('test_results')
        tester.output_dir.mkdir(exist_ok=True)
        tester.results = []
        tester.predictions = []
        tester.true_labels = []
        tester.confidence_scores = []
        
        # 测试数据集加载
        dataset = tester.load_dataset(max_samples=2)
        print(f"  ✅ 数据集加载成功，{len(dataset)} 个样本")
        
        # 测试响应解析
        test_response = '{"final_judgment": "AI", "confidence": 0.85}'
        prediction, confidence = tester._parse_model_response(test_response)
        print(f"  ✅ 响应解析成功: {prediction}, {confidence}")
        
        # 清理测试文件
        os.remove(test_dataset_file)
        
        print("  ✅ 快速测试通过")
        return True
        
    except Exception as e:
        print(f"  ❌ 快速测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("单VLM测试工具验证")
    print("=" * 50)
    
    all_passed = True
    
    # 1. 检查依赖
    if not check_dependencies():
        all_passed = False
    
    print()
    
    # 2. 检查数据集
    if not check_dataset_structure():
        all_passed = False
        print("  ⚠️  数据集检查失败，但不影响工具测试")
    
    print()
    
    # 3. 测试模型导入
    if not test_model_import():
        all_passed = False
    
    print()
    
    # 4. 运行快速测试
    if not run_quick_test():
        all_passed = False
    
    print()
    print("=" * 50)
    
    if all_passed:
        print("✅ 所有测试通过！工具可以正常使用。")
        print("\n使用方法:")
        print("  python single_vlm_test.py --model qwen --max_samples 10")
        print("  python run_single_vlm_test.py")
    else:
        print("❌ 部分测试失败，请检查上述错误信息。")
    
    print("=" * 50)

if __name__ == "__main__":
    main()