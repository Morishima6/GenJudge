#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试Chain-of-Discussion检测器
简单的功能验证脚本
"""

import os
import sys
import json
from pathlib import Path

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from chain_of_discussion_detector import ChainOfDiscussionDetector

def test_single_sample():
    """测试单个样本"""
    print("=== 测试单个样本 ===")
    
    # 初始化检测器
    evidence_db_path = "/home/huiwei/fy/gzx/GenJudge/evidence_database.json"
    detector = ChainOfDiscussionDetector(evidence_db_path)
    
    # 测试数据
    test_image = "/home/huiwei/fy/gzx/data/dataset/doc/image/fake/doc_AA_00000.jpg"
    test_text = "Table 1. Comparisons of the use of different modalities and pre-training techniques with existing SOTA methods in DLA task., Figure 2. Some special layout categories of D4LA dataset."
    
    # 检查图像是否存在
    if not os.path.exists(test_image):
        print(f"测试图像不存在: {test_image}")
        # 尝试查找其他可用的图像
        doc_image_dir = "/home/huiwei/fy/gzx/data/dataset/doc/image/fake"
        if os.path.exists(doc_image_dir):
            image_files = list(Path(doc_image_dir).glob("*.jpg"))[:5]
            if image_files:
                test_image = str(image_files[0])
                print(f"使用替代图像: {test_image}")
            else:
                print("未找到可用的测试图像")
                return
        else:
            print("图像目录不存在")
            return
    
    try:
        print(f"\n开始检测...")
        print(f"图像: {test_image}")
        print(f"文本: {test_text[:100]}...")
        
        # 运行检测
        result = detector.detect(test_image, test_text)
        
        # 输出结果
        print(f"\n=== 检测结果 ===")
        print(f"详细分类: {result.final_detailed_label}")
        print(f"是否生成: {result.final_is_generated}")
        print(f"置信度: {result.final_confidence:.3f}")
        print(f"共识分数: {result.consensus_score:.3f}")
        print(f"证据摘要: {result.evidence_summary}")
        
        # 保存详细结果
        output_file = "/home/huiwei/fy/gzx/GenJudge/test_result.json"
        detailed_result = {
            "test_image": test_image,
            "test_text": test_text,
            "final_detailed_label": result.final_detailed_label,
            "final_is_generated": result.final_is_generated,
            "final_confidence": result.final_confidence,
            "consensus_score": result.consensus_score,
            "evidence_summary": result.evidence_summary,
            "discussion_log": result.discussion_log
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(detailed_result, f, ensure_ascii=False, indent=2)
        
        print(f"\n详细结果已保存到: {output_file}")
        
    except Exception as e:
        print(f"检测过程中出错: {e}")
        import traceback
        traceback.print_exc()

def test_model_availability():
    """测试模型可用性"""
    print("=== 测试模型可用性 ===")
    
    from VLM_call import Qwen2_5_vl, Llama4
    
    # 创建一个简单的测试图像（如果不存在的话）
    test_image = "/home/huiwei/fy/gzx/data/test.jpg"
    if not os.path.exists(test_image):
        print(f"测试图像不存在: {test_image}")
        # 尝试查找任何可用的图像
        possible_dirs = [
            "/home/huiwei/fy/gzx/data/dataset/doc/image/fake",
            "/home/huiwei/fy/gzx/data/dataset/general/image/fake",
            "/home/huiwei/fy/gzx/data/dataset/news/image/fake"
        ]
        
        for dir_path in possible_dirs:
            if os.path.exists(dir_path):
                image_files = list(Path(dir_path).glob("*.jpg"))[:1]
                if image_files:
                    test_image = str(image_files[0])
                    print(f"使用测试图像: {test_image}")
                    break
        
        if not os.path.exists(test_image):
            print("未找到可用的测试图像，跳过模型测试")
            return
    
    test_text = "This is a test caption."
    simple_prompt = "Please analyze this image and text pair. Is it AI-generated?"
    
    # 测试Qwen模型
    print("\n测试Qwen2.5-VL模型...")
    try:
        qwen_model = Qwen2_5_vl()
        qwen_response = qwen_model.call(simple_prompt, test_text, test_image)
        print(f"Qwen响应: {qwen_response[:200] if qwen_response else 'None'}...")
    except Exception as e:
        print(f"Qwen模型测试失败: {e}")
    
    # 测试Llama模型
    print("\n测试Llama-4模型...")
    try:
        llama_model = Llama4()
        llama_response = llama_model.call(simple_prompt, test_text, test_image)
        print(f"Llama响应: {llama_response[:200] if llama_response else 'None'}...")
    except Exception as e:
        print(f"Llama模型测试失败: {e}")

def test_evidence_database():
    """测试证据数据库加载"""
    print("=== 测试证据数据库 ===")
    
    evidence_db_path = "/home/huiwei/fy/gzx/GenJudge/evidence_database.json"
    
    if not os.path.exists(evidence_db_path):
        print(f"证据数据库不存在: {evidence_db_path}")
        return
    
    try:
        with open(evidence_db_path, 'r', encoding='utf-8') as f:
            evidence_db = json.load(f)
        
        print(f"证据数据库加载成功")
        print(f"总证据条目数: {len(evidence_db)}")
        
        # 统计证据类型
        evidence_types = {}
        for evidence in evidence_db[:1000]:  # 只统计前1000条
            evidence_type = evidence.get('evidence_type', 'unknown')
            evidence_types[evidence_type] = evidence_types.get(evidence_type, 0) + 1
        
        print("\n证据类型分布（前1000条）:")
        for evidence_type, count in sorted(evidence_types.items()):
            print(f"  {evidence_type}: {count}")
            
    except Exception as e:
        print(f"证据数据库加载失败: {e}")

def main():
    """主函数"""
    print("Chain-of-Discussion检测器测试")
    print("=" * 50)
    
    # 测试证据数据库
    test_evidence_database()
    print()
    
    # 测试模型可用性
    test_model_availability()
    print()
    
    # 测试单个样本（这个可能需要较长时间）
    user_input = input("是否运行完整的检测测试？这可能需要几分钟时间。(y/n): ")
    if user_input.lower() in ['y', 'yes']:
        test_single_sample()
    else:
        print("跳过完整检测测试")
    
    print("\n测试完成！")

if __name__ == "__main__":
    main()