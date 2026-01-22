#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单VLM模型检测测试脚本
用于在数据集上测试单个VLM模型检测AI生成图文对的性能
支持多种评测指标：准确率、精确率、召回率、F1分数、AUC、混淆矩阵等
"""

import os
import json
import argparse
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any
import random
import numpy as np
import sys
from tqdm import tqdm

# 评测指标相关
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve
)
# import matplotlib.pyplot as plt
# import seaborn as sns

# VLM模型导入
import VLM_call
from VLM_call import Qwen2_5_vl, InternVL3_5, Llava_1_5_7b_hf

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('single_vlm_test.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class SingleVLMTester:
    """单VLM模型测试器"""
    
    def __init__(self, model_name: str, dataset_path: str, output_dir: str = "results", checkpoint_interval: int = 10):
        """
        初始化测试器
        
        Args:
            model_name: 模型名称 ('qwen', 'llama', 'deepseek')
            dataset_path: 数据集JSON文件路径
            output_dir: 结果输出目录
            checkpoint_interval: 断点保存间隔（每处理多少个样本保存一次）
        """
        self.model_name = model_name
        self.dataset_path = dataset_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.checkpoint_interval = checkpoint_interval
        
        # 初始化模型
        self.model = self._init_model(model_name)
        
        # 结果存储
        self.results = []
        self.predictions = []
        self.true_labels = []
        self.confidence_scores = []
        
        # 断点保存相关
        self.checkpoint_file = self.output_dir / f"{self.model_name}_checkpoint.json"
        self.processed_uttids = set()  # 记录已处理的样本ID
        
        # 检测提示词
        self.detection_prompt = """
You are an AI detection expert. Analyze the given image-text pair and determine if it's AI-generated.

Please follow these steps:
1. Consider the image, text, and the consistency between image and text for AI generation artifacts
2. Make your final judgment

Output your analysis in JSON format with these fields:
{
    "final_judgment": "AI" or "Human",
    "confidence": 0.0-1.0,
    "reasoning": "brief explanation of your decision"
}

Image-Text pair to analyze:
Text: 
"""
    
    def _init_model(self, model_name: str):
        """初始化指定的VLM模型"""
        model_map = {
            'qwen': Qwen2_5_vl,
            # 'llama': Llama4,
            # 'deepseek': DeepseekJanusPro,
            'internvl': InternVL3_5,
            'llava': Llava_1_5_7b_hf
        }
        
        if model_name not in model_map:
            raise ValueError(f"Unsupported model: {model_name}. Choose from {list(model_map.keys())}")
        
        logger.info(f"Initializing {model_name} model...")
        return model_map[model_name]()
    
    def load_dataset(self, max_samples: int = None, domains: List[str] = None) -> List[Dict]:
        """加载数据集"""
        logger.info(f"Loading dataset from {self.dataset_path}")
        
        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        # 过滤域
        if domains:
            dataset = [item for item in dataset if item['domain'] in domains]
            logger.info(f"Filtered to domains: {domains}")
        
        # 限制样本数量
        if max_samples and len(dataset) > max_samples:
            dataset = random.sample(dataset, max_samples)
            logger.info(f"Sampled {max_samples} items from dataset")
        
        logger.info(f"Loaded {len(dataset)} samples")
        return dataset
    
    def _parse_model_response(self, response: str) -> Tuple[str, float]:
        """解析模型响应，提取判断结果和置信度"""
        try:
            # 尝试解析JSON
            if isinstance(response, str):
                # 查找JSON内容
                import re
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    response_data = json.loads(json_match.group())
                else:
                    response_data = json.loads(response)
            else:
                response_data = response
            
            # 提取判断结果
            final_judgment = response_data.get('final_judgment', '').upper()
            if 'AI' in final_judgment or 'GENERATED' in final_judgment:
                prediction = 'AI'
            elif 'HUMAN' in final_judgment or 'REAL' in final_judgment:
                prediction = 'Human'
            else:
                # 备用解析逻辑
                response_text = str(response).upper()
                if 'AI' in response_text or 'GENERATED' in response_text:
                    prediction = 'AI'
                else:
                    prediction = 'Human'
            
            # 提取置信度
            confidence = float(response_data.get('confidence', 0.5))
            
            return prediction, confidence
            
        except Exception as e:
            logger.warning(f"Failed to parse response: {e}. Response: {response[:200]}...")
            # 简单的文本分析作为备用
            response_text = str(response).upper()
            if 'AI' in response_text or 'GENERATED' in response_text:
                return 'AI', 0.5
            else:
                return 'Human', 0.5
    
    def test_single_sample(self, sample: Dict) -> Dict:
        """测试单个样本"""
        try:
            # 构建图像路径
            image_path = os.path.join('/home/huiwei/fy/gzx/data/dataset', sample['image'])
            
            if not os.path.exists(image_path):
                logger.warning(f"Image not found: {image_path}")
                return None
            
            # 准备提示词
            # prompt = self.detection_prompt.format(text=sample['caption'])
            prompt = self.detection_prompt + sample['caption']
            
            # 调用模型
            start_time = time.time()
            if self.model_name == "llama":
                response = self.model.call_api(prompt, sample['caption'], image_path)
            else:
                response = self.model.call(prompt, sample['caption'], image_path)
            inference_time = time.time() - start_time
            
            # print("response", response)
            if response is None:
                logger.warning(f"Model returned None for sample {sample['uttid']}")
                return None
            
            # 解析响应
            prediction, confidence = self._parse_model_response(response)
            
            # 确定真实标签 (pair_label: 1=AI生成, 0=人类创建)
            true_label = 'AI' if sample['pair_label'] == 1 else 'Human'
            
            result = {
                'uttid': sample['uttid'],
                'domain': sample['domain'],
                'true_label': true_label,
                'predicted_label': prediction,
                'confidence': confidence,
                'correct': prediction == true_label,
                'inference_time': inference_time
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error testing sample {sample.get('uttid', 'unknown')}: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def load_checkpoint(self) -> bool:
        """加载断点文件"""
        if self.checkpoint_file.exists():
            try:
                with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                    checkpoint_data = json.load(f)
                
                self.results = checkpoint_data.get('results', [])
                self.predictions = checkpoint_data.get('predictions', [])
                self.true_labels = checkpoint_data.get('true_labels', [])
                self.confidence_scores = checkpoint_data.get('confidence_scores', [])
                self.processed_uttids = set(checkpoint_data.get('processed_uttids', []))
                
                logger.info(f"Loaded checkpoint with {len(self.results)} processed samples")
                return True
            except Exception as e:
                logger.warning(f"Failed to load checkpoint: {e}")
                return False
        return False
    
    def save_checkpoint(self):
        """保存断点文件"""
        try:
            checkpoint_data = {
                'model_name': self.model_name,
                'results': self.results,
                'predictions': self.predictions,
                'true_labels': self.true_labels,
                'confidence_scores': self.confidence_scores,
                'processed_uttids': list(self.processed_uttids),
                'timestamp': datetime.now().isoformat(),
                'total_processed': len(self.results)
            }
            
            with open(self.checkpoint_file, 'w', encoding='utf-8') as f:
                json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)
            
            logger.debug(f"Checkpoint saved with {len(self.results)} samples")
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")
    
    def run_evaluation(self, dataset: List[Dict]) -> Dict:
        """运行完整评估（支持断点恢复）"""
        logger.info(f"Starting evaluation on {len(dataset)} samples with {self.model_name} model")
        
        # 尝试加载断点
        checkpoint_loaded = self.load_checkpoint()
        if checkpoint_loaded:
            logger.info(f"Resuming from checkpoint. Already processed: {len(self.processed_uttids)} samples")
        else:
            # 初始化结果存储
            self.results = []
            self.predictions = []
            self.true_labels = []
            self.confidence_scores = []
            self.processed_uttids = set()
        
        # 过滤已处理的样本
        remaining_dataset = [sample for sample in dataset if sample['uttid'] not in self.processed_uttids]
        logger.info(f"Remaining samples to process: {len(remaining_dataset)}")
        
        if not remaining_dataset:
            logger.info("All samples already processed")
            metrics = self._calculate_metrics()
            return metrics
        
        # 测试剩余样本
        try:
            for i, sample in enumerate(tqdm(remaining_dataset, desc=f"Testing with {self.model_name}")):
                try:
                    result = self.test_single_sample(sample)
                    if result:
                        self.results.append(result)
                        self.predictions.append(1 if result['predicted_label'] == 'AI' else 0)
                        self.true_labels.append(1 if result['true_label'] == 'AI' else 0)
                        self.confidence_scores.append(result['confidence'])
                        self.processed_uttids.add(sample['uttid'])
                    
                    # 定期保存断点
                    if (i + 1) % self.checkpoint_interval == 0:
                        self.save_checkpoint()
                        logger.info(f"Checkpoint saved after processing {len(self.results)} samples")
                
                except Exception as e:
                    logger.error(f"Error processing sample {sample.get('uttid', 'unknown')}: {e}")
                    # 保存当前进度
                    self.save_checkpoint()
                    continue
        
        except KeyboardInterrupt:
            logger.warning("Evaluation interrupted by user. Saving current progress...")
            self.save_checkpoint()
            raise
        except Exception as e:
            logger.error(f"Unexpected error during evaluation: {e}")
            self.save_checkpoint()
            raise
        
        # 最终保存
        self.save_checkpoint()
        logger.info(f"Completed evaluation. Processed {len(self.results)} samples")
        
        # 计算评测指标
        metrics = self._calculate_metrics()
        
        return metrics
    
    def _calculate_metrics(self) -> Dict:
        """计算各种评测指标"""
        if not self.predictions or not self.true_labels:
            logger.error("No valid predictions to calculate metrics")
            return {}
        
        y_true = np.array(self.true_labels)
        y_pred = np.array(self.predictions)
        y_scores = np.array(self.confidence_scores)
        
        # 基础指标
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='binary')
        recall = recall_score(y_true, y_pred, average='binary')
        f1 = f1_score(y_true, y_pred, average='binary')
        
        # AUC指标
        try:
            # 对于AI检测，正类是AI生成(1)，负类是人类创建(0)
            auc_score = roc_auc_score(y_true, y_scores)
        except ValueError:
            auc_score = 0.0
            logger.warning("Cannot calculate AUC - only one class present")
        
        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        
        # 特异性 (Specificity)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        # 平衡准确率 (Balanced Accuracy)
        balanced_accuracy = (recall + specificity) / 2
        
        # 按域统计
        domain_stats = self._calculate_domain_metrics()
        
        metrics = {
            'model_name': self.model_name,
            'total_samples': len(self.results),
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc_score': auc_score,
            'specificity': specificity,
            'balanced_accuracy': balanced_accuracy,
            'confusion_matrix': {
                'true_negative': int(tn),
                'false_positive': int(fp),
                'false_negative': int(fn),
                'true_positive': int(tp)
            },
            'domain_statistics': domain_stats,
            'average_inference_time': np.mean([r['inference_time'] for r in self.results]),
            'timestamp': datetime.now().isoformat()
        }
        
        return metrics
    
    def _calculate_domain_metrics(self) -> Dict:
        """按域计算指标"""
        domain_stats = {}
        
        # 按域分组
        domain_results = {}
        for result in self.results:
            domain = result['domain']
            if domain not in domain_results:
                domain_results[domain] = []
            domain_results[domain].append(result)
        
        # 计算每个域的指标
        for domain, results in domain_results.items():
            y_true = [1 if r['true_label'] == 'AI' else 0 for r in results]
            y_pred = [1 if r['predicted_label'] == 'AI' else 0 for r in results]
            
            if len(set(y_true)) > 1:  # 确保有两个类别
                domain_stats[domain] = {
                    'samples': len(results),
                    'accuracy': accuracy_score(y_true, y_pred),
                    'precision': precision_score(y_true, y_pred, average='binary', zero_division=0),
                    'recall': recall_score(y_true, y_pred, average='binary', zero_division=0),
                    'f1_score': f1_score(y_true, y_pred, average='binary', zero_division=0)
                }
            else:
                domain_stats[domain] = {
                    'samples': len(results),
                    'accuracy': accuracy_score(y_true, y_pred),
                    'precision': 0.0,
                    'recall': 0.0,
                    'f1_score': 0.0
                }
        
        return domain_stats
    
    def save_results(self, metrics: Dict):
        """保存结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        try:
            # 保存详细结果
            results_file = self.output_dir / f"{self.model_name}_detailed_results_{timestamp}.json"
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'metrics': metrics,
                    'detailed_results': self.results
                }, f, indent=2, ensure_ascii=False)
            
            # 保存指标摘要
            summary_file = self.output_dir / f"{self.model_name}_metrics_summary_{timestamp}.json"
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
            
            # 清理断点文件（评估完成后）
            if self.checkpoint_file.exists():
                try:
                    self.checkpoint_file.unlink()
                    logger.info("Checkpoint file cleaned up")
                except Exception as e:
                    logger.warning(f"Failed to clean up checkpoint file: {e}")
            
            logger.info(f"Results saved to {results_file}")
            logger.info(f"Metrics summary saved to {summary_file}")
            
            return results_file, summary_file
        
        except Exception as e:
            logger.error(f"Failed to save results: {e}")
            # 至少保存断点文件
            self.save_checkpoint()
            raise
    
    def generate_visualizations(self, metrics: Dict):
        """生成可视化图表"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 1. 混淆矩阵
        plt.figure(figsize=(8, 6))
        cm_data = metrics['confusion_matrix']
        cm_matrix = np.array([
            [cm_data['true_negative'], cm_data['false_positive']],
            [cm_data['false_negative'], cm_data['true_positive']]
        ])
        
        sns.heatmap(cm_matrix, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Predicted Human', 'Predicted AI'],
                   yticklabels=['Actual Human', 'Actual AI'])
        plt.title(f'{self.model_name} Model - Confusion Matrix')
        plt.tight_layout()
        plt.savefig(self.output_dir / f"{self.model_name}_confusion_matrix_{timestamp}.png", dpi=300)
        plt.close()
        
        # 2. 指标对比图
        plt.figure(figsize=(10, 6))
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC', 'Balanced Accuracy']
        metric_values = [
            metrics['accuracy'], metrics['precision'], metrics['recall'],
            metrics['f1_score'], metrics['auc_score'], metrics['balanced_accuracy']
        ]
        
        bars = plt.bar(metric_names, metric_values, color=['skyblue', 'lightgreen', 'lightcoral', 'gold', 'plum', 'orange'])
        plt.ylim(0, 1)
        plt.title(f'{self.model_name} Model - Performance Metrics')
        plt.ylabel('Score')
        plt.xticks(rotation=45)
        
        # 在柱子上添加数值
        for bar, value in zip(bars, metric_values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f"{self.model_name}_metrics_comparison_{timestamp}.png", dpi=300)
        plt.close()
        
        # 3. 按域性能对比
        if metrics['domain_statistics']:
            domains = list(metrics['domain_statistics'].keys())
            domain_accuracies = [metrics['domain_statistics'][d]['accuracy'] for d in domains]
            
            plt.figure(figsize=(12, 6))
            bars = plt.bar(domains, domain_accuracies, color='lightblue')
            plt.title(f'{self.model_name} Model - Accuracy by Domain')
            plt.ylabel('Accuracy')
            plt.xlabel('Domain')
            plt.xticks(rotation=45)
            plt.ylim(0, 1)
            
            # 添加数值标签
            for bar, acc in zip(bars, domain_accuracies):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{acc:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(self.output_dir / f"{self.model_name}_domain_accuracy_{timestamp}.png", dpi=300)
            plt.close()
        
        logger.info(f"Visualizations saved to {self.output_dir}")
    
    def print_summary(self, metrics: Dict):
        """打印结果摘要"""
        print(f"\n{'='*60}")
        print(f"  {self.model_name.upper()} MODEL EVALUATION SUMMARY")
        print(f"{'='*60}")
        print(f"Total Samples: {metrics['total_samples']}")
        print(f"Average Inference Time: {metrics['average_inference_time']:.3f}s")
        print(f"\nPerformance Metrics:")
        print(f"  Accuracy:          {metrics['accuracy']:.4f}")
        print(f"  Precision:         {metrics['precision']:.4f}")
        print(f"  Recall:            {metrics['recall']:.4f}")
        print(f"  F1-Score:          {metrics['f1_score']:.4f}")
        print(f"  AUC Score:         {metrics['auc_score']:.4f}")
        print(f"  Specificity:       {metrics['specificity']:.4f}")
        print(f"  Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
        
        print(f"\nConfusion Matrix:")
        cm = metrics['confusion_matrix']
        print(f"  True Negative:  {cm['true_negative']}")
        print(f"  False Positive: {cm['false_positive']}")
        print(f"  False Negative: {cm['false_negative']}")
        print(f"  True Positive:  {cm['true_positive']}")
        
        if metrics['domain_statistics']:
            print(f"\nDomain-wise Performance:")
            for domain, stats in metrics['domain_statistics'].items():
                print(f"  {domain}: Acc={stats['accuracy']:.3f}, F1={stats['f1_score']:.3f} ({stats['samples']} samples)")
        
        print(f"\n{'='*60}")

def main():
    parser = argparse.ArgumentParser(description='Single VLM Model Testing')
    parser.add_argument('--model', type=str, required=True, 
                       choices=['qwen', 'llava', 'deepseek', 'internvl'],
                       help='VLM model to test')
    parser.add_argument('--dataset', type=str, 
                       default='/home/huiwei/fy/gzx/data/dataset/merged_dataset.json',
                       help='Path to dataset JSON file')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum number of samples to test')
    parser.add_argument('--domains', type=str, nargs='+', default=None,
                       help='Specific domains to test (e.g., doc news general)')
    parser.add_argument('--output_dir', type=str, default='single_vlm_results',
                       help='Output directory for results')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--checkpoint_interval', type=int, default=10,
                       help='Save checkpoint every N samples (default: 10)')
    parser.add_argument('--resume', action='store_true',
                       help='Resume from checkpoint if available')
    
    args = parser.parse_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # 创建测试器
    tester = SingleVLMTester(
        model_name=args.model,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        checkpoint_interval=args.checkpoint_interval
    )
    
    # 加载数据集
    dataset = tester.load_dataset(max_samples=args.max_samples, domains=args.domains)
    
    if not dataset:
        logger.error("No samples loaded from dataset")
        return
    
    # 运行评估
    try:
        metrics = tester.run_evaluation(dataset)
        
        if not metrics:
            logger.error("Evaluation failed")
            return
        
        # 保存结果
        tester.save_results(metrics)
        
        # 生成可视化
        # tester.generate_visualizations(metrics)
        
        # 打印摘要
        tester.print_summary(metrics)
        
    except KeyboardInterrupt:
        logger.warning("\nEvaluation interrupted by user.")
        logger.info("Progress has been saved. You can resume with --resume flag.")
        print(f"\nTo resume evaluation, run:")
        print(f"python {' '.join(sys.argv)} --resume")
        
    except Exception as e:
        logger.error(f"Evaluation failed with error: {e}")
        logger.info("Progress has been saved. You can resume with --resume flag.")
        print(f"\nTo resume evaluation, run:")
        print(f"python {' '.join(sys.argv)} --resume")
        raise

if __name__ == "__main__":
    main()