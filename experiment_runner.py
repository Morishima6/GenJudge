#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验测试脚本
在数据集上批量测试Chain-of-Discussion检测器的性能
"""

import os
import json
import time
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
from datetime import datetime
import argparse
from tqdm import tqdm
import logging
import signal
import sys
import shutil
from chain_of_discussion_detector import ChainOfDiscussionDetector, DiscussionResult

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('experiment.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ExperimentRunner:
    """实验运行器"""
    
    def __init__(self, dataset_dir: str, evidence_db_path: str, output_dir: str):
        """初始化实验运行器"""
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 初始化检测器
        self.detector = ChainOfDiscussionDetector(evidence_db_path)
        
        # 标签映射
        self.label_mapping = {
            'HH': (0, 0),  # (image_label, caption_label) - 0表示人类，1表示AI
            'AH': (1, 0),
            'HA': (0, 1),
            'AA': (1, 1)
        }
        
        # 反向映射
        self.reverse_label_mapping = {v: k for k, v in self.label_mapping.items()}
        
        # 状态管理
        self.current_results_file = None
        self.current_progress_file = None
        self.current_backup_dir = None
        
        # 设置信号处理器
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """信号处理器，确保程序中断时保存数据"""
        logger.warning(f"接收到信号 {signum}，正在保存当前进度...")
        if hasattr(self, '_current_results') and hasattr(self, '_current_stats'):
            self._emergency_save()
        logger.info("数据已保存，程序退出")
        sys.exit(0)
    
    def _emergency_save(self):
        """紧急保存当前数据"""
        try:
            if self.current_results_file and hasattr(self, '_current_results'):
                emergency_file = self.current_results_file.with_suffix('.emergency.json')
                emergency_data = {
                    'experiment_info': getattr(self, '_current_experiment_info', {}),
                    'statistics': getattr(self, '_current_stats', {}),
                    'results': getattr(self, '_current_results', [])
                }
                with open(emergency_file, 'w', encoding='utf-8') as f:
                    json.dump(emergency_data, f, ensure_ascii=False, indent=2)
                logger.info(f"紧急保存完成: {emergency_file}")
        except Exception as e:
            logger.error(f"紧急保存失败: {e}")
    
    def load_dataset(self, json_file: str, max_samples: int = None) -> List[Dict]:
        """加载数据集"""
        logger.info(f"加载数据集: {json_file}")
        
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if max_samples:
            data = random.sample(data, min(max_samples, len(data)))
        
        logger.info(f"加载了 {len(data)} 个样本")
        return data
    
    def load_all_domains_dataset(self, dataset_dir: str, domains: List[str], 
                                samples_per_domain: int) -> Tuple[List[Dict], Dict[str, str]]:
        """加载所有domain的数据集，每个domain平均选择指定样本数"""
        logger.info(f"加载所有domain数据集: {domains}，每个domain选择 {samples_per_domain} 个样本")
        
        all_selected_data = []
        domain_base_dirs = {}

        json_file = os.path.join(f"../data/dataset/merged_dataset.json")
        with open(json_file, 'r', encoding='utf-8') as f:
            all_data = json.load(f)
        
        for domain in domains:
            # 注意：JSON文件中的image路径已经包含了domain前缀，所以base_image_dir应该是dataset_dir
            base_image_dir = dataset_dir

            # domain数据来自所有all_data中"domain"==domain的样本
            domain_data = [sample for sample in all_data if sample.get('domain') == domain]
            
            if len(domain_data) == 0:
                logger.warning(f"Domain {domain} 的数据文件不存在!")
                continue
            
            # 随机选择指定数量的样本
            if len(domain_data) > samples_per_domain:
                selected_samples = random.sample(domain_data, samples_per_domain)
            else:
                selected_samples = domain_data
                logger.warning(f"Domain {domain} 只有 {len(domain_data)} 个样本，少于请求的 {samples_per_domain} 个")
            
            # 为每个样本添加domain信息
            for sample in selected_samples:
                sample['domain'] = domain
                sample['base_image_dir'] = base_image_dir
            
            all_selected_data.extend(selected_samples)
            domain_base_dirs[domain] = base_image_dir
            
            logger.info(f"Domain {domain}: 加载了 {len(selected_samples)} 个样本")
        
        # 打乱所有数据
        random.shuffle(all_selected_data)
        
        logger.info(f"总共加载了 {len(all_selected_data)} 个样本，来自 {len(domain_base_dirs)} 个domain")
        return all_selected_data, domain_base_dirs
    
    def _create_progress_file(self, results_file: Path, target_model_name: str='llava') -> Path:
        """创建进度文件"""
        progress_file = results_file.with_suffix('.progress.json')
        return progress_file
    
    def _save_progress(self, progress_file: Path, current_index: int, total_samples: int, 
                      processed_uttids: List[str], target_model_name: str='llava'):
        """保存进度状态"""
        progress_data = {
            'current_index': current_index,
            'total_samples': total_samples,
            'processed_uttids': processed_uttids,
            'timestamp': datetime.now().isoformat()
        }
        with open(progress_file, 'w', encoding='utf-8') as f:
            json.dump(progress_data, f, ensure_ascii=False, indent=2)
    
    def _load_progress(self, progress_file: Path) -> Optional[Dict]:
        """加载进度状态"""
        if not progress_file.exists():
            return None
    
    def _find_existing_all_domains_experiment(self, dataset_dir: str, domains: List[str], 
                                            samples_per_domain: int, target_model_name: str='llava') -> Optional[Tuple[Path, Dict]]:
        """查找现有的跨domain实验文件"""
        domains_str = '_'.join(sorted(domains))
        pattern = f"results_all_domains_{domains_str}_{target_model_name}_*.json"
        
        for results_file in self.output_dir.glob(pattern):
            try:
                with open(results_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # 检查实验参数是否匹配
                exp_info = data.get('experiment_info', {})
                if (exp_info.get('experiment_type') == 'all_domains' and
                    exp_info.get('dataset_dir') == dataset_dir and 
                    set(exp_info.get('domains', [])) == set(domains) and
                    exp_info.get('samples_per_domain') == samples_per_domain):
                    
                    # 检查是否有对应的进度文件
                    progress_file = self._create_progress_file(results_file)
                    if progress_file.exists():
                        return results_file, data
            except Exception as e:
                logger.warning(f"检查跨domain实验文件 {results_file} 失败: {e}")
                continue
        
        return None
        try:
            with open(progress_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"加载进度文件失败: {e}")
            return None
    
    def _find_existing_experiment(self, json_file: str, base_image_dir: str, 
                                 max_samples: int) -> Optional[Tuple[Path, Dict]]:
        """查找现有的实验文件"""
        dataset_name = Path(json_file).stem
        pattern = f"results_{dataset_name}_*.json"
        
        for results_file in self.output_dir.glob(pattern):
            try:
                with open(results_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # 检查实验参数是否匹配
                exp_info = data.get('experiment_info', {})
                if (exp_info.get('dataset_file') == json_file and 
                    exp_info.get('base_image_dir') == base_image_dir and
                    exp_info.get('max_samples') == max_samples):
                    
                    # 检查是否有对应的进度文件
                    progress_file = self._create_progress_file(results_file)
                    if progress_file.exists():
                        return results_file, data
            except Exception as e:
                logger.warning(f"检查实验文件 {results_file} 失败: {e}")
                continue
        
        return None
    
    def _create_backup_dir(self, results_file: Path) -> Path:
        """创建备份目录"""
        backup_dir = results_file.parent / f"backup_{results_file.stem}"
        backup_dir.mkdir(exist_ok=True)
        return backup_dir
    
    def _create_backup(self, results_file: Path, backup_dir: Path, backup_count: int = 5):
        """创建备份文件"""
        try:
            if results_file.exists():
                timestamp = datetime.now().strftime("%H%M%S")
                backup_file = backup_dir / f"{results_file.stem}_{timestamp}.json"
                shutil.copy2(results_file, backup_file)
                
                # 清理旧备份，只保留最新的几个
                backup_files = sorted(backup_dir.glob(f"{results_file.stem}_*.json"))
                if len(backup_files) > backup_count:
                    for old_backup in backup_files[:-backup_count]:
                        old_backup.unlink()
        except Exception as e:
            logger.warning(f"创建备份失败: {e}")
    
    def get_ground_truth_label(self, sample: Dict) -> str:
        """获取真实标签"""
        image_label = sample.get('image_label', 1)  # 默认为AI生成
        caption_label = sample.get('caption_label', 1)  # 默认为AI生成
        
        return self.reverse_label_mapping.get((image_label, caption_label), 'AA')
    
    def _evaluate_binary_classification(self, predicted_is_generated: bool, ground_truth: str) -> bool:
        """评估二元分类准确性"""
        # 将详细标签转换为二元标签
        ground_truth_is_generated = ground_truth in ['AH', 'HA', 'AA']
        return predicted_is_generated == ground_truth_is_generated
    
    def run_single_experiment(self, sample: Dict, base_image_dir: str = None, target_model_name: str = 'llava') -> Dict:
        """运行单个样本的实验"""
        uttid = sample.get('uttid', 'unknown')
        image_path = sample.get('image', '')
        caption = sample.get('caption', '')
        domain = sample.get('domain', 'unknown')
        
        # 如果样本包含base_image_dir信息，优先使用；否则使用传入的参数
        if 'base_image_dir' in sample:
            actual_base_dir = sample['base_image_dir']
        else:
            actual_base_dir = base_image_dir
        
        # 构建完整的图像路径
        full_image_path = os.path.join(actual_base_dir, image_path)
        
        # 检查图像文件是否存在
        if not os.path.exists(full_image_path):
            logger.warning(f"图像文件不存在: {full_image_path}")
            return {
                'uttid': uttid,
                'domain': domain,
                'status': 'error',
                'error': 'image_not_found',
                'ground_truth': self.get_ground_truth_label(sample)
            }
        
        try:
            # 运行检测
            start_time = time.time()
            result = self.detector.detect(full_image_path, caption, target_model_name=target_model_name)
            end_time = time.time()
            
            # 获取真实标签
            ground_truth = self.get_ground_truth_label(sample)
            
            # 计算准确性 - 支持两种评估方式
            detailed_correct = (result.final_detailed_label == ground_truth)
            binary_correct = self._evaluate_binary_classification(result.final_is_generated, ground_truth)
            
            return {
                'uttid': uttid,
                'domain': domain,
                'status': 'success',
                'predicted_detailed_label': result.final_detailed_label,
                'predicted_is_generated': result.final_is_generated,
                'ground_truth': ground_truth,
                'confidence': result.final_confidence,
                'consensus_score': result.consensus_score,
                'detailed_correct': detailed_correct,
                'binary_correct': binary_correct,
                'processing_time': end_time - start_time,
                'evidence_summary': result.evidence_summary,
                'image_path': image_path,
                'caption': caption[:100] + '...' if len(caption) > 100 else caption
            }
            
        except Exception as e:
            logger.error(f"处理样本 {uttid} 时出错: {e}")
            return {
                'uttid': uttid,
                'domain': domain,
                'status': 'error',
                'error': str(e),
                'ground_truth': self.get_ground_truth_label(sample)
            }
    
    def run_batch_experiment(self, json_file: str, base_image_dir: str, 
                           max_samples: int = None, save_interval: int = 5, 
                           resume: bool = True, target_model_name: str = 'llava') -> Dict:
        """运行批量实验，支持断点续传"""
        logger.info(f"开始批量实验: {json_file}")
        
        # 加载数据集
        dataset = self.load_dataset(json_file, max_samples)
        
        # 检查是否有现有实验可以续传
        existing_experiment = None
        if resume:
            existing_experiment = self._find_existing_experiment(json_file, base_image_dir, max_samples)
        
        if existing_experiment:
            results_file, existing_data = existing_experiment
            logger.info(f"发现现有实验，继续从 {results_file} 恢复")
            
            # 加载现有结果和统计信息
            results = existing_data.get('results', [])
            stats = existing_data.get('statistics', {})
            experiment_info = existing_data.get('experiment_info', {})
            
            # 加载进度信息
            progress_file = self._create_progress_file(results_file)
            progress_data = self._load_progress(progress_file)
            
            if progress_data:
                start_index = progress_data.get('current_index', 0)
                processed_uttids = set(progress_data.get('processed_uttids', []))
                logger.info(f"从第 {start_index} 个样本开始继续处理")
            else:
                start_index = len(results)
                processed_uttids = set(r.get('uttid', '') for r in results)
                logger.info(f"从第 {start_index} 个样本开始继续处理（基于现有结果）")
        else:
            # 新实验
            results = []
            stats = {
                'total_samples': len(dataset),
                'processed_samples': 0,
                'successful_samples': 0,
                'error_samples': 0,
                'detailed_correct_predictions': 0,
                'binary_correct_predictions': 0,
                'detailed_accuracy': 0.0,
                'binary_accuracy': 0.0,
                'avg_confidence': 0.0,
                'avg_consensus_score': 0.0,
                'avg_processing_time': 0.0
            }
            
            # 创建输出文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dataset_name = Path(json_file).stem
            results_file = self.output_dir / f"results_{dataset_name}_{target_model_name}_{timestamp}.json"
            
            experiment_info = {
                'dataset_file': json_file,
                'base_image_dir': base_image_dir,
                'timestamp': timestamp,
                'max_samples': max_samples
            }
            
            start_index = 0
            processed_uttids = set()
            logger.info("开始新实验")
        
        # 设置状态管理
        self.current_results_file = results_file
        self.current_progress_file = self._create_progress_file(results_file)
        self.current_backup_dir = self._create_backup_dir(results_file)
        
        # 设置实例变量供信号处理器使用
        self._current_results = results
        self._current_stats = stats
        self._current_experiment_info = experiment_info
        
        # 处理每个样本
        try:
            for i in range(start_index, len(dataset)):
                sample = dataset[i]
                uttid = sample.get('uttid', f'sample_{i}')
                
                # 跳过已处理的样本
                if uttid in processed_uttids:
                    logger.info(f"跳过已处理的样本: {uttid}")
                    continue
                
                # 处理样本
                try:
                    result = self.run_single_experiment(sample, base_image_dir, target_model_name=target_model_name)
                    results.append(result)
                    processed_uttids.add(uttid)
                    
                    # 更新统计信息
                    stats['processed_samples'] += 1
                    
                    if result['status'] == 'success':
                        stats['successful_samples'] += 1
                        if result['detailed_correct']:
                            stats['detailed_correct_predictions'] += 1
                        if result['binary_correct']:
                            stats['binary_correct_predictions'] += 1
                    else:
                        stats['error_samples'] += 1
                    
                    # 更新实例变量
                    self._current_results = results
                    self._current_stats = stats
                    
                except Exception as e:
                    logger.error(f"处理样本 {uttid} 时出错: {e}")
                    # 记录错误但继续处理
                    error_result = {
                        'uttid': uttid,
                        'status': 'error',
                        'error': str(e),
                        'ground_truth': self.get_ground_truth_label(sample)
                    }
                    results.append(error_result)
                    stats['error_samples'] += 1
                    processed_uttids.add(uttid)
                
                # 定期保存结果和进度
                if (i + 1) % save_interval == 0 or i == len(dataset) - 1:
                    self._save_with_backup(results, stats, experiment_info, results_file)
                    self._save_progress(self.current_progress_file, i + 1, len(dataset), 
                                      list(processed_uttids))
                    logger.info(f"已处理 {i + 1}/{len(dataset)} 个样本，已保存进度")
                
                # 添加延时避免API限制
                time.sleep(random.uniform(1, 3))
                
        except KeyboardInterrupt:
            logger.warning("接收到中断信号，正在保存当前进度...")
            self._save_with_backup(results, stats, experiment_info, results_file)
            self._save_progress(self.current_progress_file, i + 1, len(dataset), 
                              list(processed_uttids))
            logger.info("进度已保存，可以使用 --resume 参数继续实验")
            raise
        
        # 计算最终统计信息
        self._calculate_final_stats(results, stats)
        
        # 保存最终结果
        final_results = {
            'experiment_info': experiment_info,
            'statistics': stats,
            'results': results
        }
        
        self._save_with_backup(results, stats, experiment_info, results_file, is_final=True)
        
        # 清理进度文件（实验完成）
        if self.current_progress_file.exists():
            self.current_progress_file.unlink()
        
        logger.info(f"实验完成，结果保存到: {results_file}")
        return final_results
    
    def run_all_domains_experiment(self, dataset_dir: str, domains: List[str] = None, 
                                  samples_per_domain: int = 20, save_interval: int = 5, 
                                  resume: bool = True, target_model_name: str = 'llava') -> Dict:
        """运行跨所有domain的实验"""
        if domains is None:
            domains = ['doc', 'general', 'news', 'satellite']
        
        logger.info(f"开始跨domain实验，domains: {domains}，每个domain {samples_per_domain} 个样本")
        
        # 加载所有domain的数据
        dataset, domain_base_dirs = self.load_all_domains_dataset(dataset_dir, domains, samples_per_domain)
        
        if not dataset:
            logger.error("没有加载到任何数据")
            return {}
        
        # 构建实验标识符
        domains_str = '_'.join(sorted(domains))
        experiment_key = f"all_domains_{target_model_name}_{domains_str}_{samples_per_domain}per"
        
        # 检查是否有现有实验可以续传
        existing_experiment = None
        if resume:
            existing_experiment = self._find_existing_all_domains_experiment(
                dataset_dir, domains, samples_per_domain, target_model_name)
        
        if existing_experiment:
            results_file, existing_data = existing_experiment
            logger.info(f"发现现有跨domain实验，继续从 {results_file} 恢复")
            
            # 加载现有结果和统计信息
            results = existing_data.get('results', [])
            stats = existing_data.get('statistics', {})
            experiment_info = existing_data.get('experiment_info', {})
            
            # 加载进度信息
            progress_file = self._create_progress_file(results_file)
            progress_data = self._load_progress(progress_file)
            
            if progress_data:
                start_index = progress_data.get('current_index', 0)
                processed_uttids = set(progress_data.get('processed_uttids', []))
                logger.info(f"从第 {start_index} 个样本开始继续处理")
            else:
                start_index = len(results)
                processed_uttids = set(r.get('uttid', '') for r in results)
                logger.info(f"从第 {start_index} 个样本开始继续处理（基于现有结果）")
        else:
            # 新实验
            results = []
            stats = {
                'total_samples': len(dataset),
                'processed_samples': 0,
                'successful_samples': 0,
                'error_samples': 0,
                'detailed_correct_predictions': 0,
                'binary_correct_predictions': 0,
                'detailed_accuracy': 0.0,
                'binary_accuracy': 0.0,
                'avg_confidence': 0.0,
                'avg_consensus_score': 0.0,
                'avg_processing_time': 0.0,
                'domain_stats': {domain: {
                    'total': 0, 'correct_detailed': 0, 'correct_binary': 0,
                    'accuracy_detailed': 0.0, 'accuracy_binary': 0.0
                } for domain in domains}
            }
            
            # 创建输出文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            results_file = self.output_dir / f"results_all_domains_{target_model_name}_{domains_str}_{timestamp}.json"
            
            experiment_info = {
                'experiment_type': 'all_domains',
                'dataset_dir': dataset_dir,
                'domains': domains,
                'samples_per_domain': samples_per_domain,
                'timestamp': timestamp,
                'total_samples': len(dataset)
            }
            
            start_index = 0
            processed_uttids = set()
            logger.info("开始新的跨domain实验")
        
        # 设置状态管理
        self.current_results_file = results_file
        self.current_progress_file = self._create_progress_file(results_file)
        self.current_backup_dir = self._create_backup_dir(results_file)
        
        # 设置实例变量供信号处理器使用
        self._current_results = results
        self._current_stats = stats
        self._current_experiment_info = experiment_info
        
        # 处理每个样本
        try:
            for i in range(start_index, len(dataset)):
                sample = dataset[i]
                uttid = sample.get('uttid', f'sample_{i}')
                domain = sample.get('domain', 'unknown')
                
                # 跳过已处理的样本
                if uttid in processed_uttids:
                    logger.info(f"跳过已处理的样本: {uttid}")
                    continue
                
                # 处理样本
                try:
                    # 从样本中获取base_image_dir，如果没有则使用dataset_dir
                    sample_base_dir = sample.get('base_image_dir', dataset_dir)
                    result = self.run_single_experiment(sample, sample_base_dir, target_model_name=target_model_name)
                    results.append(result)
                    processed_uttids.add(uttid)
                    
                    # 更新统计信息
                    stats['processed_samples'] += 1
                    stats['domain_stats'][domain]['total'] += 1
                    
                    if result['status'] == 'success':
                        stats['successful_samples'] += 1
                        if result['detailed_correct']:
                            stats['detailed_correct_predictions'] += 1
                            stats['domain_stats'][domain]['correct_detailed'] += 1
                        if result['binary_correct']:
                            stats['binary_correct_predictions'] += 1
                            stats['domain_stats'][domain]['correct_binary'] += 1
                    else:
                        stats['error_samples'] += 1
                    
                    # 更新实例变量
                    self._current_results = results
                    self._current_stats = stats
                    
                except Exception as e:
                    logger.error(f"处理样本 {uttid} 时出错: {e}")
                    # 记录错误但继续处理
                    error_result = {
                        'uttid': uttid,
                        'domain': domain,
                        'status': 'error',
                        'error': str(e),
                        'ground_truth': self.get_ground_truth_label(sample)
                    }
                    results.append(error_result)
                    stats['error_samples'] += 1
                    stats['domain_stats'][domain]['total'] += 1
                    processed_uttids.add(uttid)
                
                # 定期保存结果和进度
                if (i + 1) % save_interval == 0 or i == len(dataset) - 1:
                    self._save_with_backup(results, stats, experiment_info, results_file, target_model_name)
                    self._save_progress(self.current_progress_file, i + 1, len(dataset), 
                                      list(processed_uttids), target_model_name)
                    logger.info(f"已处理 {i + 1}/{len(dataset)} 个样本，已保存进度")
                
                # 添加延时避免API限制
                time.sleep(random.uniform(1, 3))
                
        except KeyboardInterrupt:
            logger.warning("接收到中断信号，正在保存当前进度...")
            self._save_with_backup(results, stats, experiment_info, results_file)
            self._save_progress(self.current_progress_file, i + 1, len(dataset), 
                              list(processed_uttids))
            logger.info("进度已保存，可以使用 --resume 参数继续实验")
            raise
        
        # 计算最终统计信息
        self._calculate_final_stats_with_domains(results, stats)
        
        # 保存最终结果
        final_results = {
            'experiment_info': experiment_info,
            'statistics': stats,
            'results': results
        }
        
        self._save_with_backup(results, stats, experiment_info, results_file, is_final=True, target_model_name=target_model_name)
        
        # 清理进度文件（实验完成）
        if self.current_progress_file.exists():
            self.current_progress_file.unlink()
        
        logger.info(f"跨domain实验完成，结果保存到: {results_file}")
        return final_results
    
    def _save_with_backup(self, results: List[Dict], stats: Dict, experiment_info: Dict, 
                         output_file: Path, is_final: bool = False, target_model_name: str = "llava"):
        """保存结果并创建备份"""
        try:
            # 创建备份（如果文件已存在）
            if not is_final:
                self._create_backup(output_file, self.current_backup_dir)
            
            # 准备数据
            data = {
                'experiment_info': experiment_info,
                'statistics': stats,
                'results': results
            }
            
            # 先写入临时文件
            temp_file = output_file.with_suffix('.tmp.json')
            with open(temp_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            # 原子性移动到目标文件
            shutil.move(str(temp_file), str(output_file))
            
            if is_final:
                logger.info(f"最终结果已保存: {output_file}")
            
        except Exception as e:
            logger.error(f"保存结果失败: {e}")
            # 尝试紧急保存
            try:
                emergency_file = output_file.with_suffix('.emergency.json')
                with open(emergency_file, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                logger.info(f"紧急保存成功: {emergency_file}")
            except Exception as e2:
                logger.error(f"紧急保存也失败: {e2}")
    
    def _save_intermediate_results(self, results: List[Dict], stats: Dict, output_file: Path, target_model_name: str="llava"):
        """保存中间结果（保持向后兼容）"""
        intermediate_data = {
            'statistics': stats,
            'results': results
        }
        
        temp_file = output_file.with_suffix('.tmp.json')
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(intermediate_data, f, ensure_ascii=False, indent=2)
    
    def _calculate_final_stats(self, results: List[Dict], stats: Dict):
        """计算最终统计信息"""
        successful_results = [r for r in results if r['status'] == 'success']
        
        if successful_results:
            stats['detailed_accuracy'] = stats['detailed_correct_predictions'] / stats['successful_samples']
            stats['binary_accuracy'] = stats['binary_correct_predictions'] / stats['successful_samples']
            stats['avg_confidence'] = sum(r['confidence'] for r in successful_results) / len(successful_results)
            stats['avg_consensus_score'] = sum(r['consensus_score'] for r in successful_results) / len(successful_results)
            stats['avg_processing_time'] = sum(r['processing_time'] for r in successful_results) / len(successful_results)
        
        # 计算混淆矩阵
        confusion_matrix = self._calculate_confusion_matrix(successful_results)
        stats['confusion_matrix'] = confusion_matrix
        
        # 计算各类别的精确率和召回率
        class_metrics = self._calculate_class_metrics(confusion_matrix)
        stats['class_metrics'] = class_metrics
    
    def _calculate_final_stats_with_domains(self, results: List[Dict], stats: Dict):
        """计算包含domain信息的最终统计信息"""
        successful_results = [r for r in results if r['status'] == 'success']
        
        if successful_results:
            stats['detailed_accuracy'] = stats['detailed_correct_predictions'] / stats['successful_samples']
            stats['binary_accuracy'] = stats['binary_correct_predictions'] / stats['successful_samples']
            stats['avg_confidence'] = sum(r['confidence'] for r in successful_results) / len(successful_results)
            stats['avg_consensus_score'] = sum(r['consensus_score'] for r in successful_results) / len(successful_results)
            stats['avg_processing_time'] = sum(r['processing_time'] for r in successful_results) / len(successful_results)
        
        # 计算每个domain的准确率
        for domain in stats['domain_stats']:
            domain_stat = stats['domain_stats'][domain]
            if domain_stat['total'] > 0:
                domain_stat['accuracy_detailed'] = domain_stat['correct_detailed'] / domain_stat['total']
                domain_stat['accuracy_binary'] = domain_stat['correct_binary'] / domain_stat['total']
        
        # 计算混淆矩阵
        confusion_matrix = self._calculate_confusion_matrix(successful_results)
        stats['confusion_matrix'] = confusion_matrix
        
        # 计算各类别的精确率和召回率
        class_metrics = self._calculate_class_metrics(confusion_matrix)
        stats['class_metrics'] = class_metrics
        
        # 计算每个domain的混淆矩阵
        domain_confusion_matrices = {}
        for domain in stats['domain_stats']:
            domain_results = [r for r in successful_results if r.get('domain') == domain]
            if domain_results:
                domain_confusion_matrices[domain] = self._calculate_confusion_matrix(domain_results)
        stats['domain_confusion_matrices'] = domain_confusion_matrices
    
    def _calculate_confusion_matrix(self, results: List[Dict]) -> Dict:
        """计算混淆矩阵"""
        labels = ['HH', 'AH', 'HA', 'AA']
        matrix = {true_label: {pred_label: 0 for pred_label in labels} for true_label in labels}
        
        for result in results:
            true_label = result['ground_truth']
            pred_label = result['predicted_detailed_label']
            if true_label in labels and pred_label in labels:
                matrix[true_label][pred_label] += 1
        
        return matrix
    
    def _calculate_class_metrics(self, confusion_matrix: Dict) -> Dict:
        """计算各类别的精确率、召回率和F1分数"""
        labels = ['HH', 'AH', 'HA', 'AA']
        metrics = {}
        
        for label in labels:
            # 计算TP, FP, FN
            tp = confusion_matrix[label][label]
            fp = sum(confusion_matrix[other_label][label] for other_label in labels if other_label != label)
            fn = sum(confusion_matrix[label][other_label] for other_label in labels if other_label != label)
            
            # 计算精确率、召回率、F1分数
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            metrics[label] = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'support': tp + fn
            }
        
        return metrics
    
    def generate_report(self, results_file: str) -> str:
        """生成实验报告"""
        with open(results_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        stats = data['statistics']
        experiment_info = data['experiment_info']
        
        report = f"""
# Chain-of-Discussion AI生成图文对检测实验报告

## 实验信息
- 数据集: {experiment_info['dataset_file']}
- 图像目录: {experiment_info['base_image_dir']}
- 实验时间: {experiment_info['timestamp']}
- 最大样本数: {experiment_info.get('max_samples', '全部')}

## 总体性能
- 总样本数: {stats['total_samples']}
- 成功处理: {stats['successful_samples']}
- 处理失败: {stats['error_samples']}
- 详细分类准确率: {stats['detailed_accuracy']:.3f}
- 二元分类准确率: {stats['binary_accuracy']:.3f}
- 平均置信度: {stats['avg_confidence']:.3f}
- 平均共识分数: {stats['avg_consensus_score']:.3f}
- 平均处理时间: {stats['avg_processing_time']:.2f}秒

## 混淆矩阵
```
        预测标签
真实标签  HH    AH    HA    AA
"""
        
        # # 添加混淆矩阵
        # confusion_matrix = stats.get('confusion_matrix', {})
        # for true_label in ['HH', 'AH', 'HA', 'AA']:
        #     row = f"{true_label:8}"
        #     for pred_label in ['HH', 'AH', 'HA', 'AA']:
        #         count = confusion_matrix.get(true_label, {}).get(pred_label, 0)
        #         row += f"{count:6}"
        #     report += row + "\n"
        
        report += "```\n\n## 各类别性能\n"
        
        # 添加各类别性能
        class_metrics = stats.get('class_metrics', {})
        for label in ['HH', 'AH', 'HA', 'AA']:
            metrics = class_metrics.get(label, {})
            report += f"\n### {label} 类别\n"
            report += f"- 精确率: {metrics.get('precision', 0):.3f}\n"
            report += f"- 召回率: {metrics.get('recall', 0):.3f}\n"
            report += f"- F1分数: {metrics.get('f1_score', 0):.3f}\n"
            report += f"- 支持样本数: {metrics.get('support', 0)}\n"
        
        # 保存报告
        report_file = Path(results_file).with_suffix('.md')
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"实验报告保存到: {report_file}")
        return str(report_file)

def main():
    parser = argparse.ArgumentParser(description='运行Chain-of-Discussion检测实验')
    parser.add_argument('--dataset_dir', type=str, default='/home/huiwei/fy/gzx/data/dataset',
                       help='数据集目录路径')
    parser.add_argument('--evidence_db', type=str, default='/home/huiwei/fy/gzx/GenJudge/evidence_database.json',
                       help='证据数据库路径')
    parser.add_argument('--output_dir', type=str, default='/home/huiwei/fy/gzx/GenJudge/results',
                       help='输出目录')
    parser.add_argument('--domain', type=str, choices=['doc', 'general', 'news', 'satellite'], 
                       default='doc', help='测试的领域（单domain模式）')
    parser.add_argument('--all_domains', action='store_true', 
                       help='测试所有domain，每个domain平均选择指定样本数')
    parser.add_argument('--domains', type=str, nargs='+', 
                       choices=['doc', 'general', 'news', 'satellite'],
                       help='指定要测试的domain列表（用于跨domain测试）')
    parser.add_argument('--max_samples', type=int, default=20, 
                       help='最大测试样本数（单domain模式）')
    parser.add_argument('--samples_per_domain', type=int, default=20, 
                       help='每个domain的样本数（跨domain模式）')
    parser.add_argument('--save_interval', type=int, default=5, 
                       help='保存间隔（每处理多少个样本保存一次）')
    parser.add_argument('--no_resume', action='store_true', 
                       help='不使用断点续传，强制开始新实验')
    parser.add_argument('--generate_report', action='store_true', help='生成实验报告')
    parser.add_argument('--target_model_name', type=str, default='llava', help='目标模型名称')
    args = parser.parse_args()
    
    # 创建实验运行器
    runner = ExperimentRunner(args.dataset_dir, args.evidence_db, args.output_dir)
    
    # 检查是否使用跨domain模式
    if args.all_domains or args.domains:
        # 跨domain测试模式
        if args.domains:
            domains = args.domains
        else:
            domains = ['doc', 'general', 'news', 'satellite']
        
        logger.info(f"使用跨domain测试模式，domains: {domains}")
        
        # 检查是否有可恢复的实验
        resume = not args.no_resume
        if resume:
            existing_experiment = runner._find_existing_all_domains_experiment(
                args.dataset_dir, domains, args.samples_per_domain)
            if existing_experiment:
                logger.info("发现可恢复的跨domain实验，将从断点继续")
            else:
                logger.info("未发现可恢复的跨domain实验，将开始新实验")
        else:
            logger.info("已禁用断点续传，将开始新的跨domain实验")
        
        try:
            # 运行跨domain实验
            results = runner.run_all_domains_experiment(
                dataset_dir=args.dataset_dir,
                domains=domains,
                samples_per_domain=args.samples_per_domain,
                save_interval=args.save_interval,
                resume=resume,
                target_model_name=args.target_model_name
            )
            
            # 生成报告
            if args.generate_report:
                results_file = runner.current_results_file
                if results_file and results_file.exists():
                    runner.generate_report(str(results_file))
                else:
                    # 查找最新的跨domain结果文件
                    results_files = list(Path(args.output_dir).glob("results_all_domains_*.json"))
                    if results_files:
                        latest_file = max(results_files, key=lambda x: x.stat().st_mtime)
                        runner.generate_report(str(latest_file))
                    else:
                        logger.warning("未找到跨domain结果文件，无法生成报告")
            
            logger.info("跨domain实验完成！")
            
        except KeyboardInterrupt:
            logger.info("跨domain实验被用户中断，进度已保存")
            logger.info("可以使用相同参数重新运行来继续实验")
        except Exception as e:
            logger.error(f"跨domain实验过程中发生错误: {e}")
            logger.info("如果有保存的进度，可以尝试重新运行来继续实验")
            raise
    
    else:
        # 单domain测试模式
        logger.info(f"使用单domain测试模式，domain: {args.domain}")
        
        # 构建数据集文件路径
        json_file = os.path.join(args.dataset_dir, args.domain, f"{args.domain}_AA_fakeclue_{args.domain}_AA.json")
        base_image_dir = os.path.join(args.dataset_dir, args.domain)
        
        if not os.path.exists(json_file):
            logger.error(f"数据集文件不存在: {json_file}")
            return
        
        # 检查是否有可恢复的实验
        resume = not args.no_resume
        if resume:
            existing_experiment = runner._find_existing_experiment(json_file, base_image_dir, args.max_samples)
            if existing_experiment:
                logger.info("发现可恢复的实验，将从断点继续")
            else:
                logger.info("未发现可恢复的实验，将开始新实验")
        else:
            logger.info("已禁用断点续传，将开始新实验")
        
        try:
            # 运行单domain实验
            results = runner.run_batch_experiment(
                json_file, base_image_dir, 
                max_samples=args.max_samples,
                save_interval=args.save_interval,
                resume=resume
            )
            
            # 生成报告
            if args.generate_report:
                results_file = runner.current_results_file
                if results_file and results_file.exists():
                    runner.generate_report(str(results_file))
                else:
                    # 查找最新的结果文件
                    results_files = list(Path(args.output_dir).glob("results_*.json"))
                    if results_files:
                        latest_file = max(results_files, key=lambda x: x.stat().st_mtime)
                        runner.generate_report(str(latest_file))
                    else:
                        logger.warning("未找到结果文件，无法生成报告")
            
            logger.info("实验完成！")
            
        except KeyboardInterrupt:
            logger.info("实验被用户中断，进度已保存")
            logger.info("可以使用相同参数重新运行来继续实验")
        except Exception as e:
            logger.error(f"实验过程中发生错误: {e}")
            logger.info("如果有保存的进度，可以尝试重新运行来继续实验")
            raise

if __name__ == "__main__":
    main()