#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
消融实验主运行脚本
自动运行所有消融实验配置并收集结果
"""

import os
import sys
import json
import time
import logging
import argparse
import signal
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from ablation_detector import AblationDetector, AblationMode, AblationConfig
from evaluation_metrics import run_evaluation_pipeline

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    tqdm = None
    HAS_TQDM = False
    logger.warning("tqdm not available, progress bars will not be shown")

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AblationExperimentRunner:
    """消融实验运行器"""

    def __init__(self, data_config: Dict[str, Any], evidence_db_path: str = None):
        self.data_config = data_config
        self.evidence_db_path = evidence_db_path
        self.results_dir = Path("ablation_experiments/results")
        self.results_dir.mkdir(parents=True, exist_ok=True)

        # 实验配置
        self.experiments_config = {
            'full_chain': AblationConfig(AblationMode.FULL_CHAIN),
            'majority_vote_baseline': AblationConfig(AblationMode.MAJORITY_VOTE_BASELINE),
            'single_model_baselines': AblationConfig(AblationMode.SINGLE_MODEL_BASELINE),
            'no_evidence_expansion': AblationConfig(AblationMode.NO_EVIDENCE_EXPANSION),
            'skip_stage2': AblationConfig(AblationMode.SKIP_STAGE2),
            'no_criticism': AblationConfig(AblationMode.NO_CRITICISM),
            'simple_aggregation': AblationConfig(AblationMode.SIMPLE_AGGREGATION),
            'text_only_evidence': AblationConfig(AblationMode.TEXT_ONLY_EVIDENCE),
            'image_only_evidence': AblationConfig(AblationMode.IMAGE_ONLY_EVIDENCE),
            'cross_modal_only_evidence': AblationConfig(AblationMode.CROSS_MODAL_ONLY_EVIDENCE),
            'limited_models_2': AblationConfig(AblationMode.LIMITED_MODELS, num_models=2),
            'limited_models_1': AblationConfig(AblationMode.LIMITED_MODELS, num_models=1),
            'no_json_constraint': AblationConfig(AblationMode.NO_JSON_CONSTRAINT),
            'sequential_execution': AblationConfig(AblationMode.SEQUENTIAL_EXECUTION, enable_parallel=False)
        }

    def load_dataset(self, max_samples: int = None, samples_per_domain: int = None,
                    domains: List[str] = None, balance_classes: bool = None) -> List[Dict[str, Any]]:
        """加载测试数据集，与源代码保持一致"""
        dataset_path = self.data_config.get('dataset_path', '/home/huiwei/fy/gzx/data/dataset')
        if domains is None:
            domains = self.data_config.get('domains', ['general', 'doc', 'news', 'satellite'])
        if max_samples is None:
            max_samples = self.data_config.get('max_samples')
        if samples_per_domain is None:
            samples_per_domain = self.data_config.get('samples_per_domain')
        if balance_classes is None:
            balance_classes = self.data_config.get('balance_classes', True)

        # 如果指定了samples_per_domain，则使用跨domain加载方式（与源代码一致）
        if samples_per_domain is not None:
            dataset, domain_base_dirs = self._load_all_domains_dataset(dataset_path, domains, samples_per_domain)
        else:
            # 否则使用传统方式加载
            from data_loader import AblationDataLoader
            loader = AblationDataLoader(dataset_path)
            samples = loader.load_dataset(
                domains=domains,
                max_samples=max_samples,
                balance_classes=balance_classes
            )

            if not samples:
                logger.warning("没有加载到任何样本，使用默认测试样例")
                return [
                    {
                        'image_path': f'{dataset_path}/general/image/fake/general_AH_00000.png',
                        'text': 'a portrait of a female robot made from code, very intricate details, octane render, 8 k, trending on artstation',
                        'ground_truth': 'AH',
                        'domain': 'general'
                    },
                    {
                        'image_path': f'{dataset_path}/general/image/real/general_HH_00001.png',
                        'text': 'A realistic photograph of a cat sitting on a windowsill',
                        'ground_truth': 'HH',
                        'domain': 'general'
                    }
                ]

            # 转换为字典格式以保持兼容性
            dataset = []
            for sample in samples:
                dataset.append({
                    'image_path': sample.image_path,
                    'text': sample.text,
                    'ground_truth': sample.ground_truth,
                    'domain': sample.metadata.get('domain', 'unknown'),
                    'sample_id': sample.sample_id
                })

        # 应用max_samples限制
        if max_samples and len(dataset) > max_samples:
            import random
            dataset = random.sample(dataset, max_samples)
            logger.info(f"限制为 {max_samples} 个样本")

        logger.info(f"加载了 {len(dataset)} 个样本")
        return dataset

    def _load_all_domains_dataset(self, dataset_dir: str, domains: List[str],
                                samples_per_domain: int) -> Tuple[List[Dict], Dict[str, str]]:
        """加载所有domain的数据集，每个domain平均选择指定样本数，保证HH/HA/AH/AA类别平衡"""
        import random
        import os

        logger.info(f"加载所有domain数据集: {domains}，每个domain选择 {samples_per_domain} 个样本（类别平衡）")

        all_selected_data = []
        domain_base_dirs = {}

        # 使用合并数据集文件
        merged_dataset_path = os.path.join(dataset_dir, "merged_dataset.json")
        if not os.path.exists(merged_dataset_path):
            logger.error(f"合并数据集文件不存在: {merged_dataset_path}")
            return [], {}

        with open(merged_dataset_path, 'r', encoding='utf-8') as f:
            all_data = json.load(f)

        for domain in domains:
            base_image_dir = dataset_dir

            # domain数据来自所有all_data中"domain"==domain的样本
            domain_data = [sample for sample in all_data if sample.get('domain') == domain]

            if len(domain_data) == 0:
                logger.warning(f"Domain {domain} 的数据文件不存在!")
                continue

            # 按类别分组进行平衡采样
            class_groups = {'HH': [], 'AH': [], 'HA': [], 'AA': []}
            for sample in domain_data:
                uttid = sample.get('uttid', '')
                if '_' in uttid:
                    parts = uttid.split('_')
                    if len(parts) >= 2:
                        class_label = parts[-2]
                        if class_label in class_groups:
                            class_groups[class_label].append(sample)

            # 计算每个类别应该选择的样本数
            classes = ['HH', 'AH', 'HA', 'AA']
            samples_per_class = max(1, samples_per_domain // len(classes))

            selected_samples = []
            for cls in classes:
                class_samples = class_groups[cls]
                if len(class_samples) > 0:
                    n_samples = min(len(class_samples), samples_per_class)
                    selected = random.sample(class_samples, n_samples)
                    selected_samples.extend(selected)
                    logger.debug(f"Domain {domain} 类 {cls}: 选择 {n_samples}/{len(class_samples)} 个样本")

            # 如果选择的样本总数不够，用随机采样补充
            if len(selected_samples) < samples_per_domain:
                remaining_needed = samples_per_domain - len(selected_samples)
                unselected_samples = [s for s in domain_data if s not in selected_samples]
                if len(unselected_samples) > 0:
                    additional_samples = random.sample(unselected_samples, min(remaining_needed, len(unselected_samples)))
                    selected_samples.extend(additional_samples)
                    logger.info(f"Domain {domain}: 类别平衡后补充 {len(additional_samples)} 个随机样本")

            # 如果仍然不够，记录警告
            if len(selected_samples) < samples_per_domain:
                logger.warning(f"Domain {domain} 只有 {len(selected_samples)} 个样本，少于请求的 {samples_per_domain} 个")

            # 为每个样本添加domain信息，并标准化字段名
            for sample in selected_samples:
                standardized_sample = {
                    'sample_id': sample.get('uttid', f'{domain}_{len(all_selected_data)}'),
                    'image_path': os.path.join(base_image_dir, sample.get('image', '')),
                    'text': sample.get('caption', ''),
                    'ground_truth': self._extract_ground_truth_from_uttid(sample.get('uttid', '')),
                    'domain': domain,
                    'base_image_dir': base_image_dir
                }
                all_selected_data.append(standardized_sample)
            domain_base_dirs[domain] = base_image_dir

            logger.info(f"Domain {domain}: 加载了 {len(selected_samples)} 个样本（类别平衡）")

        # 打乱所有数据
        random.shuffle(all_selected_data)

        logger.info(f"总共加载了 {len(all_selected_data)} 个样本，来自 {len(domain_base_dirs)} 个domain（类别平衡）")
        return all_selected_data, domain_base_dirs

    def _extract_ground_truth_from_uttid(self, uttid: str) -> str:
        """从uttid中提取ground truth标签，如 'doc_AA_00000' -> 'AA'"""
        if '_' in uttid:
            parts = uttid.split('_')
            if len(parts) >= 2:
                # 通常标签在倒数第二个部分
                potential_label = parts[-2]
                if potential_label in ['HH', 'AH', 'HA', 'AA']:
                    return potential_label
        # 默认返回AA
        return 'AA'

    def run_single_experiment(self, exp_name: str, config: AblationConfig,
                            test_samples: List[Dict[str, Any]], resume: bool = False) -> Dict[str, Any]:
        """运行单个消融实验，支持断点续传"""
        logger.info(f"开始运行实验: {exp_name}")

        start_time = time.time()

        # 检查是否可以从检查点恢复
        checkpoint_data = None
        existing_experiment = None

        if resume:
            # 首先尝试加载检查点
            checkpoint_data = self._load_checkpoint(exp_name)
            if checkpoint_data:
                logger.info("从检查点恢复实验进度")
                predictions = checkpoint_data.get('predictions', [])
                successful_samples = len([p for p in predictions if p.get('status') == 'success'])
                error_samples = len([p for p in predictions if p.get('status') == 'error'])
                processed_sample_ids = set(checkpoint_data.get('processed_sample_ids', []))
                start_index = checkpoint_data.get('current_index', 0)
            else:
                # 如果没有检查点，尝试查找现有实验结果
                existing_experiment = self._find_existing_experiment(exp_name)
                if existing_experiment:
                    results_file, existing_data = existing_experiment
                    logger.info("从现有实验结果恢复")
                    predictions = existing_data.get('predictions', [])
                    successful_samples = existing_data.get('statistics', {}).get('successful_samples', 0)
                    error_samples = existing_data.get('statistics', {}).get('error_samples', 0)
                    processed_sample_ids = set(p.get('uttid', '') for p in predictions if p.get('uttid'))
                    start_index = len(predictions)
                else:
                    # 新实验
                    predictions = []
                    successful_samples = 0
                    error_samples = 0
                    processed_sample_ids = set()
                    start_index = 0
        else:
            # 不恢复，从头开始
            predictions = []
            successful_samples = 0
            error_samples = 0
            processed_sample_ids = set()
            start_index = 0

        logger.info(f"从第 {start_index} 个样本开始处理 (共 {len(test_samples)} 个样本)")

        # 设置信号处理器以便优雅地处理中断
        interrupted = False
        def signal_handler(signum, frame):
            nonlocal interrupted
            interrupted = True
            logger.warning("接收到中断信号，正在保存当前进度...")

        signal.signal(signal.SIGINT, signal_handler)

        try:
            detector = AblationDetector(self.evidence_db_path, config)

            # 从start_index开始处理
            checkpoint_interval = self.data_config.get('checkpoint_interval', 10)  # 默认每10个样本保存一次

            # 创建进度条 - 针对高输出实验优化显示
            if tqdm is not None:
                pbar = tqdm(total=len(test_samples), initial=start_index,
                           desc=f"Running {exp_name}", unit="sample",
                           disable=False,  # 强制启用进度条
                           file=sys.stderr,  # 输出到stderr避免与日志混合
                           mininterval=1.0,  # 增加最小更新间隔
                           maxinterval=5.0,  # 增加最大更新间隔
                           ncols=100,  # 固定宽度避免换行
                           position=0,  # 固定位置
                           leave=True)  # 完成后保留进度条
                logger.info(f"进度条已创建，总数: {len(test_samples)}，初始位置: {start_index}")
                pbar.refresh()  # 立即刷新显示进度条
            else:
                logger.warning("tqdm不可用，进度条将不显示")
                pbar = None

            for sample_idx in range(start_index, len(test_samples)):
                sample = test_samples[sample_idx]

                # 安全地获取样本字段
                try:
                    image_path = sample['image_path']
                    text = sample['text']
                    ground_truth = sample['ground_truth']
                    domain = sample.get('domain', 'unknown')
                    sample_id = sample.get('sample_id', f'sample_{sample_idx}')
                except KeyError as e:
                    logger.error(f"样本 {sample_idx} 缺少必要字段: {e}")
                    error_samples += 1
                    if pbar:
                        pbar.update(1)
                    continue

                # 跳过已处理的样本
                if sample_id in processed_sample_ids:
                    logger.debug(f"跳过已处理的样本: {sample_id}")
                    if pbar:
                        pbar.update(1)
                    continue

                if not Path(image_path).exists():
                    logger.warning(f"图像文件不存在: {image_path}，跳过")
                    error_samples += 1
                    # 更新进度条，即使跳过
                    if pbar:
                        pbar.update(1)
                    continue

                try:
                    # 运行检测
                    sample_results = detector.detect(image_path, text)

                    # 消融实验返回列表，但我们只需要第一个结果
                    if sample_results and len(sample_results) > 0:
                        result = sample_results[0]

                        # 构建预测结果
                        prediction = {
                            'uttid': sample_id,
                            'domain': domain,
                            'status': 'success',
                            'predicted_detailed_label': result.final_result.final_detailed_label,
                            'predicted_is_generated': result.final_result.final_is_generated,
                            'ground_truth': ground_truth,
                            'confidence': result.final_result.final_confidence,
                            'consensus_score': result.final_result.consensus_score,
                            'detailed_correct': result.final_result.final_detailed_label == ground_truth,
                            'binary_correct': result.final_result.final_is_generated == (ground_truth in ['AH', 'HA', 'AA']),
                            'processing_time': result.execution_time,
                            'evidence_summary': result.final_result.evidence_summary,
                            'image_path': image_path,
                            'caption': text
                        }

                        predictions.append(prediction)
                        processed_sample_ids.add(sample_id)
                        successful_samples += 1

                        logger.debug(f"样本 {sample_id} 处理完成: {result.final_result.final_detailed_label} (GT: {ground_truth})")

                        # 更新进度条描述
                        if pbar:
                            elapsed_time = time.time() - start_time
                            processed_count = successful_samples + error_samples
                            if processed_count > 0:
                                avg_time_per_sample = elapsed_time / processed_count
                                remaining_samples = len(test_samples) - sample_idx - 1
                                eta_seconds = remaining_samples * avg_time_per_sample

                                # 格式化ETA时间
                                if eta_seconds > 3600:
                                    hours = int(eta_seconds // 3600)
                                    minutes = int((eta_seconds % 3600) // 60)
                                    eta_str = f"{hours}h{minutes}m"
                                elif eta_seconds > 60:
                                    minutes = int(eta_seconds // 60)
                                    seconds = int(eta_seconds % 60)
                                    eta_str = f"{minutes}m{seconds}s"
                                else:
                                    eta_str = f"{int(eta_seconds)}s"

                                # 计算当前准确率
                                if processed_count > 0:
                                    current_detailed_acc = sum(1 for p in predictions if p.get('detailed_correct', False)) / processed_count
                                    current_binary_acc = sum(1 for p in predictions if p.get('binary_correct', False)) / processed_count
                                    pbar.set_description(
                                        f"{exp_name} | Acc: D{current_detailed_acc:.2f} B{current_binary_acc:.2f} | ETA: {eta_str}"
                                    )
                                else:
                                    pbar.set_description(f"{exp_name} | Processing...")

                        # 定期保存检查点
                        if successful_samples % checkpoint_interval == 0:
                            self._save_checkpoint(exp_name, sample_idx + 1, predictions, list(processed_sample_ids))
                            logger.info(f"进度保存: 已处理 {successful_samples} 个样本")

                    else:
                        logger.warning(f"样本 {sample_id} 没有返回结果")
                        error_samples += 1

                except Exception as e:
                    logger.error(f"处理样本 {sample_id} 时出错: {e}")
                    error_samples += 1
                    # 添加错误样本
                    prediction = {
                        'uttid': sample_id,
                        'domain': domain,
                        'status': 'error',
                        'predicted_detailed_label': 'AA',  # 默认预测
                        'predicted_is_generated': True,
                        'ground_truth': ground_truth,
                        'confidence': 0.5,
                        'consensus_score': 0.0,
                        'detailed_correct': False,
                        'binary_correct': False,
                        'processing_time': 0.0,
                        'evidence_summary': [],
                        'image_path': image_path,
                        'caption': text,
                        'error': str(e)
                    }
                    predictions.append(prediction)
                    processed_sample_ids.add(sample_id)

                    # 即使出错也保存检查点
                    if (successful_samples + error_samples) % checkpoint_interval == 0:
                        self._save_checkpoint(exp_name, sample_idx + 1, predictions, list(processed_sample_ids))

                # 更新进度条
                if pbar:
                    pbar.update(1)

            # 关闭进度条
            if pbar:
                pbar.close()

            # 计算统计信息
            total_samples = len(predictions)
            processed_samples = successful_samples

            if processed_samples > 0:
                detailed_correct_predictions = sum(1 for p in predictions if p.get('detailed_correct', False))
                binary_correct_predictions = sum(1 for p in predictions if p.get('binary_correct', False))
                total_confidence = sum(p.get('confidence', 0) for p in predictions)
                total_consensus = sum(p.get('consensus_score', 0) for p in predictions)
                total_processing_time = sum(p.get('processing_time', 0) for p in predictions)

                avg_confidence = total_confidence / processed_samples
                avg_consensus_score = total_consensus / processed_samples
                avg_processing_time = total_processing_time / processed_samples
            else:
                detailed_correct_predictions = 0
                binary_correct_predictions = 0
                avg_confidence = 0.0
                avg_consensus_score = 0.0
                avg_processing_time = 0.0

            # 按domain统计
            domain_stats = {}
            for prediction in predictions:
                domain = prediction.get('domain', 'unknown')
                if domain not in domain_stats:
                    domain_stats[domain] = {
                        'total': 0,
                        'correct_detailed': 0,
                        'correct_binary': 0,
                        'accuracy_detailed': 0.0,
                        'accuracy_binary': 0.0
                    }

                domain_stats[domain]['total'] += 1
                if prediction.get('detailed_correct', False):
                    domain_stats[domain]['correct_detailed'] += 1
                if prediction.get('binary_correct', False):
                    domain_stats[domain]['correct_binary'] += 1

            # 计算domain准确率
            for domain, stats in domain_stats.items():
                if stats['total'] > 0:
                    stats['accuracy_detailed'] = stats['correct_detailed'] / stats['total']
                    stats['accuracy_binary'] = stats['correct_binary'] / stats['total']

            # 构建完整实验结果
            experiment_result = {
                'experiment_info': {
                    'experiment_type': exp_name,
                    'dataset_dir': self.data_config.get('dataset_path', ''),
                    'domains': list(domain_stats.keys()),
                    'samples_per_domain': None,  # 可以后续计算
                    'timestamp': time.time(),
                    'total_samples': total_samples
                },
                'statistics': {
                    'total_samples': total_samples,
                    'processed_samples': processed_samples,
                    'successful_samples': successful_samples,
                    'error_samples': error_samples,
                    'detailed_correct_predictions': detailed_correct_predictions,
                    'binary_correct_predictions': binary_correct_predictions,
                    'detailed_accuracy': detailed_correct_predictions / processed_samples if processed_samples > 0 else 0.0,
                    'binary_accuracy': binary_correct_predictions / processed_samples if processed_samples > 0 else 0.0,
                    'avg_confidence': avg_confidence,
                    'avg_consensus_score': avg_consensus_score,
                    'avg_processing_time': avg_processing_time,
                    'domain_stats': domain_stats
                },
                'predictions': predictions
            }

            # 保存结果
            output_file = self.results_dir / f"{exp_name}_results.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(experiment_result, f, indent=2, ensure_ascii=False)

            # 删除检查点文件（实验成功完成）
            checkpoint_file = self._get_checkpoint_file(exp_name)
            if checkpoint_file.exists():
                checkpoint_file.unlink()
                logger.info("检查点文件已清理")

            total_time = time.time() - start_time
            logger.info(f"实验 {exp_name} 完成，耗时: {total_time:.2f}s，处理样本: {processed_samples}/{total_samples}")

            return {
                'experiment_name': exp_name,
                'config': config,
                'results_file': str(output_file),
                'statistics': experiment_result['statistics'],
                'total_time': total_time,
                'num_samples': total_samples,
                'status': 'success'
            }

        except Exception as e:
            total_time = time.time() - start_time
            logger.error(f"实验 {exp_name} 失败: {e}")

            # 确保进度条被关闭
            try:
                if pbar:
                    pbar.close()
            except:
                pass  # 忽略进度条关闭的错误

            return {
                'experiment_name': exp_name,
                'config': config,
                'results': [],
                'total_time': total_time,
                'num_samples': 0,
                'status': 'failed',
                'error': str(e)
            }

    def run_all_experiments(self, parallel: bool = True, max_workers: int = 4, resume: bool = False,
                           max_samples: int = None, samples_per_domain: int = None,
                           domains: List[str] = None, balance_classes: bool = None) -> Dict[str, Any]:
        """运行所有消融实验，支持断点续传"""
        logger.info("开始运行所有消融实验")

        # 加载测试数据
        test_samples = self.load_dataset(max_samples, samples_per_domain, domains, balance_classes)
        logger.info(f"加载了 {len(test_samples)} 个测试样本")

        if parallel:
            # 并行运行实验（注意：并行模式下断点续传可能不准确）
            logger.warning("并行模式下断点续传功能可能不准确，建议使用顺序模式")
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = []
                for exp_name, config in self.experiments_config.items():
                    future = executor.submit(self.run_single_experiment, exp_name, config, test_samples, resume)
                    futures.append((exp_name, future))

                results = {}
                for exp_name, future in futures:
                    try:
                        result = future.result(timeout=3600)  # 1小时超时
                        results[exp_name] = result
                    except Exception as e:
                        logger.error(f"实验 {exp_name} 执行异常: {e}")
                        results[exp_name] = {
                            'experiment_name': exp_name,
                            'status': 'failed',
                            'error': str(e)
                        }
        else:
            # 顺序运行实验
            results = {}
            for exp_name, config in self.experiments_config.items():
                results[exp_name] = self.run_single_experiment(exp_name, config, test_samples, resume)

        # 保存汇总结果
        self.save_summary_results(results)

        return results

    def save_summary_results(self, results: Dict[str, Any]):
        """保存实验汇总结果"""
        summary = {
            'timestamp': time.time(),
            'total_experiments': len(results),
            'successful_experiments': sum(1 for r in results.values() if r.get('status') == 'success'),
            'failed_experiments': sum(1 for r in results.values() if r.get('status') == 'failed'),
            'experiments': {}
        }

        for exp_name, result in results.items():
            summary['experiments'][exp_name] = {
                'status': result.get('status'),
                'total_time': result.get('total_time', 0),
                'num_samples': result.get('num_samples', 0),
                'results_file': result.get('results_file', None),
                'statistics': result.get('statistics', {}),
                'error': result.get('error', None)
            }

        summary_file = self.results_dir / "experiment_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        logger.info(f"实验汇总结果已保存到: {summary_file}")

    def _save_checkpoint(self, exp_name: str, current_index: int, predictions: List[Dict], processed_sample_ids: List[str]):
        """保存检查点"""
        checkpoint_data = {
            'experiment_name': exp_name,
            'current_index': current_index,
            'predictions': predictions,
            'processed_sample_ids': processed_sample_ids,
            'timestamp': datetime.now().isoformat(),
            'total_predictions': len(predictions)
        }

        checkpoint_file = self._get_checkpoint_file(exp_name)
        with open(checkpoint_file, 'w', encoding='utf-8') as f:
            json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)

        logger.debug(f"检查点已保存: {checkpoint_file}")

    def _load_checkpoint(self, exp_name: str) -> Optional[Dict]:
        """加载检查点"""
        checkpoint_file = self._get_checkpoint_file(exp_name)
        if not checkpoint_file.exists():
            return None

        try:
            with open(checkpoint_file, 'r', encoding='utf-8') as f:
                checkpoint_data = json.load(f)
            logger.info(f"从检查点恢复: 已处理 {len(checkpoint_data.get('predictions', []))} 个样本")
            return checkpoint_data
        except Exception as e:
            logger.warning(f"加载检查点失败: {e}")
            return None

    def _get_checkpoint_file(self, exp_name: str) -> Path:
        """获取检查点文件路径"""
        return self.results_dir / f"{exp_name}_checkpoint.json"

    def _find_existing_experiment(self, exp_name: str) -> Optional[Tuple[Path, Dict]]:
        """查找现有的实验结果"""
        results_file = self.results_dir / f"{exp_name}_results.json"
        if not results_file.exists():
            return None

        try:
            with open(results_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return results_file, data
        except Exception as e:
            logger.warning(f"加载现有实验结果失败: {e}")
            return None

    def run_evaluation(self):
        """运行评估流程"""
        logger.info("开始运行评估流程")
        return run_evaluation_pipeline(str(self.results_dir))


def create_default_config() -> Dict[str, Any]:
    """创建默认配置，与源代码保持一致"""
    return {
        'dataset_path': '/home/huiwei/fy/gzx/data/dataset',  # 数据集根目录路径
        'domains': ['general', 'doc', 'news', 'satellite'],  # 要加载的数据集类型
        'max_samples': 20,  # 最大样本数量，默认20个，与源代码一致
        'samples_per_domain': 20,  # 每个domain的最大样本数，默认20个，与源代码一致
        'balance_classes': True,  # 是否平衡各类别，确保每个类别样本数相同
        'evidence_db_path': 'evidence_database.json',  # 证据数据库路径
        'parallel_execution': True,  # 是否并行运行实验
        'max_workers': 4,  # 最大并行数
        'checkpoint_interval': 10,  # 检查点保存间隔（每N个样本保存一次）
        'random_seeds': [42, 123, 456, 789, 999],  # 随机种子用于多次运行
        'output_dir': 'ablation_experiments/results'  # 输出目录
    }

def run_single_ablation_experiment(experiment_name: str, config: Dict[str, Any] = None, resume: bool = False):
    """运行单个消融实验，支持断点续传"""
    if config is None:
        config = create_default_config()

    if resume:
        logger.info(f"=== 从断点恢复单个消融实验: {experiment_name} ===")
    else:
        logger.info(f"=== 开始单个消融实验: {experiment_name} ===")

    # 创建运行器
    runner = AblationExperimentRunner(
        data_config=config,
        evidence_db_path=config['evidence_db_path']
    )

    # 获取实验配置
    if experiment_name not in runner.experiments_config:
        logger.error(f"未知的实验名称: {experiment_name}")
        logger.info(f"可用的实验: {list(runner.experiments_config.keys())}")
        return None, None

    exp_config = runner.experiments_config[experiment_name]

    # 加载测试数据
    test_samples = runner.load_dataset(
        max_samples=config.get('max_samples'),
        samples_per_domain=config.get('samples_per_domain'),
        domains=config.get('domains'),
        balance_classes=config.get('balance_classes', True)
    )
    logger.info(f"加载了 {len(test_samples)} 个测试样本")

    # 运行单个实验
    experiment_result = runner.run_single_experiment(experiment_name, exp_config, test_samples, resume)

    logger.info(f"=== 单个消融实验完成: {experiment_name} ===")

    # 如果实验成功，返回结果和统计信息
    if experiment_result.get('status') == 'success':
        return experiment_result, experiment_result.get('statistics', {})
    else:
        return experiment_result, None

def run_ablation_pipeline(config: Dict[str, Any] = None, resume: bool = False):
    """运行完整的消融实验流程，支持断点续传"""
    if config is None:
        config = create_default_config()

    logger.info("=== 开始Chain-of-Discussion消融实验流程 ===")

    # 创建运行器
    runner = AblationExperimentRunner(
        data_config=config,
        evidence_db_path=config['evidence_db_path']
    )

    # 运行所有实验
    logger.info("第一阶段：运行所有消融实验")
    experiment_results = runner.run_all_experiments(
        parallel=config['parallel_execution'],
        max_workers=config['max_workers'],
        resume=resume,
        max_samples=config.get('max_samples'),
        samples_per_domain=config.get('samples_per_domain'),
        domains=config.get('domains'),
        balance_classes=config.get('balance_classes', True)
    )

    # 运行评估
    logger.info("第二阶段：评估实验结果")
    evaluation_results = runner.run_evaluation()

    logger.info("=== 消融实验流程完成 ===")

    return experiment_results, evaluation_results


if __name__ == "__main__":
    # 添加命令行参数，控制单个消融还是全部消融
    parser = argparse.ArgumentParser(description='运行Chain-of-Discussion消融实验')
    parser.add_argument('--experiment', type=str, default=None, help='单个消融实验名称')
    parser.add_argument('--list_experiments', action='store_true', help='列出所有可用的实验')
    parser.add_argument('--all', action='store_true', help='运行所有消融实验')
    parser.add_argument('--resume', action='store_true', help='从断点恢复实验')
    parser.add_argument('--max_samples', type=int, default=20, help='最大样本数量，默认20个（与源代码一致）')
    parser.add_argument('--samples_per_domain', type=int, default=20, help='每个domain的最大样本数，默认20个（与源代码一致）')
    parser.add_argument('--domains', nargs='+', default=None, help='要加载的数据集类型，默认所有')
    parser.add_argument('--no_balance', action='store_true', help='不平衡各类别样本')
    parser.add_argument('--checkpoint_interval', type=int, default=10, help='检查点保存间隔（每N个样本保存一次）')
    args = parser.parse_args()

    if args.list_experiments:
        # 列出所有可用实验
        config = create_default_config()
        runner = AblationExperimentRunner(data_config=config)
        print("可用的消融实验:")
        for exp_name in runner.experiments_config.keys():
            print(f"  - {exp_name}")
        exit(0)

    if args.experiment:
        # 运行单个消融实验
        config = create_default_config()
        config['checkpoint_interval'] = args.checkpoint_interval
        config['max_samples'] = args.max_samples
        config['samples_per_domain'] = args.samples_per_domain
        config['domains'] = args.domains if args.domains else config['domains']
        config['balance_classes'] = not args.no_balance

        # 如果设置了samples_per_domain且大于max_samples，自动调整max_samples
        if args.samples_per_domain and args.samples_per_domain > args.max_samples:
            num_domains = len(config['domains'])
            expected_total = args.samples_per_domain * num_domains
            config['max_samples'] = expected_total
            logger.info(f"由于samples_per_domain={args.samples_per_domain}，自动调整max_samples为{expected_total}")

        experiment_result, evaluation_results = run_single_ablation_experiment(args.experiment, config, args.resume)

        if experiment_result:
            # 打印结果
            print(f"\n=== 实验结果: {args.experiment} ===")
            status = experiment_result.get('status', 'unknown')
            time_taken = experiment_result.get('total_time', 0)
            num_samples = experiment_result.get('num_samples', 0)
            print(f"状态: {status}")
            print(".2f")
            print(f"样本数: {num_samples}")
            print(f"结果文件: {experiment_result.get('results_file', 'N/A')}")

            if status == 'success' and evaluation_results:
                print("统计信息:")
                print(f"  详细准确率: {evaluation_results.get('detailed_accuracy', 0):.4f}")
                print(f"  二元准确率: {evaluation_results.get('binary_accuracy', 0):.4f}")
                print(f"  平均置信度: {evaluation_results.get('avg_confidence', 0):.4f}")
                print(f"  平均共识分数: {evaluation_results.get('avg_consensus_score', 0):.4f}")

            if status == 'failed':
                print(f"错误: {experiment_result.get('error', '未知错误')}")

    elif args.all:
        # 运行完整的消融实验流程
        config = create_default_config()
        config['checkpoint_interval'] = args.checkpoint_interval
        config['max_samples'] = args.max_samples
        config['samples_per_domain'] = args.samples_per_domain
        config['domains'] = args.domains if args.domains else config['domains']
        config['balance_classes'] = not args.no_balance

        # 如果设置了samples_per_domain且大于max_samples，自动调整max_samples
        if args.samples_per_domain and args.samples_per_domain > args.max_samples:
            num_domains = len(config['domains'])
            expected_total = args.samples_per_domain * num_domains
            config['max_samples'] = expected_total
            logger.info(f"由于samples_per_domain={args.samples_per_domain}，自动调整max_samples为{expected_total}")

        experiment_results, evaluation_results = run_ablation_pipeline(config, args.resume)

        # 打印关键结果
        print("\n=== 实验执行汇总 ===")
        for exp_name, result in experiment_results.items():
            status = result.get('status', 'unknown')
            time_taken = result.get('total_time', 0)
            num_samples = result.get('num_samples', 0)
            results_file = result.get('results_file', 'N/A')
            print(f"{exp_name}: {status} - 耗时: {time_taken:.2f}s - 样本数: {num_samples} - 文件: {results_file}")

            if status == 'success' and 'statistics' in result:
                stats = result['statistics']
                print(f"  详细准确率: {stats.get('detailed_accuracy', 0):.4f}, 二元准确率: {stats.get('binary_accuracy', 0):.4f}")

    else:
        print("请使用以下选项之一:")
        print("  --list_experiments          列出所有可用实验")
        print("  --experiment <name>        运行单个实验")
        print("  --all                       运行所有实验")
        print("  --resume                    从断点恢复实验")
        print("  --max_samples <n>           最大样本数量（默认20，与源代码一致）")
        print("  --samples_per_domain <n>    每个domain的最大样本数（默认20，与源代码一致）")
        print("  --domains <list>            要加载的数据集类型")
        print("  --no_balance                不平衡各类别样本")
        print("  --checkpoint_interval <n>   检查点保存间隔（默认10）")
        print("\n示例:")
        print("  python run_ablation_experiments.py --list_experiments")
        print("  python run_ablation_experiments.py --experiment full_chain  # 使用默认20个样本")
        print("  python run_ablation_experiments.py --experiment full_chain --max_samples 100")
        print("  python run_ablation_experiments.py --experiment full_chain --samples_per_domain 25")
        print("  python run_ablation_experiments.py --experiment full_chain --domains general doc")
        print("  python run_ablation_experiments.py --all")
        print("  python run_ablation_experiments.py --all --max_samples 500 --resume")

    print("\n=== 详细结果已保存到 ablation_experiments/results/ 目录 ===")
