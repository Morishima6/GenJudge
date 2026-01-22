#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
消融实验数据加载和预处理
加载测试数据集，提取ground truth标签，进行数据增强等
"""

import os
import json
import random
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class DatasetSample:
    """数据集样本"""
    image_path: str
    text: str
    ground_truth: str  # HH/AH/HA/AA
    sample_id: str
    metadata: Dict[str, Any] = None


class AblationDataLoader:
    """消融实验数据加载器"""

    def __init__(self, dataset_root: str = "../data/dataset", use_merged_dataset: bool = True):
        self.dataset_root = Path(dataset_root)
        self.use_merged_dataset = use_merged_dataset

        # 数据集类型
        self.domains = ['general', 'doc', 'news', 'satellite']

        # 类别映射
        self.class_mapping = {
            'HH': 'human_human',
            'AH': 'ai_human',
            'HA': 'human_ai',
            'AA': 'ai_ai'
        }

        # 反向映射
        self.reverse_mapping = {v: k for k, v in self.class_mapping.items()}

        # 合并数据集路径
        self.merged_dataset_path = self.dataset_root / "merged_dataset.json"

    def load_dataset(self, domains: List[str] = None, max_samples: int = None,
                    balance_classes: bool = True, samples_per_domain: int = None) -> List[DatasetSample]:
        """加载数据集

        Args:
            domains: 要加载的数据集类型，默认加载所有 ['general', 'doc', 'news', 'satellite']
            max_samples: 最大样本数量
            balance_classes: 是否平衡各类别
            samples_per_domain: 每个domain的最大样本数
        """
        samples = []

        if domains is None:
            domains = self.domains

        if self.use_merged_dataset and self.merged_dataset_path.exists():
            # 使用合并数据集
            samples = self._load_from_merged_dataset(domains, samples_per_domain)
        else:
            # 使用传统目录结构
            samples = self._load_from_directory_structure(domains)

        if not samples:
            logger.warning("没有加载到任何样本，使用默认样本")
            return self._get_default_samples()

        logger.info(f"加载了 {len(samples)} 个原始样本")

        # 数据平衡（可选）
        if balance_classes:
            samples = self._balance_classes(samples)

        # 限制样本数量
        if max_samples and len(samples) > max_samples:
            samples = random.sample(samples, max_samples)

        # 打乱顺序
        random.shuffle(samples)

        logger.info(f"最终数据集包含 {len(samples)} 个样本")
        return samples

    def _load_from_merged_dataset(self, domains: List[str], samples_per_domain: int = None) -> List[DatasetSample]:
        """从合并的数据集中加载数据"""
        samples = []

        try:
            with open(self.merged_dataset_path, 'r', encoding='utf-8') as f:
                all_data = json.load(f)
        except Exception as e:
            logger.error(f"加载合并数据集失败: {e}")
            return samples

        # 按domain分组
        domain_data = {domain: [] for domain in domains}
        for sample in all_data:
            sample_domain = sample.get('domain')
            if sample_domain in domains:
                domain_data[sample_domain].append(sample)

        # 为每个domain选择样本
        for domain in domains:
            domain_samples = domain_data[domain]

            if samples_per_domain and len(domain_samples) > samples_per_domain:
                selected_samples = random.sample(domain_samples, samples_per_domain)
            else:
                selected_samples = domain_samples

            # 转换为DatasetSample格式
            for sample in selected_samples:
                # 从合并数据集中获取图像路径，需要转换为绝对路径
                relative_image_path = sample.get('image', sample.get('image_path', ''))
                if relative_image_path:
                    image_path = str(self.dataset_root / relative_image_path)
                else:
                    image_path = ''

                text = sample.get('caption', sample.get('text', ''))

                # 从uttid中提取标签，如"doc_AA_00000" -> "AA"
                uttid = sample.get('uttid', '')
                label = 'HH'  # 默认值
                if '_' in uttid:
                    parts = uttid.split('_')
                    if len(parts) >= 2:
                        potential_label = parts[-2]  # 倒数第二个部分通常是标签
                        if potential_label in ['HH', 'AH', 'HA', 'AA']:
                            label = potential_label

                dataset_sample = DatasetSample(
                    image_path=image_path,
                    text=text,
                    ground_truth=label,
                    sample_id=f"{domain}_{label}_{Path(image_path).stem}",
                    metadata={
                        'domain': domain,
                        'original_sample': sample
                    }
                )
                samples.append(dataset_sample)

            logger.info(f"从 {domain} 数据集中加载了 {len(selected_samples)} 个样本")

        return samples

    def _load_from_directory_structure(self, domains: List[str]) -> List[DatasetSample]:
        """从传统目录结构中加载数据"""
        samples = []

        for domain in domains:
            domain_path = self.dataset_root / domain
            if not domain_path.exists():
                logger.warning(f"数据集目录不存在: {domain_path}")
                continue

            image_dir = domain_path / "image"
            text_dir = domain_path / "text"

            if not image_dir.exists() or not text_dir.exists():
                logger.warning(f"数据集 {domain} 的图像或文本目录不存在")
                continue

            # 扫描所有类别
            for class_label, class_dir in self.class_mapping.items():
                class_path = image_dir / class_dir
                if not class_path.exists():
                    continue

                # 获取该类别下的所有图像文件
                image_files = list(class_path.glob("*.png")) + list(class_path.glob("*.jpg")) + list(class_path.glob("*.jpeg"))

                for image_file in image_files:
                    # 构造对应的文本文件路径
                    text_file = text_dir / class_dir / f"{image_file.stem}.txt"

                    if not text_file.exists():
                        continue

                    # 读取文本内容
                    try:
                        with open(text_file, 'r', encoding='utf-8') as f:
                            text_content = f.read().strip()
                    except Exception as e:
                        logger.warning(f"读取文本文件失败 {text_file}: {e}")
                        continue

                    # 创建样本
                    sample = DatasetSample(
                        image_path=str(image_file),
                        text=text_content,
                        ground_truth=class_label,
                        sample_id=f"{domain}_{class_label}_{image_file.stem}",
                        metadata={
                            'domain': domain,
                            'class_dir': class_dir,
                            'image_size': image_file.stat().st_size,
                            'text_length': len(text_content)
                        }
                    )
                    samples.append(sample)

        return samples

    def _balance_classes(self, samples: List[DatasetSample]) -> List[DatasetSample]:
        """平衡各类别的样本数量"""
        # 统计各类别数量
        class_counts = {}
        for sample in samples:
            class_counts[sample.ground_truth] = class_counts.get(sample.ground_truth, 0) + 1

        min_count = min(class_counts.values())
        logger.info(f"各类别原始数量: {class_counts}，最小类别数量: {min_count}")

        # 对每个类别进行下采样
        balanced_samples = []
        class_samples = {}

        # 按类别分组
        for sample in samples:
            if sample.ground_truth not in class_samples:
                class_samples[sample.ground_truth] = []
            class_samples[sample.ground_truth].append(sample)

        # 从每个类别中随机选择min_count个样本
        for class_label, class_sample_list in class_samples.items():
            if len(class_sample_list) > min_count:
                selected_samples = random.sample(class_sample_list, min_count)
            else:
                selected_samples = class_sample_list
            balanced_samples.extend(selected_samples)

        logger.info(f"平衡后各类别数量: {min_count} per class")
        return balanced_samples

    def _get_default_samples(self) -> List[DatasetSample]:
        """获取默认测试样本（当数据集不存在时使用）"""
        logger.info("使用默认测试样本")

        return [
            DatasetSample(
                image_path="../data/dataset/general/image/fake/general_AH_00000.png",
                text="a portrait of a female robot made from code, very intricate details, octane render, 8 k, trending on artstation",
                ground_truth="AH",
                sample_id="default_AH_1",
                metadata={"source": "default", "domain": "general"}
            ),
            DatasetSample(
                image_path="../data/dataset/general/image/real/general_HH_00001.png",
                text="A realistic photograph of a cat sitting on a windowsill",
                ground_truth="HH",
                sample_id="default_HH_1",
                metadata={"source": "default", "domain": "general"}
            ),
            DatasetSample(
                image_path="../data/dataset/general/image/fake/general_AA_00002.png",
                text="A futuristic cityscape with flying cars and neon lights, generated by AI",
                ground_truth="AA",
                sample_id="default_AA_1",
                metadata={"source": "default", "domain": "general"}
            ),
            DatasetSample(
                image_path="../data/dataset/general/image/real/general_HA_00003.png",
                text="This image shows a beautiful sunset over the ocean, but the description was written by an AI assistant.",
                ground_truth="HA",
                sample_id="default_HA_1",
                metadata={"source": "default", "domain": "general"}
            )
        ]

    def get_class_distribution(self, samples: List[DatasetSample]) -> Dict[str, int]:
        """获取类别分布"""
        distribution = {}
        for sample in samples:
            distribution[sample.ground_truth] = distribution.get(sample.ground_truth, 0) + 1
        return distribution

    def get_domain_distribution(self, samples: List[DatasetSample]) -> Dict[str, int]:
        """获取domain分布"""
        distribution = {}
        for sample in samples:
            domain = sample.metadata.get('domain', 'unknown')
            distribution[domain] = distribution.get(domain, 0) + 1
        return distribution

    def split_dataset(self, samples: List[DatasetSample], train_ratio: float = 0.7,
                     val_ratio: float = 0.15, test_ratio: float = 0.15,
                     stratify_by_domain: bool = True) -> Tuple[List[DatasetSample], List[DatasetSample], List[DatasetSample]]:
        """将数据集分割为训练/验证/测试集"""
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("训练/验证/测试比例之和必须等于1")

        if stratify_by_domain:
            # 按domain分别分割以保持domain平衡
            return self._split_by_domain(samples, train_ratio, val_ratio, test_ratio)
        else:
            # 按类别分别分割以保持平衡
            return self._split_by_class(samples, train_ratio, val_ratio, test_ratio)

    def _split_by_domain(self, samples: List[DatasetSample], train_ratio: float, val_ratio: float, test_ratio: float) -> Tuple[List[DatasetSample], List[DatasetSample], List[DatasetSample]]:
        """按domain分割数据集"""
        train_samples, val_samples, test_samples = [], [], []

        domain_samples = {}
        for sample in samples:
            domain = sample.metadata.get('domain', 'unknown')
            if domain not in domain_samples:
                domain_samples[domain] = []
            domain_samples[domain].append(sample)

        for domain, domain_sample_list in domain_samples.items():
            random.shuffle(domain_sample_list)
            n_samples = len(domain_sample_list)

            n_train = int(n_samples * train_ratio)
            n_val = int(n_samples * val_ratio)

            train_samples.extend(domain_sample_list[:n_train])
            val_samples.extend(domain_sample_list[n_train:n_train + n_val])
            test_samples.extend(domain_sample_list[n_train + n_val:])

        logger.info(f"数据集按domain分割完成: 训练集{len(train_samples)}, 验证集{len(val_samples)}, 测试集{len(test_samples)}")
        return train_samples, val_samples, test_samples

    def _split_by_class(self, samples: List[DatasetSample], train_ratio: float, val_ratio: float, test_ratio: float) -> Tuple[List[DatasetSample], List[DatasetSample], List[DatasetSample]]:
        """按类别分割数据集"""
        train_samples, val_samples, test_samples = [], [], []

        class_samples = {}
        for sample in samples:
            if sample.ground_truth not in class_samples:
                class_samples[sample.ground_truth] = []
            class_samples[sample.ground_truth].append(sample)

        for class_label, class_sample_list in class_samples.items():
            random.shuffle(class_sample_list)
            n_samples = len(class_sample_list)

            n_train = int(n_samples * train_ratio)
            n_val = int(n_samples * val_ratio)

            train_samples.extend(class_sample_list[:n_train])
            val_samples.extend(class_sample_list[n_train:n_train + n_val])
            test_samples.extend(class_sample_list[n_train + n_val:])

        logger.info(f"数据集按类别分割完成: 训练集{len(train_samples)}, 验证集{len(val_samples)}, 测试集{len(test_samples)}")
        return train_samples, val_samples, test_samples

    def create_hard_samples_subset(self, samples: List[DatasetSample], criteria: Dict[str, Any] = None) -> List[DatasetSample]:
        """创建困难样本子集"""
        if not criteria:
            criteria = {
                'min_text_length': 50,
                'max_text_length': 200,
                'include_contradictions': True
            }

        hard_samples = []

        for sample in samples:
            is_hard = False

            # 检查文本长度
            text_len = len(sample.text)
            if text_len >= criteria.get('min_text_length', 0) and text_len <= criteria.get('max_text_length', float('inf')):
                is_hard = True

            # 检查是否包含矛盾特征（可选）
            if criteria.get('include_contradictions', False):
                contradiction_keywords = ['but', 'however', 'although', 'despite', 'while']
                if any(keyword in sample.text.lower() for keyword in contradiction_keywords):
                    is_hard = True

            if is_hard:
                hard_samples.append(sample)

        logger.info(f"筛选出 {len(hard_samples)} 个困难样本")
        return hard_samples

    def save_dataset_info(self, samples: List[DatasetSample], filename: str = "dataset_info.json"):
        """保存数据集信息"""
        info = {
            'total_samples': len(samples),
            'class_distribution': self.get_class_distribution(samples),
            'domain_distribution': self.get_domain_distribution(samples),
            'samples': [
                {
                    'sample_id': s.sample_id,
                    'ground_truth': s.ground_truth,
                    'domain': s.metadata.get('domain', 'unknown'),
                    'text_length': len(s.text),
                    'image_path': s.image_path,
                    'metadata': s.metadata
                }
                for s in samples
            ]
        }

        output_path = Path("ablation_experiments") / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=2, ensure_ascii=False)

        logger.info(f"数据集信息已保存到: {output_path}")

    def load_ground_truths(self, samples: List[DatasetSample]) -> Dict[str, str]:
        """为评估准备ground truth字典"""
        return {sample.sample_id: sample.ground_truth for sample in samples}


def create_bootstrap_samples(samples: List[DatasetSample], n_bootstrap: int = 5,
                           sample_size: int = None) -> List[List[DatasetSample]]:
    """创建自举样本用于统计显著性检验"""
    if sample_size is None:
        sample_size = len(samples)

    bootstrap_sets = []
    for i in range(n_bootstrap):
        bootstrap_sample = random.choices(samples, k=sample_size)
        bootstrap_sets.append(bootstrap_sample)

    return bootstrap_sets


def validate_dataset_integrity(samples: List[DatasetSample]) -> Dict[str, Any]:
    """验证数据集完整性"""
    validation_results = {
        'total_samples': len(samples),
        'missing_images': 0,
        'missing_texts': 0,
        'invalid_labels': 0,
        'valid_samples': 0
    }

    valid_samples = []
    for sample in samples:
        is_valid = True

        # 检查图像文件是否存在
        if not Path(sample.image_path).exists():
            validation_results['missing_images'] += 1
            is_valid = False

        # 检查文本是否为空
        if not sample.text.strip():
            validation_results['missing_texts'] += 1
            is_valid = False

        # 检查标签是否有效
        if sample.ground_truth not in ['HH', 'AH', 'HA', 'AA']:
            validation_results['invalid_labels'] += 1
            is_valid = False

        if is_valid:
            validation_results['valid_samples'] += 1
            valid_samples.append(sample)

    logger.info(f"数据集验证完成: {validation_results}")
    return validation_results


if __name__ == "__main__":
    # 测试数据加载器
    loader = AblationDataLoader()

    # 加载数据集
    samples = loader.load_dataset(max_samples=100)

    # 验证数据集
    validation = validate_dataset_integrity(samples)
    print(f"数据集验证结果: {validation}")

    # 显示类别分布
    distribution = loader.get_class_distribution(samples)
    print(f"类别分布: {distribution}")

    # 保存数据集信息
    loader.save_dataset_info(samples)
