# Copyright (c) ModelScope Contributors. All rights reserved.
import os
from typing import Any

import numpy as np
import torch

__all__ = ['TemplateCollator']


class TemplateCollator:
    """Legacy HF batch collator for export tools; training uses ``InputProcessor``."""

    def __init__(self, template):
        self.template = template

    def collate(self, batch: list[dict[str, Any]], *, padding_to: int | None = None) -> dict[str, Any]:
        if self.template.packing and isinstance(batch[0], list):
            batch = [row for group in batch for row in group]
        task_type = self.template.task_type
        if task_type in {'causal_lm', 'prm'}:
            res = self.template._data_collator(batch, padding_to=padding_to)
        elif task_type == 'seq_cls':
            res = self._seq_cls_data_collator(batch, padding_to=padding_to)
        elif task_type == 'embedding':
            res = self._embedding_data_collator(batch, padding_to=padding_to)
        elif task_type in {'reranker', 'generative_reranker'}:
            res = self._reranker_data_collator(batch, padding_to=padding_to)
        elif task_type == 'decision':
            res = self._decision_data_collator(batch, padding_to=padding_to)
        else:
            raise ValueError(f'task_type: {task_type} is not supported.')
        if not self.template.remove_unused_columns:
            extra_kwargs = [b['_extra_kwargs'] for b in batch if b.get('_extra_kwargs') is not None]
            extra_kwargs = self.template._rows_to_batched(extra_kwargs)
            res.update({k: v for k, v in extra_kwargs.items() if k not in res})
        return res

    @staticmethod
    def _fetch_inputs_startswith(batch: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
        new_batch = []
        for inputs in batch:
            new_inputs = {}
            for key, value in inputs.items():
                if key.startswith(prefix):
                    new_inputs[key[len(prefix):]] = value
            new_batch.append(new_inputs)
        return new_batch

    def _embedding_data_collator(self,
                                 batch: list[dict[str, Any]],
                                 *,
                                 padding_to: int | None = None) -> dict[str, Any]:
        labels = []
        new_batch = []
        for row in batch:
            if 'input_ids' in row:
                new_batch += [row]
            else:
                keys = [key for key in row if 'negative' in key]
                max_neg = None
                for key in keys:
                    value_list = row[key]
                    suffix = key[len('negative_'):]
                    max_neg = len(value_list)
                    for index, value in enumerate(value_list):
                        row[f'negative{index}_{suffix}'] = value
                    row.pop(key)
                indexes = ['anchor_', 'positive_']
                if max_neg is not None:
                    for index in range(max_neg):
                        indexes.append(f'negative{index}_')
                for prefix in indexes:
                    new_batch += self._fetch_inputs_startswith([row], prefix)
            labels.extend(row.get('labels', []))
        res = self.template._data_collator(new_batch, padding_to=padding_to)
        if labels:
            res['labels'] = torch.tensor(labels, dtype=torch.float32)
        return res

    def _reranker_data_collator(self,
                                batch: list[dict[str, Any]],
                                *,
                                padding_to: int | None = None) -> dict[str, Any]:
        if self.template.is_training:
            if not hasattr(self.template, 'random_state'):
                self.template.random_state = np.random.RandomState(42)
            max_positive_samples = int(os.environ.get('MAX_POSITIVE_SAMPLES', '1'))
            max_negative_samples = int(os.environ.get('MAX_NEGATIVE_SAMPLES', '7'))
            labels_list = []
            new_batch = []
            for row in batch:
                labels = row.pop('labels', None)
                positive_num = sum(labels)
                negative_num = len(labels) - positive_num
                max_positive = min(positive_num, max_positive_samples)
                max_negative = min(negative_num, max_negative_samples)
                for index in self.template.random_state.choice(positive_num, max_positive, replace=False):
                    new_batch.append({
                        key: row[key][index]
                        for key in row if isinstance(row[key], list) and row[key][index] is not None
                    })
                    labels_list.append(1)
                    for negative_index in self.template.random_state.choice(
                            negative_num, max_negative, replace=False):
                        new_batch.append({
                            key: row[key][negative_index + positive_num]
                            for key in row
                            if isinstance(row[key], list) and row[key][negative_index + positive_num] is not None
                        })
                        labels_list.append(0)
            res = self.template._data_collator(new_batch, padding_to=padding_to)
            if labels_list:
                res['labels'] = torch.tensor(labels_list, dtype=torch.long)
        else:
            res = self.template._data_collator(batch, padding_to=padding_to)
        return res

    def _seq_cls_data_collator(self,
                               batch: list[dict[str, Any]],
                               *,
                               padding_to: int | None = None) -> dict[str, Any]:
        labels = [row.pop('labels') for row in batch if row.get('labels') is not None]
        res = self.template._data_collator(batch, padding_to=padding_to)
        if labels:
            problem_type = self.template.config.problem_type
            if problem_type == 'regression':
                labels = torch.tensor(labels, dtype=torch.float32)
            elif problem_type == 'multi_label_classification':
                one_hot_labels = torch.zeros((len(labels), self.template.config.num_labels), dtype=torch.float32)
                for index, label in enumerate(labels):
                    one_hot_labels[index, label] = 1
                labels = one_hot_labels
            else:
                labels = torch.tensor(labels, dtype=torch.long)
            res['labels'] = labels
        return res

    def _decision_data_collator(self,
                                batch: list[dict[str, Any]],
                                *,
                                padding_to: int | None = None) -> dict[str, Any]:
        record_metas = [row.pop('decision_meta', None) for row in batch]
        record_targets = [row.pop('target_probs', None) for row in batch]
        res = self.template._data_collator(batch, padding_to=padding_to)
        flat: dict[str, Any] = {
            'record_index': [],
            'n_options': [],
            'kinds': [],
            'question_spans': [],
            'option_spans': [],
            'counts': [],
        }
        max_opt = 0
        for record_index, meta in enumerate(record_metas):
            self.template._extract_extra_decision_meta(meta, record_index, flat)
            if meta is None:
                continue
            n_options = [int(value) for value in (meta.get('n_options') or [])]
            num_questions = len(n_options)
            flat['counts'].append(num_questions)
            flat['record_index'].extend([record_index] * num_questions)
            flat['n_options'].extend(n_options)
            flat['kinds'].extend(meta.get('kinds') or [])
            flat['question_spans'].extend(meta.get('question_spans') or [])
            flat['option_spans'].extend(meta.get('option_spans') or [])
            if num_questions:
                max_opt = max(max_opt, max(n_options))
        flat['max_opt'] = max_opt
        padding_side = self.template.padding_side if self.template.is_training else 'left'
        flat['left_padding'] = padding_side == 'left'
        attention_mask = res.get('attention_mask')
        if isinstance(attention_mask, torch.Tensor):
            flat['seq_lens'] = attention_mask.sum(dim=-1).tolist()
        else:
            flat['seq_lens'] = None
        res['decision_meta'] = flat
        if not all(target is None for target in record_targets) and max_opt > 0:
            rows: list[list[float]] = []
            for targets in record_targets:
                if targets is None:
                    continue
                for question in targets:
                    row = [0.0] * max_opt
                    size = min(len(question), max_opt)
                    row[:size] = [float(value) for value in question[:size]]
                    rows.append(row)
            if rows:
                res['labels'] = torch.tensor(rows, dtype=torch.float32)
        return res
