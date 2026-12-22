# Copyright (c) ModelScope Contributors. All rights reserved.
from collections import defaultdict
from typing import Any

from .inputs import TemplateInputs

__all__ = ['encode_task']


def encode_causal_lm(template, inputs: TemplateInputs) -> dict[str, Any]:
    return template._encode_truncated(inputs.chosen)


def encode_seq_cls(template, inputs: TemplateInputs) -> dict[str, Any]:
    chosen = inputs.chosen
    encoded = template._encode_truncated(chosen)
    if chosen.label is None:
        if template.is_training:
            raise ValueError('seq_cls training rows need a `label` (the class index, or the index '
                             'list for multi_label_classification); this row carries none. Label the '
                             'row, or run it as inference.')
        return encoded
    labels = chosen.label
    problem_type = template.config.problem_type
    if problem_type == 'single_label_classification':
        labels = int(labels)
    elif problem_type == 'multi_label_classification' and isinstance(labels, (list, tuple)):
        one_hot = [0.0] * template.config.num_labels
        for index in labels:
            one_hot[int(index)] = 1.0
        labels = one_hot
    encoded['labels'] = labels
    return encoded


def encode_embedding(template, inputs: TemplateInputs) -> dict[str, Any]:
    encoded = {}
    labels = []
    if template.is_training:
        anchor = inputs.chosen
        anchor_encoded = template._encode_truncated(anchor)
        for key, value in anchor_encoded.items():
            encoded[f'anchor_{key}'] = value
        positive = inputs.positive
        if isinstance(positive, list):
            if not positive:
                raise ValueError('An embedding row has an empty `positive` list: the positive leg '
                                 'is required (labels default to 1.0 off it), so encoding cannot '
                                 'proceed. Provide at least one positive message pair.')
            positive = positive[0]
        positive_encoded = template._encode_truncated(positive)
        for key, value in positive_encoded.items():
            encoded[f'positive_{key}'] = value
        labels.append(float(inputs.chosen.label) if inputs.chosen.label is not None else 1.0)

        all_negative_keys = set()
        for idx, negative in enumerate(inputs.negative):
            negative_encoded = template._encode_truncated(negative)
            tmp_negative_keys = set()
            for key, value in negative_encoded.items():
                negative_key = f'negative_{key}'
                all_negative_keys.add(negative_key)
                tmp_negative_keys.add(negative_key)
                if negative_key not in encoded:
                    encoded[negative_key] = [None] * idx
                encoded[negative_key].append(value)
            for missing_key in all_negative_keys - tmp_negative_keys:
                encoded[missing_key].append(None)
            labels.append(0.0)
        encoded['labels'] = labels
    else:
        encoded = template._encode_truncated(inputs.chosen)
        encoded.pop('labels', None)
    return encoded


def encode_reranker(template, inputs: TemplateInputs) -> dict[str, Any]:
    if template.is_training:
        chosen = inputs.chosen
        instruction = chosen.system
        encoded = defaultdict(list)
        labels = []
        if not inputs.positive and not inputs.negative:
            raise ValueError('A reranker training row has neither `positive` nor `negative` legs: '
                             'labels are 1 per positive and 0 per negative, so encoding cannot '
                             'proceed. Provide at least one positive or negative message pair.')
        for positive in inputs.positive:
            if instruction is not None and positive.system is None:
                positive.system = instruction
            positive.messages = chosen.messages + positive.messages
            positive.images = chosen.images + positive.images
            positive.audios = chosen.audios + positive.audios
            positive.videos = chosen.videos + positive.videos
            positive_encoded = template._encode_truncated(positive)
            labels.append(1)
            for key, value in positive_encoded.items():
                encoded[key].append(value)
        for negative in inputs.negative:
            if instruction is not None and negative.system is None:
                negative.system = instruction
            negative.messages = chosen.messages + negative.messages
            negative.images = chosen.images + negative.images
            negative.audios = chosen.audios + negative.audios
            negative.videos = chosen.videos + negative.videos
            negative_encoded = template._encode_truncated(negative)
            labels.append(0)
            for key, value in negative_encoded.items():
                encoded[key].append(value)
        encoded['labels'] = labels
    else:
        encoded = template._encode_truncated(inputs.chosen)
        encoded.pop('labels', None)
    return encoded


def encode_decision(template, inputs: TemplateInputs) -> dict[str, Any]:
    chosen = inputs.chosen
    encoded = template._encode_truncated(chosen)
    if template.is_training:
        target_probs = chosen.extra_kwargs.get('target_probs')
        if target_probs is None:
            raise ValueError('decision training rows need `target_probs` (the per-question gold '
                             'distributions); this row carries none. Label the row, or run it as inference.')
        encoded['target_probs'] = target_probs
    return encoded


TASK_ENCODERS = {
    'causal_lm': encode_causal_lm,
    'prm': encode_causal_lm,
    'seq_cls': encode_seq_cls,
    'embedding': encode_embedding,
    'reranker': encode_reranker,
    'generative_reranker': encode_reranker,
    'decision': encode_decision,
}


def encode_task(template, inputs: TemplateInputs) -> dict[str, Any]:
    encoder = TASK_ENCODERS.get(template.task_type)
    if encoder is None:
        raise ValueError(f'task_type: {template.task_type} is not supported.')
    return encoder(template, inputs)
