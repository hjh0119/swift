# Copyright (c) ModelScope Contributors. All rights reserved.
from collections.abc import Sequence
from typing import Literal

from ..utils import ContextType, Message, Messages
from .base import ALL_BASE_STRATEGY

_FRAME_RULES = {'base', 'ignore_thinking', 'ignore_empty_think', 'ignore_think_prefix'}
_THINKING_FRAMES = {'thinking_opener', 'thinking', 'thinking_end'}


class FrameLossScale:
    """Structured supervision for frame templates.

    Frame templates own protocol boundaries, so this policy only selects rounds/frames and
    applies message-level overrides. Text matching rules deliberately do not run here.
    """

    is_binary = True

    def __init__(self, base_strategy: Literal['default', 'last_round', 'all'] = 'default',
                 rules: Sequence[str] = ()):
        if base_strategy not in ALL_BASE_STRATEGY:
            raise ValueError(f'ALL_BASE_STRATEGY: {ALL_BASE_STRATEGY}, base_strategy: {base_strategy}')
        self.base_strategy = base_strategy
        self.rules = tuple(rules)

    @property
    def is_binary_loss_scale(self):
        return True

    def __call__(self,
                 context_list: list,
                 context_types: list[ContextType],
                 rounds: list[tuple[Messages, Message | None]],
                 *,
                 round_indices: list[int] | None = None,
                 frame_types: list[str | None] | None = None,
                 frame_empty: list[bool] | None = None,
                 **kwargs):
        size = len(context_list)
        round_indices = round_indices or [None] * size
        frame_types = frame_types or [None] * size
        frame_empty = frame_empty or [False] * size
        if not (len(round_indices) == len(frame_types) == len(frame_empty) == size):
            raise ValueError('round_indices, frame_types and frame_empty must align with context_list')
        last_round_idx = len(rounds) - 1
        next_round_idx = 0
        response_span_counts = {}
        res_context_list = []
        res_loss_scale = []
        for context, context_type, round_idx, frame_type, is_empty in zip(
                context_list, context_types, round_indices, frame_types, frame_empty):
            loss = loss_scale = None
            if context_type == ContextType.RESPONSE:
                if round_idx is None:
                    round_idx = next_round_idx
                    next_round_idx += 1
                if round_idx >= len(rounds) or rounds[round_idx][1] is None:
                    raise ValueError(f'Response context has no assistant message at round {round_idx}.')
                response_message = rounds[round_idx][1]
                span_idx = response_span_counts.get(round_idx, 0)
                response_span_counts[round_idx] = span_idx + 1
                loss = response_message.get('loss')
                loss_scale = response_message.get('loss_scale')
                if isinstance(loss, list):
                    if span_idx >= len(loss):
                        raise ValueError(f'loss list has {len(loss)} values for round {round_idx}, span {span_idx}')
                    loss = loss[span_idx]
                if isinstance(loss_scale, list):
                    if span_idx >= len(loss_scale):
                        raise ValueError(
                            f'loss_scale list has {len(loss_scale)} values for round {round_idx}, span {span_idx}')
                    loss_scale = loss_scale[span_idx]
            contexts = context if isinstance(context, list) and not (
                len(context) > 0 and isinstance(context[0], int)) else [context]
            for item in contexts:
                new_context, weight = self._apply_one(
                    item, context_type, round_idx, frame_type, is_empty, loss, loss_scale, last_round_idx)
                res_context_list += new_context
                res_loss_scale += weight
        return res_context_list, res_loss_scale

    def _apply_one(self, context, context_type, round_idx, frame_type, is_empty, loss, loss_scale,
                   last_round_idx):
        if isinstance(context, dict) and 'loss_scale' in context:
            return [[token] for token in context['token_ids']], list(context['loss_scale'])
        if isinstance(context, dict) and 'token_ids' in context:
            context = context['token_ids']
        is_assistant = context_type in {ContextType.RESPONSE, ContextType.SUFFIX}
        selected = loss or (loss is None and
                            (self.base_strategy == 'all' or
                             (self.base_strategy == 'default' and is_assistant) or
                             (self.base_strategy == 'last_round' and is_assistant
                              and round_idx == last_round_idx)))
        if not selected:
            return [context], [0.0]
        if loss_scale is not None:
            return [context], [float(loss_scale)]
        weight = 1.0
        if 'ignore_thinking' in self.rules and frame_type in _THINKING_FRAMES:
            weight = 0.0
        if 'ignore_empty_think' in self.rules and frame_type in _THINKING_FRAMES and is_empty:
            weight = 0.0
        if 'ignore_think_prefix' in self.rules and frame_type == 'thinking_opener':
            weight = 0.0
        return [context], [weight]


def get_frame_loss_scale(loss_scale: str) -> FrameLossScale:
    parts = loss_scale.split('+')
    if parts[0] in ALL_BASE_STRATEGY:
        base_strategy = parts[0]
        names = parts[1:] or ['base']
    else:
        base_strategy = 'default'
        names = parts
    unknown = [name for name in names if name not in _FRAME_RULES]
    if unknown:
        raise ValueError(f'Frame templates do not support text-matching loss_scale segment(s) {unknown} '
                         f'in {loss_scale!r}; supported: {sorted(_FRAME_RULES)}')
    return FrameLossScale(base_strategy, names)
