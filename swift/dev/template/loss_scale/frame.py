# Copyright (c) ModelScope Contributors. All rights reserved.
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ..utils import Context, ContextType
from .base import ALL_BASE_STRATEGY

_FRAME_RULES = {'base', 'ignore_thinking', 'ignore_empty_think', 'ignore_think_prefix'}
_THINKING_FRAMES = {'thinking_opener', 'thinking', 'thinking_end'}


@dataclass
class Frame:
    content: Context | list[Context] | dict[str, Any]
    context_type: str = ContextType.OTHER
    round_idx: int | None = None
    frame_type: str | None = None
    is_empty: bool = False
    loss: int | list[int] | None = None
    loss_scale: float | list[float] | None = None


class FrameLossScale:
    """Select rendered frames; explicit message and token weights remain authoritative."""

    is_binary = True

    def __init__(self, base_strategy: Literal['default', 'last_round', 'all'] = 'default', rules: Sequence[str] = ()):
        if base_strategy not in ALL_BASE_STRATEGY:
            raise ValueError(f'ALL_BASE_STRATEGY: {ALL_BASE_STRATEGY}, base_strategy: {base_strategy}')
        self.base_strategy = base_strategy
        self.rules = tuple(rules)

    @property
    def is_binary_loss_scale(self):
        return True

    def __call__(self, frames: list[Frame]):
        response_counts = Counter()
        for frame in frames:
            if frame.context_type == ContextType.RESPONSE:
                if frame.round_idx is None:
                    raise ValueError('A RESPONSE frame must declare round_idx.')
                if not frame.frame_type:
                    raise ValueError('A RESPONSE frame must declare frame_type.')
                response_counts[frame.round_idx] += 1
            elif (self.base_strategy == 'last_round' and frame.context_type == ContextType.SUFFIX
                  and frame.round_idx is None):
                raise ValueError('A SUFFIX frame must declare round_idx with last_round supervision.')

        last_round_idx = max(response_counts, default=None)
        response_indices = defaultdict(int)
        res_context_list = []
        res_loss_scale = []
        for frame in frames:
            loss = loss_scale = None
            if frame.context_type == ContextType.RESPONSE:
                span_idx = response_indices[frame.round_idx]
                response_indices[frame.round_idx] += 1
                loss = self._override(frame.loss, span_idx, response_counts[frame.round_idx], 'loss', frame.round_idx)
                loss_scale = self._override(frame.loss_scale, span_idx, response_counts[frame.round_idx], 'loss_scale',
                                            frame.round_idx)
            content = frame.content
            contexts = content if isinstance(
                content, list) and not (len(content) > 0 and isinstance(content[0], int)) else [content]
            for item in contexts:
                new_context, weight = self._apply_one(frame, item, loss, loss_scale, last_round_idx)
                res_context_list += new_context
                res_loss_scale += weight
        return res_context_list, res_loss_scale

    @staticmethod
    def _override(value, span_idx: int, span_count: int, name: str, round_idx: int):
        if not isinstance(value, list):
            return value
        if len(value) != span_count:
            raise ValueError(f'{name} list has {len(value)} values for round {round_idx}, expected {span_count}')
        return value[span_idx]

    def _apply_one(self, frame: Frame, context, loss, loss_scale, last_round_idx):
        if isinstance(context, dict) and 'loss_scale' in context:
            token_ids = context['token_ids']
            token_weights = context['loss_scale']
            if len(token_ids) != len(token_weights):
                raise ValueError('TITO token_ids and loss_scale must have the same length')
            return [[token] for token in token_ids], list(token_weights)
        if isinstance(context, dict) and 'token_ids' in context:
            context = context['token_ids']
        is_assistant = frame.context_type in {ContextType.RESPONSE, ContextType.SUFFIX}
        if loss is None:
            selected = (
                self.base_strategy == 'all' or (self.base_strategy == 'default' and is_assistant)
                or (self.base_strategy == 'last_round' and is_assistant and frame.round_idx == last_round_idx))
        else:
            selected = bool(loss)
        if not selected:
            return [context], [0.0]
        if loss_scale is not None:
            return [context], [float(loss_scale)]
        weight = 1.0
        if 'ignore_thinking' in self.rules and frame.frame_type in _THINKING_FRAMES:
            weight = 0.0
        if 'ignore_empty_think' in self.rules and frame.frame_type in _THINKING_FRAMES and frame.is_empty:
            weight = 0.0
        if 'ignore_think_prefix' in self.rules and frame.frame_type == 'thinking_opener':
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
