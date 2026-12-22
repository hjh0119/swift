# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
from typing import List, Literal, Optional, Tuple

from ..utils import ContextType, Message, Messages, merge_query_messages
from .utils import calculate_loss_scale

ALL_BASE_STRATEGY = ['default', 'last_round', 'all']


class LossScale:
    """Weigh which rendered parts contribute to the loss.

    ``base_strategy``: ``'default'`` (assistant responses only), ``'last_round'`` (last response only),
    ``'all'`` (everything). ``is_binary=True`` means weights are only 0/1 and live in ``labels``
    (-100 masks); otherwise a per-token ``loss_scale`` field is emitted for a weighted loss.
    """

    is_binary = True

    def __init__(self, base_strategy: Literal['default', 'last_round', 'all'] = 'default'):
        if base_strategy not in ALL_BASE_STRATEGY:
            raise ValueError(f'ALL_BASE_STRATEGY: {ALL_BASE_STRATEGY}, base_strategy: {base_strategy}')
        self.base_strategy = base_strategy

    def get_loss_scale(self, context: str, **kwargs) -> Tuple[List[str], List[float]]:
        """Split one context into (parts, weights); the base keeps it whole at weight 1."""
        return [context], [1.0]

    def __call__(self, context_list: list[str], context_types: list[ContextType],
                 rounds: list[tuple[Messages, Message | None]], **kwargs) -> tuple[list[str], list[float]]:
        """Weigh the rendered conversation; returns ``(contexts, weights)`` aligned 1:1.

        A RESPONSE segment maps to one ``(query_messages, response_message)`` round, whose
        per-message ``loss`` / ``loss_scale`` override the strategy: ``loss=1`` forces training,
        ``loss=0`` forces masking, ``None`` defers to ``base_strategy``. Segments may split.
        """
        res_context_list = []
        res_loss_scale = []
        round_idx = 0
        last_round_idx = len(rounds) - 1
        for context, context_type in zip(context_list, context_types):
            is_last_round = round_idx >= last_round_idx
            query, loss, loss_scale = None, None, None
            if context_type == ContextType.RESPONSE:
                if round_idx >= len(rounds):
                    raise ValueError(
                        'More response contexts than rounds: one round can carry exactly one '
                        '`{{RESPONSE}}`; render multiple frames (thinking/text/tool) as one response string '
                        'instead of several contexts.')
                query_messages, response_message = rounds[round_idx]
                if response_message is None:
                    raise ValueError(f'Response context has no assistant message at round {round_idx}.')
                query = merge_query_messages(query_messages)['content']
                # Currently, we only support applying loss/mask to the response part.
                loss = response_message.get('loss')
                loss_scale = response_message.get('loss_scale')
                if context != response_message['content']:
                    # Not an assert: it would vanish under `python -O`, letting a mispaired
                    # context/weight through unweighed.
                    raise ValueError(
                        f'Loss-scale context pairing broke at turn {round_idx}: rendered {context!r} does not '
                        f"match the message it was weighed against ({response_message['content']!r}).")
                round_idx += 1
            if not isinstance(context, list) or (len(context) > 0 and isinstance(context[0], int)):
                context = [context]
            has_prior = False
            for j in range(len(context)):
                part = context[j]
                part_loss = loss[j] if isinstance(loss, list) else loss
                part_loss_scale = loss_scale[j] if isinstance(loss_scale, list) else loss_scale
                if isinstance(part, dict) and 'loss_scale' in part:
                    new_context = [[token] for token in part['token_ids']]
                    new_loss_scale = part['loss_scale']
                else:
                    if isinstance(part, dict) and 'token_ids' in part:
                        part = part['token_ids']
                    is_assistant = context_type in {ContextType.RESPONSE, ContextType.SUFFIX}
                    if (part_loss or part_loss is None and
                        (self.base_strategy == 'all' or (self.base_strategy == 'default' and is_assistant) or
                         (self.base_strategy == 'last_round' and is_assistant and is_last_round))):
                        if part_loss_scale is None:
                            new_context, new_loss_scale = self.get_loss_scale(part, query=query, is_start=not has_prior)
                        else:
                            new_context, new_loss_scale = [part], [part_loss_scale]
                    else:
                        new_context, new_loss_scale = [part], [0.0]
                res_context_list += new_context
                res_loss_scale += new_loss_scale
                if isinstance(part, dict):
                    has_prior = has_prior or bool(part.get('token_ids'))
                elif part:
                    has_prior = True

        # The values in loss_scale_list correspond one-to-one with the values in context_list.
        return res_context_list, res_loss_scale

    @property
    def is_binary_loss_scale(self):
        """Check if loss scale values are binary (only 0 and 1)."""
        return self.is_binary


class ConfigLossScale(LossScale):
    """Weights come from ``config/<loss_scale_config>`` (a JSON map of delimiters -> weights)."""

    is_binary = None
    loss_scale_config = None  # path

    def __init__(self, base_strategy: Literal['default', 'last_round', 'all'] = 'default'):
        super().__init__(base_strategy)
        self.loss_scale_map = None
        if self.loss_scale_config is not None:
            path = os.path.dirname(os.path.abspath(__file__))
            config_path = os.path.join(path, 'config', self.loss_scale_config)
            with open(config_path, 'r', encoding='utf-8') as json_file:
                self.loss_scale_map = json.load(json_file)

    @property
    def is_binary_loss_scale(self):
        if self.is_binary is not None:
            return self.is_binary
        if self.loss_scale_map is None:
            return True
        return all(scale in {0.0, 1.0} for lst in self.loss_scale_map.values() for scale in lst)

    def get_loss_scale(self, context: str, *, query: Optional[str] = None, is_start: bool = True, **kwargs):
        """String contexts split by the JSON map (query shortcuts + delimiter weights)."""
        if isinstance(context, str):
            return calculate_loss_scale(query, context, self.loss_scale_map, is_start=is_start)
        return super().get_loss_scale(context)


class ConcatLossScale(LossScale):
    """Apply multiple loss scales sequentially, feeding each one's output segments into the
    next and multiplying the weights (e.g. ``hermes+ignore_empty_think``)."""

    is_binary = None

    def __init__(self,
                 loss_scales: List[LossScale],
                 base_strategy: Literal['default', 'last_round', 'all'] = 'default'):
        super().__init__(base_strategy)
        assert loss_scales, 'loss_scales must be a non-empty list'
        self.loss_scales = loss_scales

    def get_loss_scale(self, context, **kwargs):
        base_is_start = kwargs.get('is_start', True)
        contexts = [context]
        weights = [1.0]
        for ls in self.loss_scales:
            new_contexts: List = []
            new_weights: List[float] = []
            has_prior = not base_is_start
            for c, w in zip(contexts, weights):
                sub_contexts, sub_weights = ls.get_loss_scale(c, **{**kwargs, 'is_start': not has_prior})
                for sc, sw in zip(sub_contexts, sub_weights):
                    new_contexts.append(sc)
                    new_weights.append(w * sw)
                if isinstance(c, dict):
                    has_prior = has_prior or bool(c.get('token_ids'))
                elif c:
                    has_prior = True
            contexts = new_contexts
            weights = new_weights
        return contexts, weights

    @property
    def is_binary_loss_scale(self):
        return all(ls.is_binary_loss_scale for ls in self.loss_scales)
