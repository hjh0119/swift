# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest

from swift.dev.template.loss_scale import build_supervision
from swift.dev.template.loss_scale.base import ContextType, LossScale
from swift.dev.template.loss_scale.frame import FrameLossScale, get_frame_loss_scale
from swift.dev.template.loss_scale.mapping import get_loss_scale, loss_scale_map

OPEN, CLOSE = chr(60) + 'think' + chr(62), chr(60) + '/think' + chr(62)

CTX = ['Q1', 'A1', 'Q2', 'A2']
TYPES = [ContextType.OTHER, ContextType.RESPONSE, ContextType.OTHER, ContextType.RESPONSE]
MSGS = [
    {
        'role': 'user',
        'content': 'Q1'
    },
    {
        'role': 'assistant',
        'content': 'A1'
    },
    {
        'role': 'user',
        'content': 'Q2'
    },
    {
        'role': 'assistant',
        'content': 'A2'
    },
]


ROUNDS = [([MSGS[0]], MSGS[1]), ([MSGS[2]], MSGS[3])]


def _copy_rounds(rounds=ROUNDS):
    return [([dict(query) for query in queries], dict(response)) for queries, response in rounds]


def _scales(strategy, rounds=ROUNDS):
    _, weights = get_loss_scale(strategy)(CTX, TYPES, rounds)
    return weights


class TestBaseStrategies:
    """The three ALL_BASE_STRATEGY semantics on a 2-round conversation."""

    def test_default_trains_responses_only(self):
        assert _scales('default') == [0.0, 1.0, 0.0, 1.0]

    def test_last_round_trains_only_the_last_response(self):
        assert _scales('last_round') == [0.0, 0.0, 0.0, 1.0]

    def test_all_trains_everything(self):
        assert _scales('all') == [1.0, 1.0, 1.0, 1.0]

    def test_base_strategy_is_binary(self):
        """The base strategies emit 0/1 weights carried in labels (-100 masks), so no
        per-token loss_scale field is needed."""
        assert get_loss_scale('default').is_binary is True


class TestMessageOverride:
    """A per-message ``loss`` field overrides the strategy: loss=0 forces masking even where the
    strategy would train (and loss=1 would force training even under last_round)."""

    def test_loss_zero_masks_that_response(self):
        rounds = _copy_rounds()
        rounds[0][1]['loss'] = 0  # mask A1 under 'default'
        assert _scales('default', rounds) == [0.0, 0.0, 0.0, 1.0]

    def test_loss_one_forces_training_under_last_round(self):
        rounds = _copy_rounds()
        rounds[0][1]['loss'] = 1  # train A1 even though last_round would mask it
        assert _scales('last_round', rounds) == [0.0, 1.0, 0.0, 1.0]

    def test_last_round_uses_round_boundaries(self):
        rounds = [([MSGS[0], {'role': 'tool', 'content': 'T1'}], MSGS[1]), ([MSGS[2]], MSGS[3])]
        assert _scales('last_round', rounds) == [0.0, 0.0, 0.0, 1.0]


class TestFamilyStrategies:
    """The registered agent families and their context splits."""

    def test_registered_families_all_resolve(self):
        """Every key in loss_scale_map resolves to a distinct LossScale subclass; the three
        base strategy names are NOT map keys (they parameterize the base class)."""
        assert set(loss_scale_map) == {
            'agentflan', 'alpha_umi', 'base', 'hermes', 'ignore_empty_think', 'ignore_think_prefix', 'qwen', 'react'
        }
        classes = {get_loss_scale(name) for name in loss_scale_map}
        assert len(classes) == len(loss_scale_map), 'each key must resolve to its own instance'

    def test_qwen_keeps_think_and_answer_together(self):
        """The qwen strategy does NOT split a think-block response: the whole context stays one
        part at weight 1.0 (the model is trained to produce thought+answer jointly)."""
        contexts, weights = get_loss_scale('qwen').get_loss_scale(OPEN + 'reasoning' + CLOSE + 'answer', query='Q')
        assert contexts == [OPEN + 'reasoning' + CLOSE + 'answer']
        assert weights == [1.0]

    def test_react_splits_thought_from_action_at_double_weight(self):
        """The react strategy splits a ReAct response into the thought (weight 1.0) and the action
        parts (weight 2.0 -- the action is what the loss emphasizes)."""
        contexts, weights = get_loss_scale('react').get_loss_scale(
            OPEN + 'reasoning' + CLOSE + '\nAction: x', query='Q')
        assert contexts == [OPEN + 'reasoning' + CLOSE + '\n', 'Action:', ' x']
        assert weights == [1.0, 2.0, 2.0]

    def test_qwen_is_not_binary(self):
        """qwen may emit fractional weights, so is_binary is not True (a per-token
        loss_scale field is emitted instead of label masking)."""
        assert get_loss_scale('qwen').is_binary is not True

    def test_unknown_strategy_name_rejected(self):
        """An unknown name fails loudly at resolution, never silently falls back to default.

        A named ValueError (not a bare KeyError): the message lists the unknown segment and the
        available ones, matching the template registry's contract for the same failure."""
        with pytest.raises(ValueError, match='Unknown loss_scale segment'):
            get_loss_scale('bogus')
        with pytest.raises(ValueError, match='Unknown loss_scale segment'):
            get_loss_scale('default+')  # trailing '+': an empty segment is unknown too


class TestSupervisionBoundary:

    def test_frame_template_uses_structured_supervision(self):
        supervision = build_supervision(frame_template=True, loss_scale='default+ignore_thinking')
        assert isinstance(supervision, FrameLossScale)

    def test_non_frame_template_keeps_text_supervision(self):
        supervision = build_supervision(frame_template=False, loss_scale='react')
        assert isinstance(supervision, LossScale)
        assert supervision.is_binary is not True

    def test_frame_template_rejects_text_matching_rules(self):
        with pytest.raises(ValueError, match='text-matching'):
            build_supervision(frame_template=True, loss_scale='react')

    def test_non_frame_template_rejects_frame_only_rules(self):
        with pytest.raises(ValueError, match='Unknown loss_scale segment'):
            build_supervision(frame_template=False, loss_scale='ignore_thinking')


class TestFrameLossScale:

    def _apply(self, spec, contexts, types, rounds, *, round_indices=None, frame_types=None, frame_empty=None):
        return get_frame_loss_scale(spec)(
            contexts,
            types,
            rounds,
            round_indices=round_indices,
            frame_types=frame_types,
            frame_empty=frame_empty,
        )

    def test_last_round_and_ignore_thinking_use_structured_metadata(self):
        contexts = ['Q', '<think>', 'reason', '</think>', 'A']
        types = [ContextType.OTHER] + [ContextType.RESPONSE] * 4
        rounds = [([{'role': 'user', 'content': 'Q'}], {'role': 'assistant', 'content': 'A'})]
        _, weights = self._apply(
            'last_round+ignore_thinking',
            contexts,
            types,
            rounds,
            round_indices=[None, 0, 0, 0, 0],
            frame_types=[None, 'thinking_opener', 'thinking', 'thinking_end', 'response'],
        )
        assert weights == [0.0, 0.0, 0.0, 0.0, 1.0]

    def test_ignore_think_prefix_keeps_thinking_payload(self):
        contexts = ['<think>', 'reason', '</think>', 'A']
        types = [ContextType.RESPONSE] * 4
        rounds = [([{'role': 'user', 'content': 'Q'}], {'role': 'assistant', 'content': 'A'})]
        _, weights = self._apply(
            'default+ignore_think_prefix',
            contexts,
            types,
            rounds,
            round_indices=[0, 0, 0, 0],
            frame_types=['thinking_opener', 'thinking', 'thinking_end', 'response'],
        )
        assert weights == [0.0, 1.0, 1.0, 1.0]

    def test_ignore_empty_think_masks_only_empty_thinking_frames(self):
        contexts = ['<think>', ' ', '</think>', 'A']
        types = [ContextType.RESPONSE] * 4
        rounds = [([{'role': 'user', 'content': 'Q'}], {'role': 'assistant', 'content': 'A'})]
        _, weights = self._apply(
            'default+ignore_empty_think',
            contexts,
            types,
            rounds,
            round_indices=[0, 0, 0, 0],
            frame_types=['thinking_opener', 'thinking', 'thinking_end', 'response'],
            frame_empty=[True, True, True, False],
        )
        assert weights == [0.0, 0.0, 0.0, 1.0]

    def test_message_overrides_apply_to_every_frame_in_the_round(self):
        contexts = ['<think>', 'reason', 'A']
        types = [ContextType.RESPONSE] * 3
        rounds = [([{'role': 'user', 'content': 'Q'}], {
            'role': 'assistant', 'content': 'A', 'loss_scale': 0.4
        })]
        _, weights = self._apply(
            'default', contexts, types, rounds, round_indices=[0, 0, 0], frame_types=['thinking', 'thinking', 'response'])
        assert weights == [0.4, 0.4, 0.4]

    def test_tito_mask_is_preserved(self):
        contexts = [{'token_ids': [10, 11], 'loss_scale': [0.0, 0.5]}]
        types = [ContextType.RESPONSE]
        rounds = [([{'role': 'user', 'content': 'Q'}], {'role': 'assistant', 'content': ''})]
        new_contexts, weights = self._apply(
            'default', contexts, types, rounds, round_indices=[0], frame_types=['response'])
        assert new_contexts == [[10], [11]]
        assert weights == [0.0, 0.5]

    def test_text_matching_rules_are_rejected(self):
        with pytest.raises(ValueError, match='text-matching'):
            get_frame_loss_scale('react')
