# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest

from swift.dev.builder.template import build_template
from swift.dev.config import TemplateConfig
from swift.dev.template import TRAIN
from tests.v5.component.processor.test_template_meta_model import _processor


def _inkling_template(loss_scale, is_binary=None):
    return build_template(
        TemplateConfig(
            template='inkling2_loop', max_length=1024, loss_scale=loss_scale, is_binary_loss_scale=is_binary),
        _processor(),
    )


def _prediction_label_for(template, encoded, pattern):
    pattern_ids = template.tokenizer.encode(pattern, add_special_tokens=False)
    input_ids = encoded['input_ids']
    for index in range(1, len(input_ids) - len(pattern_ids) + 1):
        if input_ids[index:index + len(pattern_ids)] == pattern_ids:
            return encoded['labels'][index - 1]
    raise AssertionError(f'pattern not found: {pattern!r}')


def _inkling_sample(reasoning='reason one'):
    return {
        'messages': [
            {
                'role': 'user',
                'content': 'q1'
            },
            {
                'role': 'assistant',
                'content': '111',
                'reasoning_content': reasoning
            },
            {
                'role': 'user',
                'content': 'q2'
            },
            {
                'role': 'assistant',
                'content': '222',
                'reasoning_content': 'reason two'
            },
        ]
    }


def _labels_for(template, encoded, pattern):
    pattern_ids = template.tokenizer.encode(pattern, add_special_tokens=False)
    input_ids = encoded['input_ids']
    for index in range(len(input_ids) - len(pattern_ids) + 1):
        if input_ids[index:index + len(pattern_ids)] == pattern_ids:
            return encoded['labels'][index:index + len(pattern_ids)]
    raise AssertionError(f'pattern not found: {pattern!r}')


def test_inkling_ignore_thinking_masks_reasoning_but_keeps_answers():
    template = _inkling_template('default+ignore_thinking')
    encoded = template.encode(_inkling_sample(), intent=TRAIN)
    assert all(label == -100 for label in _labels_for(template, encoded, 'reason one'))
    assert all(label != -100 for label in _labels_for(template, encoded, '111'))
    assert all(label != -100 for label in _labels_for(template, encoded, '222'))


@pytest.mark.parametrize('reasoning,enable_thinking,train_close', [('reason', None, True), ('', None, False),
                                                                   ('', False, False)])
def test_qwen4_default_ignore_empty_think_only_masks_empty_close(reasoning, enable_thinking, train_close):
    kwargs = {} if enable_thinking is None else {'enable_thinking': enable_thinking}
    template = build_template(TemplateConfig(template='qwen4_moe', max_length=1024, **kwargs), _processor())
    sample = {
        'messages': [
            {
                'role': 'user',
                'content': 'q'
            },
            {
                'role': 'assistant',
                'content': 'answer',
                'reasoning_content': reasoning
            },
        ]
    }
    encoded = template.encode(sample, intent=TRAIN)
    close_ids = template.tokenizer.encode('</think>', add_special_tokens=False)
    expected = close_ids[0] if train_close else -100
    assert _prediction_label_for(template, encoded, '</think>') == expected
    assert all(label != -100 for label in _labels_for(template, encoded, 'answer'))


def test_inkling_last_round_ignore_thinking_only_trains_last_answer():
    template = _inkling_template('last_round+ignore_thinking')
    encoded = template.encode(_inkling_sample(), intent=TRAIN)
    assert all(label == -100 for label in _labels_for(template, encoded, '111'))
    assert all(label == -100 for label in _labels_for(template, encoded, 'reason two'))
    assert all(label != -100 for label in _labels_for(template, encoded, '222'))


def test_inkling_ignore_think_prefix_keeps_reasoning_payload():
    template = _inkling_template('default+ignore_think_prefix')
    encoded = template.encode(_inkling_sample(), intent=TRAIN)
    assert all(label == -100 for label in _labels_for(template, encoded, '<think>'))
    assert all(label != -100 for label in _labels_for(template, encoded, 'reason one'))
    assert all(label != -100 for label in _labels_for(template, encoded, '111'))


def test_inkling_ignore_empty_think_masks_empty_block():
    template = _inkling_template('default+ignore_empty_think')
    encoded = template.encode(_inkling_sample(reasoning='   '), intent=TRAIN)
    assert all(label == -100 for label in _labels_for(template, encoded, '<think>'))
    assert all(label != -100 for label in _labels_for(template, encoded, '111'))


def test_inkling_message_loss_override_masks_one_round():
    sample = _inkling_sample()
    sample['messages'][1]['loss'] = 0
    template = _inkling_template('default')
    encoded = template.encode(sample, intent=TRAIN)
    assert all(label == -100 for label in _labels_for(template, encoded, '111'))
    assert all(label != -100 for label in _labels_for(template, encoded, '222'))


@pytest.mark.parametrize('is_binary', [None, False])
def test_inkling_message_loss_scale_override_is_preserved(is_binary):
    sample = _inkling_sample()
    sample['messages'][1]['loss_scale'] = 0.4
    template = _inkling_template('default', is_binary=is_binary)
    encoded = template.encode(sample, intent=TRAIN)
    pattern_ids = template.tokenizer.encode('111', add_special_tokens=False)
    input_ids = encoded['input_ids']
    start = next(
        index for index in range(len(input_ids) - len(pattern_ids) + 1)
        if input_ids[index:index + len(pattern_ids)] == pattern_ids)
    assert encoded['loss_scale'][start:start + len(pattern_ids)] == [0.4] * len(pattern_ids)


@pytest.mark.parametrize('is_binary', [None, True])
def test_inkling_binary_weights_do_not_emit_loss_scale(is_binary):
    encoded = _inkling_template('default', is_binary=is_binary).encode(_inkling_sample(), intent=TRAIN)
    assert encoded.get('loss_scale') is None


def test_inkling_explicit_weighted_config_emits_binary_weights():
    encoded = _inkling_template('default', is_binary=False).encode(_inkling_sample(), intent=TRAIN)
    assert set(encoded['loss_scale']) <= {0.0, 1.0}


def test_inkling_explicit_binary_config_rejects_fractional_weights():
    sample = _inkling_sample()
    sample['messages'][1]['loss_scale'] = 0.4
    template = _inkling_template('default', is_binary=True)
    with pytest.raises(ValueError, match='cannot represent'):
        template.encode(sample, intent=TRAIN)


def test_inkling_tito_weights_are_preserved_by_default():
    template = _inkling_template('default')
    token_ids = template.tokenizer.encode('22', add_special_tokens=False)
    token_weights = [0.0] + [0.5] * (len(token_ids) - 1)
    sample = {
        'messages': [
            {
                'role': 'user',
                'content': 'q'
            },
            {
                'role': 'assistant',
                'content': {
                    'token_ids': token_ids,
                    'loss_scale': token_weights
                }
            },
        ]
    }
    encoded = template.encode(sample, intent=TRAIN)
    size = len(token_ids)
    assert encoded['input_ids'][-size:] == token_ids
    assert encoded['loss_scale'][-size:] == token_weights[1:] + [0.0]
    assert encoded['labels'][-size:] == token_ids[1:] + [-100]


def test_inkling_rejects_text_matching_loss_scale():
    template = _inkling_template('react')
    with pytest.raises(ValueError, match='text-matching'):
        template.encode(_inkling_sample(), intent=TRAIN)


@pytest.mark.parametrize('template_type', ['qwen4_moe', 'inkling2_loop'])
@pytest.mark.parametrize('strategy,expected_digits', [('default', {'1', '2'}), ('last_round', {'2'})])
def test_frame_families_use_round_loss_scale(template_type, strategy, expected_digits):
    template = build_template(
        TemplateConfig(template=template_type, max_length=1024, loss_scale=strategy, is_binary_loss_scale=False),
        _processor(),
    )
    sample = {
        'messages': [
            {
                'role': 'user',
                'content': 'first question'
            },
            {
                'role': 'assistant',
                'content': '111'
            },
            {
                'role': 'user',
                'content': 'second question'
            },
            {
                'role': 'assistant',
                'content': '222'
            },
        ]
    }

    encoded = template.encode(sample, intent=TRAIN)
    supervised = {
        chr(token - 16)
        for token, label in zip(encoded['input_ids'], encoded['labels']) if label != -100 and 16 <= token < 16 + 128
    }

    assert ('1' in supervised) == ('1' in expected_digits)
    assert ('2' in supervised) == ('2' in expected_digits)
