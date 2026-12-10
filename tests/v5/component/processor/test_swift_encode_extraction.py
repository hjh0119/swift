# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest

from swift.dev.builder.template import build_template
from swift.dev.config import TemplateConfig
from swift.dev.template import TRAIN, Template
from swift.dev.template.renderers import swift_encode
from tests.v5.component.processor.test_template_meta_model import _processor


def test_swift_encode_hook_delegates_to_extracted_implementation(monkeypatch):
    template = object.__new__(Template)
    inputs = object()
    result = (['context'], [1.0], 1)
    calls = []

    def render(template_arg, inputs_arg):
        calls.append((template_arg, inputs_arg))
        return result

    monkeypatch.setattr(swift_encode, 'render_swift', render)

    assert template._swift_encode(inputs) is result
    assert calls == [(template, inputs)]


def _inkling_template(loss_scale):
    return build_template(
        TemplateConfig(template='inkling2_loop', max_length=1024, loss_scale=loss_scale, is_binary_loss_scale=False),
        _processor(),
    )


def _inkling_sample(reasoning='reason one'):
    return {
        'messages': [
            {'role': 'user', 'content': 'q1'},
            {'role': 'assistant', 'content': '111', 'reasoning_content': reasoning},
            {'role': 'user', 'content': 'q2'},
            {'role': 'assistant', 'content': '222', 'reasoning_content': 'reason two'},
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


def test_inkling_message_loss_scale_override_is_preserved():
    sample = _inkling_sample()
    sample['messages'][1]['loss_scale'] = 0.4
    template = _inkling_template('default')
    encoded = template.encode(sample, intent=TRAIN)
    pattern_ids = template.tokenizer.encode('111', add_special_tokens=False)
    input_ids = encoded['input_ids']
    start = next(index for index in range(len(input_ids) - len(pattern_ids) + 1)
                 if input_ids[index:index + len(pattern_ids)] == pattern_ids)
    assert encoded['loss_scale'][start:start + len(pattern_ids)] == [0.4] * len(pattern_ids)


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
            {'role': 'user', 'content': 'first question'},
            {'role': 'assistant', 'content': '111'},
            {'role': 'user', 'content': 'second question'},
            {'role': 'assistant', 'content': '222'},
        ]
    }

    encoded = template.encode(sample, intent=TRAIN)
    supervised = {
        chr(token - 16)
        for token, label in zip(encoded['input_ids'], encoded['labels'])
        if label != -100 and 16 <= token < 16 + 128
    }

    assert ('1' in supervised) == ('1' in expected_digits)
    assert ('2' in supervised) == ('2' in expected_digits)


def test_family_super_reaches_extracted_implementation(monkeypatch):
    class FamilyTemplate(Template):

        def _swift_encode(self, inputs):
            return super()._swift_encode(inputs)

    template = object.__new__(FamilyTemplate)
    inputs = object()
    result = (['context'], [1.0], 1)
    calls = []

    def render(template_arg, inputs_arg):
        calls.append((template_arg, inputs_arg))
        return result

    monkeypatch.setattr(swift_encode, 'render_swift', render)

    assert template._swift_encode(inputs) is result
    assert calls == [(template, inputs)]
