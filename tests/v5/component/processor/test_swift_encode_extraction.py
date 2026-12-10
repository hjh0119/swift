# Copyright (c) ModelScope Contributors. All rights reserved.
from swift.dev.template import Template
from swift.dev.template.renderers import swift_encode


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
