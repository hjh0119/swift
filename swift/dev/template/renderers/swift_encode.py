# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import TYPE_CHECKING

from ..utils import Context, ContextType, merge_query_messages, split_rounds

if TYPE_CHECKING:
    from ..base import Template
    from ..inputs import StdTemplateInputs


def render_swift(template: 'Template', inputs: 'StdTemplateInputs'):
    template_meta = template.template_meta
    if template.use_chat_template:
        if template.add_non_thinking_prefix and template.template_meta.train_final_think_block is not None:
            template._add_non_thinking_prefix(inputs)
        preserve_thinking = template._get_preserve_thinking(inputs)
        if not preserve_thinking:
            template._remove_history_thinking(inputs)
        system = template._get_system(inputs)
    else:
        system = None
    template._get_std_messages(inputs.messages)
    template._on_messages_ready(inputs)
    template._validate_message_capabilities(inputs.messages)

    res_context_list: list[Context] = []
    res_context_types: list[ContextType] = []
    sep_token = None
    if template_meta.auto_add_bos:
        all_tokens = template.tokenizer.encode('a')
        single_token = template.tokenizer.encode('a', add_special_tokens=False)
        assert len(single_token) == 1
        idx = all_tokens.index(single_token[0])
        bos_token = all_tokens[:idx]
        sep_token = all_tokens[idx + 1:]
        if bos_token:
            res_context_list.append(bos_token)
            res_context_types.append(ContextType.OTHER)

    if template_meta.is_post_system or not system:
        prefix = template_meta.prefix
    else:
        prefix = template_meta.system_prefix
    template._concat_context_list(prefix, res_context_list, res_context_types, system=system)
    if system and inputs.tools and template_meta.tools_after_system:
        first_message = inputs.messages[0] if inputs.messages else None
        res_context_list.append(template.agent_template._format_tools(inputs.tools, '', first_message))
        res_context_types.append(ContextType.OTHER)

    assert len(inputs.messages) > 0 or system, f'inputs.messages: {inputs.messages}'
    rounds = split_rounds(inputs.messages)

    requested_prompt = inputs.extra_kwargs.get('add_generation_prompt')
    wants_generation_prompt = True if requested_prompt is None else bool(requested_prompt)

    response_prefix = template._get_response_prefix(inputs) if wants_generation_prompt else None
    response = None
    extra_context_list: list[Context] = []
    for round_idx, (query_messages, response_message) in enumerate(rounds):
        last_round = round_idx == len(rounds) - 1
        for query_message in query_messages:
            query_role, query = query_message['role'], query_message['content']
            if query_role == 'tool':
                context_list = query.copy() if isinstance(query, list) else [query]
                block_slots = {'system': None, 'query': None, 'round0': None}
            elif template_meta.is_post_system and system is not None and last_round and response_message is None:
                context_list = template_meta.system_prompt.copy()
                block_slots = {'system': system, 'query': query, 'round0': round_idx}
            else:
                context_list = template_meta.prompt.copy()
                block_slots = {'system': system, 'query': query, 'round0': round_idx}
            template._concat_context_list(
                context_list,
                res_context_list,
                res_context_types,
                **block_slots,
            )
        opener_suppressed = (
            template_meta.suppress_opener_after_tool and query_messages
            and all(query_message['role'] == 'tool' and not query_message.get('_tool_user_followup')
                    for query_message in query_messages))
        if template_meta.response_opener and not opener_suppressed:
            opener = template_meta.response_opener.copy()
            if response_message is None and not wants_generation_prompt:
                opener = []
            elif response_message is None and template_meta.generation_opener is not None:
                opener = template_meta.generation_opener.copy()
            elif response_message is None and not template_meta.opener_on_generation_prompt:
                opener = []
            elif response_message is None and template_meta.strip_opener_whitespace:
                opener = [item[:-1] if isinstance(item, str) and item[-1:].isspace() else item for item in opener]
            template._concat_context_list(opener, res_context_list, res_context_types)
        response = None if response_message is None else response_message['content']
        context_list = []
        extra_context_list = []
        extra_context_type = None
        if response is not None and not last_round:
            context_list = ['{{RESPONSE}}']
            extra_context_list = template_meta.chat_sep
            extra_context_type = ContextType.OTHER
        elif response is not None:
            context_list = ['{{RESPONSE}}']
            response_content = response
            if not isinstance(response_content, str):
                if (isinstance(response_content, list) and response_content
                        and isinstance(response_content[-1], str)):
                    response_content = response_content[-1]
                else:
                    token_ids = (
                        response_content if isinstance(response_content, list) else response_content['token_ids'])
                    response_content = template.tokenizer.decode(token_ids[-20:])
            endswith_stop_words = any(
                response_content.endswith(stop_word) for stop_word in template_meta.stop_words
                if isinstance(stop_word, str))
            add_eos = inputs.extra_kwargs.get('add_eos')
            if add_eos is None:
                add_eos = ((template.is_training or template.task_type != 'causal_lm') and not sep_token
                           and not endswith_stop_words)
            if add_eos:
                extra_context_list = template_meta.suffix
                extra_context_type = ContextType.SUFFIX
        elif response_prefix:
            context_list = [response_prefix]

        if context_list:
            template._concat_context_list(
                context_list,
                res_context_list,
                res_context_types,
                response=response,
                system=system,
                round0=round_idx,
            )
        res_context_list += template._wire(extra_context_list)
        res_context_types += [extra_context_type] * len(extra_context_list)
    if template_meta.auto_add_bos and sep_token:
        res_context_list.append(sep_token)
        res_context_types.append(ContextType.SUFFIX)
    paired_messages = []
    for query_messages, response_message in rounds:
        paired_messages.append(merge_query_messages(query_messages))
        paired_messages.append(response_message if response_message is not None else {
            'role': 'assistant',
            'content': None
        })
    res_context_list, loss_scale_list = template.loss_scale(res_context_list, res_context_types, paired_messages,
                                                            **inputs.extra_kwargs)
    if template.is_training:
        answer_len = len(extra_context_list) + bool(response is not None)
    else:
        answer_len = 0
    return res_context_list, loss_scale_list, answer_len
