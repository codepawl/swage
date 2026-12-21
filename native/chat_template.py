"""Chat template detection, assistant-only loss masking, and EOS token resolution.

Shared byte-for-byte in behavior with rust/src/chat_template.rs.
"""
import json
from pathlib import Path


CHAT_TEMPLATES = ("auto", "chatml", "llama3", "llama2", "plain")
VALID_ROLES = ("system", "user", "assistant")
PLAIN_ROLE_LABELS = {"system": "System", "user": "User", "assistant": "Assistant"}


def resolve_eos_tokens(config):
    """Return a validated list of EOS token IDs supporting int or Llama 3.x int lists."""
    vocab_size = config["vocab_size"]
    raw_eos = config.get("eos_token_id")
    if isinstance(raw_eos, int) and not isinstance(raw_eos, bool):
        candidates = [raw_eos]
    elif isinstance(raw_eos, list) and raw_eos:
        if not all(isinstance(item, int) and not isinstance(item, bool) for item in raw_eos):
            raise ValueError("Expected integer EOS token IDs")
        candidates = list(raw_eos)
    else:
        raise ValueError("Expected one EOS token ID or a non-empty list of EOS token IDs")
    result = []
    for token_id in candidates:
        if not 0 <= token_id < vocab_size:
            raise ValueError("EOS token ID outside model vocabulary")
        if token_id not in result:
            result.append(token_id)
    return result


def _read_template_hint(base_dir):
    if base_dir is None:
        return ""
    config_path = Path(base_dir) / "tokenizer_config.json"
    if not config_path.is_file():
        return ""
    try:
        payload = json.loads(config_path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return ""
    template_value = payload.get("chat_template")
    if isinstance(template_value, str):
        return template_value
    if isinstance(template_value, list):
        return " ".join(
            item.get("template", "") for item in template_value if isinstance(item, dict)
        )
    return ""


def detect_chat_template(base_dir, config, tokenizer, requested="auto"):
    """Resolve chat template name from explicit flag, tokenizer metadata, or vocab."""
    if requested not in CHAT_TEMPLATES:
        raise ValueError(
            f"Unsupported chat template '{requested}'. Expected one of: {', '.join(CHAT_TEMPLATES)}."
        )
    if requested != "auto":
        return requested
    template_text = _read_template_hint(base_dir)
    if (
        (tokenizer.token_to_id("<|start_header_id|>") is not None
         and tokenizer.token_to_id("<|eot_id|>") is not None)
        or "<|start_header_id|>" in template_text
    ):
        return "llama3"
    if (
        config.get("model_type") in ("qwen2", "qwen3")
        or (tokenizer.token_to_id("<|im_start|>") is not None
            and tokenizer.token_to_id("<|im_end|>") is not None)
        or "<|im_start|>" in template_text
    ):
        return "chatml"
    if "[/INST]" in template_text:
        return "llama2"
    return "plain"


def turn_stop_token_id(template_name, tokenizer):
    """Return the turn-ending special token ID for the resolved template, if present."""
    if template_name == "chatml":
        return tokenizer.token_to_id("<|im_end|>")
    if template_name == "llama3":
        return tokenizer.token_to_id("<|eot_id|>")
    if template_name == "llama2":
        return tokenizer.token_to_id("</s>")
    return None


def validate_messages(messages, *, require_assistant=True, line_number=0):
    """Validate chat message list into (role, content) tuples."""
    location = f" at line {line_number}" if line_number else ""
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"Expected a non-empty messages list{location}")
    parsed = []
    has_assistant = False
    for entry in messages:
        if not isinstance(entry, dict):
            raise ValueError(f"Expected message object{location}")
        role = entry.get("role")
        content = entry.get("content")
        if role not in VALID_ROLES or not isinstance(content, str):
            raise ValueError(f"Expected role in {VALID_ROLES} and string content{location}")
        if role == "assistant":
            if not content:
                raise ValueError(f"Empty assistant message{location}")
            has_assistant = True
        parsed.append((role, content))
    if require_assistant and not has_assistant:
        raise ValueError(f"Expected at least one assistant message{location}")
    return parsed


def _encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False).ids if text else []


def _append_segment(all_ids, supervised, segment_ids, is_supervised):
    all_ids.extend(segment_ids)
    supervised.extend([is_supervised] * len(segment_ids))


def _format_turns(parsed_messages, tokenizer, eos, template_name, *, add_generation_prompt=False):
    all_ids = []
    supervised = []
    if template_name == "chatml":
        end_id = tokenizer.token_to_id("<|im_end|>")
        turn_end_id = end_id if end_id is not None else eos
        for role, content in parsed_messages:
            is_assistant = role == "assistant"
            _append_segment(all_ids, supervised, _encode(tokenizer, f"<|im_start|>{role}\n"), False)
            _append_segment(all_ids, supervised, _encode(tokenizer, content), is_assistant)
            _append_segment(all_ids, supervised, [turn_end_id], is_assistant)
            _append_segment(all_ids, supervised, _encode(tokenizer, "\n"), False)
        if add_generation_prompt:
            _append_segment(all_ids, supervised, _encode(tokenizer, "<|im_start|>assistant\n"), False)
    elif template_name == "llama3":
        bos_id = tokenizer.token_to_id("<|begin_of_text|>")
        if bos_id is not None:
            _append_segment(all_ids, supervised, [bos_id], False)
        eot_id = tokenizer.token_to_id("<|eot_id|>")
        turn_end_id = eot_id if eot_id is not None else eos
        for role, content in parsed_messages:
            is_assistant = role == "assistant"
            _append_segment(
                all_ids,
                supervised,
                _encode(tokenizer, f"<|start_header_id|>{role}<|end_header_id|>\n\n"),
                False,
            )
            _append_segment(all_ids, supervised, _encode(tokenizer, content), is_assistant)
            _append_segment(all_ids, supervised, [turn_end_id], is_assistant)
        if add_generation_prompt:
            _append_segment(
                all_ids,
                supervised,
                _encode(tokenizer, "<|start_header_id|>assistant<|end_header_id|>\n\n"),
                False,
            )
    elif template_name == "llama2":
        bos_id = tokenizer.token_to_id("<s>")
        eos_id = tokenizer.token_to_id("</s>")
        turn_end_id = eos_id if eos_id is not None else eos
        pending_system = None
        started_pair = False
        for role, content in parsed_messages:
            if role == "system":
                pending_system = content if pending_system is None else f"{pending_system}\n{content}"
                continue
            if role == "user":
                if started_pair and bos_id is not None:
                    _append_segment(all_ids, supervised, [bos_id], False)
                elif not started_pair and bos_id is not None:
                    _append_segment(all_ids, supervised, [bos_id], False)
                if pending_system is not None:
                    header = f"[INST] <<SYS>>\n{pending_system}\n<</SYS>>\n\n{content} [/INST] "
                    pending_system = None
                else:
                    header = f"[INST] {content} [/INST] "
                _append_segment(all_ids, supervised, _encode(tokenizer, header), False)
                started_pair = True
            else:
                _append_segment(all_ids, supervised, _encode(tokenizer, content), True)
                _append_segment(all_ids, supervised, [turn_end_id], True)
    elif template_name == "plain":
        for role, content in parsed_messages:
            label = PLAIN_ROLE_LABELS[role]
            is_assistant = role == "assistant"
            _append_segment(all_ids, supervised, _encode(tokenizer, f"{label}: "), False)
            _append_segment(all_ids, supervised, _encode(tokenizer, content), is_assistant)
            if is_assistant:
                _append_segment(all_ids, supervised, [eos], True)
            else:
                _append_segment(all_ids, supervised, _encode(tokenizer, "\n"), False)
        if add_generation_prompt:
            _append_segment(all_ids, supervised, _encode(tokenizer, "Assistant: "), False)
    else:
        raise ValueError(f"Unsupported chat template: {template_name}")
    return all_ids, supervised


def encode_chat_sft(messages, tokenizer, eos, template_name, length, line_number=0):
    """Tokenize multi-turn messages for SFT, supervising assistant turns and their end tokens only."""
    parsed = validate_messages(messages, require_assistant=True, line_number=line_number)
    all_ids, supervised = _format_turns(
        parsed, tokenizer, eos, template_name, add_generation_prompt=False
    )
    if len(all_ids) < 2:
        raise ValueError(f"Empty chat conversation at line {line_number}")
    inputs = all_ids[:-1]
    labels = [all_ids[index] if supervised[index] else -100 for index in range(1, len(all_ids))]
    if len(inputs) > length:
        raise ValueError(
            f"Oversized chat conversation at line {line_number} ({len(inputs)} tokens > --length {length}). "
            f"Pass --length {len(inputs)} or larger."
        )
    if not any(label != -100 for label in labels):
        raise ValueError(f"Chat conversation at line {line_number} has no supervised assistant tokens")
    return inputs, labels


def encode_chat_prompt(messages, tokenizer, eos, template_name):
    """Tokenize messages and append the assistant generation prompt prefix."""
    parsed = validate_messages(messages, require_assistant=False)
    all_ids, _ = _format_turns(parsed, tokenizer, eos, template_name, add_generation_prompt=True)
    if not all_ids:
        raise ValueError("Chat prompt tokenized to zero tokens")
    return all_ids


def _extract_dpo_response_text(value, field_name, line_number):
    if isinstance(value, str):
        if not value:
            raise ValueError(f"Empty {field_name} at line {line_number}.")
        return value
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
        entry = value[0]
        if entry.get("role") == "assistant" and isinstance(entry.get("content"), str) and entry["content"]:
            return entry["content"]
    raise ValueError(
        f"Expected non-empty string or single assistant message for {field_name} at line {line_number}."
    )


def encode_chat_dpo_pair(prompt_messages, chosen_value, rejected_value, tokenizer, eos,
                         template_name, length, line_number=0):
    """Encode a chat-formatted DPO pair with prompt tokens masked to -100."""
    prompt_ids = encode_chat_prompt(prompt_messages, tokenizer, eos, template_name)
    chosen_text = _extract_dpo_response_text(chosen_value, "chosen", line_number)
    rejected_text = _extract_dpo_response_text(rejected_value, "rejected", line_number)
    stop_id = turn_stop_token_id(template_name, tokenizer)
    turn_end_id = stop_id if stop_id is not None else eos
    chosen_ids = _encode(tokenizer, chosen_text)
    rejected_ids = _encode(tokenizer, rejected_text)
    if not chosen_ids or not rejected_ids:
        raise ValueError(f"Empty chosen or rejected at line {line_number}.")
    needed = max(len(prompt_ids) + len(chosen_ids), len(prompt_ids) + len(rejected_ids))
    if needed > length:
        raise ValueError(
            f"Oversized DPO pair at line {line_number} ({needed} tokens > --length {length}). "
            f"Pass --length {needed} or larger."
        )
    prefix = len(prompt_ids) - 1
    branches = []
    for answer_ids in (chosen_ids, rejected_ids):
        combined = prompt_ids + answer_ids + [turn_end_id]
        inputs = combined[:-1]
        labels = combined[1:]
        labels[:prefix] = [-100] * prefix
        branches.append((inputs, labels))
    return branches[0], branches[1]
