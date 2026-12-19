"""Optional causal language modeling and LoRA on text or completion-only JSONL."""
from functools import partial
import json
import torch
from torch.nn.utils.rnn import pad_sequence

from .trainer import Trainer


def tokenize(path, tokenizer, limit):
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
        item = json.loads(line)
        if set(item) == {"text"}:
            prompt, answer = "", item["text"]
        elif set(item) == {"prompt", "completion"}:
            prompt, answer = item["prompt"], item["completion"]
        else:
            raise ValueError(f"{path.name} line {i} needs text or prompt and completion")
        if not isinstance(prompt, str) or not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Invalid text on line {i}")
        inputs = tokenizer.encode(prompt, add_special_tokens=False) if prompt else []
        targets = tokenizer.encode(answer, add_special_tokens=False)
        if not targets or len(inputs) >= limit:
            raise ValueError(f"No usable targets on line {i}. Check max_length.")
        if tokenizer.eos_token_id is not None:
            targets.append(tokenizer.eos_token_id)
        ids = torch.tensor((inputs + targets)[:limit], dtype=torch.long)
        labels = ids.clone()
        labels[:len(inputs)] = -100
        if not (labels[1:] != -100).any():
            raise ValueError(f"No next token on line {i}")
        rows.append((ids, labels))
    return rows


def collate(rows, *, pad):
    ids, labels = zip(*rows)
    return dict(input_ids=pad_sequence(ids, batch_first=True, padding_value=pad),
                labels=pad_sequence(labels, batch_first=True, padding_value=-100),
                attention_mask=pad_sequence([torch.ones_like(x) for x in ids], batch_first=True))


def causal_loss(model, batch):
    return model(**batch, use_cache=False).loss


def target_count(batch):
    return int((batch["labels"][:, 1:] != -100).sum())


def language_task(root, train, valid, folder, options, config, callbacks, identity):
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ValueError("Install transformers and peft for the causal_lm recipe") from exc
    source = options.pop("base")
    revision = options.pop("revision", None)
    length = options.pop("max_length", 512)
    lora = options.pop("lora", None)
    if options or type(length) is not int or length < 2:
        raise ValueError("Check model fields and max_length")
    if (root / source).is_dir():
        source = str((root / source).resolve())
        from .recipes import _hash
        from pathlib import Path
        base = Path(source)
        identity["base"] = {p.name: _hash(p) for p in sorted(base.iterdir())
                            if p.suffix in (".json", ".safetensors", ".bin", ".model", ".txt")}
    tok = AutoTokenizer.from_pretrained(source, revision=revision, trust_remote_code=False)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if pad is None:
        raise ValueError("Tokenizer must define a pad or EOS token")
    training, validation = (tokenize(p, tok, length) for p in (train, valid))
    kwargs = {"dtype": torch.bfloat16} if config.bf16 and lora else {}
    model = AutoModelForCausalLM.from_pretrained(source, revision=revision, trust_remote_code=False,
                                                use_safetensors=True, **kwargs)
    identity["revision"] = getattr(model.config, "_commit_hash", None)
    if lora is not None:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ValueError("Install peft for LoRA") from exc
        if not lora or set(lora) - {"rank", "alpha", "targets"}:
            raise ValueError("LoRA needs targets and optional rank and alpha")
        rank = lora.get("rank", 8)
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=rank,
                               lora_alpha=lora.get("alpha", rank), target_modules=lora["targets"]))
    trainer = Trainer(model, config, loss_fn=causal_loss, weight_fn=target_count,
                      collate_fn=partial(collate, pad=pad), callbacks=callbacks)

    def export():
        directory = "adapter" if lora is not None else "model"
        model.save_pretrained(folder / directory, safe_serialization=True)
        tok.save_pretrained(folder / directory)
        return directory

    return trainer, training, validation, export
