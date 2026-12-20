"""Compare native Qwen3 against Transformers. PyTorch is a test dependency only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch
import transformers
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from decoder import Decoder, read_config


def compare(actual, expected, limit):
    expected = expected.detach().cpu().numpy()
    delta = actual - expected
    relative = float(np.linalg.norm(delta) / max(np.linalg.norm(expected), 1e-12))
    if not relative <= limit:
        raise AssertionError(f"Relative error {relative} exceeds {limit}")
    return dict(relative_l2=relative, max_abs=float(np.abs(delta).max()), limit=limit)


def tiny():
    config = dict(model_type="qwen3", hidden_act="silu", hidden_size=128, head_dim=64,
                  num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=2,
                  tie_word_embeddings=True, intermediate_size=192, vocab_size=37,
                  rms_norm_eps=1e-6, max_position_embeddings=64, rope_theta=1000000.)
    settings = Qwen3Config(**config)
    settings._attn_implementation = "eager"
    reference = Qwen3ForCausalLM(settings).eval()
    tokens = np.arange(16).reshape(1, 16)
    targets = (tokens+1)*2
    with Decoder(config, 1, 16, graph=False) as model:
        params = dict(reference.named_parameters())
        assert set(model.names) == set(params)
        with torch.no_grad():
            for name in model.names:
                params[name].copy_(torch.from_numpy(model.read(name)))
        loss, tail = model.run(tokens, targets, last_logits=True)
        gradient = model.read(-1) / 0.1
        order = model.names
    logits = reference(torch.tensor(tokens), use_cache=False).logits
    expected = torch.nn.functional.cross_entropy(logits[0], torch.tensor(targets[0]))
    expected.backward()
    error = abs(loss - expected.item())
    assert error < 2e-5
    result = dict(loss_error=error, logits=compare(tail, logits[0, -1], 2e-5))
    start = 0
    flat = []
    for name in order:
        tensor = params[name].grad.flatten()
        flat.append(tensor)
        end = start + tensor.numel()
        if name.endswith(("q_norm.weight", "k_norm.weight")):
            result[name] = compare(gradient[start:end], tensor, 1e-4)
        start = end
    result["gradient"] = compare(gradient, torch.cat(flat), 1e-4)
    return result


def pretrained(base):
    tokenizer = Tokenizer.from_file(str(base/"tokenizer.json"))
    prompt = "Việt Nam có thủ đô là"
    tokens = np.array([tokenizer.encode(prompt, add_special_tokens=False).ids])
    expected = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    assert expected.encode(prompt, add_special_tokens=False) == tokens[0].tolist()
    with Decoder(read_config(base), 1, tokens.size, rank=4, base=base, graph=False) as model:
        _, tail = model.run(tokens, tokens, train=False, last_logits=True)
    reference = Qwen3ForCausalLM.from_pretrained(
        base, local_files_only=True, dtype=torch.float32, attn_implementation="eager").eval()
    with torch.no_grad():
        logits = reference(torch.tensor(tokens), use_cache=False).logits[0, -1]
    metrics = compare(tail, logits, 1e-3)
    assert tail.argmax() == logits.argmax().item()
    return dict(**metrics, tokenizer_match=True, top_token=int(tail.argmax()), length=tokens.size)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    options = parser.parse_args()
    torch.set_num_threads(4)
    report = dict(torch=torch.__version__, transformers=transformers.__version__, tiny=tiny())
    if options.base:
        report["pretrained"] = pretrained(options.base)
    print(json.dumps(report, allow_nan=False))
