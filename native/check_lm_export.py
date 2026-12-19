"""Independently reload a native export with Transformers and optionally PEFT."""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM

from train_lm import batches, epoch, records
from decoder import Decoder, read_config


@torch.inference_mode()
def verify(run, valid, base, length, batch):
    export = run / "best"
    adapter = (export / "adapter_config.json").exists()
    if adapter and not base:
        raise ValueError("Specify the original base for the adapter")
    source = base if adapter else export
    config = read_config(source)
    tok = Tokenizer.from_file(str(source / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    rows = records(valid, tok, config["eos_token_id"], length)
    history = json.loads((run / "metrics.json").read_text(encoding="utf8"))
    best = min(history, key=lambda row: row["valid_loss"])
    expected = best["valid_loss"]
    if best.get("bf16") or best.get("flash"):
        # Compare the exported artifact with both loaders in the same precision.
        rank = json.loads((export / "adapter_config.json").read_text(encoding="utf8"))["r"] if adapter else 0
        with Decoder(config, batch, length, base=source, rank=rank,
                     adapter=export / "adapter_model.safetensors" if adapter else None) as decoder:
            expected = epoch(decoder, rows, range(len(rows)), False)
    model = LlamaForCausalLM.from_pretrained(source, local_files_only=True, dtype=torch.float32,
                                            attn_implementation="sdpa").cuda()
    if adapter:
        model = PeftModel.from_pretrained(model, export, local_files_only=True)
    model.eval()
    loss, count = 0., 0
    for x, y in batches(rows, batch, length, range(len(rows))):
        logits = model(input_ids=torch.from_numpy(x).cuda().long(), use_cache=False).logits
        labels = torch.from_numpy(y).cuda().long()
        loss += torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(),
                                                 reduction="sum", ignore_index=-100).item()
        count += int((y != -100).sum())
    return dict(run=run.name, adapter=adapter, targets=count, native=expected,
                training_precision_loss=best["valid_loss"],
                reference=loss/count, absolute_error=abs(expected - loss/count))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("valid", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--batch", type=int, default=1)
    a = p.parse_args()
    result = verify(a.run, a.valid, a.base, a.length, a.batch)
    print(json.dumps(result, allow_nan=False))
    if result["absolute_error"] > 1e-4:
        raise SystemExit("Validation loss mismatch")
