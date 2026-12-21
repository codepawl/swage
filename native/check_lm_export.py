"""Independently reload a native export with Transformers and optionally PEFT."""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from train_lm import batches, epoch, records
from decoder import Decoder, read_config


@torch.inference_mode()
def verify(run, valid, base, length, batch, bf16=False):
    export = run / "best"
    adapter = (export / "adapter_config.json").exists()
    if bf16 and not adapter:
        raise ValueError("BF16 verification requires a LoRA adapter")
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
    nf4 = best.get("nf4", False)
    bf16 = bf16 or nf4
    if bf16 or best.get("bf16") or best.get("flash"):
        # Compare the exported artifact with both loaders in the same precision.
        meta = json.loads((export / "adapter_config.json").read_text(encoding="utf8")) if adapter else {}
        rank = meta.get("r", 0)
        alpha = meta.get("lora_alpha") if adapter else None
        targets = meta.get("target_modules") if adapter else None
        with Decoder(config, batch, length, base=source, rank=rank, alpha=alpha, targets=targets, bf16=bf16, nf4=nf4,
                     experimental_gate=best.get("experimental_gate", 0),
                     host_embeddings=best.get("host_embeddings", False),
                     flash=bf16 and best.get("flash", False), checkpoint_blocks=bf16,
                     activation_storage=best.get("activation_storage", "gpu") if bf16 else "gpu",
                     adapter=export / "adapter_model.safetensors" if adapter else None) as decoder:
            expected = epoch(decoder, rows, range(len(rows)), False)
    dtype = torch.bfloat16 if bf16 else torch.float32
    opts = {}
    if nf4:
        from transformers import BitsAndBytesConfig
        opts["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                         bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=False)
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, dtype=dtype,
                                                 attn_implementation="sdpa", device_map={"": 0}, **opts)
    if adapter:
        model = PeftModel.from_pretrained(model, export, local_files_only=True)
    model.eval()
    loss, count = 0., 0
    for x, y in batches(rows, batch, length, range(len(rows))):
        ids = torch.from_numpy(x).cuda().long()
        labels = torch.from_numpy(y).cuda().long()
        if bf16:
            lm = model.get_base_model()
            h = lm.model(input_ids=ids, use_cache=False).last_hidden_state
        for start in range(0, length, 256 if bf16 else length):
            ix = slice(start, start+256 if bf16 else length)
            logits = lm.lm_head(h[:, ix]).float() if bf16 else model(input_ids=ids, use_cache=False).logits
            loss += torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels[:, ix].flatten(),
                                                      reduction="sum", ignore_index=-100).item()
            del logits
        count += int((y != -100).sum())
    return dict(run=run.name, adapter=adapter, targets=count, native=expected, bf16=bf16, nf4=nf4,
                training_precision_loss=best["valid_loss"],
                reference=loss/count, absolute_error=abs(expected - loss/count))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("valid", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--bf16", action="store_true", help="Check a large LoRA adapter in BF16")
    a = p.parse_args()
    result = verify(a.run, a.valid, a.base, a.length, a.batch, a.bf16)
    print(json.dumps(result, allow_nan=False))
    if result["absolute_error"] > (0.1 if result["bf16"] else 1e-4):
        raise SystemExit("Validation loss mismatch")
