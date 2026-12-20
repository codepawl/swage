"""Optional comparison against bitsandbytes on a small synthetic Qwen2 decoder."""
import json

import numpy as np
import torch
import bitsandbytes as bnb

from decoder import Decoder


def compare():
    cfg = dict(model_type="qwen2", tie_word_embeddings=False, hidden_act="silu",
               hidden_size=512, num_attention_heads=4, num_key_value_heads=1,
               intermediate_size=1536, num_hidden_layers=1, vocab_size=256,
               max_position_embeddings=16, rms_norm_eps=1e-6)
    rng = np.random.default_rng(123)
    details = {}
    with Decoder(cfg, 1, 8, rank=4, bf16=True, flash=True, nf4=True, backend="native") as model:
        for key, shape in model._spec.items():
            if not key.endswith("_proj.weight"):
                continue
            values = rng.normal(0, .02, size=shape).astype(np.float32)
            values[0, :64] = 0
            values[0, 64:128] = 1
            model.write(key, values)
            native = model.read(key)
            data = torch.from_numpy(values).to(device="cuda", dtype=torch.bfloat16)
            packed, state = bnb.functional.quantize_4bit(data, blocksize=64, quant_type="nf4",
                                                         compress_statistics=False)
            ref = bnb.functional.dequantize_4bit(packed, state).float().cpu().numpy()
            details[key] = dict(values=int(values.size), mismatched=int(np.count_nonzero(native != ref)),
                                max_abs=float(np.max(np.abs(native-ref))))
    if len(details) != 7:
        raise ValueError("Expected all seven projections")
    return dict(bitsandbytes=bnb.__version__, torch=str(torch.__version__), seed=123, projections=details)


if __name__ == "__main__":
    result = compare()
    print(json.dumps(result, allow_nan=False))
    if any(p["mismatched"] for p in result["projections"].values()):
        raise SystemExit("Reconstructed BF16 weights differ")
