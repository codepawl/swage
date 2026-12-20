"""Deterministic UIT-VSFC supervision for the isolated LoRA benchmark."""
import csv
import hashlib
import math
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

REVISION = "c572aed01a811a1dbc68e9aed9f9e684980a10a2"
DIGESTS = {
    "test": "e528e33091e5ef0f933d6064ad432dac98ebac13576595961d50dcaac46c59cf",
    "train": "9e839fb8f13a5251f8a465243d52e46f25794fc8ace4f265de41c1609fe564f0",
    "valid": "b1d5833efd5f28ad62a24541183d5c7292e72a5b6f786a5d6544c1634a980ea8",
}
LABELS = ("negative", "neutral", "positive")


def read(folder, split):
    path = folder / (split + ".csv")
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[split]:
        raise ValueError("Unexpected UIT-VSFC split or revision")
    with path.open(encoding="utf-8-sig", newline="") as src:
        return [(row["text"].strip(), LABELS.index(row["label"])) for row in csv.DictReader(src)
                if row["text"] or row["label"]]


def metrics(gold, pred):
    table = np.zeros((3, 3), dtype=np.int64)
    np.add.at(table, (gold, pred), 1)
    denom = table.sum(0) + table.sum(1)
    scores = 2*table.diagonal() / np.maximum(denom, 1)
    return dict(accuracy=float(table.trace()/table.sum()), macro_f1=float(scores.mean()),
                f1=scores.tolist(), confusion=table.tolist())


class Feedback:
    """Right-pad prompts. Only the digit following the final colon contributes to loss."""

    def __init__(self, args):
        tok = Tokenizer.from_file(str(args.base / "tokenizer.json"))
        tok.no_padding()
        tok.no_truncation()

        def encode(text):
            return tok.encode(text, add_special_tokens=False).ids

        digits = [encode(str(i)) for i in range(3)]
        self.first = digits[0][0]
        if digits != [[self.first+i] for i in range(3)]:
            raise ValueError("Expected consecutive single-token digits")
        prefix, suffix = encode("0=negative 1=neutral 2=positive\n"), encode("\nSentiment:")
        limit = args.length-len(prefix)-len(suffix)
        if limit < 8 or args.length*args.batch > 256:
            raise ValueError("Use a short prompt with at most 256 positions per batch")
        rng = np.random.default_rng(getattr(args, "seed", 19))
        seen = set()

        def groups(split, count):
            rows = read(args.vsfc, split)
            selected, result = [], []
            for i in rng.permutation(len(rows)):
                text, label = rows[i]
                prompt = tuple(prefix + encode(text)[:limit] + suffix)
                if prompt in seen:
                    continue
                seen.add(prompt)
                selected.append((prompt, label))
                if len(selected) == args.batch:
                    x = np.zeros((args.batch, args.length), np.int64)
                    y = np.full_like(x, -100)
                    for j, (ids, target) in enumerate(selected):
                        x[j, :len(ids)] = ids
                        y[j, len(ids)-1] = self.first + target
                    result.append((x, y))
                    selected.clear()
                    if len(result) == count:
                        return result
            raise ValueError("Not enough distinct prompts")

        self.train = groups("train", args.steps)
        self.valid = groups("valid", getattr(args, "validation_size", 256) // args.batch)
        count = getattr(args, "test_size", 0)
        self.test = groups("test", count // args.batch) if count else []
        self.steps = {0, args.steps//2, args.steps}
        self.history = []
        self.digest = hashlib.sha256()
        for x, y in self.train + self.valid + self.test:
            self.digest.update(x.tobytes())
            self.digest.update(y.tobytes())

    def evaluate(self, model, step, torch=None):
        if step not in self.steps:
            return
        self.history.append(self.score(model, step, self.valid, torch))

    def score(self, model, step, batches, torch=None):
        start = perf_counter()
        losses, gold, pred = [], [], []
        if torch:
            model.eval()
        try:
            for x, y in batches:
                rows = np.flatnonzero(y.ravel() != -100)
                gold.extend(y.ravel()[rows] - self.first)
                if torch:
                    with torch.no_grad():
                        ids = torch.from_numpy(x).cuda()
                        lm = model.get_base_model()
                        hidden = lm.model(input_ids=ids, use_cache=False).last_hidden_state
                        scores = lm.lm_head(hidden).float().flatten(0, 1)
                        loss = torch.nn.functional.cross_entropy(scores, torch.from_numpy(y).cuda().flatten())
                        losses.append(loss.item())
                        selected = scores[:, self.first:self.first+3].cpu().numpy()
                        del scores, hidden
                else:
                    loss, selected = model.run(x, y, train=False, score_slice=(self.first, 3))
                    losses.append(loss)
                pred.extend(selected[rows].argmax(1))
        finally:
            if torch:
                model.train()
        loss = float(np.mean(losses))
        if not math.isfinite(loss):
            raise ValueError("Nonfinite validation loss")
        return dict(step=step, loss=loss, seconds=perf_counter()-start, **metrics(gold, pred))


class PackedText:
    """Contiguous next-token targets from distinct, EOS-delimited reviews."""

    def __init__(self, args, config):
        tokenizer = Tokenizer.from_file(str(args.base / "tokenizer.json"))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        eos = config["eos_token_id"]
        seen = set()

        def pack(split, seed, count):
            rows = read(args.vsfc, split)
            stream = []
            for index in np.random.default_rng(seed).permutation(len(rows)):
                text = rows[index][0]
                if not text or text in seen:
                    continue
                seen.add(text)
                stream.extend(tokenizer.encode(text, add_special_tokens=False).ids)
                stream.append(eos)
                if len(stream) >= count * args.length + 1:
                    break
            size = count * args.length
            if len(stream) <= size:
                raise ValueError("Not enough distinct reviews for the requested packed batches")
            tokens = np.asarray(stream[:size+1], dtype=np.int64)
            return [(tokens[None, start:start+args.length].copy(),
                     tokens[None, start+1:start+args.length+1].copy())
                    for start in range(0, size, args.length)]

        # Choose held-out documents first so training seeds cannot change the test set.
        self.test = pack("test", 0, max(1, 8192 // args.length))
        self.train = pack("train", args.seed, args.steps)
        self.digest = hashlib.sha256()
        for x, y in self.test:
            self.digest.update(x.tobytes())
            self.digest.update(y.tobytes())
        self.test_hash = self.digest.hexdigest()
        for x, y in self.train:
            self.digest.update(x.tobytes())
            self.digest.update(y.tobytes())
        self.steps = {0, args.steps}
        self.history = []

    def evaluate(self, model, step, torch=None):
        if step not in self.steps:
            return
        start = perf_counter()
        losses = self.block_losses(model, self.test, torch)
        loss = float(np.mean(losses))
        if not math.isfinite(loss):
            raise ValueError("Nonfinite held-out loss")
        self.history.append(dict(step=step, loss=loss, seconds=perf_counter()-start))

    @staticmethod
    def block_losses(model, batches, torch=None):
        losses = []
        if torch:
            model.eval()
        try:
            for x, y in batches:
                if torch is None:
                    losses.append(model.run(x, y, train=False))
                    continue
                with torch.no_grad():
                    decoder = model.get_base_model()
                    hidden = decoder.model(input_ids=torch.from_numpy(x).cuda(), use_cache=False).last_hidden_state
                    labels = torch.from_numpy(y).cuda().flatten()
                    total = torch.zeros((), device=hidden.device, dtype=torch.float32)
                    for offset in range(0, x.size, 256):
                        part = slice(offset, offset+256)
                        scores = decoder.lm_head(hidden[:, part]).float().flatten(0, 1)
                        total.add_(torch.nn.functional.cross_entropy(scores, labels[part], reduction="sum"))
                        del scores
                    losses.append(total.item()/x.size)
                    del hidden
        finally:
            if torch:
                model.train()
        return losses
