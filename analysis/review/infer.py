import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import sys
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, DynamicCache

base = Path(os.environ["MODEL_DIR"])
torch.set_num_threads(int(os.getenv("THREADS", "24")))
torch.set_num_interop_threads(1)
torch.manual_seed(20261214)
task, seed, shard, parts = sys.argv[1:]
seed, shard, parts = map(int, (seed, shard, parts))
data = json.loads((Path(os.environ["RAW_DIR"]) / (task + ".json")).read_text())
texts = data["text"]
anchors = np.load("anchors.npy")
inputs = [
    base / name
    for name in (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "mini/config.json",
        "mini/model.safetensors",
        "mini/tokenizer.json",
        "mini/tokenizer_config.json",
    )
]


def digest(path):
    hashobj = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            hashobj.update(chunk)
    return hashobj.hexdigest()


if task not in ("product", "yelp", "product2", "yelp2"):
    sys.exit("Unknown review pool.")
if seed == 0:
    Path("hashes.json").write_text(
        json.dumps({str(path.relative_to(base)): digest(path) for path in inputs}, indent=2)
    )
order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
started = time.time()


@torch.inference_mode()
def embed():
    tokenizer = AutoTokenizer.from_pretrained(base / "mini", local_files_only=True)
    model = AutoModel.from_pretrained(base / "mini", local_files_only=True).eval()
    vectors = np.empty((len(texts), 384), dtype="float32")
    for start in range(0, len(order), 48):
        ids = order[start : start + 48]
        batch = tokenizer(
            [texts[index] for index in ids],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        hidden = model(**batch).last_hidden_state
        pooled = (hidden * batch.attention_mask[:, :, None]).sum(1)
        vectors[ids] = torch.nn.functional.normalize(pooled).numpy()
    np.save("mini.npy", vectors)
    print("MiniLM done", time.time() - started, flush=True)


@torch.inference_mode()
def predict():
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, torch_dtype=torch.float32, attn_implementation="sdpa"
    ).eval()
    classes = list("12345")
    digits = [tokenizer.encode(item, add_special_tokens=False) for item in classes]
    assert all(len(item) == 1 for item in digits)
    head = model.lm_head.weight[[item[0] for item in digits]]
    for prompt_seed in [seed]:
        output = Path(f"part_{seed}_{shard}.npz")
        if output.exists():
            continue
        template = json.loads(Path(f"../prompt_{seed}.json").read_text())["template"]
        examples = "SST"
        prefix, suffix = template.split("PLACEHOLDER")
        prefix_ids = tokenizer.encode(
            prefix.rstrip(), return_tensors="pt", add_special_tokens=False
        )
        prefix_length = prefix_ids.shape[1]
        past = model.model(prefix_ids, use_cache=True).past_key_values
        subset = order[shard::parts]
        values = np.empty((len(subset), 5))
        print("prompt", seed, examples, "prefix", prefix_length, flush=True)
        step = 32
        for start in range(0, len(subset), step):
            ids = subset[start : start + step]
            batch = tokenizer(
                [" " + texts[index] + suffix for index in ids],
                add_special_tokens=False,
                padding=True,
                padding_side="right",
                return_tensors="pt",
            )
            cache = DynamicCache()
            for layer, (keys, vals) in enumerate(past):
                cache.update(
                    keys.expand(len(ids), -1, -1, -1), vals.expand(len(ids), -1, -1, -1), layer
                )
            hidden = model.model(
                batch.input_ids, past_key_values=cache, use_cache=True
            ).last_hidden_state
            last = hidden[torch.arange(len(ids)), batch.attention_mask.sum(1) - 1]
            values[start : start + len(ids)] = (last @ head.T).softmax(-1).numpy()
            if start % (step * 5) == 0:
                print(seed, start, round(time.time() - started, 2), flush=True)
        assert np.isfinite(values).all()
        np.savez(output, values=values, ids=subset)
        print("done", seed, time.time() - started, flush=True)


if seed == 0:
    embed()
else:
    predict()
