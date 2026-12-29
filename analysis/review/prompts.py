"""Rebuild fixed prompts from a local copy of the SST training set."""

import argparse
import hashlib
import json
from pathlib import Path
import re

# SHA-256 identifies the required sentences independently of row order.
# A separate digest verifies each complete prompt, including its whitespace.
PREFIX = "<|im_start|>system\nYou are a movie review sentiment classifier.<|im_end|>\n<|im_start|>user\nRate the sentiment of each movie review: 1 very negative, 2 negative, 3 neutral, 4 positive, 5 very positive. Respond with only one digit.\n"
SUFFIX = "Review: PLACEHOLDER\nRating:<|im_end|>\n<|im_start|>assistant\n"
PROMPTS = {
    17: (
        "c00caa825b545e6a9d3bb3f57f5ed1dcddaa902d068da3a553a102f40ff72424",
        [
            ("1b34d905a322a1c9e3aee240e8fef5f9e19c8c532dd2da63f3430db84be5406d", 5),
            ("4605fc8413598251c537a013fbb4145d60b481059587d424527568990fca80a4", 1),
            ("89373498c25ff8dea81b463d47335422e5e0d692aef8542e6e6771d73a723cf7", 3),
            ("e3b876a9561eab6148f4ee839cc6afa6de142f543502aecc6f2a7e7a2063b817", 2),
            ("7480c67cbf9fab0a890341b19e440eefcae068ee49638e1e88c09045c3eab48c", 4),
        ],
    ),
    29: (
        "4614bc3501954e10de05b7ff1982773113454c42a4f4dcefc402e3317a2fcf0c",
        [
            ("f1592dd057829b4305299fa309d2fa6c56746bd3cb72c0c0623c9035ad9eafcb", 4),
            ("01a7c51540b57aa31912cce4fdcf2e1ffbc21e7762d88cbdbe371052bf25f68d", 5),
            ("ce1ea863e324d28a8cf3b8719d710dafb9775bc7e2f513a01064dd205c4ab769", 3),
            ("8beb584d24a53419a806e1f46a9f80f827be999075fd2b1e94fa4c21527628a5", 1),
            ("1e2c759e4d61f99cd2bd1c4dcfef1743c5dbe76d7bbc071996ad12f147dd24f8", 2),
        ],
    ),
    43: (
        "b8aa3639fc0062b2f05b2093ab0899aa9412ad3cfde163d970ad605e55b13055",
        [
            ("6a0c96d1d51c11f2f1f70ff1fc079dbe794a48727e95970d860204aa7cdee2ed", 5),
            ("35d09c3580bf9a50ab5503bbe028689ccadec5dc40328e9896db807ac4d50d43", 2),
            ("6396e8745e4b54807b435a46dc0124b0ea5a1cd51f2a79fdc1bba66edaa2081e", 3),
            ("793323f41028f3fc9af57d7d48471a4d65d84c83afebd8909f165f29f4fe2d76", 1),
            ("2a38eec61083cfc3cf2a952611c08b6a2d4d9f4fc80fe083d310fc7ed0e434a2", 4),
        ],
    ),
}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def training_sentences(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            if re.match(r"^\([0-4] ", text):
                text = " ".join(re.findall(r"\([0-4] ([^()]+)\)", text))
            elif text.startswith("{"):
                item = json.loads(text)
                text = item["sentence"]
            yield text
            yield text.replace("-LRB-", "(").replace("-RRB-", ")")


def build(path, output):
    wanted = {key for _, slots in PROMPTS.values() for key, _ in slots}
    found = {}
    for sentence in training_sentences(path):
        key = digest(sentence)
        if key in wanted:
            found[key] = sentence
    missing = wanted.difference(found)
    if missing:
        raise SystemExit(
            f"{len(missing)} SST sentences unmatched. Use the complete five-class training "
            "split with original token spacing, punctuation and case. Check the README."
        )
    output.mkdir(parents=True, exist_ok=True)
    for seed, (expected, slots) in PROMPTS.items():
        examples = "".join(f"Review: {found[key]}\nRating: {rating}\n" for key, rating in slots)
        text = PREFIX + examples + SUFFIX
        if digest(text) != expected:
            raise SystemExit(f"Prompt {seed} differs from the fixed template.")
        with (output / f"prompt_{seed}.json").open("x", encoding="utf-8") as handle:
            json.dump({"template": text}, handle, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.train, args.output)
