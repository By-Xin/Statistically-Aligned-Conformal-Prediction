import json, os, tarfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

base = Path(os.environ["RAW_DIR"])
inputs = ["yelp.parquet", "vader.tar.gz"]
Path("hashes.json").write_text(
    json.dumps(
        {name: hashlib.sha256((base / name).read_bytes()).hexdigest() for name in inputs}, indent=2
    )
)
tables = {"yelp": pd.read_parquet(base / "yelp.parquet")}
with tarfile.open(base / inputs[1]) as archive:
    for name, stem in [("product", "amazonReviewSnippets")]:
        lines = (
            archive.extractfile("hutto_ICWSM_2014/" + stem + "_GroundTruth.txt")
            .read()
            .decode("utf-8-sig")
            .splitlines()
        )
        frame = pd.DataFrame(
            [line.split("\t", 2) for line in lines if line.strip()], columns=["id", "score", "text"]
        )
        frame["label"] = (frame.score.astype(float) + 4) / 2
        tables[name] = frame
templates = [json.load(open(f"prompt_{seed}.json"))["template"].lower() for seed in (17, 29, 43)]
for name, frame in tables.items():
    folder = Path(name)
    folder.mkdir(exist_ok=True)
    frame = frame.dropna(subset=["text", "label"]).copy()
    frame["text"] = frame.text.map(lambda text: " ".join(text.split()[:120]))
    frame = frame.drop_duplicates("text")
    frame = frame[
        ~frame.text.map(
            lambda text: any(
                ("review: " + text.lower() + "\nrating:") in template for template in templates
            )
        )
    ]
    print(name, len(frame), frame.label.min(), frame.label.max(), flush=True)
    assert frame.label.between(0, 4).all()
    target = frame.sample(n=2210, random_state=20261214)
    np.save(folder / "rows.npy", target.index.to_numpy())
    np.save(folder / "labels.npy", target.label.to_numpy(dtype=float) / 4)
    np.save(folder / "anchors.npy", np.linspace(0, 1, 5))
    (base / (name + ".json")).write_text(json.dumps(dict(text=target.text.tolist())))
    if name in ["yelp", "product"]:
        holdout = frame.drop(index=target.index).sample(n=1000, random_state=20261215)
        assert set(target.text).isdisjoint(holdout.text)
        folder = Path(name + "2")
        folder.mkdir(exist_ok=True)
        np.save(folder / "rows.npy", holdout.index.to_numpy())
        np.save(folder / "labels.npy", holdout.label.to_numpy(dtype=float) / 4)
        np.save(folder / "anchors.npy", np.linspace(0, 1, 5))
        (base / (folder.name + ".json")).write_text(json.dumps(dict(text=holdout.text.tolist())))
