# Statistically Aligned Conformal Prediction

Zhen Zhang, Baiying Xin, Xin Liu and Jiaye Teng · *iFuture*

[ACP](acp.py) fits a correction to the residuals of a fixed predictor and calibrates prediction intervals on a separate sample. The [analysis scripts](analysis/) generate simulation records, regression and review results, figures and selected LaTeX table rows from local inputs.

## Using ACP

With NumPy installed, import `fit_acp` from the repository root.

```python
from acp import fit_acp

interval = fit_acp(frozen, correction, x_fit, y_fit, x_cal, y_cal, alpha=0.1)
lower, upper = interval(x_test)
```

`frozen` is a callable that returns one prediction per row. `correction` is a regressor with `fit` and `predict` methods. Use one-dimensional NumPy arrays for targets and predictions. Keep the fitting and calibration samples disjoint.

## Environment

Run the shell blocks from the directory containing this README. The numerical environment uses Linux and Python 3.9.18. Keep assertions enabled. The fixed-model driver uses Unix fork. Model inference uses a separate Python 3.11 environment.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export EXP=analysis/regression/experiments
export UCI_ROOT="$PWD/local/uci"
export MPLBACKEND=Agg
mkdir -p local runs
```

Run the commands in the same shell. Start with an empty `runs/` directory. The full studies can take substantial CPU time and disk space. The repository excludes local data, model weights and generated outputs.

## Simulation and bound calculations

The first loop generates the primary draws. The comparisons script calculates the allocation and rank comparisons and the lower bounds used by Figure 4. The follow-up driver uses the three settings identified in the first amplitude sweep and a separate full sweep at 400 labels. Its outputs remain separate from the original 182 settings.

```bash
for study in rotation amplitude shift quality gaussian lookup; do
    python "$EXP/replay.py" "$study" --jobs 2 --output "runs/$study.csv.gz"
done
python "$EXP/additional.py" population --output runs/population
python "$EXP/additional.py" frequency --jobs 2 --output runs/frequency
python "$EXP/comparisons.py" --output runs/comparisons
python analysis/bounds.py --output runs/tables/cert.tex
python analysis/follow_up.py --jobs 2 --output runs/follow_up
```

The paired regression and simulation seeds come from [common.py](analysis/regression/experiments/original/common.py). The fixed-model study uses seed 20261213. Rotation and lookup jobs each represent a batch. For heteroscedasticity and Boost, see the C++ section below.

## UCI data and regression studies

The download script obtains six archives from the UCI Machine Learning Repository. You can also place extracted files under `UCI_ROOT` using the paths below and omit the download command.

| Source | Path relative to UCI_ROOT |
|---|---|
| [Bike Sharing](https://doi.org/10.24432/C5W894) | `bike/hour.csv` |
| [Concrete Compressive Strength](https://doi.org/10.24432/C5PK67) | `concrete/Concrete_Data.xls` |
| [Seoul Bike Sharing Demand](https://doi.org/10.24432/C5F62R) | `seoul/SeoulBikeData.csv` |
| [Wine Quality](https://doi.org/10.24432/C56S3T) | `wine/winequality-red.csv`, `wine/winequality-white.csv` |
| [Abalone](https://doi.org/10.24432/C55C7W) | `abalone/abalone.data` |
| [Communities and Crime](https://doi.org/10.24432/C53W3X) | `communities/communities.data` |

The input manifest covers the five files used in the main comparisons. The additional random-split controls use Abalone and Communities and Crime as well.

```bash
python "$EXP/original/prepare_data.py"
python analysis/verify_inputs.py --uci "$UCI_ROOT"
python "$EXP/replay.py" real --data "$UCI_ROOT" --jobs 2 --output runs/real.csv.gz
python "$EXP/additional.py" controls --jobs 2 --output runs/controls
python "$EXP/fixed.py" --data "$UCI_ROOT" --jobs 2 --output runs/fixed.csv.gz
python "$EXP/summary.py" runs
```

### C++ implementation of Boost

Compile the supplied C++17 source locally. The heteroscedasticity study uses simulated inputs. The other two commands require the UCI files and the exported `UCI_ROOT`.

```bash
g++ -O3 -std=c++17 -shared -fPIC "$EXP/extended/length_boost.cpp" -o "$EXP/extended/length_boost.so"
python "$EXP/additional.py" hetero --jobs 2 --output runs/hetero
python "$EXP/additional.py" boost --jobs 2 --output runs/boost
python "$EXP/additional.py" sources --jobs 2 --output runs/sources
```

### Figures 1–6 and E.1

The following command reads the rotation, amplitude, quality, Gaussian and main UCI draws, the comparison bounds and the full fixed-model summaries. It writes seven PDFs under `runs/figures/` and CSV summaries under `runs/`. Use all repetitions and study settings for these plots. Figure 2 displays positive amplitudes at the smallest, middle and largest sample sizes. The CSV includes all amplitudes and sample sizes. Each point on the right of Figure E.1 uses the ratio of the two mean lengths over 60 splits for one frozen model.

```bash
python analysis/plot_regression.py runs
```

## Review studies and Figure 7

Obtain the materials directly from the providers under the terms for the version you use. Place each input in the indicated location. Keep the resulting review work directories private. They contain review texts, example sentences and model outputs.

| Source | Local location |
|---|---|
| [VADER human ratings](https://github.com/cjhutto/vaderSentiment/tree/master/additional_resources) | Save the original `hutto_ICWSM_2014.tar.gz` as `local/raw/vader.tar.gz`. The script reads Amazon review snippets. |
| [Yelp Review Full](https://huggingface.co/datasets/Yelp/yelp_review_full) | Save the test split Parquet file as `local/raw/yelp.parquet`. |
| [Stanford Sentiment Treebank](https://nlp.stanford.edu/sentiment/) | Use the five-class training set. Save the training trees from `trees/train.txt`, one tokenized training sentence per line, or JSON Lines with a `sentence` field as `local/raw/sst-train.txt`. |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Download the model snapshot to `local/model/`. |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Download the encoder snapshot to `local/model/mini/`. |

[The manifest](analysis/input_checksums.txt) records file checksums for VADER, Yelp and both models. The review driver verifies these before use. The prompt builder matches sentence fingerprints to the local SST training text, preserves the fixed order and ratings for seeds 17, 29 and 43, and verifies each complete prompt. It stops on mismatches. For SST, keep the original token spacing, case and punctuation. A binary sentiment subset will omit neutral examples.

```bash
python -m pip install pyarrow==21.0.0
export RAW_DIR="$PWD/local/raw"
export SST_TRAIN="$RAW_DIR/sst-train.txt"
export MODEL_DIR="$PWD/local/model"
python3.11 -m venv .venv-inference
export INFER_PYTHON="$PWD/.venv-inference/bin/python"
"$INFER_PYTHON" -m pip install -r requirements-inference.txt
THREADS=8 WORKERS=4 bash analysis/rebuild_reviews.sh "$RAW_DIR" "$SST_TRAIN" runs/reviews
python analysis/plot_reviews.py runs/reviews
```

For text preparation alone, set `PREPARE_ONLY=1` and choose a different new output directory. This step only requires the numerical environment, PyArrow and the three text inputs.

The four pools are `product`, `yelp`, `product2` and `yelp2`. Each pool has 400 target splits. The primary pools use six label budgets and the additional pools use 400 labels. The per-pool files `summary.csv` and `runs.npy` retain the six methods and both score conditions. The plotting command produces `runs/reviews/figures/reviews.pdf` and table rows under `runs/reviews/tables/`. The three benchmarks in the joint win event are Vanilla, Global and Target.

The review intervals measure variation across target splits for fixed texts, prompts, model scores and features. Model scores and runtimes can vary across hardware and software environments.
