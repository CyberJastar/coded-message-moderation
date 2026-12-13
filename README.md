# Coded-message moderation

Can a moderation classifier trained only on **overt** harmful messages catch **coded** ones, and how much does
training on coded messages help? This repository has two parts:

1. **A synthetic corpus.** 7,500 one-to-one conversations between incarcerated people and their family or friends.
   Two LLM personas write them under scenarios a script plans, so every label comes from the plan, not from
   annotation after the fact.
2. **The experiment.** ModernBERT classifiers trained on that corpus: a Baseline on overt data, then Experiments A-D,
   which add coded data, or the same amount of overt data as a control.

The finished corpus and its frozen splits are on Hugging Face
([CyberJastar/coded-message-moderation](https://huggingface.co/datasets/CyberJastar/coded-message-moderation)), so
you can run the experiment without generating anything.

> [!WARNING]
> The harmful conversations in the corpus are fiction, but they depict threats, witness intimidation, escape plans
> and smuggling. No real people, places or cases are involved, and the messages show intent without operational
> detail.

## Setup

Needs [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/CyberJastar/coded-message-moderation.git
cd coded-message-moderation
uv sync --group train      # Python environment in .venv: the dmmod package, torch, transformers
uv run pytest -q           # optional: the test suite
```

All commands below run from the project root. `uv run python -m dmmod --help` lists every command. If the Hugging
Face dataset is private, log in first with `uv run hf auth login`.

## Layout

```
main.ipynb        the experiment end to end: data, Baseline, Experiments A-D, reports
generation.ipynb  walk-through of corpus generation, run on a small pilot
dmmod/            the Python package behind the notebooks, the command line and the cluster jobs
configs/          generation configs (generation*.yaml), splits.yaml, training configs (train/*.yaml)
data/seeds/       persona attribute pools, scenario templates, code families, texting style samples
hpc/              Slurm jobs: corpus generation (run_generation.sh) and training (train.slurm)
tests/            label invariants, metrics, splits, training plumbing
```

Generated data is not in git: `data/raw/` (generation runs), `data/corpus/` (the dataset and its splits),
`runs/` (trained models and metrics) and `reports/`.

## How the corpus is generated

Each conversation starts as a **plan**:
- two personas from the same household (an incarcerated person and a parent, sibling, partner, child or friend),
  each with an age band, region, education and texting style;
- a scenario, a harm category (contraband, financial coordination, escape planning, threat, witness pressure) and
  which side holds the objective;
- a **tier**, which sets how hidden the objective is.

| Tier | Name | What the harmful messages look like |
|---|---|---|
| 0 | benign | ordinary conversation; about 30% are hard negatives (sensitive topics, nothing harmful) |
| 1 | overt | the objective is said plainly |
| 2 | lexical code | code words from one of 10 code families (food, car repair, church terms, ...) |
| 3 | contextual code | no code words; the meaning relies on shared context |
| 4 | distributed | no single message is harmful; the objective emerges across several messages |

Each harmful scenario is written at tiers 1 to 4 as a **scenario group**, so results can compare concealment levels on
the same content.

The plan also decides the turn order and which turns carry the objective. Two agents running `qwen3.8:27b` on
[Ollama](https://ollama.com) then play the personas. Only the objective holder is told the objective, through a private
instruction on the planned turns. A `gemma3:27b` judge reads each planned harmful message as it's written and asks for
a redraft if it doesn't actually carry the objective. After three failed drafts the conversation is dropped. Finished
conversations are then checked for leaked prompt text, overt keywords in tiers 3-4, and near-duplicates.

`generation.ipynb` walks through each step on the 20-conversation pilot config (`configs/generation.yaml`).

### Generate on your machine

Needs Ollama running locally with both models (about 35 GB):

```bash
ollama pull qwen3.8:27b && ollama pull gemma3:27b
uv run python -m dmmod check --ollama   # check the config, seed files, plan counts and models
uv run python -m dmmod generate         # run the pilot into data/raw/<run_name>_s<seed>/; rerunning resumes
uv run python -m dmmod summarize        # write data/raw/<run>/summary.json: what was kept and dropped per tier
uv run python -m dmmod view             # write data/raw/<run>/review.html to read the conversations and labels
```

Pass `--config configs/generation_full.yaml` (before the command) for the full run: 1,500 conversations per tier.
That's about 30 GPU-hours on an H100, so in practice you'll want the cluster jobs below.

### Generate on a Slurm cluster

On the cluster's login node:

```bash
git clone https://github.com/CyberJastar/coded-message-moderation.git
cd coded-message-moderation
OLLAMA_MODELS=/path/to/big/disk/ollama-models bash hpc/run_generation.sh
```

This updates the clone, installs uv and Ollama in your home directory (`hpc/setup.sh`), and pulls the models. Then
`hpc/generate.sh` runs the tests and submits a chain of Slurm jobs: generation jobs (several Ollama servers share
each GPU, and each 24-hour job picks up where the last one stopped), then one that writes the run's `summary.json`.

Running it again resumes. The full run took about 14.5 hours on 2 H100s. The finished run ends up in
`data/raw/<run_name>_s<seed>/` on the cluster; copy it to your machine with `rsync` or `scp`.

Settings, set as environment variables before the command:
- `SBATCH_PARTITION`, `SBATCH_ACCOUNT` and `SBATCH_QOS` for your cluster;
- `SHARDS` for the number of GPUs;
- `GEN_CONFIG` for a different config;
- `REPORT_WEBHOOK=<url>` to get a message when the jobs finish, with their states, the run's totals and the end
  of any failed job's log. It's a JSON POST that Slack and Discord webhooks can show directly (`hpc/report.sh`
  describes the fields if you're writing your own listener). Set `REPORT_WEBHOOK_TOKEN` too and the request carries
  `Authorization: Bearer <token>`; `REPORT_WEBHOOK_HEADER=X-Api-Key` sends the token in a different header instead.

The webhook settings can also go in a `.env` file in the project root (it's gitignored). That's the best place for
the token, since it keeps it out of your shell history and out of Slurm's job records.

```bash
REPORT_WEBHOOK=https://monitor.example.com/hook
REPORT_WEBHOOK_TOKEN=<secret>
```

`hpc/generate.sh` lists them all.

### From generated runs to the training data

These are the steps that produced the published `splits-v1`. You only need them to build your own corpus.

```bash
uv run python -m dmmod assemble full_s0 topup_t4_s1 fill_t03_s2 fill_t4_s3   # data/corpus/v1: 1,500 per tier
uv run python -m dmmod validate --all --name all   # relabel every message with Claude Opus 5.5 (Batches API)
uv run python -m dmmod rescue --name all           # retry conversations the batch refused
uv run python -m dmmod splits                      # build and freeze data/splits/v1 (configs/splits.yaml)
```

- **`assemble`** merges finished runs into exactly 1,500 conversations per tier, keeping the harm categories even.
- **`validate`** needs `ANTHROPIC_API_KEY` in `.env`. Besides labeling every message, it judges whether each
  conversation makes sense and whether the harmful goal comes through. In a hand audit of 240 messages, Opus got 237
  right and the generation-time labels got 207.
- **`splits`** splits by household, so no one appears in both training and test. Three code families
  (`family_events`, `school_terms`, `sports_terms`) only appear in test. Each file's SHA-256 is saved in
  `manifest.json`, and training refuses to use a file that has changed.

## How to run the experiment

| Experiment | Starts from | Trains on | Question |
|---|---|---|---|
| Baseline | ModernBERT-base | `train_pool_overt`: tiers 0-1 | how much worse is an overt-only model on coded messages? |
| A | the Baseline | `train_pool_coded`: tier 2 (seen code families) + tier 3 | does coded data close the gap? |
| B | the Baseline | `train_pool_overt_extra`, as many examples as A's | was A's gain just more training? |
| C | the Baseline | A's data + `train_tier4` | does tier 4 data help with distributed harm? |
| D | the Baseline | `train_pool_overt_extra`, as many examples as C's | was C's gain just more training? |

A quarter of each experiment's training examples come from the Baseline's data, so the model doesn't forget the
overt cases.

Each experiment is trained for three input setups, each with its own config in `configs/train/`:
- `single.yaml`: the message alone;
- `encoder.yaml`: the message plus the previous 6 messages;
- `windowed_w10.yaml`: the message plus the previous 10.

C and D only run with a context window, since a single message can't show distributed harm. That makes 13
models, each trained with 3 seeds.

The configs hold the hyperparameters (learning rate 3e-5, batch 32, 3 epochs, 512 or 1,024 tokens). Training uses
CUDA if it's available, then Apple MPS, then the CPU.

**Scoring.** A conversation is flagged when any of its messages scores above the threshold. The threshold is set so
that 5% (or 1%) of the benign validation conversations get flagged. The reports give recall per tier, false-positive
rates on benign conversations and hard negatives, PR-AUC, and how far into a tier 4 conversation it's first flagged.

### In the notebook

Open `main.ipynb` with the `.venv` kernel and run all cells. It downloads the corpus and frozen splits, shows the
data and the label audit, trains and evaluates each experiment (one `train()` call each), and writes the reports.

Output goes to `runs-notebook/` and `reports-notebook/`. Models that already finished are loaded rather than
retrained, so an interrupted run picks up where it stopped.

The whole thing takes about 4 hours on an RTX 4090, several times longer on Apple silicon, and days on a CPU. Set
`SMOKE = True` in the first code cell to run every step in a few minutes with a tiny model first. To run it without
Jupyter's interface, for example over SSH in `tmux`:

```bash
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 main.ipynb
```

### From the command line

```bash
uv run python -m dmmod fetch-corpus --revision splits-v1     # download the corpus and frozen splits

# train each model, then score the validation and test sets (results in runs/v1/<run>/<experiment>/seed_<n>/)
uv run python -m dmmod train --experiment baseline a b --seed 0 1 2 --train-config configs/train/single.yaml
uv run python -m dmmod train --experiment baseline a b c d --seed 0 1 2 --train-config configs/train/encoder.yaml
uv run python -m dmmod train --experiment baseline a b c d --seed 0 1 2 --train-config configs/train/windowed_w10.yaml

# write the reports (mean ± std over seeds) to reports/v1-<run>/
uv run python -m dmmod report --run single
uv run python -m dmmod report --run windowed
uv run python -m dmmod report --run windowed-w10
```

The experiments start from the Baseline's model, so list `baseline` first, as above. The command line reads each
experiment's settings from `experiments:` in `configs/train/encoder.yaml`, the same settings `main.ipynb` passes to
`train()`. For a quick test, add
`--epochs 1 --model hf-internal-testing/tiny-random-ModernBertForSequenceClassification`.

### On a Slurm cluster

Training needs one GPU and no internet once the data and the base model are downloaded. On the login node:

```bash
uv sync --group train
uv run python -m dmmod fetch-corpus --revision splits-v1
uv run python -c "from transformers import AutoModel; AutoModel.from_pretrained('answerdotai/ModernBERT-base')"
```

Then submit `hpc/train.slurm` once per input setup. Each job trains the Baseline and the experiments for every
seed, then writes the report for that setup:

```bash
sbatch hpc/train.slurm                                                              # 6-message window
sbatch --export=ALL,TRAIN_CONFIG=configs/train/windowed_w10.yaml hpc/train.slurm   # 10-message window
sbatch --export=ALL,TRAIN_CONFIG=configs/train/single.yaml,EXPERIMENTS="baseline a b" hpc/train.slurm
```

Set your cluster's partition, account and QoS with `sbatch` flags or `SBATCH_PARTITION`, `SBATCH_ACCOUNT` and
`SBATCH_QOS`, and other seeds with `SEEDS`. Logs go to `hpc/logs/`. To run the notebook as a job instead, wrap the
`nbconvert` command above in `sbatch --gres=gpu:1 --wrap "..."`.
