# SpeechAudio LM: data, baselines, and evaluation

This repository contains the dataset preparation, modular cascaded baselines, and
metric suite for SpeechAudio LM, which studies generation between environmental
audio and speech. Learned SALM models are implemented in the companion
[SALM-model repository](https://github.com/lovenya/SALM-model).

## What is here

| Path | Purpose |
| --- | --- |
| `baseline.py` | Single-backend inference |
| `baseline_cascaded.py` | ASR/captioning → text reasoning → audio/speech generation |
| `evaluate.py`, `evaluation/` | Metric selection, scoring, validation, and reports |
| `baselines/models/` | Model adapters with optional dependencies loaded per backend |
| `configs/` | Dataset policies, model capabilities, metric settings, and named paths |
| `data/` | Split metadata, quality decisions, tags, and reference pools |
| `scripts/build_clean_v2_manifests.py` | Direction-specific training manifest construction |
| `scripts/run_geval_audio_qwen3_criterion.py` | Executable audio-judge rubrics and protocol |
| `tests/` | Manifest, metric, result, and backend regression checks |

Audio, model weights, generated samples, caches, and machine-specific working
notes stay outside Git. Tests that protect scientific behavior belong with the code.

## Dataset

TTAS has fixed 80/10/10 train/validation/test splits using seed `1337` and
stratification by gender and bucketed emotion. Filtering preserves original split
membership and row order. The final clean-v2 manifests are direction-specific:

| Direction | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Audio → speech (A2S) | 17,596 | 2,206 | 2,197 |
| Speech → audio (S2A) | 15,033 | 1,887 | 1,878 |

The v6 policy excludes a direction when its final score is null or ≤3, scenario
plausibility is ≤2, or target-modality success is 1. Policy and eligibility decisions
are recorded in `configs/ttas_geval_audio_v6_clean_v2.json` and `data/quality/`.
The [dataset audit](docs/Geval_prompts/ttas_geval_audio_v6_dataset_audit.md)
records score provenance.

The six final manifests live at `data/manifests/clean_v2/{a2s,s2a}/ttas_{train,val,test}.jsonl`.
They and the media are currently local release dependencies; a Git clone alone does
not provide the complete training dataset. The builder also needs the original v6
score files named in its policy config. Do not substitute a newly scored dataset
and assume it reproduces the submitted splits.

## Setup and paths

See the [environment and asset reference](docs/SETUP.md) for recorded backend
anchors, packaging caveats, and lightweight checks.

Python dependencies vary by model and metric backend. Use `uv` with an explicitly
selected environment; compatible metrics can share an environment, while conflicting
native/model stacks need isolation. There is currently no complete, portable public
installation recipe for every backend.

`configs/project_paths.json` defines roots and named assets. Set its roots for your
machine or override them with `SALM_REPO_ROOT`, `SALM_DATASETS_ROOT`,
`SALM_RESULTS_ROOT`, `SALM_MODEL_ROOT`, `SALM_ENVIRONMENT_ROOT`, and
`SALM_CACHE_ROOT`. The committed paths reflect the research workspace and require
configuration on another machine. Model and metric configs use these placeholders.

The examples below assume a prepared environment and local model assets. Set
`SALM_PYTHON` to that environment's Python interpreter. `--dry-run` inspects selection
and paths without running neural inference.

```bash
export SALM_PYTHON=/absolute/path/to/prepared-env/bin/python
uv run --offline --no-project --python "$SALM_PYTHON" baseline.py \
    --model audiogen --task T2A --split test --num-samples 2 --dry-run
```

## Baselines

The modular cascade supports independent ASR, captioning, text reasoning, speech
synthesis, and audio generation backends. See [baseline conventions](baselines/README.md)
for selectors and stage artifacts. A dry run of a cascade is:

```bash
uv run --offline --no-project --python "$SALM_PYTHON" baseline_cascaded.py \
    --pipeline S2A --asr whisper --text-model llama3_3_70b_instruct \
    --t2a tangoflux --split test --num-samples 2 --dry-run
```

`reference` ASR/captioning selectors use paired ground-truth text. They are controls,
not audio-conditioned understanding backends. Likewise, the single-backend
Qwen3-Omni A2S adapter uses paired `speech_text` before speech synthesis.

## Evaluation

See [metric semantics and coverage](docs/METRICS.md) for preprocessing, aggregation,
versioning, and failure reporting contracts.

Select metrics explicitly and pass the exact generated-output manifest for cascaded
stages or SALM runs. Use the direction-specific dataset config for the cohort being
evaluated. For example:

```bash
uv run --offline --no-project --python "$SALM_PYTHON" evaluate.py \
    --model salm_e2e --stage a2s --evaluated-run-id RUN_ID \
    --manifest /absolute/path/to/manifest.jsonl \
    --dataset-config configs/ttas_clean_v2_a2s_dataset.json \
    --metrics asr_wer,dwer,utmos --split test --dry-run
```

| Stage/output | Example metric IDs |
| --- | --- |
| ASR (`s2t`) | `wer` |
| Captioning (`a2t`) | `mace`, `spider`, `aac_clapsim`, `fense` |
| Intermediate text (`t2t`) | `nli_contradiction`, `geval_text_plausibility` |
| Generated speech (`a2s`, `t2s`) | `asr_wer`, `dwer`, `utmos`, `dnsmos` |
| Generated audio (`s2a`, `t2a`) | `fad`, `kad`, `kl_passt`, `inception_score`, `target_caption_clap_score` |
| Generated audio or speech | `geval_audio_plausibility`, `geval_audio_reference` |

`configs/task_metric_map.json` contains the full allowed mapping; availability also
requires the backend environment and assets. `asr_wer` compares the paired transcript
with ASR of generated speech; `dwer` compares ASR of reference and generated speech.
Target-caption CLAP and exact-generation-prompt CLAP are separate scores.

Canonical scoring consumes the full manifest. Use `--temporary --max-samples 2`
for a small compute check. Each metric writes its own run under
`{results_root}/evals/stages/<direction>/<stage>/<model>/<dataset>/<split>/<evaluated_run_id>/<metric_id>/<eval_run_id>/`.
Run metadata, configs, sample-level results, errors, and summaries preserve coverage;
partial results are not automatically comparison-ready.

The dataset filter is pinned to G-Eval Audio v6. Later judge revisions also exist in
source. Reproducing an old table requires its exact prompt/scoring version, generated
manifests, and cohort; current defaults alone are insufficient.

## Reproducibility status

The source includes data policies, baseline adapters, scoring logic, and substantive
regression tests. A full paper reproduction still needs a release manifest tying
reported systems to exact checkpoints, model revisions, environments, generation
settings, judge versions, and evaluation cohorts. Final dataset manifests/media,
portable backend locks and setup instructions, and table regeneration inputs also
need a public release route. This repository does not yet constitute a one-command
paper reproduction.
