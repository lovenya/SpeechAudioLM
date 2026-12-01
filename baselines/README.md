# Baseline runners

`baseline.py` runs one backend. `baseline_cascaded.py` runs individual stages or a
cascade from input audio/speech through text reasoning to generated speech/audio.
Optional model dependencies load inside their adapters in `models/`.

| Stage | CLI selector | Backends |
| --- | --- | --- |
| Speech recognition | `--asr` | `audio_omni`, `reference`, `whisper`, `qwen3_asr` |
| Audio captioning | `--captioner` | `audio_omni`, `reference`, `audio_flamingo_next`, `qwen3_omni_captioner` |
| Text reasoning | `--text-model` | `template`, `qwen3_32b`, `llama3_3_70b_instruct` |
| Speech synthesis | `--tts` | `audio_omni`, `qwen3_omni`, `f5_tts`, `cosyvoice3` |
| Audio generation | `--t2a` | `audiogen`, `tangoflux`, `audio_omni` |

`--pipeline` accepts `A2T`, `S2T`, `T2T`, `T2A`, `T2S`, `A2S`, and `S2A`.
Each stage can run in its own compatible environment; pass its persisted output to
the next stage rather than forcing every model dependency into one environment.
Per-stage model-path overrides are exposed by `--help`.

With `SALM_PYTHON` pointing to a prepared environment, inspect an A2S cascade:

```bash
uv run --offline --no-project --python "$SALM_PYTHON" baseline_cascaded.py \
    --pipeline A2S --captioner audio_flamingo_next \
    --text-model llama3_3_70b_instruct --tts cosyvoice3 \
    --split test --num-samples 2 --dry-run
```

`reference` supplies paired ground-truth text and is an oracle control. The
single-backend Qwen3-Omni A2S adapter also uses paired `speech_text` before TTS;
it does not implement scene understanding.

## Artifacts

The cascaded runner retains `legacy` and `v1` result formats. The default remains
`legacy`; `--results-schema v1` selects stage artifacts for individual stage runs.
Keep that setting explicit when matching existing results.

V1 stage runs live under `{results_root}/cascaded/stages/`. Their relative paths are:

```text
a2t/<model>/<dataset>/<split>/<run_id>/
s2t/<model>/<dataset>/<split>/<run_id>/
t2t/<direction>/<model>/from-<a2t_or_s2t>/<upstream_model>/<dataset>/<split>/<run_id>/
t2a/<model>/from-t2t/<upstream_model>/<dataset>/<split>/<run_id>/
t2s/<model>/from-t2t/<upstream_model>/<dataset>/<split>/<run_id>/
```

`results_structure.py` constructs and validates these paths.
Legacy cascades use
`{results_root}/baselines/cascaded/<pipeline>/<variant>/<dataset>/<split>/`.
Logs use the corresponding configured log root. `--temporary` redirects checks to
temporary roots. Generated media, caches, logs, and result manifests stay outside Git.

Preserve sample IDs, reference fields, exact prompts, stage model identities, and
upstream lineage. Score intermediate text using the appropriate `a2t`, `s2t`, or
`t2t` stage, and final generated speech/audio using `a2s` or `s2a`. Cascaded evaluation
currently requires an explicit `evaluate.py --manifest` path. The evaluator's
`--model cascaded` value is a category label; concrete identities remain in the
manifest and stage metadata.

Use `configs/model_capabilities.json` and `configs/task_metric_map.json` for supported
tasks and metrics. A backend appearing in those files does not mean its environment
or weights are supplied in a fresh clone.
