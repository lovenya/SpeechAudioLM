# Metric semantics and coverage

`evaluate.py` scores persisted generation manifests. The authoritative task mapping
is [task_metric_map.json](../configs/task_metric_map.json); backend settings are in
[eval_metrics.json](../configs/eval_metrics.json). An allowed metric still requires
its environment and assets. `urgentmos` and `spk_sim` currently have no configured
backend and are unavailable.

## Select the stage and inputs

| Stage | Input being scored | Metrics |
| --- | --- | --- |
| `a2t` | Generated caption and reference scene | `mace`, `spider`, `aac_clapsim`, `fense` |
| `s2t` | Generated transcript and paired transcript | `wer` |
| `t2t` | Input and generated intermediate text | `nli_contradiction`, `geval_text_plausibility`, `geval_text_reference` |
| `a2s`, `t2s` | Generated speech | `asr_wer`, `dwer`, `utmos`, `dnsmos`, audio G-Eval |
| `s2a`, `t2a` | Generated environmental audio | `fad`, `kad`, `kl_passt`, `inception_score`, both CLAP scores, audio G-Eval |

`--stage t2t` requires `--direction a2s` or `s2a`. Other stages imply a direction;
a conflicting explicit direction is rejected. Score cascade components using their
own stage manifests. Final audio alone does not define an ASR or captioning score.

Use the exact target manifest and evaluated run ID. For cascaded stages the current
resolver needs `--manifest`; it does not infer nested cascade paths. `--model cascaded`
is an evaluator category label, with concrete model identity retained in the target
manifest and stage metadata.

## Speech and text

Whisper-backed `asr_wer` is `WER(reference_transcript, ASR(generated_speech))`.
Directional `dwer` is `WER(ASR(reference_speech), ASR(generated_speech))`. Both use
fixed English transcription and retain normalized and raw edit counts. The primary
aggregate sums substitutions, deletions, insertions, and reference-word counts before
dividing; macro utterance WER is a separate diagnostic. Conservative normalization
uses Unicode NFKC, case folding, punctuation-to-space replacement, and collapsed
whitespace. Empty normalized references are errors. See
[WER primitives](../evaluation/metrics/wer.py) and [worker policy](../scripts/wer_backend.py).

The internal `wer` metric currently follows an older path: whitespace normalization
only and mean per-utterance WER. Its empty-reference convention is 0 for an empty
hypothesis and 1 otherwise. It does not share the Whisper workers' normalization or
corpus aggregation. Preserve this distinction when interpreting existing results.

UTMOS uses the official UTMOSv2 `fusion_stage3`, fold 0 / checkpoint seed 42,
pretrained model, five stochastic repetitions, and no optional silence removal.
Native random segmentation remains stochastic; a checkpoint's training seed does
not fix inference RNG streams. Batch settings and failure recovery are recorded.
See [UTMOS policy](../evaluation/metrics/utmos_policy.py).

DNSMOS returns the overall score as `dnsmos`, retaining P.808, signal, background,
and overall components. Runtime device, worker count, and ONNX threads are recorded.
Neither MOS predictor replaces a human listening study.

NLI contradiction is a risk diagnostic over intermediate text. Neutral predictions
are not automatically failures; entailment is not required for an open-ended response.

## Caption and audio metrics

Target-caption CLAP compares generated audio with the dataset target caption.
Prompt-adherence CLAP compares it with the exact persisted generation prompt. The
[CLAP policy](../evaluation/metrics/clap_score.py) forbids cross-field fallback and
records LAION-CLAP's 48 kHz mono, peak-normalization, PCM round-trip, and 77-token
RoBERTa behavior.

Captioning `aac_clapsim` uses MS-CLAP 2023, a different backend. Its released 44.1 kHz,
seven-second tiling/random-crop behavior is preserved and seeded with `1337` over
ordered surviving rows. Candidate text is preserved; inputs exceeding GPT-2's hard
context limit produce attributable errors. Filtering changes the crop stream, so
independently scored subsets are not merged as if scored once.

MACE reconstructs per-sample scores from CLAP similarity and binary fluency-error
indicators as `clap_sim * (1 - penalty * fer)`. The backend's repeated corpus scalar
is not treated as a per-sample score. SPIDEr preserves its official corpus score;
that value need not equal the mean of sentence-level SPIDEr scores. See
[AAC validation](../evaluation/metrics/aac_audio.py) and
[caption preprocessing](../evaluation/metrics/aac_preprocessing.py).

FAD, KAD, and Inception Score are corpus results, not independent sample scores.
They require the configured minimum valid corpus size; the worker does not duplicate
examples to satisfy it. AudioLDM Eval may compute FAD and Inception Score in one
backend pass while retaining separate metric results. FAD, KAD, and KL-PaSST are
lower-is-better; Inception Score is higher-is-better.
KAD summary metadata now correctly marks that direction; stored numerical scores
are unchanged. A pinned backend and its configured backbone are part of the metric
definition.

KL-PaSST is paired despite its corpus-level report. It pools window logits before
softmax and computes `KL(P_generated || P_reference + 1e-6)`, then averages passed
pairs. Reference/generated identities and the selected window collection policy
must match. See [KL-PaSST policy](../evaluation/metrics/kl_passt.py).

Audio and text G-Eval retain separate metric IDs: `geval_audio_*` and `geval_text_*`.
They score criteria independently and combine scores using the selected protocol.
Persist prompt version, scoring-policy version, exact prompts, responses, feedback,
criterion scores/weights, model settings, and coverage. Current audio rubrics are in
[the executable runner](../scripts/run_geval_audio_qwen3_criterion.py); human-readable
[rubric notes](Geval_prompts/geval_criterion_prompts.md) also contain historical versions.
The v6 dataset filter and later evaluator revisions are distinct protocols.

## Coverage and saved results

Canonical evaluation consumes the full provided manifest; a start offset or sample
limit requires `--temporary`. This checks the provided cohort, not whether that
manifest is a complete external dataset split. Preserve split membership and order
when preparing target manifests, including missing/failed generations.

Failed inputs and metric errors remain attributable to sample IDs. Reports retain
attempted, passed, and error counts and failed IDs. Policy validators reject invalid
values and identity mismatches; structural result validation rejects duplicate,
missing, or unexpected row IDs. A structurally accepted result may still contain
errors: inspect `result_status`, per-metric counts, and `comparison_ready` rather than
using `scientifically_valid` as proof of complete, comparable measurements.

Each metric writes its own `run.json`, `config.json`, `manifest.jsonl`, `inspect.json`,
`errors.json`, `summary.json`, and `report.md`, with backend artifacts under `artifacts/`.
Runs are grouped by direction, stage, model, dataset, split, evaluated run ID, metric,
and evaluation run ID. Do not silently drop failed rows or compare systems with
unexamined differences in successful cohorts.
