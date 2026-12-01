# Environments and external assets

The evaluator runs each external metric with the interpreter selected by
[eval_metrics.json](../configs/eval_metrics.json). Configure named roots in
[project_paths.json](../configs/project_paths.json) for your machine. The baseline
adapters similarly need backend-specific packages and local model assets. A list of
supported adapters is not an installation manifest.

Use `uv` and an explicitly selected interpreter/environment. Reuse a compatible
environment for small orchestration or metadata tasks; isolate incompatible native
or model stacks. Do not synchronize a shared environment from a lockfile covering
only one of its workloads.

## Recorded environment anchors

These are anchors from the research setup, not universal installation commands:

| Workload | Recorded Python | Main anchors and extra requirements |
| --- | --- | --- |
| Shared speech/caption metrics | 3.12.4 | Torch 2.9.1, torchaudio 2.9.1, Transformers 4.57.6, AAC Metrics 0.5.5, Whisper 20250625, MS-CLAP 1.3.4, UTMOSv2 1.3.1.dev0; cached model/tokenizer/ONNX assets; Java for SPICE |
| AudioLDM FAD/Inception | 3.10.13 | Torch 2.6.0; AudioLDM Eval source `8dc07ee7c42f9dc6e295460a1034175a0d49b436`; pinned source wheel; CNN14/VGGish assets as required by configured backbone |
| KAD | 3.10.13 | KADTK 1.1.0, Torch 2.5.1, TensorFlow 2.17.0, protobuf 4.25.9; compatible native libraries and assets |
| CLAP/KL-PaSST | 3.10.13 | Torch 2.1.0, LAION-CLAP 1.1.4, Transformers 4.34.0; stable-audio-metrics source `fd55536cc812c460ecc421220864993c7f168184`, PaSST source/assets and tokenizer caches |
| Qwen3-Omni audio judge | 3.10.13 | Torch 2.6.0, Transformers 5.3.0, qwen-omni-utils 0.0.9; local judge revision and media stack |

The existing cluster locks were compiled by `uv` with Compute Canada wheelhouses and
CVMFS constraints, and contain platform-specific `+computecanada` builds. They are
retained with local setup receipts; they are not a portable PyPI dependency solution.
The public repository still needs reviewed per-backend requirements/locks and setup
instructions tested on a clean target machine.

AudioLDM Eval also has a packaging exception: its pinned wheel and `ssr-eval==0.0.7`
were installed separately with `--no-deps` after their actual runtime dependencies.
The latter's metadata asks for an unrelated PyPI `wave` distribution; the runtime
uses Python's standard-library `wave`. Do not treat an unrestricted dependency
installation as an equivalent reconstruction.

Model packages, source checkouts, model revisions, checkpoint hashes, tokenizer
caches, and package locks are separate dependencies. Record all of them for a new
setup. An offline run also needs all import-time assets cached; a model directory
alone may be insufficient. Older Torch builds need hardware-specific validation
before claiming support for a new GPU.

## Lightweight checks

With `SALM_PYTHON` pointing to an existing Python 3.12 environment, these
policy checks use the standard library and synthetic data; they do not load models:

```bash
uv run --offline --no-project --python "$SALM_PYTHON" python -m unittest \
    tests.test_wer_metrics tests.test_utmos_policy \
    tests.test_clap_score_semantics tests.test_kl_passt_semantics \
    tests.test_metric_contracts tests.test_final_result_completeness
```

Use CLI `--dry-run` to inspect stage, metric, sample, and output-path selection
before requesting compute. Import/policy checks do not validate model inference or
numerical backend compatibility. Run those checks on suitable compute resources
with local weights and a small explicitly temporary cohort.
