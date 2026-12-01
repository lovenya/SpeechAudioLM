SpeechAudioLM — G-Eval Audio matched / mismatched review

OPEN THE SITE
Extract the entire ZIP, then open index.html in a current browser (Chrome or Edge
recommended on Windows). Keep all files and the media directory together.
No installation, model execution, internet connection, or server is required.
For private hosting, serve this entire folder as static files. Deployment and
shared storage for annotations are not included in this bundle.

WHAT IS INCLUDED
120 confirmed mappings, each shown in A2S and S2A: 240 comparisons.
Each comparison has the original input, original paired output, donor output,
five scores and five feedback explanations for BOTH outputs, plus both totals.
The total is the equally weighted mean of five criteria (1–5), not a sum.
There is no separate total-score explanation or binary verdict in the source.
Exact raw responses and judge prompts are available under each criterion.
All 480 audio files are byte-identical copies, shared between directions.
Captions and transcripts are from the dataset, not an ASR run of this review.
The saved feedback is model-written explanation, not internal chain of thought.

REVIEWING
Choose A2S or S2A; browse all 120 samples with the picker or Previous/Next.
Search IDs, captions, and transcripts. A reviewer can flag a case, enter notes,
mark agreement for each criterion/total and either output, and optionally
provide a score of their own. Empty fields mean no reviewer judgment supplied.
Hide judge scores/feedback and leave dataset text hidden to listen first.
Labels still identify matched/mismatched: this is not a blinded study.

Enter a reviewer name/initials. Notes save locally under that name. The same
name in another browser/device does NOT synchronize. Browser storage may be
unavailable for local files; the page reports this and still allows downloads.
Download JSON regularly and share each person's export with the project owner.
CSV is convenient for analysis. Restore JSON loads a saved review into the
named reviewer profile; it asks before replacing unsaved/current local notes.
Use a consistent reviewer name to keep exports easy to combine.
The bundle does not upload audio or notes to any service.

DATA FOR YOUR WEBSITE DEVELOPER
review_data.json: normalized data. cases[] has a stable case_id (direction:ID),
pair_number, direction, ids_and_texts, input, matched, mismatched, criteria_order.
Each output includes relative media, sample_id, kind, final_score, weights,
criteria. Each criterion preserves score, feedback, raw_response, runtime_prompt,
and parse metadata from the actual saved evaluation.
review_data.js: same data as a classic JavaScript variable for offline opening.
criterion_scores.csv: 1,440 rows (240 comparisons x 5 criteria plus total),
including side-by-side scores and criterion feedback.
raw/{a2s,s2a}_{matched,mismatched}.jsonl: the 480 selected original result rows.
raw/ and provenance.json preserve historical cluster paths for traceability;
the website's playback paths are portable and relative to this bundle.
provenance.json: exact source paths, source hashes, audio hashes and selection.
validation.json: data-integrity checks and counts. These checks establish
correct bundling; they do not establish that the judge's verdicts are correct.

SCIENTIFIC CONTEXT
Only the 120 approved pairs from the filtered clean-v2 test set are included.
Both original and donor IDs belong to the filtered manifests in both directions.
Existing matched v6 scores are reused. The default mismatch run is 20260917_2138.
An alternate --run-id must also contain v6 judgments; the selected run is recorded
in the bundle identity and provenance. V8 experiments use a separate protocol.
Matched scores predate the mismatches. Prompt and scoring-policy versions agree;
that does not establish identical libraries/hardware or judge repeatability.
Clean-v2 was filtered using these matched scores. Differences measured on this
selected subset do not independently validate the metric on an unfiltered set.
Scenario, detail and contextual-fit scores concern the relationship between
clips. Quality and modality scores can stay high for an unrelated output.
Human reviewers can examine both criterion scores and contradictions in feedback.
