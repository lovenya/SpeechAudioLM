/* Offline review interface. No network calls or third-party dependencies. */
"use strict";
const data = window.REVIEW_DATA;
const $ = (id) => document.getElementById(id);
const escapeHTML = (value) => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const label = (key) => key.replace(/_/g, " ").replace(/^./, c => c.toUpperCase());
const score = (value) => Number(value).toFixed(2);
const criteriaInfo = {
  scenario_plausibility: "Do the input and output form a believable, meaningfully grounded shared situation?",
  controlled_detail: "Are the output's details justified, without unsupported additions?",
  expressive_delivery_fit: "Does the speech delivery fit its content and the input scene?",
  contextual_acoustic_fit: "Do the output's acoustic characteristics fit the input speech context?",
  target_modality_success: "Does the output succeed in its required modality? A valid output can still be unrelated.",
  perceptual_audio_quality: "Output-only perceptual quality. A mismatched output can still sound good."
};
const prefix = `${data.bundle_id}:reviews:`;
let direction = "a2s", currentID = data.cases[0].case_id, visible = [], notes = {}, reviewer = "";
let storageOK = true;
try { reviewer = localStorage.getItem(`${prefix}last-reviewer`) || ""; } catch { storageOK = false; }
$("reviewer").value = reviewer;

function storageMessage() {
  $("save-status").textContent = storageOK ? "Saved locally · download to share" : "Browser storage unavailable · download before closing";
}
function loadNotes() {
  notes = {};
  try { notes = JSON.parse(localStorage.getItem(prefix + reviewer) || "{}"); }
  catch { storageOK = false; }
  storageMessage();
}
function persist() {
  try { localStorage.setItem(prefix + reviewer, JSON.stringify(notes)); }
  catch { storageOK = false; }
  storageMessage();
}
function current() { return data.cases.find(c => c.case_id === currentID); }
function hasNotes(c) {
  const n = notes[c.case_id];
  if (!n) return false;
  return Boolean(n.flagged || n.note || ["matched", "mismatched"].some(v => Object.values(n[v] || {}).some(x => x.agreement || x.score || x.note)));
}
function refreshList() {
  const query = $("search").value.trim().toLowerCase(), filter = $("filter").value;
  visible = data.cases.filter(c => c.direction === direction
    && (!query || Object.values(c.ids_and_texts).join(" ").toLowerCase().includes(query))
    && (filter !== "flagged" || notes[c.case_id]?.flagged)
    && (filter !== "annotated" || hasNotes(c))
    && (filter !== "reversal" || c.mismatched.final_score >= c.matched.final_score));
  if (!visible.some(c => c.case_id === currentID)) currentID = visible[0]?.case_id;
  $("case-picker").innerHTML = visible.map(c => `<option value="${escapeHTML(c.case_id)}">${String(c.pair_number).padStart(3,"0")} · ${escapeHTML(c.input.sample_id)} → ${escapeHTML(c.mismatched.sample_id)}</option>`).join("");
  $("case-picker").value = currentID || "";
  render();
}
function opinion(variant, criterion) {
  const saved = notes[currentID]?.[variant]?.[criterion] || {};
  const attrs = `data-variant="${variant}" data-criterion="${criterion}"`;
  const options = [["", "Choose…"], ["agree", "Agree"], ["partly_agree", "Partly agree"], ["disagree", "Disagree"], ["unsure", "Unsure"]];
  return `<div class="opinion">
    <label class="field">Your agreement with the judge<select ${attrs} data-note-field="agreement">${options.map(([v,t]) => `<option value="${v}" ${saved.agreement === v ? "selected" : ""}>${t}</option>`).join("")}</select></label>
    <label class="field">Your score<input type="number" min="1" max="5" step="${criterion === "total" ? "0.01" : "1"}" ${attrs} data-note-field="score" value="${escapeHTML(saved.score || "")}" placeholder="1–5"></label>
    <label class="field notes-label">Your notes<textarea rows="2" ${attrs} data-note-field="note" placeholder="What matches or contradicts the audio?">${escapeHTML(saved.note || "")}</textarea></label>
  </div>`;
}
function transcript(c, variant) {
  const key = variant === "mismatched" ? "mismatched" : "original";
  const kind = c[variant].kind;
  return c.ids_and_texts[`${key}_${kind === "audio" ? "audio_caption" : "speech_transcript"}`];
}
function mediaCard(c, variant, title) {
  const item = c[variant];
  return `<article class="media-card ${variant}"><span class="tag">${title}</span>
    <h3>${item.kind === "audio" ? "Environmental audio" : "Speech"}</h3><div class="case-meta">ID: ${escapeHTML(item.sample_id)}</div>
    <audio controls preload="none" src="${escapeHTML(item.media)}" aria-label="${title}"></audio><p class="media-error" hidden>Audio could not be loaded. Extract the whole bundle and keep the media folder beside index.html.</p>
    ${$("show-text").checked ? `<p class="caption">${escapeHTML(transcript(c, variant))}</p>` : ""}</article>`;
}
function render() {
  document.querySelectorAll("audio").forEach(a => a.pause());
  const c = current(), i = visible.findIndex(x => x.case_id === currentID);
  $("previous").disabled = i <= 0;
  $("next").disabled = i < 0 || i === visible.length-1;
  $("case-picker").disabled = !visible.length;
  $("position").textContent = visible.length ? `${i+1} / ${visible.length}` : "0 results";
  if (!c) { $("case-view").innerHTML = '<p class="empty">No comparisons match these filters.</p>'; return; }
  const hidden = $("hide-judge").checked ? "hidden-judge" : "";
  const head = `<div class="case-heading"><div><span class="eyebrow">${direction.toUpperCase()} · Pair ${String(c.pair_number).padStart(3,"0")}</span><h2>One input, two outputs</h2></div><label class="check"><input type="checkbox" id="flag-case" ${notes[currentID]?.flagged ? "checked" : ""}>Flag for discussion</label></div>`;
  const totals = `<div class="score-overview">${["matched", "mismatched"].map(v => `<div><div class="total ${v}"><span class="score ${hidden}">${score(c[v].final_score)} <small>/ 5</small></span><div><p><strong>${v === "matched" ? "Matched" : "Mismatched"} total</strong></p><p>Mean of all five criteria</p></div></div>${opinion(v, "total")}</div>`).join("")}</div>`;
  const criteria = c.criteria_order.map(k => `<article class="criterion"><div class="criterion-title"><h3>${label(k)}</h3><p>${criteriaInfo[k]}</p></div><div class="judgments">${["matched", "mismatched"].map(v => {
    const j = c[v].criteria[k];
    return `<section class="judgment"><div class="judgment-heading"><span class="variant">${v === "matched" ? "Matched output" : "Mismatched output"}</span><span class="criterion-score ${hidden}">${j.score} / 5</span></div>
      <div class="${hidden}"><p class="feedback">${escapeHTML(j.feedback)}</p><details class="trace"><summary>Exact judge response & prompt</summary><p>Saved response (${escapeHTML(j.parse_status)}${j.parse_repair_attempted ? "; parse repair attempted" : ""})</p><pre>${escapeHTML(j.raw_response)}</pre><p>Exact prompt and scoring rubric</p><pre>${escapeHTML(j.runtime_prompt.backend_formatted_prompt)}</pre></details></div>${opinion(v,k)}</section>`;
  }).join("")}</div></article>`).join("");
  $("case-view").innerHTML = head + `<div class="media-grid">${mediaCard(c,"input","Original input · shared context")}${mediaCard(c,"matched","Original matched output")}${mediaCard(c,"mismatched","Mismatched output · donor")}</div><p class="transcript-note">The same input was used for both evaluations. Scores range from 1 to 5.</p>`
    + (hidden ? '<p class="listening-note">Judge scores and feedback are hidden. Your notes and scores remain available. Uncheck the control above to reveal the judge.</p>' : "")
    + totals + `<label class="field case-note">Notes about this comparison<textarea id="case-note" placeholder="Overall concerns, contradictions, or questions for the team">${escapeHTML(notes[currentID]?.note || "")}</textarea></label>` + criteria;
  document.querySelectorAll("audio").forEach(a => {
    a.addEventListener("play", () => document.querySelectorAll("audio").forEach(other => { if (a !== other) other.pause(); }));
    a.addEventListener("error", () => { a.nextElementSibling.hidden = false; });
  });
}

$("case-view").addEventListener("input", event => {
  const target = event.target, field = target.dataset.noteField;
  if (!field && !["flag-case", "case-note"].includes(target.id)) return;
  const n = notes[currentID] ||= {};
  if (field) {
    if (field === "score" && !target.checkValidity()) { target.reportValidity(); return; }
    const dest = (n[target.dataset.variant] ||= {});
    (dest[target.dataset.criterion] ||= {})[field] = target.value;
  } else if (target.id === "flag-case") n.flagged = target.checked;
  else n.note = target.value;
  n.updated_at = new Date().toISOString();
  persist();
});
for (const d of ["a2s", "s2a"]) $(d).addEventListener("click", () => {
  const sid = current()?.input.sample_id;
  direction = d; currentID = `${d}:${sid}`;
  for (const key of ["a2s", "s2a"]) { $(key).classList.toggle("active", key === d); $(key).setAttribute("aria-pressed", String(key === d)); }
  refreshList();
});
for (const id of ["search", "filter"]) $(id).addEventListener("input", refreshList);
for (const id of ["hide-judge", "show-text"]) $(id).addEventListener("change", render);
$("case-picker").addEventListener("change", () => { currentID = $("case-picker").value; render(); });
for (const [id, step] of [["previous",-1],["next",1]]) $(id).addEventListener("click", () => {
  const next = visible[visible.findIndex(c => c.case_id === currentID)+step];
  if (next) { currentID = next.case_id; $("case-picker").value = currentID; render(); }
});
$("reviewer").addEventListener("change", () => {
  const newName = $("reviewer").value.trim();
  if (newName === reviewer) return;
  // Carry anonymous notes into the first named profile if it has no saved notes.
  const anonymous = reviewer === "" ? notes : null;
  reviewer = newName;
  loadNotes();
  if (anonymous && !Object.keys(notes).length) { notes = anonymous; persist(); }
  try { localStorage.setItem(`${prefix}last-reviewer`, reviewer); } catch { storageOK = false; }
  refreshList();
});
function download(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], {type}));
  const a = document.createElement("a"); a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function exportName() {
  if (!reviewer) { alert("Enter your name or initials before exporting so the team can identify your review."); $("reviewer").focus(); return null; }
  return `${data.bundle_id}-${reviewer.replace(/[^a-z0-9_-]/gi,"_")}-${new Date().toISOString().replace(/[:.]/g,"-")}`;
}
$("export-json").addEventListener("click", () => {
  const name = exportName(); if (!name) return;
  download(`${name}.json`, JSON.stringify({schema_version:1,bundle_id:data.bundle_id,reviewer,exported_at:new Date().toISOString(),notes},null,2), "application/json");
});
function csvValue(value) {
  let s = String(value ?? "");
  if (/^[=+@-]/.test(s)) s = "'" + s; // Keep reviewer-entered text literal in spreadsheets.
  return '"' + s.replace(/"/g,'""') + '"';
}
$("export-csv").addEventListener("click", () => {
  const name = exportName(); if (!name) return;
  const rows = [["reviewer","case_id","direction","original_id","mismatched_id","flagged","case_note","variant","criterion","judge_score","agreement","reviewer_score","reviewer_note","updated_at"]];
  for (const c of data.cases) {
    const n = notes[c.case_id]; if (!n || !hasNotes(c)) continue;
    for (const v of ["matched","mismatched"]) for (const k of ["total",...c.criteria_order]) {
      const x = n[v]?.[k] || {};
      rows.push([reviewer,c.case_id,c.direction,c.input.sample_id,c.mismatched.sample_id,Boolean(n.flagged),n.note,v,k,k === "total" ? c[v].final_score : c[v].criteria[k].score,x.agreement,x.score,x.note,n.updated_at]);
    }
  }
  download(`${name}.csv`, "\uFEFF" + rows.map(row => row.map(csvValue).join(",")).join("\r\n"), "text/csv;charset=utf-8");
});
function validReview(value) {
  if (value.schema_version !== 1 || value.bundle_id !== data.bundle_id || typeof value.reviewer !== "string" || !value.reviewer.trim() || value.reviewer.length > 80 || !value.notes || typeof value.notes !== "object" || Array.isArray(value.notes)) return false;
  for (const [id,n] of Object.entries(value.notes)) {
    const c = data.cases.find(x => x.case_id === id);
    if (!c || !n || typeof n !== "object" || Array.isArray(n)) return false;
    if (n.note !== undefined && typeof n.note !== "string") return false;
    if (n.flagged !== undefined && typeof n.flagged !== "boolean") return false;
    if (n.updated_at !== undefined && typeof n.updated_at !== "string") return false;
    if (Object.keys(n).some(k => !["matched","mismatched","note","flagged","updated_at"].includes(k))) return false;
    for (const v of ["matched","mismatched"]) {
      if (n[v] !== undefined && (!n[v] || typeof n[v] !== "object" || Array.isArray(n[v]))) return false;
      for (const [k,j] of Object.entries(n[v] || {})) {
        if (!["total",...c.criteria_order].includes(k) || !j || typeof j !== "object" || Array.isArray(j)) return false;
        if (Object.keys(j).some(f => !["agreement","score","note"].includes(f))) return false;
        if (j.agreement !== undefined && !["","agree","partly_agree","disagree","unsure"].includes(j.agreement)) return false;
        if (j.note !== undefined && typeof j.note !== "string") return false;
        if (j.score !== undefined && j.score !== "" && (!Number.isFinite(Number(j.score)) || Number(j.score) < 1 || Number(j.score) > 5 || (k !== "total" && !Number.isInteger(Number(j.score))))) return false;
      }
    }
  }
  return true;
}
$("import-review").addEventListener("click", () => $("import-file").click());
$("import-file").addEventListener("change", async () => {
  try {
    const file = $("import-file").files[0]; if (!file) return;
    const imported = JSON.parse(await file.text());
    if (!validReview(imported)) throw new Error("This file is not a valid review for this bundle.");
    if (!confirm(`Load ${imported.reviewer}'s review? This replaces that reviewer's locally saved notes with this file. Download current notes first if needed.`)) return;
    reviewer = imported.reviewer.trim(); notes = imported.notes; $("reviewer").value = reviewer;
    persist(); refreshList();
  } catch (error) { alert(`Could not restore review: ${error.message}`); }
  finally { $("import-file").value = ""; }
});
loadNotes(); refreshList();
