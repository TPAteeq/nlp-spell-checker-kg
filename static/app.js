// Frontend logic for the Intelligent Spell Checker.
// State: the last /api/check result plus the user's decision for every issue.
const $ = (id) => document.getElementById(id);
let result = null;          // server response
let decisions = {};         // token index -> {decision, final}
let selected = null;        // currently selected token index

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => (x * 100).toFixed(1) + "%";

$("examples").addEventListener("change", (e) => {
  if (e.target.value) {
    $("text").value = e.target.value;
    if (/paciente|patient|metf|Celebrex/i.test(e.target.value)) $("mode").value = "kg";
  }
});

$("check").addEventListener("click", async () => {
  const text = $("text").value.trim();
  if (!text) return;
  $("status").textContent = "Checking…";
  try {
    const resp = await fetch("/api/check", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, mode: $("mode").value }),
    });
    result = await resp.json();
    if (result.error) throw new Error(result.error);
    decisions = {};
    for (const iss of result.issues) {
      // default decision mirrors the system's confidence-based action
      decisions[iss.index] = iss.action === "correct"
        ? { decision: "accepted", final: iss.suggestion }
        : { decision: "pending", final: iss.original };
    }
    selected = result.issues.length ? result.issues[0].index : null;
    $("status").textContent = `${result.issues.length} issue(s) · ${result.protected.length} protected term(s) · ${result.elapsed_ms} ms · mode: ${result.mode}`;
    renderAll();
  } catch (err) {
    $("status").textContent = "Error: " + err.message;
  }
});

$("accept-all").addEventListener("click", () => {
  if (!result) return;
  for (const iss of result.issues) if (iss.suggestion) decisions[iss.index] = { decision: "accepted", final: iss.suggestion };
  renderAll();
});
$("reject-all").addEventListener("click", () => {
  if (!result) return;
  for (const iss of result.issues) decisions[iss.index] = { decision: "rejected", final: iss.original };
  renderAll();
});
$("finalize").addEventListener("click", async () => {
  if (!result) return;
  const payload = {
    original: result.original_text, corrected: buildCorrected(false),
    decisions: result.issues.map((i) => ({ original: i.original, final: decisions[i.index].final, decision: decisions[i.index].decision })),
  };
  await fetch("/api/finalize", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
  $("status").textContent = "Final text sent to the server (see terminal).";
});

function issueAt(idx) { return result.issues.find((i) => i.index === idx); }

function buildCorrected(asHtml) {
  const text = result.original_text;
  let out = "", pos = 0;
  const sorted = [...result.issues].sort((a, b) => a.start - b.start);
  for (const iss of sorted) {
    const d = decisions[iss.index];
    out += asHtml ? esc(text.slice(pos, iss.start)) : text.slice(pos, iss.start);
    const changed = d.final !== iss.original;
    out += asHtml && changed ? `<span class="changed">${esc(d.final)}</span>` : (asHtml ? esc(d.final) : d.final);
    pos = iss.end;
  }
  out += asHtml ? esc(text.slice(pos)) : text.slice(pos);
  return out;
}

function renderHighlighted() {
  const text = result.original_text;
  const protectedIdx = new Map(result.protected.map((p) => [p.index, p.reason]));
  let html = "", pos = 0;
  for (const tok of result.tokens) {
    html += esc(text.slice(pos, tok.start));
    const iss = issueAt(tok.index);
    if (iss) {
      const d = decisions[iss.index];
      const cls = ["hl", iss.error_type, iss.action === "keep" ? "keep" : "",
        d.decision === "accepted" || d.decision === "alternative" ? "accepted" : "",
        d.decision === "rejected" ? "rejected" : "", selected === iss.index ? "selected" : ""].join(" ");
      const shown = d.final !== iss.original ? `${esc(iss.original)} → ${esc(d.final)}` : esc(iss.original);
      html += `<span class="${cls}" data-idx="${iss.index}" title="${esc(iss.error_type)}: ${esc(iss.reason)}">${shown}</span>`;
    } else if (protectedIdx.has(tok.index)) {
      html += `<span class="prot" title="Protected: ${esc(protectedIdx.get(tok.index))}">${esc(tok.text)}</span>`;
    } else {
      html += esc(tok.text);
    }
    pos = tok.end;
  }
  html += esc(text.slice(pos));
  $("highlighted").innerHTML = html;
  $("highlighted").querySelectorAll(".hl").forEach((el) =>
    el.addEventListener("click", () => { selected = +el.dataset.idx; renderAll(); }));
}

function bar(x) { return `<span class="barwrap"><div class="bar" style="width:${Math.max(2, x * 100)}%"></div></span>${x.toFixed(3)}`; }

function renderDetail() {
  const box = $("detail-body");
  if (selected === null || !issueAt(selected)) {
    box.innerHTML = '<span class="muted">No issues detected, or nothing selected.</span>';
    return;
  }
  const iss = issueAt(selected), d = decisions[iss.index];
  const isBaseline = result.mode === "baseline";
  let rows = "";
  for (const c of iss.candidates) {
    const chosen = d.final.toLowerCase() === c.word.toLowerCase() ? "chosen" : "";
    const orig = (c.sources || []).includes("original") ? "original-row" : "";
    const kg = c.extra && c.extra.kg_score !== undefined ? c.extra.kg_score.toFixed(3) : "–";
    rows += isBaseline
      ? `<tr class="cand ${chosen}" data-word="${esc(c.word)}"><td>${esc(c.word)}</td><td>${c.distance}</td><td>${c.frequency_zipf}</td><td>${bar(c.final_score / 8)}</td></tr>`
      : `<tr class="cand ${chosen} ${orig}" data-word="${esc(c.word)}">
          <td>${esc(c.word)}</td><td>${bar(c.lexical_similarity)}</td><td>${c.phonetic_match ? "✓" : ""}</td>
          <td>${bar(c.context_score)}<br><small class="muted">log p=${c.context_logprob}</small></td>
          <td>${c.frequency_zipf}</td><td>${kg}</td><td>${bar(c.final_score)}</td>
          <td><small>${esc((c.operations || []).join(", "))}<br>${esc((c.sources || []).join(", "))}</small></td></tr>`;
  }
  const head = isBaseline
    ? "<tr><th>Candidate</th><th>Edit dist.</th><th>Zipf freq.</th><th>Rank score (Zipf / 8)</th></tr>"
    : "<tr><th>Candidate</th><th>Lexical sim.</th><th>Phon.</th><th>Context relevance</th><th>Zipf</th><th>KG score</th><th>Final score (posterior)</th><th>Edit ops / sources</th></tr>";
  let kgHtml = "";
  const top = iss.candidates[0];
  if (top && top.extra && top.extra.kg_evidence && top.extra.kg_evidence.length) {
    kgHtml = `<div class="kg"><b>Knowledge-graph evidence:</b><br>${iss.candidates.filter((c) => c.extra && c.extra.kg_evidence && c.extra.kg_evidence.length)
      .map((c) => `<code>${esc(c.word)}</code>: ${c.extra.kg_evidence.map(esc).join("; ")}`).join("<br>")}</div>`;
  }
  if (iss.context_entities && iss.context_entities.length) {
    kgHtml += `<div class="kg"><b>Entities linked in the sentence:</b> ${iss.context_entities.map(esc).join(", ")}</div>`;
  }
  box.innerHTML = `
    <div><b>${esc(iss.original)}</b> <span class="pill">${esc(iss.error_type)}</span>
      <span class="pill ${iss.action}">system: ${iss.action === "correct" ? "auto-correct" : "keep original"}</span>
      <span class="pill">confidence ${pct(iss.confidence)}</span></div>
    <div class="reason">${esc(iss.reason)}</div>
    <div class="actions">
      <button id="btn-accept" ${iss.suggestion ? "" : "disabled"}>Accept “${esc(iss.suggestion || "")}”</button>
      <button id="btn-reject">Reject (keep “${esc(iss.original)}”)</button>
      <button id="btn-dict">Add “${esc(iss.original)}” to dictionary</button>
    </div>
    <div class="muted" style="margin-bottom:6px">Click any candidate row to select it as the correction.</div>
    <table><thead>${head}</thead><tbody>${rows}</tbody></table>${kgHtml}`;
  $("btn-accept").onclick = () => { decisions[iss.index] = { decision: "accepted", final: iss.suggestion }; renderAll(); };
  $("btn-reject").onclick = () => { decisions[iss.index] = { decision: "rejected", final: iss.original }; renderAll(); };
  $("btn-dict").onclick = async () => {
    await fetch("/api/dictionary", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ word: iss.original }) });
    decisions[iss.index] = { decision: "rejected", final: iss.original };
    $("status").textContent = `“${iss.original}” added to the user dictionary.`;
    renderAll();
  };
  box.querySelectorAll("tr.cand").forEach((tr) => tr.addEventListener("click", () => {
    const w = matchCase(iss.original, tr.dataset.word);
    decisions[iss.index] = { decision: w === iss.original ? "rejected" : "alternative", final: w };
    renderAll();
  }));
}

function matchCase(template, word) {
  if (template.length > 1 && template === template.toUpperCase()) return word.toUpperCase();
  if (template[0] === template[0].toUpperCase()) return word[0].toUpperCase() + word.slice(1);
  return word;
}

function renderIssues() {
  const body = $("issues").querySelector("tbody");
  body.innerHTML = result.issues.map((i, k) => {
    const d = decisions[i.index];
    return `<tr data-idx="${i.index}" class="cand"><td>${k + 1}</td><td>${esc(i.original)}</td><td>${esc(i.error_type)}</td>
      <td>${esc(i.suggestion || "–")}</td><td>${pct(i.confidence)}</td>
      <td><span class="pill ${i.action}">${i.action}</span></td><td>${esc(d.decision)} → <b>${esc(d.final)}</b></td></tr>`;
  }).join("") || '<tr><td colspan="7" class="muted">No spelling errors detected.</td></tr>';
  body.querySelectorAll("tr[data-idx]").forEach((tr) => tr.addEventListener("click", () => { selected = +tr.dataset.idx; renderAll(); }));
  $("protected").innerHTML = result.protected.length
    ? "<b>Protected (not corrected):</b> " + result.protected.map((p) => `${esc(p.token)} <small>(${esc(p.reason)})</small>`).join(", ")
    : "";
}

function renderAll() {
  if (!result) return;
  renderHighlighted();
  renderDetail();
  renderIssues();
  $("original").textContent = result.original_text;
  $("corrected").innerHTML = buildCorrected(true);
}

// Optional URL parameters (used for reproducible screenshots / demos):
//   /?mode=kg&text=...&auto=1&select=2&decide=reject   or   &choose=<word>
window.addEventListener("DOMContentLoaded", () => {
  const q = new URLSearchParams(location.search);
  if (q.get("mode")) $("mode").value = q.get("mode");
  if (q.get("text")) $("text").value = q.get("text");
  if (q.get("auto") === "1") {
    $("check").click();
    const wait = setInterval(() => {
      if (!result) return;
      clearInterval(wait);
      if (q.get("select") !== null && result.issues[+q.get("select")]) {
        selected = result.issues[+q.get("select")].index;
        if (q.get("decide") === "reject") decisions[selected] = { decision: "rejected", final: issueAt(selected).original };
        if (q.get("choose")) {
          decisions[selected] = { decision: "alternative", final: matchCase(issueAt(selected).original, q.get("choose")) };
        }
        renderAll();
      }
    }, 100);
  }
});
