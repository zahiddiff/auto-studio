"use strict";
/* Auto Studio front-end: plain JavaScript, talks to the local server at /api */

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const state = { info: null, lib: null, items: [], queue: {}, selected: new Set(), view: null, settings: null, editId: null, identAck: false };

async function api(path, opts = {}) {
  const o = { ...opts };
  if (o.json !== undefined) { o.body = JSON.stringify(o.json); o.headers = { "Content-Type": "application/json" }; delete o.json; }
  const r = await fetch(path, o);
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = j.detail || msg; } catch { /* not json */ }
    throw new Error(msg);
  }
  const ct = r.headers.get("content-type") || "";
  return ct.includes("json") ? r.json() : r;
}

function toast(msg, isErr = false) {
  const t = $("#toast");
  t.textContent = msg; t.className = "toast" + (isErr ? " err" : ""); t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), isErr ? 6000 : 3000);
}
const fmtBytes = b => b >= 1e9 ? (b / 1e9).toFixed(2) + " GB" : (b / 1e6).toFixed(0) + " MB";
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };

/* ---------------------------------------------------------------- dialog */
function dialog({ title, body, buttons, wide = false }) {
  return new Promise(resolve => {
    $("#dialog .dialog").classList.toggle("wide", wide);
    $("#dlg-title").textContent = title;
    const b = $("#dlg-body"); b.innerHTML = "";
    if (typeof body === "string") b.append(el("p", "", body)); else if (body) b.append(body);
    const bar = $("#dlg-buttons"); bar.innerHTML = "";
    for (const btn of buttons) {
      const x = el("button", "btn" + (btn.primary ? " primary" : ""), btn.label);
      x.onclick = () => { $("#dialog").hidden = true; resolve(btn.value); };
      bar.append(x);
    }
    $("#dialog").hidden = false;
    const inp = $("input[type=text]", b); if (inp) { inp.focus(); inp.select(); inp.onkeydown = e => { if (e.key === "Enter") $(".btn.primary", bar)?.click(); }; }
  });
}

async function askText(title, label, value = "", withRemember = false) {
  const box = el("div");
  box.append(el("p", "muted", label));
  const inp = el("input"); inp.type = "text"; inp.value = value; box.append(inp);
  let rem;
  if (withRemember) {
    const l = el("label", "chk"); rem = el("input"); rem.type = "checkbox"; rem.checked = true;
    l.append(rem, document.createTextNode("Remember this car so the AI recognises it next time"));
    box.append(l);
  }
  const ok = await dialog({ title, body: box, buttons: [{ label: "Cancel", value: false }, { label: "OK", value: true, primary: true }] });
  return ok ? { text: inp.value.trim(), remember: rem ? rem.checked : false } : null;
}

async function ensureIdentAck() {
  if (state.identAck || localStorage.getItem("identAck") === "1") return true;
  const box = el("div");
  box.append(el("div", "warnbox", state.info?.identify_warning || "AI car names can be wrong."));
  box.append(el("p", "muted", "The AI only suggests names. Check every name before you publish photos; you can always correct it, and the app learns from your corrections."));
  const ok = await dialog({ title: "⚠ Car identification may be wrong", body: box, buttons: [{ label: "Cancel", value: false }, { label: "I understand", value: true, primary: true }] });
  if (ok) { state.identAck = true; localStorage.setItem("identAck", "1"); }
  return ok;
}

/* ---------------------------------------------------------------- navigation */
function show(view) {
  if (view !== "library" && state.lib && !state.lib.ready) view = "library";
  state.view = view;
  $$(".view").forEach(v => v.classList.toggle("on", v.id === "view-" + view));
  $$("#tabs button").forEach(b => b.classList.toggle("on", b.dataset.view === view));
  if (view === "settings") loadSettings();
  if (view === "photos") refreshItems();
  location.hash = view;
}
$$("#tabs button").forEach(b => (b.onclick = () => show(b.dataset.view)));

/* ---------------------------------------------------------------- library */
function libCard(it) {
  const c = el("div", "lib-card " + it.status);
  const top = el("div", "top");
  top.append(el("span", "name", it.name));
  top.append(el("span", "chip " + (it.required ? "req" : ""), it.required ? "Required" : "Optional"));
  c.append(top, el("div", "desc", it.description));
  if (it.note) c.append(el("div", "hint", it.note));
  const pct = it.status === "installed" ? 100 : (it.total ? Math.floor((100 * (it.done || 0)) / it.total) : 0);
  const bar = el("div", "bar"); const fill = el("div"); fill.style.width = pct + "%"; bar.append(fill);
  if (it.kind === "model") c.append(bar);
  const meta = el("div", "meta");
  let st;
  if (it.status === "installed") st = el("span", "status-installed", "✓ Installed");
  else if (it.status === "working") st = el("span", "pulse", it.kind === "model"
    ? `${it.stage === "verifying" ? "Verifying" : "Downloading"} ${pct}% · ${fmtBytes(it.done || 0)} of ${fmtBytes(it.total || it.size)}${it.speed ? " · " + fmtBytes(it.speed) + "/s" : ""}`
    : (it.stage || "Installing…"));
  else if (it.status === "restart") st = el("span", "", "Installed: restart Auto Studio to use it");
  else st = el("span", "", it.kind === "model" ? fmtBytes(it.size) : (it.package ? "pip: " + it.package : ""));
  meta.append(st);
  if (it.status !== "installed" && it.status !== "working" && it.status !== "restart" && it.available !== false) {
    const b = el("button", "btn small" + (it.required ? " primary" : ""), it.status === "error" ? "Retry" : (it.kind === "plugin" ? "Install" : "Download"));
    b.onclick = async () => { try { await api(`/api/library/${it.id}/install`, { method: "POST" }); pollLibrary(); } catch (e) { toast(e.message, true); } };
    meta.append(b);
  } else if (it.status === "installed" && it.kind === "model" && !it.required) {
    const b = el("button", "btn small", "Remove");
    b.onclick = async () => { await api(`/api/library/${it.id}`, { method: "DELETE" }); pollLibrary(); };
    meta.append(b);
  }
  c.append(meta);
  if (it.error) c.append(el("div", "err", it.error));
  return c;
}

async function pollLibrary() {
  try { state.lib = await api("/api/library"); } catch { return; }
  const lib = state.lib;
  const req = $("#lib-required"), opt = $("#lib-optional");
  req.innerHTML = ""; opt.innerHTML = "";
  for (const it of lib.items) (it.required ? req : opt).append(libCard(it));
  const need = lib.items.filter(i => i.required && i.status !== "installed");
  const needBytes = need.reduce((a, i) => a + i.size - (i.done || 0), 0);
  $("#lib-summary").textContent = lib.ready
    ? "✓ Everything required is installed. Optional upgrades below improve quality and speed."
    : `${need.length} required item(s) left to download (${fmtBytes(needBytes)}).`;
  if (lib.disk_free != null) $("#lib-summary").textContent += ` ${fmtBytes(lib.disk_free)} free on this drive.`;
  $("#btn-continue").disabled = !lib.ready;
  $("#btn-dl-required").disabled = lib.ready || need.every(i => i.status === "working");
  const rec = lib.items.filter(i => (lib.recommended || []).includes(i.id) && i.status !== "installed");
  const PLUGIN_BYTES = { "ai-lighting": 2.5e9, "gpu-acceleration": 3e8 };
  const recBytes = rec.reduce((a, i) => a + (i.kind === "plugin" ? (PLUGIN_BYTES[i.id] || 0) : i.size - (i.done || 0)), 0);
  const allBtn = $("#btn-dl-all");
  allBtn.disabled = !rec.length || rec.every(i => i.status === "working");
  allBtn.textContent = rec.length ? `Download everything (best quality, about ${fmtBytes(recBytes)})` : "✓ Everything downloaded";
  if (rec.length && lib.disk_free != null && recBytes > lib.disk_free) allBtn.textContent += " · not enough free disk space";
  $$("#tabs button").forEach(b => (b.disabled = !lib.ready && b.dataset.view !== "library"));
  const busy = lib.items.some(i => i.status === "working");
  clearTimeout(pollLibrary._t);
  if (busy || state.view === "library") pollLibrary._t = setTimeout(pollLibrary, busy ? 1000 : 4000);
}
$("#btn-dl-all").onclick = async () => { await api("/api/library/install-recommended", { method: "POST" }); setTimeout(pollLibrary, 300); };
$("#btn-dl-required").onclick = async () => { await api("/api/library/install-required", { method: "POST" }); setTimeout(pollLibrary, 300); };
$("#btn-continue").onclick = () => show("photos");

/* ---------------------------------------------------------------- photos */
const STATUS_TEXT = { queued: "Waiting…", cutting: "Removing background…", relighting: "AI studio lighting…", completing: "AI completing car…", generating: "AI generating picture…", rendering: "Placing in studio…", naming: "Check the name", done: "", error: "Error" };
const WORKING = ["queued", "cutting", "completing", "generating", "relighting", "rendering"];
const fmtTime = s => s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min` : s >= 60 ? `${Math.round(s / 60)} min` : `${Math.round(s)} s`;

function cardFor(it) {
  const c = el("div", "card"); c.dataset.id = it.id;
  const img = el("div", "img");
  const badge = el("span", "badge " + it.status); img.append(badge);
  const chk = el("span", "check", "✓"); img.append(chk);
  c.append(img);
  const info = el("div", "info");
  info.append(el("div", "title"), el("div", "sub"));
  c.append(info);
  chk.onclick = e => { e.stopPropagation(); toggleSel(it.id); };
  c.onclick = e => {
    if (e.ctrlKey || e.metaKey || e.shiftKey) toggleSel(it.id);
    else if (state.items.find(i => i.id === it.id)?.await_name) nameAndGenerate([it.id]);
    else openEditor(it.id);
  };
  updateCard(c, it);
  return c;
}

function updateCard(c, it) {
  const img = $(".img", c);
  const url = it.status === "done" || it.output ? `/api/items/${it.id}/thumb?v=${it.version}` : `/api/items/${it.id}/original`;
  if (img.dataset.url !== url) { img.style.backgroundImage = `url("${url}")`; img.dataset.url = url; }
  const badge = $(".badge", c);
  badge.className = "badge " + it.status + (WORKING.includes(it.status) ? " pulse" : "");
  badge.textContent = it.status === "error" ? "Error: " + it.error
    : (STATUS_TEXT[it.status] || it.status) + (["relighting", "completing", "generating"].includes(it.status) && it.progress ? ` ${Math.round(it.progress * 100)}%` : "");
  let flag = $(".aiflag", c);
  if (!flag) { flag = el("div", "aiflag"); img.append(flag); }
  flag.textContent = it.ai_new ? "AI picture · not the real car" : it.ai_generated ? "AI-generated · check" : "AI-completed · check";
  flag.title = it.ai_generated ? "This picture was painted by AI from the photo. Check badges, wheels and details against the real car before publishing."
    : "Part of this car was drawn by AI because it was outside the photo. Check it before publishing.";
  flag.style.display = it.ai_completed || it.ai_generated ? "" : "none";
  const t = $(".title", c);
  t.textContent = it.name || "Unnamed car"; t.className = "title" + (it.name ? "" : " unnamed");
  let sub = it.source_name;
  if (it.ident && it.ident.status === "working") sub = "🔍 identifying…";
  else if (it.ident && it.ident.status === "done" && !it.name && it.ident.candidates?.length) sub = `AI guess: ${it.ident.candidates[0].name} (check!)`;
  $(".sub", c).textContent = sub;
  c.classList.toggle("sel", state.selected.has(it.id));
}

function renderGrid() {
  const grid = $("#grid");
  const existing = new Map($$(".card", grid).map(c => [c.dataset.id, c]));
  const ids = new Set(state.items.map(i => i.id));
  for (const [id, c] of existing) if (!ids.has(id)) c.remove();
  state.items.forEach((it, idx) => {
    let c = existing.get(it.id);
    if (!c) c = cardFor(it); else updateCard(c, it);
    if (grid.children[idx] !== c) grid.insertBefore(c, grid.children[idx] || null);
  });
  for (const id of [...state.selected]) if (!ids.has(id)) state.selected.delete(id);
  $("#empty").style.display = state.items.length ? "none" : "";
  $$("[data-needs-sel]").forEach(b => (b.disabled = !state.selected.size));
  $("#btn-select-all").textContent = state.selected.size && state.selected.size === state.items.length ? "Select none" : "Select all";
  const q = state.queue, cnt = q.counts || {};
  const working = (cnt.queued || 0) + (cnt.cutting || 0) + (cnt.relighting || 0) + (cnt.rendering || 0);
  let line = `${q.total || 0} photo(s) · ${cnt.done || 0} ready`;
  if (working) line += ` · ${working} in progress`;
  if (cnt.naming) line += ` · ${cnt.naming} waiting for a name (click the photo, or press Generate)`;
  if (cnt.error) line += ` · ${cnt.error} with errors`;
  if (state.selected.size) line += ` · ${state.selected.size} selected`;
  $("#statusline").textContent = line;
  const b = q.batch || {};
  $("#batch").hidden = !b.total;
  if (b.total) {
    $("#batch").classList.toggle("finished", !!b.finished);
    $("#batch-text").textContent = b.finished ? `✓ Generated ${b.total} picture(s) in ${fmtTime(b.elapsed)}` : `Generating ${b.done} / ${b.total}`;
    $("#batch-eta").textContent = b.finished ? "" : (b.eta ? `about ${fmtTime(b.eta)} left` : "estimating time…");
    $("#batch-bar").style.width = Math.round(100 * b.done / b.total) + "%";
  }
}

function toggleSel(id) {
  state.selected.has(id) ? state.selected.delete(id) : state.selected.add(id);
  renderGrid();
}

async function refreshItems() {
  try {
    const r = await api("/api/items");
    state.items = r.items; state.queue = r.queue;
    renderGrid();
    if (state.editId) syncEditor();
  } catch { /* server restarting */ }
  clearTimeout(refreshItems._t);
  const busy = state.items.some(i => WORKING.includes(i.status) || i.ident?.status === "working");
  refreshItems._t = setTimeout(refreshItems, busy ? 1200 : 4000);
}

async function uploadFiles(files) {
  files = [...files].filter(f => f.type.startsWith("image/") || /\.(jpe?g|png|webp|bmp|tiff?)$/i.test(f.name));
  if (!files.length) return;
  let done = 0, errors = [], toName = [];
  toast(`Adding ${files.length} photo${files.length > 1 ? "s" : ""}…`);
  for (let i = 0; i < files.length; i += 8) {  // small batches keep memory low for 1000+ photos
    const fd = new FormData();
    files.slice(i, i + 8).forEach(f => fd.append("files", f, f.name));
    try { const r = await api("/api/items/upload", { method: "POST", body: fd }); done += r.added.length; errors.push(...r.errors); if (r.naming) toName.push(...r.added.map(a => a.id)); }
    catch (e) { errors.push(e.message); }
    $("#statusline").textContent = `Uploading… ${Math.min(i + 8, files.length)} / ${files.length}`;
  }
  toast(`${done} photo(s) added` + (errors.length ? `, ${errors.length} skipped` : ""), !!errors.length && !done);
  await refreshItems();
  if (toName.length) nameAndGenerate(toName);
}

/* Name each car, then draw: a new AI car is drawn from its name, so every photo shows the suggested
   name to keep or change. Suggestions appear as they are found; typed names are never overwritten. */
async function nameAndGenerate(ids, note) {
  if (!$("#dialog").hidden) return;
  const box = el("div");
  box.append(el("p", "", "The AI draws each car from its photo and its name. Keep the suggested name, or type your own. Adding the year helps, e.g. 2005 Toyota Corolla."));
  box.append(el("div", "warnbox", state.info?.identify_warning || "AI car names can be wrong."));
  if (note) box.append(el("div", "warnbox", note));
  const list = el("div", "names"); box.append(list);
  const rows = ids.map(id => {
    const it = state.items.find(i => i.id === id) || {};
    const row = el("div", "name-item"), img = el("img"), main = el("div", "name-main");
    img.src = `/api/items/${id}/original`; img.loading = "lazy"; img.alt = "";
    const inp = el("input"); inp.type = "text"; inp.value = it.name || "";
    inp.setAttribute("aria-label", `Car name for ${it.source_name || "photo"}`);
    const hint = el("div", "name-hint"), picks = el("div", "name-picks");
    main.append(el("div", "name-file", it.source_name || ""), inp, hint, picks);
    row.append(img, main); list.append(row);
    const r = { id, inp, hint, picks, saved: it.name || "", touched: false, ready: false };
    inp.oninput = () => { r.touched = true; update(); };
    return r;
  });
  function update() {
    for (const r of rows) {
      const it = state.items.find(i => i.id === r.id), id = it?.ident;
      const found = id?.status === "done" && id.candidates?.length ? id.candidates : null;
      r.ready = !it || !!found || id?.status === "error" || !!r.saved || r.touched;
      if (found && !r.picks.childElementCount) {
        if (!r.touched && !r.saved) r.inp.value = found[0].name;
        for (const c of found.slice(0, 4)) {
          const b = el("button", "pick", c.name); b.type = "button";
          b.onclick = () => { r.inp.value = c.name; r.touched = true; update(); };
          r.picks.append(b);
        }
      }
      const top = found?.[0], sure = top && (top.source === "memory" || top.score >= 0.85);
      let text = id?.status === "working" ? "Finding the name… (the first time takes about a minute)" : "Waiting for the car before it…", warn = false;
      if (r.touched) text = r.inp.value.trim() ? "Your name" : "No name: the AI only gets the colour and shape from the photo";
      else if (r.saved) text = "Current name";
      else if (top) { text = top.source === "memory" ? "Looks like a car you named before" : sure ? "Suggested name: check it" : "Not sure about this one: please check it, or type the right name"; warn = !sure; }
      else if (id?.status === "error") { text = "No suggestion: type the name"; warn = true; }
      r.hint.textContent = text; r.hint.classList.toggle("warn", warn);
      r.inp.placeholder = r.ready ? "Make and model, e.g. Hyundai Tucson" : "Finding the name…";
    }
    const ready = rows.filter(r => r.ready).length, go = $("#dlg-buttons .primary");
    if (go) { go.disabled = ready < rows.length; go.textContent = go.disabled ? `Finding names… ${ready} of ${rows.length}` : `Draw ${rows.length} picture${rows.length > 1 ? "s" : ""}`; }
  }
  const missing = rows.filter(r => { const it = state.items.find(i => i.id === r.id); return it && !r.saved && !it.ident && !it.await_name; });
  if (missing.length) {
    try { await api("/api/items/identify", { method: "POST", json: { ids: missing.map(r => r.id), one_by_one: true } }); }
    catch (e) { toast(e.message, true); return; }
  }
  const answer = dialog({ title: "Name your cars", body: box, wide: true, buttons: [{ label: "Later", value: false }, { label: "Draw", value: true, primary: true }] });
  // Enter goes to the next car instead of starting everything
  rows.forEach((r, i) => { r.inp.onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); (rows[i + 1]?.inp || $("#dlg-buttons .primary")).focus(); } }; });
  update(); refreshItems();
  const timer = setInterval(update, 500);
  const ok = await answer;
  clearInterval(timer);
  if (!ok) { toast("Nothing drawn yet. Press Generate when you are ready."); return; }
  const names = {};
  for (const r of rows) { const name = r.inp.value.trim(); names[r.id] = { name, remember: r.touched && !!name && name !== r.saved }; }
  try { await api("/api/generate-all", { method: "POST", json: { ids: rows.map(r => r.id), names } }); }
  catch (e) { toast(e.message, true); }
  refreshItems();
}
$("#file-input").onchange = e => { uploadFiles(e.target.files); e.target.value = ""; };
const dz = $("#dropzone");
dz.ondragover = e => { e.preventDefault(); dz.classList.add("drag"); };
dz.ondragleave = () => dz.classList.remove("drag");
dz.ondrop = e => { e.preventDefault(); dz.classList.remove("drag"); uploadFiles(e.dataTransfer.files); };

const desktop = window.chrome?.webview;   // the Auto Studio window (packaging/desktop): it has a folder picker
desktop?.addEventListener("message", e => { if (e.data?.folder) importFolder(e.data.folder); });
$("#btn-folder").onclick = async () => {
  if (desktop) { desktop.postMessage("pick-folder"); return; }
  const r = await askText("Import a folder", "Paste the full folder path on this PC (all photos inside, including sub-folders, are added). Example: C:\\Users\\Dealer\\Pictures\\Cars");
  if (!r || !r.text) return;
  importFolder(r.text);
};
async function importFolder(path) {
  toast("Adding photos…");
  try { const x = await api("/api/items/import-folder", { method: "POST", json: { path } }); toast(`${x.added} photo(s) added` + (x.skipped ? `, ${x.skipped} skipped` : "")); await refreshItems(); if (x.naming) nameAndGenerate(x.ids); }
  catch (e) { toast(e.message, true); }
}
$("#btn-select-all").onclick = () => {
  if (state.selected.size === state.items.length) state.selected.clear(); else state.items.forEach(i => state.selected.add(i.id));
  renderGrid();
};
async function identifySelected(asOne) {
  if (!(await ensureIdentAck())) return;
  try { await api("/api/items/identify", { method: "POST", json: { ids: [...state.selected], as_one_car: asOne } }); toast("Identifying… results appear on each photo. Remember to check them."); refreshItems(); }
  catch (e) { toast(e.message, true); }
}
$("#btn-identify").onclick = () => identifySelected(false);
$("#btn-identify-one").onclick = () => identifySelected(true);
$("#btn-rename").onclick = async () => {
  const first = state.items.find(i => state.selected.has(i.id));
  const guess = first?.name || first?.ident?.candidates?.[0]?.name || "";
  const r = await askText(`Rename ${state.selected.size} photo(s)`, "Car name used for the file names when exporting (e.g. Hyundai Grandeur 2023 Silver):", guess, true);
  if (!r) return;
  await api("/api/items/rename", { method: "POST", json: { ids: [...state.selected], name: r.text, remember: r.remember } });
  refreshItems();
};
$("#btn-delete").onclick = async () => {
  const ok = await dialog({ title: `Delete ${state.selected.size} photo(s)?`, body: "The originals you imported stay untouched on your PC; only the app's copies are removed.", buttons: [{ label: "Cancel", value: false }, { label: "Delete", value: true, primary: true }] });
  if (!ok) return;
  await api("/api/items/delete", { method: "POST", json: { ids: [...state.selected] } });
  state.selected.clear(); refreshItems();
};
$("#btn-rerender").onclick = async () => {
  const ids = state.selected.size ? [...state.selected] : null;
  const r = await api("/api/items/rerender", { method: "POST", json: ids ? { ids } : {} });
  toast(`Re-rendering ${r.count} photo(s) with the current studio settings`); refreshItems();
};
$("#btn-generate").onclick = async () => {
  const ids = state.selected.size ? [...state.selected] : null;
  const n = ids ? ids.length : state.items.length;
  if (!n) { toast("Add photos first"); return; }
  const rs = await api("/api/relight-status").catch(() => ({}));
  const st = state.settings || await api("/api/settings");
  const gen = st.ai_generate && rs.generate?.ready;
  const ai = !gen && st.ai_light && rs.ready;
  if (gen && st.gen_scene === "new") {
    nameAndGenerate(ids || state.items.map(i => i.id), rs.device === "cpu" ? "No graphics card found: AI Generate takes about 12-15 minutes per photo on this PC (Draft about 6-9). You can leave it running overnight." : "");
    return;
  }
  const box = el("div");
  box.append(el("p", "", `Generate ${n} studio picture(s) with the current studio settings${gen ? ", painted by AI Generate" : ai ? " and AI Studio Lighting" : ""}.`));
  if ((gen || ai) && rs.device === "cpu") box.append(el("div", "warnbox", gen
    ? "No graphics card found: AI Generate takes about 12-15 minutes per photo on this PC (Draft about 6-9). You can leave it running overnight."
    : "No graphics card found: AI lighting takes about 5-10 minutes per photo on this PC (Normal quality; Draft is about 2). You can leave it running overnight."));
  const chk = el("label", "chk"); const cb = el("input"); cb.type = "checkbox";
  chk.append(cb, document.createTextNode("Redo AI lighting even for photos already lit")); if (ai) box.append(chk);
  const ok = await dialog({ title: "⚡ Generate all", body: box, buttons: [{ label: "Cancel", value: false }, { label: "Start", value: true, primary: true }] });
  if (!ok) return;
  await api("/api/generate-all", { method: "POST", json: { ids, force_relight: cb.checked } });
  refreshItems();
};
$("#btn-export").onclick = async () => {
  const ids = state.selected.size ? [...state.selected] : null;
  try {
    const r = await api("/api/export", { method: "POST", json: ids ? { ids } : {} });
    const box = el("div");
    box.append(el("p", "", `${r.count} picture(s) saved, named by car name, in:`));
    box.append(el("p", "muted", r.folder));
    const v = await dialog({ title: "Export finished", body: box, buttons: [{ label: "Close", value: 0 }, { label: "Open folder", value: 1 }, { label: "Download ZIP", value: 2, primary: true }] });
    if (v === 1) api("/api/open-folder", { method: "POST", json: { path: r.folder } });
    if (v === 2) location.href = `/api/export/${encodeURIComponent(r.zip)}`;
  } catch (e) { toast(e.message, true); }
};

/* ---------------------------------------------------------------- editor */
let edShowOriginal = false, drawing = false;
const edItem = () => state.items.find(i => i.id === state.editId);

function openEditor(id) {
  state.editId = id; edShowOriginal = false; drawing = false;
  $("#editor").hidden = false;
  $("#ed-after").classList.add("on"); $("#ed-before").classList.remove("on");
  const it = edItem();
  $("#ed-name").value = it.name || "";
  loadEditorImage(false);
  syncEditor(true);
}
function closeEditor() { $("#editor").hidden = true; state.editId = null; setDrawing(false); }
$("#ed-close").onclick = closeEditor;
$("#editor").onclick = e => { if (e.target.id === "editor") closeEditor(); };
document.addEventListener("keydown", e => {
  if ($("#editor").hidden || e.target.tagName === "INPUT") return;
  if (e.key === "Escape") closeEditor();
  if (e.key === "ArrowRight") step(1);
  if (e.key === "ArrowLeft") step(-1);
});
function step(d) {
  const i = state.items.findIndex(x => x.id === state.editId);
  const n = state.items[(i + d + state.items.length) % state.items.length];
  if (n) openEditor(n.id);
}
$("#ed-prev").onclick = () => step(-1);
$("#ed-next").onclick = () => step(1);

function loadEditorImage(live) {
  const it = edItem(); if (!it) return;
  const img = $("#ed-img");
  $("#ed-spin").classList.add("on");
  let src;
  if (edShowOriginal) src = `/api/items/${it.id}/original`;
  else if (live) src = `/api/preview?item_id=${it.id}&t=${Date.now()}`;
  else if (it.status === "done") src = `/api/items/${it.id}/output?v=${it.version}`;
  else src = `/api/items/${it.id}/original`;
  img.onload = () => { $("#ed-spin").classList.remove("on"); layoutPlates(); };
  img.onerror = () => $("#ed-spin").classList.remove("on");
  img.src = src;
  img.dataset.version = it.version;
}

function syncEditor(force = false) {
  const it = edItem();
  if (!it) { closeEditor(); return; }
  $("#ed-src").textContent = it.source_name + (it.status !== "done" ? " · " + (STATUS_TEXT[it.status] || it.status) : "");
  if (force) $("#ed-name").value = it.name || "";
  const a = it.adj || {};
  if (force) {
    $("#adj-scale").value = a.scale ?? 1; $("#adj-dx").value = a.dx ?? 0; $("#adj-dy").value = a.dy ?? 0;
    $("#adj-exposure").value = a.exposure ?? 0; $("#adj-flip").checked = !!a.flip; $("#adj-rotate").value = a.rotate ?? 0;
    $("#adj-ai").value = a.ai || "default";
    $("#adj-complete").value = a.complete || "default";
    $("#adj-generate").value = a.generate || "default";
    $("#adj-desc").value = a.desc || "";
    $("#adj-desc").placeholder = it.ai_desc || "e.g. silver 2019 Honda Civic coupe";
    $("#adj-body").value = a.body || "auto";
  }
  const rep = it.light_report;
  $("#ed-completed").style.display = it.ai_completed ? "" : "none";
  $("#adj-variant").style.display = (it.ai_completed || it.ai_generated || it.relit_key) ? "" : "none";
  $("#ed-generated").style.display = it.ai_generated && !it.ai_new ? "" : "none";
  $("#ed-new").style.display = it.ai_generated && it.ai_new ? "" : "none";
  $("#ed-new-how").textContent = it.ai_follow ? "The AI drew over the car in your photo."
    : "The front could not be followed from this photo (car seen from behind, from the side, cut off or small, or a body shape was picked), so the AI drew the car from its name.";
  const newMode = (state.settings?.gen_scene || "new") === "new";
  $("#row-desc").style.display = newMode ? "" : "none";
  $("#row-body").style.display = newMode ? "" : "none";
  $("#ed-light").textContent = rep ? (rep.reasons && rep.reasons.length ? "Lighting check: " + rep.reasons.join(", ") + "." : "Lighting check: no problem found.") : "";
  $("#ed-download").href = `/api/items/${it.id}/output?download=1`;
  // refresh the picture when a new render finished
  const img = $("#ed-img");
  if (!edShowOriginal && it.status === "done" && String(it.version) !== img.dataset.version && !img.src.includes("/api/preview")) loadEditorImage(false);
  renderIdent(it);
  layoutPlates();
}

function renderIdent(it) {
  const box = $("#ed-ident"); box.innerHTML = "";
  const id = it.ident;
  if (!id) return;
  if (id.status === "working") { box.append(el("div", "pulse muted", "🔍 Identifying… (the first time takes about 30 s while the model loads)")); return; }
  if (id.status === "error") { box.append(el("div", "err", id.error)); return; }
  box.append(el("div", "warn", "⚠ " + id.warning));
  box.append(el("div", "make", `Brand guess: ${id.make} (${Math.round(id.make_score * 100)}%)` + (id.group > 1 ? ` · based on ${id.group} photos` : "")));
  for (const c of id.candidates || []) {
    const row = el("div", "cand");
    row.append(el("span", "nm", c.name));
    if (c.source === "memory") row.append(el("span", "src", "your cars"));
    const mini = el("div", "mini"); const f = el("div"); f.style.width = Math.round(c.score * 100) + "%"; mini.append(f);
    row.append(mini, el("span", "pct", Math.round(c.score * 100) + "%"));
    row.title = "Click to use this name";
    row.onclick = () => { $("#ed-name").value = c.name; $("#ed-name").focus(); };
    box.append(row);
  }
  box.append(el("div", "hint", "Click a suggestion, check/edit it, then press Save."));
}

$("#ed-after").onclick = () => { edShowOriginal = false; $("#ed-after").classList.add("on"); $("#ed-before").classList.remove("on"); loadEditorImage(false); };
$("#ed-before").onclick = () => { edShowOriginal = true; setDrawing(false); $("#ed-before").classList.add("on"); $("#ed-after").classList.remove("on"); loadEditorImage(false); };
$("#ed-save-name").onclick = async () => {
  await api(`/api/items/${state.editId}`, { method: "PATCH", json: { name: $("#ed-name").value, remember: true } });
  toast("Name saved" + ($("#ed-name").value ? ": the app will remember this car" : "")); refreshItems();
};
$("#ed-name").onkeydown = e => { if (e.key === "Enter") $("#ed-save-name").click(); };
$("#ed-identify").onclick = async () => {
  if (!(await ensureIdentAck())) return;
  await api("/api/items/identify", { method: "POST", json: { ids: [state.editId] } });
  refreshItems();
};
$("#ed-delete").onclick = async () => {
  const ok = await dialog({ title: "Delete this photo?", body: "Only the app's copy is removed.", buttons: [{ label: "Cancel", value: false }, { label: "Delete", value: true, primary: true }] });
  if (!ok) return;
  const id = state.editId; step(1);
  await api("/api/items/delete", { method: "POST", json: { ids: [id] } });
  if (state.editId === id) closeEditor();
  refreshItems();
};

async function saveAdj(patch) {
  const it = edItem(); if (!it) return;
  it.adj = { ...it.adj, ...patch };
  await api(`/api/items/${it.id}`, { method: "PATCH", json: { adj: patch } });
  edShowOriginal = false; $("#ed-after").classList.add("on"); $("#ed-before").classList.remove("on");
  loadEditorImage(true);
}
const adjInputs = { "adj-scale": "scale", "adj-dx": "dx", "adj-dy": "dy", "adj-exposure": "exposure", "adj-rotate": "rotate" };
for (const [idn, key] of Object.entries(adjInputs)) $("#" + idn).onchange = e => saveAdj({ [key]: parseFloat(e.target.value) });
$("#adj-flip").onchange = e => saveAdj({ flip: e.target.checked });
$("#adj-complete").onchange = e => saveAdj({ complete: e.target.value });
$("#adj-generate").onchange = e => saveAdj({ generate: e.target.value });
$("#adj-desc").onchange = e => saveAdj({ desc: e.target.value.trim() });
$("#adj-body").onchange = e => saveAdj({ body: e.target.value });
$("#adj-variant").onclick = () => {
  const it = edItem(); if (!it) return;
  saveAdj({ variant: ((it.adj || {}).variant || 0) + 1 });
  toast("Making another AI version of this photo. Without a graphics card this takes a few minutes.");
};
$("#adj-ai").onchange = e => {
  saveAdj({ ai: e.target.value });
  if (e.target.value === "on") toast("AI lighting will run for this photo. On a PC without a graphics card this takes a few minutes.");
};
$("#adj-reset").onclick = () => {
  $("#adj-scale").value = 1; $("#adj-dx").value = 0; $("#adj-dy").value = 0; $("#adj-exposure").value = 0; $("#adj-flip").checked = false; $("#adj-rotate").value = 0;
  saveAdj({ scale: 1, dx: 0, dy: 0, exposure: 0, flip: false, rotate: 0 });
};

/* plate covers: drawn on an overlay that exactly matches the picture */
function layoutPlates() {
  const img = $("#ed-img"), layer = $("#ed-plates"), stage = $("#ed-stage");
  if (!img.naturalWidth) return;
  const ir = img.getBoundingClientRect(), sr = stage.getBoundingClientRect();
  Object.assign(layer.style, { left: ir.left - sr.left + "px", top: ir.top - sr.top + "px", width: ir.width + "px", height: ir.height + "px" });
  layer.querySelectorAll(".plate-rect.preview").forEach(r => r.remove());
  layer.style.display = edShowOriginal ? "none" : "";
}
window.addEventListener("resize", layoutPlates);
function setDrawing(on) {
  drawing = on; $("#ed-plates").classList.toggle("drawing", on);
  $("#plate-draw").textContent = on ? "Drag over the plate…" : "✎ Draw cover";
}
$("#plate-draw").onclick = () => {
  if (edShowOriginal) $("#ed-after").click();
  setDrawing(!drawing);
};
$("#plate-clear").onclick = () => saveAdj({ plates: [] });
(() => {
  const layer = $("#ed-plates");
  let start = null, box = null;
  layer.onpointerdown = e => {
    if (!drawing) return;
    const r = layer.getBoundingClientRect();
    start = { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height };
    box = el("div", "plate-rect preview"); layer.append(box);
    layer.setPointerCapture(e.pointerId);
  };
  layer.onpointermove = e => {
    if (!start) return;
    const r = layer.getBoundingClientRect();
    const x = Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1), y = Math.min(Math.max((e.clientY - r.top) / r.height, 0), 1);
    Object.assign(box.style, { left: Math.min(x, start.x) * 100 + "%", top: Math.min(y, start.y) * 100 + "%", width: Math.abs(x - start.x) * 100 + "%", height: Math.abs(y - start.y) * 100 + "%" });
    box.dataset.r = JSON.stringify([start.x, start.y, x, y]);
  };
  layer.onpointerup = () => {
    if (!start) return;
    const rect = box?.dataset.r ? JSON.parse(box.dataset.r) : null;
    start = null; setDrawing(false);
    if (rect && Math.abs(rect[2] - rect[0]) > 0.01 && Math.abs(rect[3] - rect[1]) > 0.005) {
      const plates = [...(edItem().adj?.plates || []), rect];
      saveAdj({ plates });
    } else box?.remove();
  };
})();

/* ---------------------------------------------------------------- settings */
const form = $("#settings-form");
function fillForm(s) {
  for (const inp of $$("input[name], select[name], textarea[name]", form)) {
    const v = s[inp.name];
    if (v === undefined) continue;
    if (inp.type === "checkbox") inp.checked = !!v;
    else if (inp.type === "radio") inp.checked = inp.value === v;
    else inp.value = v;
  }
  $$(".presets button").forEach(b => b.classList.toggle("on", b.dataset.preset === s.preset));
  const pk = [s.logo_mode, s.logo_file, s.logo_text, s.logo_tagline, s.logo_color, s.tagline_color, s.logo_font, s.tagline_font, s.size].join("|");
  if (pk !== fillForm.presetKey) {
    fillForm.presetKey = pk;
    $$(".presets button").forEach(b => ($("img", b).src = `/api/preset-preview?name=${b.dataset.preset}&t=${Date.now()}`));
  }
  $(".logo-text-fields").style.display = s.logo_mode === "text" ? "" : "none";
  $(".logo-image-fields").style.display = s.logo_mode === "image" ? "" : "none";
  if (s.logo_file) $("#logo-thumb").src = "/api/brand/logo?t=" + Date.now(); else $("#logo-thumb").removeAttribute("src");
  $$("#logo-styles button").forEach(b => {
    b.classList.toggle("on", b.dataset.style === s.logo_style);
    $("img", b).src = `/api/logo-preview?style=${b.dataset.style}&t=${Date.now()}`;
  });
  $$("#wm-styles button").forEach(b => {
    b.classList.toggle("on", s.watermark && b.dataset.style === s.watermark_style);
    $("img", b).src = `/api/watermark-preview?style=${b.dataset.style}&t=${Date.now()}`;
  });
  const names = { "birefnet-general": "BiRefNet General", "birefnet-lite": "BiRefNet Lite", "isnet-general": "ISNet" };
  $("#seg-in-use").textContent = s.seg_model_in_use ? `In use now: ${names[s.seg_model_in_use] || s.seg_model_in_use}` + (s.seg_model !== "auto" && s.seg_model !== s.seg_model_in_use ? " (the chosen model is not downloaded)" : "") : "";
}
function readForm() {
  const d = {};
  for (const inp of $$("input[name], select[name], textarea[name]", form)) {
    if (inp.type === "checkbox") d[inp.name] = inp.checked;
    else if (inp.type === "radio") { if (inp.checked) d[inp.name] = inp.value; }
    else if (inp.type === "range") d[inp.name] = parseFloat(inp.value);
    else d[inp.name] = inp.value;
  }
  d.jpeg_quality = Math.round(d.jpeg_quality);
  return d;
}
async function loadSettings() {
  // the saved settings first: the form must never be shown, or saved, before they are filled in
  form.inert = !state.settings;
  for (;;) {
    try { state.settings = await api("/api/settings"); break; }
    catch (e) { if (state.settings || state.view !== "settings") return; await new Promise(r => setTimeout(r, 1000)); }
  }
  fillForm(state.settings); form.inert = false;
  const sel = $("#preview-item"), cur = sel.value;
  sel.innerHTML = '<option value="">Empty studio</option>';
  const done = state.items.filter(i => i.status === "done");
  for (const it of done.slice(0, 200)) { const o = el("option", "", it.name || it.source_name); o.value = it.id; sel.append(o); }
  sel.value = cur && done.some(i => i.id === cur) ? cur : (done[0]?.id || "");
  updatePreview(); loadBoxes();
  const rs = await api("/api/relight-status").catch(() => null);
  if (rs) {
    const cb = $("input[name=ai_light]");
    cb.disabled = !rs.ready;
    $("#ai-box").classList.toggle("off", !rs.ready);
    const dev = rs.device === "cuda" ? `Graphics card: ${rs.gpu_name} (${rs.vram_gb} GB)` : rs.device === "mps" ? "Apple Silicon GPU" : "";
    $("#ai-note").textContent = [rs.note, rs.ready && dev].filter(Boolean).join(" ") || "Ready.";
    const c = rs.complete || {};
    $("input[name=ai_complete]").disabled = !c.ready;
    $("#complete-note").textContent = c.ready ? (c.note || "Ready.") : (c.note || "");
    $("textarea[name=ai_prompt]").placeholder = rs.default_prompt || "";
    const g = rs.generate || {};
    $("input[name=ai_generate]").disabled = !g.ready;
    $("#gen-box").classList.toggle("off", !g.ready);
    $("#generate-note").textContent = g.ready ? (g.note || "Ready.") : (g.note || "");
    $("textarea[name=gen_prompt]").placeholder = rs.generate_prompt || "";
  }
}
let saveTimer;
async function saveSettings(extra = {}) {
  if (!state.settings || form.inert) return;   // not loaded yet: saving now would overwrite them with blanks
  clearTimeout(saveTimer);
  saveTimer = setTimeout(async () => {
    try { state.settings = await api("/api/settings", { method: "PUT", json: { ...readForm(), ...extra } }); fillForm(state.settings); updatePreview(); loadBoxes(); }
    catch (e) { toast(e.message, true); }
  }, 250);
}
form.addEventListener("change", () => saveSettings());
form.addEventListener("input", e => { if (e.target.type === "range") saveSettings(); });
let previewSeq = 0;
function updatePreview() {
  const id = $("#preview-item").value, seq = ++previewSeq, img = $("#preview-img");
  $("#preview-spin").classList.add("on");
  const probe = new Image();
  probe.onload = () => { if (seq === previewSeq) { img.src = probe.src; $("#preview-spin").classList.remove("on"); } };
  probe.onerror = () => { if (seq === previewSeq) $("#preview-spin").classList.remove("on"); };
  probe.src = `/api/preview?item_id=${id}&t=${Date.now()}`;
}
$("#preview-item").onchange = updatePreview;
/* ---------------------------------------------------------------- studio editor
   Drag the logo, the watermark, the wall / floor line and the turntable in the live preview. */
const studioEd = $("#studio-edit");
let studioBoxes = null, studioDrag = null;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const pc = v => (v * 100).toFixed(3) + "%";
async function loadBoxes() {
  if (!$("#edit-toggle").checked) { studioEd.innerHTML = ""; return; }
  try { studioBoxes = await api("/api/studio-boxes"); drawBoxes(); } catch { /* the preview still works without the editor */ }
}
function seBox(kind, b, label, resizable) {
  const d = el("div", `se-box se-${kind}`); d.dataset.kind = kind;
  Object.assign(d.style, { left: pc(b.x), top: pc(b.y), width: pc(b.w), height: pc(b.h) });
  d.append(el("span", "se-tag", label));
  if (resizable) { const h = el("i", "se-handle"); h.dataset.resize = "1"; d.append(h); }
  return d;
}
function drawBoxes() {
  studioEd.innerHTML = "";
  const B = studioBoxes;
  if (!B || !$("#edit-toggle").checked) return;
  const t = B.table;
  const floor = seBox("floor", { x: t.cx - t.rx, y: t.cy - t.ry, w: 2 * t.rx, h: 2 * t.ry }, B.turntable ? "Turntable ↕" : "Floor ↕", false);
  if (!B.turntable) floor.classList.add("flat");
  const hz = el("div", "se-line"); hz.dataset.kind = "horizon"; hz.style.top = pc(B.horizon);
  hz.append(el("span", "se-tag", "Wall / floor line ↕"));
  studioEd.append(floor, hz);
  if (B.logo) studioEd.append(seBox("logo", B.logo, "Logo", true));
  if (B.watermark) studioEd.append(seBox("watermark", B.watermark, "Watermark", true));
}
studioEd.addEventListener("pointerdown", e => {
  const node = e.target.closest("[data-kind]");
  if (!node || !studioBoxes) return;
  e.preventDefault();
  node.setPointerCapture(e.pointerId);
  const r = studioEd.getBoundingClientRect(), kind = node.dataset.kind;
  const B = studioBoxes, t = B.table;
  const start = kind === "logo" ? B.logo : kind === "watermark" ? B.watermark
    : kind === "floor" ? { x: t.cx - t.rx, y: t.cy - t.ry, w: 2 * t.rx, h: 2 * t.ry } : { x: 0, y: B.horizon, w: 1, h: 0 };
  studioDrag = { node, kind, r, sx: e.clientX, sy: e.clientY, start: { ...start }, now: { ...start }, resize: !!e.target.dataset.resize };
  node.classList.add("drag");
});
studioEd.addEventListener("pointermove", e => {
  const D = studioDrag; if (!D) return;
  const dx = (e.clientX - D.sx) / D.r.width, dy = (e.clientY - D.sy) / D.r.height, s0 = D.start, n = D.now;
  if (D.kind === "horizon") { n.y = clamp(s0.y + dy, 0.4, 0.8); D.node.style.top = pc(n.y); return; }
  if (D.kind === "floor") { n.y = clamp(s0.y + dy, 0.3, 0.99 - s0.h); D.node.style.top = pc(n.y); return; }
  if (D.resize) {
    n.w = clamp(s0.w + dx, 0.03, 0.95); n.h = s0.h * n.w / s0.w;
    D.node.style.width = pc(n.w); D.node.style.height = pc(n.h);
  } else {
    n.x = clamp(s0.x + dx, 0, 1 - s0.w); n.y = clamp(s0.y + dy, 0, 1 - s0.h);
    D.node.style.left = pc(n.x); D.node.style.top = pc(n.y);
  }
});
function endDrag() {
  const D = studioDrag; if (!D) return;
  studioDrag = null; D.node.classList.remove("drag");
  const s = state.settings, s0 = D.start, n = D.now;
  if (Math.abs(n.x - s0.x) < 1e-4 && Math.abs(n.y - s0.y) < 1e-4 && Math.abs(n.w - s0.w) < 1e-4) return;
  const cx = n.x + n.w / 2, cy = n.y + n.h / 2;
  let ch = {};
  if (D.kind === "horizon") ch = { horizon: +n.y.toFixed(3) };
  else if (D.kind === "floor") ch = { car_bottom: +clamp(s.car_bottom + (n.y - s0.y), 0.7, 0.95).toFixed(3) };
  else if (D.kind === "logo") ch = { logo_x: +clamp(cx, 0.1, 0.9).toFixed(3), logo_y: +clamp(cy, 0.05, 0.5).toFixed(3),
    logo_w: +clamp(s.logo_w * n.w / s0.w, 0.08, 0.5).toFixed(3) };
  else if (D.kind === "watermark") ch = { watermark: true, watermark_pos: "custom", watermark_x: +cx.toFixed(3), watermark_y: +cy.toFixed(3),
    watermark_size: +clamp(s.watermark_size * n.w / s0.w, 0.5, 2).toFixed(2) };
  for (const [k, v] of Object.entries(ch)) { const inp = form.querySelector(`[name="${k}"]`); if (inp && inp.type !== "checkbox") inp.value = v; }
  saveSettings(ch);
}
studioEd.addEventListener("pointerup", endDrag);
studioEd.addEventListener("pointercancel", endDrag);
$("#edit-toggle").onchange = loadBoxes;

$("#logo-file").onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  const fd = new FormData(); fd.append("file", f, f.name);
  try { state.settings = await api("/api/brand/logo", { method: "POST", body: fd }); fillForm(state.settings); updatePreview(); loadBoxes(); toast("Logo uploaded"); }
  catch (err) { toast(err.message, true); }
  e.target.value = "";
};
$("#btn-apply-all").onclick = async () => {
  const r = await api("/api/items/rerender", { method: "POST", json: {} });
  toast(`Applying the studio to ${r.count} photo(s)… see the Photos tab`);
};
$("#btn-recut").onclick = async () => {
  const ok = await dialog({ title: "Redo all cut-outs?", body: "Background removal runs again on every photo with the selected model. This can take a while for many photos.", buttons: [{ label: "Cancel", value: false }, { label: "Redo", value: true, primary: true }] });
  if (ok) { await api("/api/items/rerender", { method: "POST", json: { recut: true } }); toast("Cut-outs queued"); }
};

/* ---------------------------------------------------------------- boot */
(async function boot() {
  try { state.info = await api("/api/info"); } catch (e) { toast("Cannot reach the Auto Studio server: " + e.message, true); return; }
  const info = state.info;
  $("#ver").textContent = "v" + info.version;
  $("#gh-link").href = info.author_url || info.github; $("#gh-repo").href = info.github;
  $("#gh-name").textContent = info.author || "GitHub";
  $("#hw-chip").textContent = info.gpu.length ? "GPU: " + info.gpu[0].replace("ExecutionProvider", "") : `CPU mode · ${info.ram_gb} GB RAM`;
  $("#hw-chip").className = "chip" + (info.gpu.length ? " ok" : "");
  $("#sizes").innerHTML = info.sizes.map(s => `<option value="${s}">${s}</option>`).join("");
  const fontOpts = Object.entries(info.fonts).map(([k, v]) => `<option value="${k}">${v}</option>`).join("");
  $("#fonts-main").innerHTML = fontOpts; $("#fonts-tag").innerHTML = fontOpts; $("#fonts-wm").innerHTML = fontOpts;
  const ws = $("#wm-styles");
  for (const [k, label] of Object.entries(info.watermark_styles || {})) {
    const b = el("button"); b.type = "button"; b.dataset.style = k;
    const im = el("img"); im.alt = label; b.append(im, el("span", "", label));
    b.onclick = () => saveSettings({ watermark_style: k, watermark: true });
    ws.append(b);
  }
  const ls = $("#logo-styles");
  for (const [k, label] of Object.entries(info.logo_styles)) {
    const b = el("button"); b.type = "button"; b.dataset.style = k;
    const im = el("img"); im.alt = label; b.append(im, el("span", "", label));
    b.onclick = () => saveSettings({ logo_style: k });
    ls.append(b);
  }
  $$("#logo-pos button").forEach(b => (b.onclick = () => saveSettings({ logo_x: +b.dataset.x, logo_y: +b.dataset.y })));
  const pre = $("#presets");
  for (const [name, p] of Object.entries(info.presets)) {
    const b = el("button"); b.type = "button"; b.dataset.preset = name; b.title = p.label || name;
    const im = el("img"); im.alt = p.label || name;
    b.append(im, el("span", "", p.label || name));
    b.onclick = () => saveSettings({ preset: name, apply_preset: true });
    pre.append(b);
  }
  const lightSel = $("#lightings");
  for (const [k, label] of Object.entries(info.lightings || {})) {
    const o = el("option", "", label); o.value = k; lightSel.append(o);
  }
  await pollLibrary();
  const want = location.hash.slice(1);
  show(state.lib.ready ? (["photos", "settings", "library"].includes(want) ? want : "photos") : "library");
  refreshItems();
})();
