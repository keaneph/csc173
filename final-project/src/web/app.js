// Shelf Scanner front end. No framework: one state object and a few render functions.
"use strict";

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) el.append(kid);
  return el;
}

const state = {
  photoId: null, W: 0, H: 0,
  spines: new Map(), order: [], run: {},
  budgets: [], budget: null,
  sel: null, query: "", done: false, source: null,
  t0: 0, timer: null, cached: false,
  reading: new Set(), fx: new Map(), raf: 0, scanT0: 0,
  motion: !(window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches),
};

// ---------- names people understand -------------------------------------------------------------

const NAMES = {
  segmenter: { sam3: "SAM 3", classical: "Edge detection (classical)", tiled: "SAM 3, tiled" },
  reader: { qwen: "Qwen3-VL 4B", rapidocr: "RapidOCR (PP-OCR)", paddlevl: "PaddleOCR-VL", "whole-shelf": "Whole-shelf lister" },
  catalog: { OpenLibraryCatalog: "Open Library API", LocalCatalog: "Local catalogue (offline)", FakeCatalog: "Demo catalogue" },
  source: { openlibrary: "Open Library API", googlebooks: "Google Books API", local: "Local catalogue", "local-prefix": "Local catalogue, partial words", demo: "Demo catalogue", fake: "Demo catalogue" },
};
function nameOf(kind, v) {
  if (!v) return "–";
  const s = String(v);
  return NAMES[kind][s] || NAMES[kind][s.split(/[^a-z0-9]/i)[0]] || s;
}
const secs = (ms) => (ms === undefined || ms === null ? "–" : ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);

// ---------- what a spine currently is ----------------------------------------------------------

function effective(sp) {
  if (sp.status === "corrected") return "corrected";
  if (sp.status === "found" || sp.status === "read") return "pending";
  if (sp.status === "unread" || sp.status === "failed") return "none";
  const conf = sp.metrics && sp.metrics.confidence;
  if (state.budget && conf !== undefined && conf !== null && sp.candidates && sp.candidates.length) {
    return conf >= state.budget.threshold ? "confirmed" : "uncertain";
  }
  return sp.status;
}
const CLS = { corrected: "known", confirmed: "known", uncertain: "check", none: "none", pending: "found" };
function bookOf(sp, eff = effective(sp)) {
  if (eff === "uncertain") return null;
  if (sp.book) return sp.book;
  if (eff === "confirmed" && sp.candidates && sp.candidates[0]) return sp.candidates[0].book;
  return null;
}
function guessOf(sp) { return bookOf(sp) || (sp.candidates && sp.candidates[0] ? sp.candidates[0].book : null); }
const mainTitle = (t) => (t || "").split(" : ")[0];

// ---------- start a scan -----------------------------------------------------------------------

async function upload(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) return toast("That file is not an image. Choose a JPG or PNG photo.");
  const body = new FormData();
  body.append("file", file);
  await start(fetch("/api/scan", { method: "POST", body }));
}

async function start(request) {
  let info;
  try {
    const res = await request;
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `server said ${res.status}`);
    info = await res.json();
  } catch (e) {
    return toast(`Could not start the scan: ${e.message}`);
  }
  if (state.source) state.source.close();
  clearInterval(state.timer);
  Object.assign(state, {
    photoId: info.photo_id, W: info.width, H: info.height, spines: new Map(), order: [], sel: null,
    done: false, run: {}, t0: performance.now(), cached: !!info.cached,
  });
  stopFx();
  state.reading = new Set();
  $("empty").hidden = true;
  $("stage").hidden = false;
  state.scanT0 = performance.now();
  $("lamp").hidden = !state.motion;
  $("lamp").className = "lamp";
  if (state.motion && !state.raf) state.raf = requestAnimationFrame(tick);
  $("progress").hidden = true;
  $("tip").hidden = true;
  $("searchBox").hidden = false;
  document.body.classList.add("has-scan");
  closePanel();
  $("stage").style.setProperty("--ar", (info.width / info.height).toFixed(4));
  $("photo").src = `/api/photos/${info.photo_id}/image`;
  $("overlay").setAttribute("viewBox", `0 0 ${info.width} ${info.height}`);
  $("overlay").replaceChildren();
  $("strip").replaceChildren();
  $("scanLinks").replaceChildren();
  $("search").value = "";
  state.query = "";
  renderSummary();
  renderScan();
  state.timer = setInterval(() => { if (!state.done) { renderScan(); renderSummary(); } }, 250);
  listen(info.photo_id);
}

function listen(photoId) {
  const es = new EventSource(`/api/photos/${photoId}/events`);
  state.source = es;
  es.onmessage = (msg) => {
    const ev = JSON.parse(msg.data);
    if (ev.type === "outlines") onOutlines(ev.spines, ev.run);
    else if (ev.type === "reading") onReading(ev.idx);
    else if (ev.type === "spine") onSpine(ev.spine);
    else if (ev.type === "done") finish(ev.run);
    else if (ev.type === "error") { finish(null); toast(`The scan stopped: ${ev.message}`); }
  };
  // EventSource reconnects by itself and the server replays the scan, so a network blip loses nothing.
}

function finish(run) {
  state.done = true;
  if (run) state.run = run;
  lampOff();
  setProgress();
  renderHud();
  setTimeout(() => { if (state.done) { $("progress").hidden = true; stopFx(); } }, 900);
  if (state.source) state.source.close();
  clearInterval(state.timer);
  renderSummary();
  renderScan();
}

function onOutlines(spines, run) {
  state.run = run || {};
  setBudgets(state.run.budgets || [], state.run.risk_alpha);
  state.spines = new Map(spines.map((s) => [s.idx, s]));
  state.order = spines.slice().sort((a, b) => a.order - b.order).map((s) => s.idx);
  drawOverlay();
  drawStrip();
  refreshAll();
  renderScan();
  if (!state.done && [...state.spines.values()].some((sp) => !isFinal(sp))) $("progress").hidden = false;
  setProgress();
}

function onSpine(update) {
  const sp = state.spines.get(update.idx);
  if (!sp) return;
  Object.assign(sp, update);
  if (sp.status === "read") {  // read, catalogue lookup next
    state.reading.delete(sp.idx);
    fxHold(sp);
  } else if (isFinal(sp)) {
    state.reading.delete(sp.idx);
    fxDone(sp);
  }
  paint(sp);
  setProgress();
  renderSummary();
  if (state.sel === sp.idx) renderPanel();
  if (state.query) applySearch();
}

// ---------- strictness: the calibrated thresholds -----------------------------------------------

const STRICT_NAMES = ["Careful", "Balanced", "Relaxed", "Loose"];
function setBudgets(budgets, defaultAlpha) {
  state.budgets = budgets.slice().sort((a, b) => a.alpha - b.alpha);
  const box = $("strict");
  box.replaceChildren();
  if (!state.budgets.length) { box.hidden = true; state.budget = null; return; }
  const saved = parseFloat(store("shelf.alpha"));
  state.budget = state.budgets.find((b) => b.alpha === saved) || state.budgets.find((b) => b.alpha === defaultAlpha) || state.budgets[0];
  state.budgets.forEach((b, i) => {
    const pct = Math.round(b.alpha * 100);
    const btn = h("button", {
      role: "radio", "aria-checked": String(b === state.budget),
      title: `Names a book only when, on average, at most ${pct} in 100 named books would be wrong`,
    }, STRICT_NAMES[i] || `${pct}%`);
    btn.addEventListener("click", () => {
      state.budget = b;
      store("shelf.alpha", b.alpha);
      box.querySelectorAll("button").forEach((x) => x.setAttribute("aria-checked", String(x === btn)));
      refreshAll();
      renderScan();
    });
    box.append(btn);
  });
  box.hidden = false;
}
function store(k, v) {
  try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, String(v)); } catch { /* private mode */ }
  return null;
}

// ---------- the photo overlay and the strip ------------------------------------------------------

function bbox(poly) {
  const xs = poly.map((p) => p[0]), ys = poly.map((p) => p[1]);
  return { x: Math.min(...xs), y: Math.min(...ys), w: Math.max(...xs) - Math.min(...xs), h: Math.max(...ys) - Math.min(...ys) };
}

function drawOverlay() {
  const svg = $("overlay");
  svg.replaceChildren();
  state.order.forEach((idx, n) => {
    const sp = state.spines.get(idx);
    const el = document.createElementNS(SVG, "polygon");
    el.setAttribute("points", sp.polygon.map((p) => p.join(",")).join(" "));
    el.setAttribute("tabindex", "0");
    el.setAttribute("role", "button");
    el.style.animationDelay = `${Math.min(n * 15, 600)}ms`;
    el.addEventListener("click", () => select(idx));
    el.addEventListener("mouseenter", (e) => showTip(idx, e));
    el.addEventListener("mousemove", (e) => moveTip(e));
    el.addEventListener("mouseleave", hideTip);
    el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(idx); } });
    sp.el = el;
    svg.append(el);
  });
  const defs = document.createElementNS(SVG, "defs");
  const px = state.W / Math.max(1, svg.clientWidth || 1);  // image pixels per screen pixel
  defs.innerHTML = `
    <pattern id="scanlines" patternUnits="userSpaceOnUse" width="${8 * px}" height="${3 * px}">
      <rect width="${8 * px}" height="${3 * px}" fill="#2fd19a" fill-opacity="0.1"/>
      <rect width="${8 * px}" height="${px}" fill="#c9ffe9" fill-opacity="0.22"/>
    </pattern>`;
  const fx = document.createElementNS(SVG, "g");
  fx.id = "fx";
  svg.prepend(defs);
  svg.append(fx);
}

function drawStrip() {
  const strip = $("strip");
  strip.replaceChildren();
  const boxes = state.order.map((i) => bbox(state.spines.get(i).polygon));
  const tall = (b) => Math.max(b.w, b.h);
  const maxT = Math.max(1, ...boxes.map(tall));
  let row = null;
  state.order.forEach((idx, n) => {
    const sp = state.spines.get(idx);
    if (row !== null && sp.row !== row) strip.append(h("span", { class: "gap", "aria-hidden": "true" }));
    row = sp.row;
    const bar = h("button", { class: "bar", role: "option", onclick: () => select(idx) });
    bar.style.height = `${Math.round(20 + 20 * (tall(boxes[n]) / maxT))}px`;
    sp.bar = bar;
    strip.append(bar);
  });
}

function labelOf(sp, eff) {
  const b = bookOf(sp, eff);
  if (b) return `${mainTitle(b.title)}${b.authors && b.authors.length ? ", " + b.authors[0] : ""}`;
  return { uncertain: "Best guess, check it", none: "Could not read", pending: "Reading" }[eff] || "";
}

function paint(sp) {
  const eff = effective(sp);
  const cls = CLS[eff] || "found";
  const label = labelOf(sp, eff);
  const sel = state.sel === sp.idx;
  if (sp.el) {
    const live = state.reading.has(sp.idx) && sp.status === "found" ? " reading" : sp.status === "read" ? " matching" : "";
    const keep = ["hit", "just-done"].filter((c) => sp.el.classList.contains(c)).map((c) => " " + c).join("");
    sp.el.setAttribute("class", `sp drawn ${cls}${live}${sel ? " sel" : ""}${keep}`);
    sp.el.setAttribute("aria-label", `Book ${state.order.indexOf(sp.idx) + 1}: ${label}`);
  }
  if (sp.bar) {
    const liveBar = state.reading.has(sp.idx) && sp.status === "found" ? " reading" : sp.status === "read" ? " matching" : "";
    sp.bar.className = `bar ${cls}${liveBar}${sel ? " sel" : ""}${sp.bar.classList.contains("hit") ? " hit" : ""}`;
    sp.bar.title = label;
    sp.bar.setAttribute("aria-label", label);
    sp.bar.setAttribute("aria-selected", String(sel));
  }
}

function refreshAll() {
  for (const sp of state.spines.values()) paint(sp);
  renderSummary();
  if (state.sel !== null) renderPanel();
  if (state.query) applySearch();
}

function tally() {
  const t = { known: 0, check: 0, none: 0, found: 0 };
  for (const sp of state.spines.values()) t[CLS[effective(sp)] || "found"]++;
  return t;
}

function renderHud() {
  // The live status sits on the photo itself, so nothing on the page moves while a shelf is scanned.
  const hud = $("hud");
  const n = state.spines.size;
  const pending = [...state.spines.values()].filter((sp) => !isFinal(sp)).length;
  if (state.done || (n && !pending)) { hud.hidden = true; return; }
  hud.hidden = false;
  $("hudText").textContent = n ? `Reading ${n - pending} of ${n}` : "Finding the spines";
  $("hudTime").textContent = `${((performance.now() - state.t0) / 1000).toFixed(1)} s`;
}

function renderSummary() {
  const box = $("summary");
  const n = state.spines.size;
  renderHud();
  if (!n) { box.replaceChildren(); return; }
  const t = tally();
  const stat = (cls, num, text) => h("span", { class: "stat" }, h("span", { class: `dot ${cls}`, "aria-hidden": "true" }), h("b", {}, String(num)), text);
  const kids = [stat("known", t.known, "identified"), stat("check", t.check, "to check"), stat("none", t.none, "unreadable")];

  box.replaceChildren(...kids);
}

// ---------- this scan: the numbers ----------------------------------------------------------------

function val(main, note) {
  // a value with an optional quieter note after it, built from text nodes only
  const dd = h("dd", {}, main);
  if (note) dd.append(h("small", {}, note));
  return dd;
}

function renderScan() {
  const r = state.run || {};
  const spines = [...state.spines.values()];
  const n = spines.length;
  const doneSp = spines.filter((s) => s.status !== "found" && s.status !== "read");
  const live = !state.done;
  const elapsed = r.total_ms !== undefined ? r.total_ms : state.cached ? null : performance.now() - state.t0;
  const num = (k) => doneSp.map((s) => s.metrics && s.metrics[k]).filter((v) => typeof v === "number");
  const avg = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
  const calls = doneSp.reduce((k, s) => k + ((s.metrics && s.metrics.calls) || []).length, 0);
  const hits = doneSp.filter((s) => s.metrics && s.metrics.cache_hit).length;
  const perMin = elapsed && doneSp.length ? doneSp.length / (elapsed / 60000) : null;
  const tokens = num("tokens").reduce((a, b) => a + b, 0);

  const items = [
    ["Elapsed", val(elapsed === null ? "Saved scan" : secs(elapsed), live && n ? `${doneSp.length} of ${n} done` : null), live],
    ["Speed", val(perMin ? perMin.toFixed(0) : "–", perMin ? "books per minute" : null)],
    ["Outlining", val(secs(r.segment_ms))],
    ["Reading, per book", val(r.read_ms !== undefined && n ? secs(r.read_ms / n) : "–", r.read_ms !== undefined ? "average" : null)],
    ["Lookup, per book", val(secs(avg(num("lookup_ms"))))],
    ["Libraries", val(r.versions ? ["torch", "transformers", "sam3"].filter((k) => r.versions[k]).map((k) => `${k} ${r.versions[k]}`).join(", ") || `python ${r.versions.python}` : "–")],
    ["Photo size", val(r.image ? `${r.image[0]} × ${r.image[1]}` : state.W ? `${state.W} × ${state.H}` : "–", "px")],
    ["Outlines by", val(nameOf("segmenter", r.segmenter))],
    ["Spines read by", val(nameOf("reader", r.reader))],
    ["Catalogue", val(nameOf("catalog", r.catalog))],
    ["Catalogue requests", val(calls || hits ? String(calls) : "–", hits ? `${hits} from cache` : null)],
    ["Model tokens", tokens ? val(tokens.toLocaleString()) : val("None", r.reader ? "not a language model" : null)],
    ["Accept rule", r.accept_rule === "calibrated" && state.budget
      ? val("Calibrated", `${Math.round(state.budget.alpha * 100)}% error budget`)
      : val(r.accept_rule ? "Score threshold" : "–")],
  ];
  $("stats").replaceChildren(...items.map(([k, dd, isLive]) => h("div", { class: isLive ? "live" : null }, h("dt", {}, k), dd)));
  if (state.photoId && !$("scanLinks").childElementCount) {
    $("scanLinks").append(
      h("a", { href: `/api/photos/${state.photoId}/metrics.csv` }, "Per-book timings (CSV)"),
      h("a", { href: `/api/photos/${state.photoId}/metrics.json`, target: "_blank", rel: "noopener" }, "Full record (JSON)"));
  }
}

// ---------- the scan animation -------------------------------------------------------------------
// Scanner-style: one lamp bar crosses the photo like a flatbed scanner's carriage. On every spine still being
// read, the part the lamp has passed fills with faint scan lines; the return pass wipes them. When a book is
// identified it drops out of the scan, corner brackets lock onto it and its outline settles to mint.

const isFinal = (sp) => sp.status !== "found" && sp.status !== "read";

function frameOf(poly) {
  // Principal axis of the outline: centre, angle, length along the spine and width across it.
  const n = poly.length;
  let mx = 0, my = 0;
  for (const [x, y] of poly) { mx += x; my += y; }
  mx /= n; my /= n;
  let sxx = 0, syy = 0, sxy = 0;
  for (const [x, y] of poly) { sxx += (x - mx) ** 2; syy += (y - my) ** 2; sxy += (x - mx) * (y - my); }
  const a = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  const ux = Math.cos(a), uy = Math.sin(a), vx = -uy, vy = ux;
  let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
  for (const [x, y] of poly) {
    const u = (x - mx) * ux + (y - my) * uy, v = (x - mx) * vx + (y - my) * vy;
    u0 = Math.min(u0, u); u1 = Math.max(u1, u); v0 = Math.min(v0, v); v1 = Math.max(v1, v);
  }
  const cx = mx + ux * (u0 + u1) / 2 + vx * (v0 + v1) / 2, cy = my + uy * (u0 + u1) / 2 + vy * (v0 + v1) / 2;
  return { cx, cy, deg: (Math.atan2(-ux, uy) * 180) / Math.PI, L: u1 - u0, W: v1 - v0 };
}

function svgEl(tag, attrs) {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}

function onReading(idxs) {
  for (const idx of idxs) {
    const sp = state.spines.get(idx);
    if (!sp || isFinal(sp)) continue;
    state.reading.add(idx);
    fxStart(sp);
    paint(sp);
  }
  if (!state.motion) for (const rec of state.fx.values()) rec.tint.setAttribute("height", state.H);
  if (state.motion && !state.raf) state.raf = requestAnimationFrame(tick);
}

function fxStart(sp) {
  // The part of a spine the lamp has already passed fills with faint scan lines, like a scan building up.
  if (state.fx.has(sp.idx) || !$("fx")) return;
  const f = frameOf(sp.polygon);
  const px = state.W / Math.max(1, $("overlay").clientWidth);
  const clip = svgEl("clipPath", { id: `clip-${sp.idx}` });
  clip.append(svgEl("polygon", { points: sp.polygon.map((p) => p.join(",")).join(" ") }));
  const b = bbox(sp.polygon);
  const tint = svgEl("rect", { x: b.x, y: 0, width: b.w, height: 0, fill: "url(#scanlines)",
    "clip-path": `url(#clip-${sp.idx})`, class: "scanned" });
  $("fx").append(clip, tint);
  state.fx.set(sp.idx, { f, px, clip, tint, frame: `translate(${f.cx} ${f.cy}) rotate(${f.deg})` });
}

// A flatbed scanner's carriage: the lamp travels down at an even pace, then returns quickly and dimmed,
// waits a moment at the top, flickers on and goes again.
const LAMP = { down: 2600, back: 650, rest: 300 };

function lampAt(t) {
  const cycle = LAMP.down + LAMP.back + LAMP.rest;
  const k = (t - (state.scanT0 || 0)) % cycle;
  if (k < LAMP.down) {
    const x = k / LAMP.down;
    return { u: 0.88 * x + 0.12 * (0.5 - 0.5 * Math.cos(Math.PI * x)), mode: "down", x };  // even, soft ends
  }
  if (k < LAMP.down + LAMP.back) {
    const x = (k - LAMP.down) / LAMP.back;
    return { u: 1 - (0.5 - 0.5 * Math.cos(Math.PI * x)), mode: "back", x };
  }
  return { u: 0, mode: "rest", x: (k - LAMP.down - LAMP.back) / LAMP.rest };
}

function tick(t) {
  const lamp = $("lamp");
  const { u, mode, x } = lampAt(t);
  lamp.style.top = `${(u * 100).toFixed(3)}%`;
  lamp.className = `lamp ${mode}${mode === "rest" && x > 0.55 ? " warm" : ""}${state.done ? " off" : ""}`;
  const y = u * state.H;
  for (const [idx, rec] of state.fx) {
    if (!state.reading.has(idx)) continue;
    rec.tint.setAttribute("height", mode === "rest" ? 0 : y);
    rec.tint.style.opacity = mode === "back" ? 0.6 : 1;
  }
  const keep = !state.done || state.fx.size;
  state.raf = keep ? requestAnimationFrame(tick) : 0;
}

function lampOff() {
  const lamp = $("lamp");
  lamp.classList.add("off");
  setTimeout(() => { if (state.done) lamp.hidden = true; }, 400);
}

function fxHold(sp) {  // the answer is in; the catalogue is being asked (the outline turns dashed meanwhile)
  const rec = state.fx.get(sp.idx);
  if (rec) rec.tint.remove();
}

function lockOn(rec) {
  // Four corner brackets close in on the spine and fade: the moment a book is identified.
  const { f, px } = rec;
  const pad = 3 * px, arm = Math.min(12 * px, 0.32 * Math.min(f.W, f.L)), hw = f.W / 2 + pad, hl = f.L / 2 + pad;
  const d = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([sx, sy]) =>
    `M${sx * hw} ${sy * hl - sy * arm}L${sx * hw} ${sy * hl}L${sx * hw - sx * arm} ${sy * hl}`).join("");
  const g = svgEl("g", { transform: rec.frame });
  g.append(svgEl("path", { class: "brk", d }));
  $("fx").append(g);
  setTimeout(() => g.remove(), 700);
}

function fxDone(sp) {
  const rec = state.fx.get(sp.idx);
  state.fx.delete(sp.idx);
  if (rec) {
    rec.tint.remove();
    rec.clip.remove();
    if (state.motion && effective(sp) !== "none") lockOn(rec);
  }
  if (sp.el && state.motion && rec) {
    sp.el.classList.add("just-done");
    setTimeout(() => sp.el && sp.el.classList.remove("just-done"), 800);
  }
}

function stopFx() {
  if (state.raf) cancelAnimationFrame(state.raf);
  state.raf = 0;
  for (const rec of state.fx.values()) { rec.tint.remove(); rec.clip.remove(); }
  state.fx.clear();
}

function setProgress() {
  const n = state.spines.size;
  const done = [...state.spines.values()].filter(isFinal).length;
  $("progress").firstElementChild.style.width = n ? `${(100 * done) / n}%` : "0";
}

// ---------- the hover label ----------------------------------------------------------------------

function tipText(sp) {
  const eff = effective(sp);
  const g = guessOf(sp);
  const m = sp.metrics || {};
  if (state.reading.has(sp.idx) && sp.status === "found") return ["Reading…", null];
  if (sp.status === "found") return ["Waiting to be read", null];
  if (sp.status === "read") return [sp.text || "Read", "Looking it up"];
  const title = eff === "none" ? "Could not read" : g ? mainTitle(g.title) : "Unknown book";
  const when = m.read_ms !== undefined ? `Read in ${secs(m.read_ms)}` : null;
  const lead = eff === "uncertain" ? "Best guess" : null;
  return [title, [lead, when].filter(Boolean).join(", ") || null];
}

function showTip(idx, e) {
  const sp = state.spines.get(idx);
  if (!sp) return;
  const [a, b] = tipText(sp);
  $("tip").replaceChildren(h("b", {}, a), b ? h("span", {}, b) : "");
  $("tip").hidden = false;
  moveTip(e);
}

function moveTip(e) {
  const tip = $("tip"), box = $("frame").getBoundingClientRect();
  let x = e.clientX - box.left + 14, y = e.clientY - box.top + 14;
  x = Math.min(x, box.width - tip.offsetWidth - 8);
  if (y + tip.offsetHeight > box.height - 8) y = e.clientY - box.top - tip.offsetHeight - 10;
  tip.style.left = `${Math.max(8, x)}px`;
  tip.style.top = `${Math.max(8, y)}px`;
}

function hideTip() { $("tip").hidden = true; }

// ---------- the details panel -------------------------------------------------------------------

function select(idx) {
  const prev = state.sel;
  state.sel = idx;
  if (prev !== null && state.spines.get(prev)) paint(state.spines.get(prev));
  if (idx === null) return closePanel();
  const sp = state.spines.get(idx);
  paint(sp);
  document.body.classList.add("panel-open");
  $("panel").hidden = false;
  renderPanel();
  $("panelBody").scrollTop = 0;
  if (sp.bar) {  // keep the selected bar visible inside the strip without scrolling the page
    const strip = $("strip"), b = sp.bar;
    if (b.offsetLeft < strip.scrollLeft || b.offsetLeft + b.offsetWidth > strip.scrollLeft + strip.clientWidth) {
      strip.scrollTo({ left: b.offsetLeft - strip.clientWidth / 2, behavior: "smooth" });
    }
  }
}
function closePanel() {
  const prev = state.sel;
  state.sel = null;
  if (prev !== null && state.spines.get(prev)) paint(state.spines.get(prev));
  $("panel").hidden = true;
  document.body.classList.remove("panel-open");
}
function step(d) {
  if (!state.order.length) return;
  const pos = state.sel === null ? (d > 0 ? -1 : 0) : state.order.indexOf(state.sel);
  select(state.order[(pos + d + state.order.length) % state.order.length]);
}

function spineCrop(sp) {
  // The spine itself, cut from the photo and turned the way the reader found it readable.
  const img = $("photo");
  if (!img.complete || !img.naturalWidth) return null;
  const sx = img.naturalWidth / state.W, sy = img.naturalHeight / state.H;
  const b = bbox(sp.polygon);
  const w = Math.max(1, b.w * sx), hgt = Math.max(1, b.h * sy);
  const upright = hgt > w;
  const scale = Math.min(1, 640 / Math.max(w, hgt));
  const c = document.createElement("canvas");
  c.className = "crop";
  c.width = Math.round((upright ? hgt : w) * scale);
  c.height = Math.round((upright ? w : hgt) * scale);
  const g = c.getContext("2d");
  if (upright) {
    const cw = (sp.metrics && sp.metrics.rotation) === "cw";
    g.translate(cw ? c.width : 0, cw ? 0 : c.height);
    g.rotate(cw ? Math.PI / 2 : -Math.PI / 2);
  }
  g.drawImage(img, b.x * sx, b.y * sy, w, hgt, 0, 0, w * scale, hgt * scale);
  c.setAttribute("role", "img");
  c.setAttribute("aria-label", "This spine, cut from your photo");
  return c;
}

function optionButton(idx, book, { yes = false, key = null } = {}) {
  return h("li", {}, h("button", { class: `option${yes ? " yes" : ""}`, onclick: () => correct(idx, book) },
    h("span", {},
      h("span", { class: "o-title" }, yes ? "Yes, it's this book" : mainTitle(book.title)),
      !yes && book.authors && book.authors.length ? h("span", { class: "o-author" }, book.authors[0]) : null),
    key ? h("kbd", {}, key) : h("span", {})));
}

function renderPanel() {
  const sp = state.spines.get(state.sel);
  if (!sp) return;
  const eff = effective(sp);
  const book = bookOf(sp, eff) || (eff === "uncertain" ? guessOf(sp) : null);
  $("pos").textContent = `${state.order.indexOf(sp.idx) + 1} of ${state.order.length}`;
  const body = [];

  const crop = spineCrop(sp);
  if (crop) body.push(crop);

  if (book) {
    if (book.cover_url) body.push(h("img", { class: "cover", src: book.cover_url, alt: "", loading: "lazy" }));
    const [main, ...sub] = book.title.split(" : ");
    body.push(h("h2", { class: "title" }, main));
    if (sub.length) body.push(h("p", { class: "subtitle" }, sub.join(" : ")));
    if (book.authors && book.authors.length) body.push(h("p", { class: "author" }, book.authors.join(", ")));
    const facts = [book.year, book.pages ? `${book.pages} pages` : null].filter(Boolean);
    if (facts.length) body.push(h("p", { class: "meta" }, facts.join(", ")));
  } else {
    body.push(h("h2", { class: "title" }, eff === "none" ? "Could not read this spine" : eff === "pending" ? "Reading…" : "Unknown book"));
  }

  const pills = {
    confirmed: ["known", "Identified"], corrected: ["known", "Picked by you"], uncertain: ["check", "Best guess"],
    none: ["none", sp.status === "failed" ? "Lookup failed" : "Unreadable"], pending: ["none", "Reading"],
  };
  const [pc, pt] = pills[eff] || pills.pending;
  const row = [h("span", { class: `pill ${pc}` }, h("span", { class: "dot", "aria-hidden": "true" }), pt)];
  const conf = sp.metrics && sp.metrics.confidence;
  if (conf !== undefined && conf !== null && eff !== "corrected") {
    const track = h("span", { class: "track", "aria-hidden": "true" }, h("i", {}));
    track.firstChild.style.width = `${Math.round(conf * 100)}%`;
    row.push(h("span", { class: "conf" }, track, `${Math.round(conf * 100)}% sure`));
  }
  body.push(h("div", { class: "status-row" }, ...row));

  if (sp.text) body.push(h("div", { class: "section" }, h("p", { class: "label" }, "Read on the spine"), h("p", { class: "read" }, sp.text)));

  const others = (sp.candidates || []).filter((c) => !book || c.book.key !== book.key).map((c) => c.book);
  if (eff === "uncertain" && book) {
    body.push(h("div", { class: "section" }, h("p", { class: "label" }, "Is this the book?"),
      h("ol", { class: "options" }, optionButton(sp.idx, book, { yes: true, key: "1" }),
        others.slice(0, 2).map((b, i) => optionButton(sp.idx, b, { key: String(i + 2) })))));
  } else if (eff !== "none" && eff !== "pending" && others.length) {
    body.push(h("div", { class: "section" }, h("p", { class: "label" }, "Not right? Other matches"),
      h("ol", { class: "options" }, others.slice(0, 3).map((b, i) => optionButton(sp.idx, b, { key: String(i + 1) })))));
  }

  const input = h("input", { type: "search", placeholder: "Title or author", "aria-label": "Search the catalogue for this book" });
  const results = h("ul", { class: "options" });
  const go = async () => {
    const q = input.value.trim();
    if (q.length < 2) return;
    try {
      const res = await fetch(`/api/search?q=${encodeURIComponent(q)}`);
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.status);
      const books = await res.json();
      results.replaceChildren(...(books.length ? books.map((b) => optionButton(sp.idx, b)) : [h("li", { class: "empty-note" }, "No matches. Try fewer words.")]));
    } catch (e) { toast(`Search failed: ${e.message}`); }
  };
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") go(); });
  body.push(h("div", { class: "section" }, h("p", { class: "label" }, "Search the catalogue"),
    h("div", { class: "find" }, input, h("button", { class: "btn ghost", onclick: go }, "Search")), results));

  if (eff !== "pending") body.push(howFound(sp));
  $("panelBody").replaceChildren(...body);
}

function howFound(sp) {
  // The technical record for this one book: timings, which reader and catalogue, the exact queries.
  const m = sp.metrics || {};
  const calls = m.calls || [];
  const pairs = [
    ["Read by", nameOf("reader", m.reader)],
    ["Spine turned", m.rotation === "cw" ? "Clockwise" : m.rotation === "ccw" ? "Counter-clockwise" : "–"],
    ["Read in", m.read_ms === undefined ? "–" : m.batch_size > 1 ? `${secs(m.read_ms)}, alongside ${m.batch_size - 1} others` : secs(m.read_ms)],
    ["Model tokens", m.tokens ? String(m.tokens) : "–"],
    ["Lookup time", secs(m.lookup_ms)],
    ["Answered by", m.matched_source ? nameOf("source", m.matched_source) : calls.length ? nameOf("source", calls[calls.length - 1].source) : "–"],
    ["From cache", m.cache_hit === true ? "Yes" : m.cache_hit === false ? "No" : "–"],
    ["Match score", sp.score ? `${Math.round(sp.score)} of 100` : "–"],
    ["Ready after", secs(m.t_done_ms)],
  ];
  const kids = [h("p", { class: "label" }, "How it was found"),
    h("dl", { class: "kv" }, pairs.filter(([, v]) => v !== "–").flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]))];
  if (calls.length) {
    kids.push(h("ul", { class: "queries" }, calls.map((c) => h("li", {},
      h("span", {}, `${nameOf("source", c.source)}  `), `“${c.query}”, ${c.n} result${c.n === 1 ? "" : "s"}`,
      c.ms !== undefined ? h("span", {}, `, ${secs(c.ms)}`) : null))));
  }
  return h("div", { class: "section" }, ...kids);
}

async function correct(idx, book) {
  try {
    const res = await fetch(`/api/photos/${state.photoId}/spines/${idx}/correct`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(book),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.status);
    onSpine(await res.json());
    toast(`Saved: ${mainTitle(book.title)}`);
  } catch (e) { toast(`Could not save that: ${e.message}`); }
}

// ---------- search this shelf --------------------------------------------------------------------

const norm = (s) => (s || "").normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
function applySearch() {
  const q = norm(state.query.trim());
  const on = q.length > 0;
  $("overlay").classList.toggle("searching", on);
  $("strip").classList.toggle("searching", on);
  let hits = 0, first = null;
  for (const idx of state.order) {
    const sp = state.spines.get(idx);
    const g = guessOf(sp);
    const hay = norm([g && g.title, g && (g.authors || []).join(" "), sp.text].join(" "));
    const hit = on && q.split(/\s+/).every((w) => hay.includes(w));
    if (hit) { hits++; if (first === null) first = idx; }
    if (sp.el) sp.el.classList.toggle("hit", hit);
    if (sp.bar) sp.bar.classList.toggle("hit", hit);
  }
  $("matchCount").textContent = on ? (hits ? `${hits} found` : "No match") : "";
  return first;
}

// ---------- the list ---------------------------------------------------------------------------

function downloadList() {
  const rows = [["n", "status", "title", "authors", "year", "read_on_spine", "confidence"]];
  state.order.forEach((idx, n) => {
    const sp = state.spines.get(idx);
    const eff = effective(sp);
    const b = bookOf(sp, eff) || {};
    const conf = sp.metrics && sp.metrics.confidence;
    rows.push([n + 1, { corrected: "picked by you", confirmed: "identified", uncertain: "to check", none: "unreadable" }[eff] || eff,
      b.title || "", (b.authors || []).join("; "), b.year || "", sp.text || "", conf === undefined || conf === null ? "" : conf.toFixed(3)]);
  });
  const csv = rows.map((r) => r.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\r\n");
  const a = h("a", { href: URL.createObjectURL(new Blob(["﻿" + csv], { type: "text/csv" })), download: "my-shelf.csv" });
  document.body.append(a);
  a.click();
  a.remove();
  toast("Downloaded my-shelf.csv");
}

function exportGoodreads() {
  // Goodreads' import format (StoryGraph reads it too): identified books only, on the to-read shelf.
  const head = ["Title", "Author", "ISBN", "My Rating", "Average Rating", "Publisher", "Binding", "Year Published",
    "Original Publication Year", "Date Read", "Date Added", "Shelves", "Bookshelves", "My Review"];
  const today = new Date().toISOString().slice(0, 10).replace(/-/g, "/");
  const rows = [head];
  for (const idx of state.order) {
    const b = bookOf(state.spines.get(idx));
    if (!b) continue;
    rows.push([mainTitle(b.title), (b.authors || [])[0] || "", b.isbn || "", "0", "", "", "", b.year || "",
      b.year || "", "", today, "to-read", "to-read", ""]);
  }
  if (rows.length === 1) return toast("No identified books to export yet.");
  const csv = rows.map((r) => r.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\r\n");
  const a = h("a", { href: URL.createObjectURL(new Blob([csv], { type: "text/csv" })), download: "goodreads_import.csv" });
  document.body.append(a);
  a.click();
  a.remove();
  toast(`Exported ${rows.length - 1} books for Goodreads`);
}

// ---------- wiring ------------------------------------------------------------------------------

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, 3600);
}

$("file").addEventListener("change", (e) => { upload(e.target.files[0]); e.target.value = ""; });
$("prev").addEventListener("click", () => step(-1));
$("next").addEventListener("click", () => step(1));
$("close").addEventListener("click", () => closePanel());
$("listBtn").addEventListener("click", downloadList);
$("grBtn").addEventListener("click", exportGoodreads);
$("photo").addEventListener("load", () => { if (state.sel !== null) renderPanel(); });
$("search").addEventListener("input", (e) => { state.query = e.target.value; applySearch(); });
$("search").addEventListener("keydown", (e) => {
  if (e.key === "Enter") { const first = applySearch(); if (first !== null) select(first); }
  if (e.key === "Escape") { e.target.value = ""; state.query = ""; applySearch(); e.target.blur(); }
});

document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "ArrowRight") { e.preventDefault(); step(1); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); step(-1); }
  else if (e.key === "Escape") closePanel();
  else if (e.key === "/" && !$("searchBox").hidden) { e.preventDefault(); $("search").focus(); }
  else if (/^[1-3]$/.test(e.key) && state.sel !== null) {
    const list = $("panelBody").querySelector(".options");
    const btn = list && list.querySelectorAll(".option")[Number(e.key) - 1];
    if (btn) btn.click();
  }
});

const drop = $("drop");
for (const type of ["dragenter", "dragover"]) document.addEventListener(type, (e) => { e.preventDefault(); drop.classList.add("over"); });
for (const type of ["dragleave", "drop"]) document.addEventListener(type, (e) => { e.preventDefault(); drop.classList.remove("over"); });
document.addEventListener("drop", (e) => upload(e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]));

fetch("/api/health").then((r) => r.json()).then((info) => {
  if (info.catalog === "FakeCatalog") {
    $("demoBtn").hidden = false;
    $("demoBtn").addEventListener("click", (e) => { e.currentTarget.blur(); start(fetch("/api/demo", { method: "POST" })); });
  }
}).catch(() => {});
