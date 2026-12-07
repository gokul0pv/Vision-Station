// Vision Result: the page over the station (results_app/app.py Bridge).
// state() is read several times a second; each part of the page is drawn
// again only when its own data changed, so its animation plays once per
// change -- a new result, a new board -- and never flickers.
"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const fmtMs = (ms) => ms == null ? "-" : ms < 1000 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(2) + " s";
const POLL_MS = 250;

let vs = null;               // the bridge
let S = null;                // the last state
const drawn = {};            // part -> what it was drawn from

function changed(part, data) {
  const key = JSON.stringify(data);
  if (drawn[part] === key) return false;
  drawn[part] = key;
  return true;
}

function call(name, arg = "") {
  return new Promise((ok) => {
    if (!vs) return ok({ ok: false });
    vs.command(name, String(arg), (r) => { try { ok(JSON.parse(r)); } catch (e) { ok({}); } });
  });
}

// ---------------------------------------------------------------- reading
function poll() {
  if (window.DEMO) { render(window.DEMO); return; }
  if (!vs) return;
  vs.state((txt) => {
    try { render(JSON.parse(txt)); } catch (e) { console.error(e); }
  });
}

function render(s) {
  S = s;
  $("clock").textContent = s.time || "";
  const on = !!s.app;
  $("welcome").classList.toggle("on", !on);
  $("app").style.visibility = on ? "visible" : "hidden";
  if (!on) { $("welcomeErr").textContent = s.error || ""; return; }
  if (changed("app", s.app)) {
    $("appName").textContent = s.app.name;
    $("appSub").textContent = "Result station · " + s.app.package;
    document.title = s.app.name + " - Vision Result";
  }
  if (changed("devices", s.devices)) drawDevices(s.devices);
  drawView(s.show, s);
  // a result's job state and board verdict appear with its picture, not before
  const fresh = !s.show || !s.show.image || s.show.image.key === shownKey;
  if (fresh && changed("flow", [s.jobs, s.board, s.barcode, s.show && s.show.pid])) drawFlow(s);
  if (changed("board", [s.board, s.barcode, s.running, s.continuous, s.last_board && s.last_board.code])) drawBoard(s);
  if (changed("alerts", s.jobs.filter((j) => j.problem || j.state === "error").map((j) => [j.pid, j.problem, j.error, j.source]))) drawAlerts(s.jobs);
  if (fresh && changed("verdict", [s.board && s.board.code, s.board && s.board.busy, s.board && s.board.taken, s.last_board, s.barcode.cycles, s.show && s.show.verdict, s.show && s.show.pid, s.running, shownKey])) drawVerdict(s);
  if (changed("recent", s.recent)) drawRecent(s.recent);
  drawCounts(s.counts);
  toasts(s.messages || []);
}

// ---------------------------------------------------------------- parts
function drawDevices(list) {
  $("devices").innerHTML = list.map((d, i) =>
    `<div class="dev ${d.state}" style="animation-delay:${i * 60}ms" title="${esc(d.text)}"><i></i>${esc(d.name)}<small>${esc(d.text)}</small></div>`).join("");
}

const DOT = { pass: "✓", fail: "✕", notset: "!", error: "!", busy: "", next: "", waiting: "" };
const SUB = { pass: "PASS", fail: "FAIL", notset: "NOT SET", error: "NO PICTURE", busy: "inspecting", next: "next", waiting: "" };

function drawFlow(s) {
  const nodes = [];
  const cyc = s.barcode.cycles;
  if (cyc) {
    const b = s.board;
    nodes.push(`<div class="node ${b ? "n-pass" : "n-next"}"><div class="dot">${b ? "✓" : ""}</div>
      <div class="lbl mono">${b ? esc(b.code) : "Barcode"}</div><div class="sub">${b ? "scanned" : "scan to start"}</div></div>`);
  }
  let before = cyc ? !!s.board : true;
  s.jobs.forEach((j, i) => {
    const done = ["pass", "fail"].includes(j.state);
    const cls = ["node", "job", "n-" + j.state, before && (done || ["busy", "next"].includes(j.state)) ? "done" : "",
      j.state === "fail" ? "failed" : "", s.show && s.show.pid === j.pid ? "shown" : ""].join(" ");
    const sub = j.state === "pass" || j.state === "fail" ? SUB[j.state] + (j.ms != null ? " · " + fmtMs(j.ms) : "") : SUB[j.state];
    nodes.push(`<div class="${cls}" data-pid="${esc(j.pid)}" title="${esc(j.problem || j.error || j.source)}">
      <div class="dot">${DOT[j.state] || i + 1}</div><div class="lbl">${esc(j.name)}</div><div class="sub">${esc(sub)}</div></div>`);
    before = before && done;
  });
  if (cyc) {
    const all = s.jobs.length && s.jobs.every((j) => ["pass", "fail"].includes(j.state)) && !s.board;
    nodes.push(`<div class="node ${before && s.board ? "done" : ""} n-waiting"><div class="dot" style="font-size:10px;color:#64748b">XML</div>
      <div class="lbl">Result</div><div class="sub">after all jobs</div></div>`);
  }
  $("flow").innerHTML = nodes.join("");
  $("flow").querySelectorAll(".node.job").forEach((n) => n.onclick = () => call("show", n.dataset.pid));
}

// A new result is shown all at once: its picture, its outlines, its checks
// and its verdict appear together when the picture has loaded. The checks
// and outlines used to arrive first, over the previous picture.
let picKey = "";            // the picture asked for
let shownKey = "";          // the picture on screen, with its result
function drawView(show, s) {
  const img = $("picture"), frame = $("frame");
  if (!show) { $("viewTitle").textContent = "-"; return; }
  const job = s.jobs.find((j) => j.pid === show.pid) || {};
  const busy = job.state === "busy" || (s.running && !s.barcode.cycles);
  const im = show.image;
  const ready = !im || shownKey === im.key;
  $("scanline").classList.toggle("on", !!busy || !ready);
  if (ready && changed("viewhead", [show.name, show.verdict, show.ms, job.state, s.board && s.board.code, s.jobs.length, busy])) {
    const idx = s.jobs.findIndex((j) => j.pid === show.pid) + 1;
    const v = show.verdict ? `<span class="v-${show.verdict === "PASS" ? "pass" : "fail"}">${show.verdict === "PASS" ? "PASS" : "FAIL"}</span>` : "";
    $("viewTitle").innerHTML = `<b>${esc(show.name)}</b> · job ${idx} of ${s.jobs.length} ${v ? "· " + v : ""}`;
    $("viewSub").textContent = job.state === "notset" ? "location not set" :
      busy ? "inspecting…" : show.ms != null ? fmtMs(show.ms) : "waiting for its picture";
  }
  $("empty").style.display = im ? "none" : "block";
  frame.style.display = im ? "block" : "none";
  if (!im) { $("checks").innerHTML = ""; drawn.checks = ""; drawn.overlay = ""; return; }
  if (im.key !== picKey) {
    picKey = im.key;
    const want = im.key, pid = show.pid, live = im.live;
    const put = (url) => {
      if (want !== picKey) return;                // a newer result is on its way
      if (!url) { shownKey = want; return; }
      const reveal = () => {
        if (want !== picKey) return;
        img.onload = null;
        shownKey = want;
        detailKey = "";
        img.style.opacity = live ? 1 : .55;
        img.classList.remove("fresh"); void img.offsetWidth; img.classList.add("fresh");
        $("backdrop").style.backgroundImage = `url("${url}")`;
        resetZoom();
        if (S) render(S);                         // its outlines, checks and verdict now
      };
      img.onload = reveal;
      img.src = url;
      if (img.complete && img.naturalWidth) reveal();
    };
    if (window.DEMO) put(im.url); else vs.picture(pid, put);
  }
  fit();
  if (!ready) return;
  if (changed("overlay", [im.key, show.tools])) drawOverlay(show, im);
  if (changed("checks", [show.pid, im.key, show.tools && show.tools.map((t) => [t.id, t.status, t.text])])) drawChecks(show.tools || []);
}

function fit() {
  const st = $("stage"), fr = $("frame");
  const im = S && S.show && S.show.image;
  if (!im) return;
  const k = Math.min(st.clientWidth / im.w, st.clientHeight / im.h);
  fr.style.width = Math.floor(im.w * k) + "px";
  fr.style.height = Math.floor(im.h * k) + "px";
  applyZoom();
}
addEventListener("resize", fit);
new ResizeObserver(fit).observe(document.getElementById("stage"));

// ---------------------------------------------------------------- zoom
// Wheel: zoom at the pointer. Drag: move. Double-click: the whole picture.
// Zoomed in, the picture is fetched again at the camera's resolution.
const Z = { k: 1, x: 0, y: 0 };
const ZMAX = 16;
let detailKey = "";
function applyZoom() {
  const fr = $("frame");
  // the frame is centred in the stage; zoom moves it about that place
  fr.style.transform = Z.k === 1 ? "" : `translate(${Z.x}px, ${Z.y}px) scale(${Z.k})`;
  $("stage").classList.toggle("zoomed", Z.k > 1);
  $("zoomInfo").textContent = Z.k > 1 ? Math.round(Z.k * 100) + " %" : "";
}
function resetZoom() { Z.k = 1; Z.x = 0; Z.y = 0; applyZoom(); }
function clampPan() {
  const fr = $("frame"), st = $("stage");
  const w = fr.offsetWidth * Z.k, h = fr.offsetHeight * Z.k;
  // keep some of the picture in view
  const mx = Math.max(0, (w - st.clientWidth) / 2 + st.clientWidth * .4);
  const my = Math.max(0, (h - st.clientHeight) / 2 + st.clientHeight * .4);
  const cx = (fr.offsetWidth * (Z.k - 1)) / 2, cy = (fr.offsetHeight * (Z.k - 1)) / 2;
  Z.x = Math.min(mx - cx, Math.max(-mx - cx, Z.x));
  Z.y = Math.min(my - cy, Math.max(-my - cy, Z.y));
}
function zoomAt(clientX, clientY, k) {
  const fr = $("frame");
  const r = fr.getBoundingClientRect();
  // the picture point under the pointer stays under it
  const px = (clientX - r.left) / Z.k, py = (clientY - r.top) / Z.k;
  const nk = Math.min(ZMAX, Math.max(1, k));
  Z.x += px * (Z.k - nk);
  Z.y += py * (Z.k - nk);
  Z.k = nk;
  if (Z.k === 1) { Z.x = 0; Z.y = 0; } else clampPan();
  applyZoom();
  if (Z.k > 1.5) wantDetail();
}
function wantDetail() {
  const show = S && S.show;
  if (!show || !show.image || window.DEMO || !vs) return;
  const key = show.image.key;
  if (detailKey === key || shownKey !== key) return;
  detailKey = key;
  vs.detail(show.pid, (url) => {
    if (url && detailKey === key && shownKey === key) $("picture").src = url;
  });
}
(function () {
  const st = $("stage");
  st.addEventListener("wheel", (e) => {
    if (!S || !S.show || !S.show.image) return;
    e.preventDefault();
    zoomAt(e.clientX, e.clientY, Z.k * Math.exp(-e.deltaY * 0.0015));
  }, { passive: false });
  let drag = null;
  st.addEventListener("pointerdown", (e) => {
    if (Z.k === 1 || e.button !== 0) return;
    drag = { x: e.clientX, y: e.clientY, zx: Z.x, zy: Z.y };
    st.setPointerCapture(e.pointerId);
    st.classList.add("dragging");
  });
  st.addEventListener("pointermove", (e) => {
    if (!drag) return;
    Z.x = drag.zx + e.clientX - drag.x;
    Z.y = drag.zy + e.clientY - drag.y;
    clampPan(); applyZoom();
  });
  const end = () => { drag = null; st.classList.remove("dragging"); };
  st.addEventListener("pointerup", end);
  st.addEventListener("pointercancel", end);
  st.addEventListener("dblclick", (e) => {
    if (Z.k > 1) resetZoom(); else zoomAt(e.clientX, e.clientY, 4);
  });
  $("zoomIn").onclick = () => { const r = $("frame").getBoundingClientRect(); zoomAt(r.left + r.width / 2, r.top + r.height / 2, Z.k * 1.6); };
  $("zoomOut").onclick = () => { const r = $("frame").getBoundingClientRect(); zoomAt(r.left + r.width / 2, r.top + r.height / 2, Z.k / 1.6); };
  $("zoomFit").onclick = resetZoom;
})();

function drawOverlay(show, im) {
  const svg = $("overlay");
  svg.setAttribute("viewBox", `0 0 ${im.w} ${im.h}`);
  let k = 0;
  svg.innerHTML = (show.tools || []).flatMap((t) => t.shapes.map((sh) => {
    const pts = sh.pts.map((p) => p.join(",")).join(" ");
    const st = sh.status === "pass" ? "" : sh.status;
    const tag = sh.closed ? "polygon" : "polyline";
    return `<${tag} class="s ${st} ${sh.closed ? "" : "open"}" points="${pts}" style="animation-delay:${(k++) * 45}ms"><title>${esc(t.id)} ${esc(t.text)}</title></${tag}>`;
  })).join("");
}

function drawChecks(tools) {
  // only the NG checks: the operator looks for those, and the picture gets
  // the room the good ones took
  const list = tools.filter((t) => t.status !== "pass");
  if (!list.length) {
    $("checks").innerHTML = tools.length
      ? `<div class="chk allok"><i></i><b>All ${tools.length} checks passed</b></div>` : "";
    return;
  }
  $("checks").innerHTML = list.map((t, i) =>
    `<div class="chk ${t.status}" style="animation-delay:${Math.min(i, 20) * 30}ms" title="${esc(t.message)}"><i></i><b>${esc(t.id)}</b><span>${esc(t.text)}${t.ai != null ? " · AI " + t.ai.toFixed(2) : ""}</span></div>`).join("");
}

function drawBoard(s) {
  const b = s.board, code = $("boardCode");
  const card = $("boardCard");
  card.style.display = s.barcode.on ? "" : "none";
  const text = b ? b.code : s.last_board ? s.last_board.code : "Scan a barcode";
  if (code.textContent !== text) { code.textContent = text; code.classList.remove("fresh"); void code.offsetWidth; code.classList.add("fresh"); }
  code.style.color = b ? "" : "var(--faint)";
  const btns = [];
  if (s.barcode.cycles) {
    btns.push(`<button class="btn primary" data-c="capture" ${!b || b.busy ? "disabled" : ""}>Capture</button>`);
    btns.push(`<button class="btn" data-c="undo" ${!b || !b.can_undo ? "disabled" : ""}>Undo last job</button>`);
    btns.push(`<button class="btn" data-c="cancel" ${!b || b.busy ? "disabled" : ""}>Cancel board</button>`);
  }
  $("boardBtns").innerHTML = btns.join("");
  // no barcodes: Run and Continuous in the board card's place
  if (!s.barcode.on) {
    card.style.display = "";
    code.textContent = s.running ? "Inspecting…" : "Ready";
    $("scanForm").style.display = "none";
    $("boardBtns").innerHTML = `<button class="btn primary" data-c="capture" ${s.running ? "disabled" : ""}>Run once</button>
      <button class="btn ${s.continuous ? "on" : ""}" data-c="continuous">${s.continuous ? "Stop" : "Run continuously"}</button>`;
  } else $("scanForm").style.display = "";
  $("boardBtns").querySelectorAll("[data-c]").forEach((x) => x.onclick = async () => {
    if (x.dataset.c === "cancel" && !confirm("Cancel board " + (S.board && S.board.code) + "? No XML is written for it.")) return;
    await call(x.dataset.c); poll();
  });
}

function drawAlerts(jobs) {
  const bad = jobs.filter((j) => j.problem || j.state === "error");
  $("alerts").innerHTML = bad.map((j, i) => {
    const notset = !!j.problem;
    let msg = esc(notset ? j.problem.replace(/^the exact job location is not set:?\s*/i, "") : j.error);
    // the path in type, the sentence in words
    msg = msg.replace(/^(folder |)(.+?) is not on this PC - change the source and run again$/,
      (_m, kind, path) => `${kind ? "Folder" : "File"} <span class="path">${path}</span> is not on this PC. Change the source and run again.`)
      .replace(/^this job has no image source - change the source and run again$/, "This job has no image source on this PC. Change the source and run again.");
    return `<div class="alert" style="animation-delay:${i * 80}ms"><b>${esc(j.name)} — ${notset ? "the exact job location is not set" : "no picture"}</b>
      <span>${msg}</span>
      <div class="btns"><button class="btn warnb" data-f="${esc(j.pid)}">Change source…</button>
      <button class="btn" data-cam="${esc(j.pid)}">Use camera 0</button></div></div>`;
  }).join("");
  $("alerts").querySelectorAll("[data-f]").forEach((x) => x.onclick = async () => { await call("source_folder", x.dataset.f); poll(); });
  $("alerts").querySelectorAll("[data-cam]").forEach((x) => x.onclick = async () => { await call("source_camera", x.dataset.cam + "|0"); poll(); });
}

function drawVerdict(s) {
  const card = $("verdictCard"), word = $("verdictWord");
  let cls = "", w = "-", cap = "Last board", sub = "";
  if (s.barcode.cycles) {
    if (s.board) { cls = "busy"; w = s.board.taken + " / " + s.board.total; cap = "Board " + s.board.code; sub = "pictures taken"; }
    else if (s.last_board) {
      const p = s.last_board.verdict === "PASS";
      cls = p ? "pass" : "fail"; w = p ? "PASS" : "FAIL"; cap = "Last board · " + s.last_board.code;
      sub = s.last_board.passed + " of " + s.last_board.total + " jobs passed";
    } else { w = "Ready"; sub = "Scan the first board"; }
  } else if (s.show && s.show.verdict && (!s.show.image || s.show.image.key === shownKey)) {
    const p = s.show.verdict === "PASS";
    cls = p ? "pass" : "fail"; w = p ? "PASS" : "FAIL"; cap = "Last result · " + s.show.name;
  } else { w = s.running ? "…" : "Ready"; cap = "Result"; }
  card.className = "verdict glass " + cls;
  $("verdictCap").textContent = cap;
  $("verdictSub").textContent = sub;
  if (word.textContent !== w) { word.textContent = w; word.classList.remove("fresh"); void word.offsetWidth; word.classList.add("fresh"); }
}

function drawRecent(list) {
  $("recent").innerHTML = list.length ? list.map((r, i) =>
    `<div class="row" style="animation-delay:${i * 40}ms"><span class="t mono">${esc(r.time)}</span><span class="c mono">${esc(r.code)}</span><span class="pill ${esc(r.verdict)}">${esc(r.verdict)}</span></div>`).join("")
    : `<div class="row" style="color:var(--faint)">Nothing inspected yet</div>`;
}

function setNum(id, text) {
  const el = $(id);
  if (el.textContent === text) return;
  el.textContent = text;
  el.classList.remove("bump"); void el.offsetWidth; el.classList.add("bump");
}
function drawCounts(c) {
  setNum("kTotal", c.total.toLocaleString());
  setNum("kOk", c.ok.toLocaleString());
  setNum("kNg", c.ng.toLocaleString());
  setNum("kYield", c.yield == null ? "-" : c.yield.toFixed(1) + " %");
  setNum("kCycle", fmtMs(c.cycle_ms));
}

let lastToast = 0;
const ROUTINE = [/^Board \S+: \d+ of \d+ taken/, /^Board \S+: \d+ jobs?, one picture each/,
  /^Barcode \S+ accepted/, /^Scanner on /];
function toasts(msgs) {
  for (const m of msgs) {
    if (m.seq <= lastToast) continue;
    lastToast = m.seq;
    // what the flow strip and the board card already show is not said twice
    if (ROUTINE.some((r) => r.test(m.text))) continue;
    const t = document.createElement("div");
    t.className = "toast"; t.textContent = m.text;
    $("toasts").appendChild(t);
    setTimeout(() => t.classList.add("out"), 6000);
    setTimeout(() => t.remove(), 6500);
    while ($("toasts").children.length > 4) $("toasts").firstChild.remove();
  }
}

// ---------------------------------------------------------------- the barcode
// A USB scanner types its code and Enter: wherever the focus is, the keys
// build the code -- unless a text box has the focus (it keeps its typing).
let keys = "", keyTime = 0;
document.addEventListener("keydown", (e) => {
  if (e.key === "F11") { e.preventDefault(); call("fullscreen"); return; }
  if (e.target && e.target.tagName === "INPUT") return;
  if (e.ctrlKey || e.altKey || e.metaKey) return;
  const now = performance.now();
  if (now - keyTime > 1500) keys = "";
  keyTime = now;
  if (e.key === "Enter") { if (keys.trim()) scan(keys.trim()); keys = ""; return; }
  if (e.key.length === 1) keys += e.key;
});
$("scanForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const v = $("scanInput").value.trim();
  if (v) scan(v);
  $("scanInput").value = "";
});
async function scan(code) {
  const r = await call("scan", code);
  if (!r.ok) {
    const f = $("scanForm");
    f.classList.remove("refused"); void f.offsetWidth; f.classList.add("refused");
  }
  poll();
}

$("btnSettings").onclick = () => call("settings", "general");
$("btnOpen").onclick = () => call("open");
$("btnFull").onclick = () => call("fullscreen");
$("welcomeOpen").onclick = () => call("open");

// ---------------------------------------------------------------- start
if (window.qt && qt.webChannelTransport) {
  new QWebChannel(qt.webChannelTransport, (ch) => { vs = ch.objects.vs; poll(); setInterval(poll, POLL_MS); });
} else {
  poll();
}
