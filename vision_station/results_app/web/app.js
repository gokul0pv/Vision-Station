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

// the bundled Inter (assets/fonts), loaded once from the file URLs the
// bridge gives: the page cannot name the application's folder itself
let fontsLoaded = false;
function loadFonts(files) {
  if (fontsLoaded || !window.FontFace) return;
  fontsLoaded = true;
  for (const [weight, url] of Object.entries(files)) {
    const face = new FontFace("Inter", "url(" + JSON.stringify(url) + ")", { weight: weight });
    face.load().then((f) => document.fonts.add(f)).catch(() => {});
  }
}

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
  if (S && S.app && (!s.app || S.app.session !== s.app.session)) {
    clearPicture();
    for (const k of Object.keys(drawn)) delete drawn[k];
    lastToast = 0;
  }
  S = s;
  // Settings > General > Appearance: light or dark, as the station's
  const th = s.theme === "dark" ? "dark" : "light";
  if (document.documentElement.dataset.theme !== th) document.documentElement.dataset.theme = th;
  // the station's design (ui/design.py web_tokens): every colour, corner
  // and typeface of this page; changed with Settings > Appearance
  if (s.tokens && changed("tokens", s.tokens)) {
    const root = document.documentElement.style;
    for (const [k, v] of Object.entries(s.tokens)) root.setProperty(k, v);
  }
  if (s.fonts) loadFonts(s.fonts);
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
  if (fresh && changed("flow", [s.jobs, s.board, s.barcode, s.show && s.show.pid, s.xml])) drawFlow(s);
  if (changed("board", [s.board, s.barcode, s.running, s.continuous, s.last_board && s.last_board.code, s.loop])) drawBoard(s);
  if (changed("alerts", s.jobs.filter((j) => j.problem || j.state === "error").map((j) => [j.pid, j.problem, j.error, j.source]))) drawAlerts(s.jobs);
  if (fresh && changed("verdict", [s.board && s.board.code, s.board && s.board.busy, s.board && s.board.taken, s.last_board, s.barcode.cycles, s.show && s.show.verdict, s.show && s.show.pid, s.running, shownKey])) drawVerdict(s);
  if (changed("recent", s.recent)) drawRecent(s.recent);
  drawCounts(s.counts);
  toasts(s.messages || []);
}

// ---------------------------------------------------------------- parts
function drawDevices(list) {
  $("devices").innerHTML = list.map((d, i) =>
    `<div class="dev ${d.state}" title="${esc(d.text)}"><i></i>${esc(d.name)}<small>${esc(d.text)}</small></div>`).join("");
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
    // the board's XML: green once written, red when it could not be, grey when off
    const x = s.xml || { state: "off" };
    const xs = { written: ["n-pass done", "✓", "XML written"], failed: ["n-fail done failed", "!", "XML not written"],
                 off: ["n-off", "XML", "XML off"], waiting: ["n-waiting " + (before && s.board ? "done" : ""), "XML", "after all jobs"] }[x.state] || ["n-waiting", "XML", ""];
    nodes.push(`<div class="node xml ${xs[0]}" title="${esc(x.error || x.file || "")}"><div class="dot">${xs[1]}</div>
      <div class="lbl">Result</div><div class="sub">${xs[2]}</div></div>`);
  }
  $("flow").innerHTML = nodes.join("");
  $("flow").querySelectorAll(".node.job").forEach((n) => n.onclick = () => call("show", n.dataset.pid));
}

// A new result is shown all at once: its picture, its outlines, its checks
// and its verdict appear together when the picture has loaded. The checks
// and outlines used to arrive first, over the previous picture.
let shownKey = "";
let displayedImage = null;
let pending = null;

function clearPicture() {
  pending = displayedImage = null;
  shownKey = detailKey = "";
  resetZoom();
  $("frame").style.display = "none";
  $("picture").removeAttribute("src");
  $("overlay").replaceChildren();
  $("empty").style.display = "block";
  $("checks").replaceChildren();
  $("viewTitle").textContent = "-";
  $("viewSub").textContent = "";
  $("scanline").classList.remove("on");
  drawn.viewhead = drawn.checks = drawn.overlay = "";
}

// Keep the current pixels, size and overlays together until the replacement
// can be painted. This also applies to the large JPEG fetched on zoom.
async function decoded(url) {
  const next = new Image();
  next.id = "picture";
  next.alt = "";
  next.src = url;
  await next.decode();
  return next;
}

function requestPicture(show) {
  const im = show.image;
  const request = pending = { key: im.key, tries: 0 };
  const retry = () => {
    if (pending !== request) return;
    if (++request.tries === 8) {
      $("viewSub").textContent = displayedImage
        ? "Picture delayed ? showing previous result" : "Waiting for picture?";
    }
    setTimeout(ask, request.tries < 8 ? 60 : 750);
  };
  const put = async (url) => {
    if (pending !== request) return;
    if (!url) return retry();
    let next;
    try { next = await decoded(url); } catch { return retry(); }
    if (pending !== request) return;
    pending = null;
    next.style.opacity = im.live ? 1 : .55;
    $("picture").replaceWith(next);
    displayedImage = im;
    shownKey = im.key;
    resetZoom();
    drawn.viewhead = "";
    render(S);
  };
  function ask() {
    if (pending !== request) return;
    if (window.DEMO) put(im.url); else vs.picture(show.pid, im.key, put);
  }
  ask();
}

function drawView(show, s) {
  const im = show && show.image;
  if (!im && (displayedImage || pending || !show)) clearPicture();
  if (!show) return;
  const job = s.jobs.find((j) => j.pid === show.pid) || {};
  const busy = job.state === "busy" || (s.running && !s.barcode.cycles);
  const ready = !im || shownKey === im.key;
  $("scanline").classList.toggle("on", !!busy || !ready);
  if (!ready) {
    if (!pending || pending.key !== im.key) requestPicture(show);
    return;
  }
  if (pending) { pending = null; drawn.viewhead = ""; }
  if (changed("viewhead", [show.pid, show.name, show.verdict, show.ms, job.state, s.board && s.board.code, s.jobs.length, busy])) {
    const idx = s.jobs.findIndex((j) => j.pid === show.pid) + 1;
    const v = show.verdict ? `<span class="v-${show.verdict === "PASS" ? "pass" : "fail"}">${show.verdict === "PASS" ? "PASS" : "FAIL"}</span>` : "";
    $("viewTitle").innerHTML = `<b>${esc(show.name)}</b> · job ${idx} of ${s.jobs.length} ${v ? "· " + v : ""}`;
    $("viewSub").textContent = job.state === "notset" ? "location not set" :
      busy ? "inspecting…" : show.ms != null ? fmtMs(show.ms) : "waiting for its picture";
  }
  $("empty").style.display = im ? "none" : "block";
  $("frame").style.display = im ? "block" : "none";
  if (!im) return;
  fit();
  if (changed("overlay", [im.key, show.tools])) drawOverlay(show, im);
  if (changed("checks", [show.pid, im.key, show.tools && show.tools.map((t) => [t.id, t.status, t.text])])) drawChecks(show.tools || []);
}

function fit() {
  const st = $("stage"), fr = $("frame");
  const im = displayedImage;
  if (!im) return;
  const k = Math.min(st.clientWidth / im.w, st.clientHeight / im.h);
  const w = Math.floor(im.w * k) + "px", h = Math.floor(im.h * k) + "px";
  // every poll asks: the page is laid out again only when the size changed
  if (fr.style.width === w && fr.style.height === h) return;
  fr.style.width = w;
  fr.style.height = h;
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
function resetZoom() { detailKey = ""; Z.k = 1; Z.x = 0; Z.y = 0; applyZoom(); }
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
  if (Z.k > 1.5) wantDetail(); else detailKey = "";
}
function wantDetail() {
  const show = S && S.show;
  if (!show || !show.image || window.DEMO || !vs) return;
  const key = show.image.key;
  if (detailKey === key || shownKey !== key) return;
  detailKey = key;
  // made on a thread of the station's own and loaded as a file: '' while it
  // is being made, so asked again (encoded and sent inline it froze the
  // window for most of a second)
  let tries = 0;
  const current = () => detailKey === key && shownKey === key && !pending && Z.k > 1.5;
  const ask = () => {
    if (!current()) return;
    vs.detail(show.pid, key, async (url) => {
      if (!current()) return;
      if (url) {
        try {
          const next = await decoded(url);
          if (current()) {
            next.style.opacity = $("picture").style.opacity;
            $("picture").replaceWith(next);
          }
          return;
        } catch { /* keep the preview if the detail file vanished */ }
      }
      if (++tries < 80) setTimeout(ask, 150);
      else detailKey = "";
    });
  };
  ask();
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
    return `<${tag} class="s ${st} ${sh.closed ? "" : "open"}" points="${pts}"><title>${esc(t.id)} ${esc(t.text)}</title></${tag}>`;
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
    `<div class="chk ${t.status}" title="${esc(t.message)}"><i></i><b>${esc(t.id)}</b><span>${esc(t.text)}${t.ai != null ? " · AI " + t.ai.toFixed(2) : ""}</span></div>`).join("");
}

function drawBoard(s) {
  const b = s.board, code = $("boardCode");
  const card = $("boardCard");
  card.style.display = s.barcode.on ? "" : "none";
  const text = !s.barcode.on ? (s.running ? "Inspecting?" : "Ready")
    : b ? b.code : s.last_board ? s.last_board.code : "Scan a barcode";
  if (code.textContent !== text) { code.textContent = text;
    if (s.barcode.on) { code.classList.remove("fresh"); void code.offsetWidth; code.classList.add("fresh"); } }
  code.style.color = b ? "" : "var(--faint)";
  drawLoop(s.loop, s.barcode.on);
  const btns = [];
  // Read the code: When Scan is pressed -- nothing is read until then
  if (s.loop && s.loop.button)
    btns.push(`<button class="btn primary scanbtn" data-c="scan_now" ${s.loop.can_scan ? "" : "disabled"} title="Read the board's code now (F6)">${s.loop.stage === "scanning" ? "Scanning…" : "Scan"}</button>`);
  if (s.loop && s.loop.can_read_again)
    btns.push(`<button class="btn primary" data-c="rescan" title="Take the code under the scanner once more - the same board inspected again">Read again</button>`);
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
    $("boardBtns").innerHTML = `<button class="btn primary" data-c="capture" ${s.running ? "disabled" : ""}>Run once</button>
      <button class="btn ${s.continuous ? "on" : ""}" data-c="continuous">${s.continuous ? "Stop" : "Run continuously"}</button>`;
  }
  $("boardBtns").querySelectorAll("[data-c]").forEach((x) => x.onclick = async () => {
    if (x.dataset.c === "cancel" && !confirm("Cancel board " + (S.board && S.board.code) + "? No XML is written for it.")) return;
    await call(x.dataset.c); poll();
  });
}

// The loop every board goes round, the step it is at, and what it waits for
// (QuickBuild.scan_loop) -- the same words as Vision Station's barcode bar.
const STEPS = ["Read code", "Take jobs", "Result", "Next board"];
function drawLoop(loop, on) {
  const el = $("loop");
  if (!on || !loop || loop.stage === "off") { el.style.display = "none"; return; }
  el.style.display = "";
  const esc = (t) => String(t || "").replace(/&/g, "&amp;").replace(/</g, "&lt;");
  el.className = "loop st-" + loop.stage;
  el.innerHTML = `<div class="steps">${STEPS.map((n, i) =>
      `<span class="${i === loop.step ? "on" : i < loop.step ? "past" : ""}">${n}</span>`).join("")}</div>
    <div class="say">${esc(loop.text)}</div>`;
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
  if (word.textContent !== w) {
    word.textContent = w;
    // stamped only when the verdict itself appears, not for "1 / 3" -> "2 / 3"
    if (w === "PASS" || w === "FAIL") { word.classList.remove("fresh"); void word.offsetWidth; word.classList.add("fresh"); }
  }
}

function drawRecent(list) {
  $("recent").innerHTML = list.length ? list.map((r, i) =>
    `<div class="row"><span class="t mono">${esc(r.time)}</span><span class="c mono">${esc(r.code)}</span><span class="pill ${esc(r.verdict)}">${esc(r.verdict)}</span></div>`).join("")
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
// The station's messages in the status line at the bottom -- the newest
// one, with its time -- never over the picture.
function toasts(msgs) {
  for (const m of msgs) {
    if (m.seq <= lastToast) continue;
    lastToast = m.seq;
    // what the flow strip and the board card already show is not said twice
    if (ROUTINE.some((r) => r.test(m.text))) continue;
    const el = $("msg");
    const bad = /not |wrong|error|failed|reject|no code|stopped|cannot|could not/i.test(m.text);
    el.className = "msg " + (bad ? "bad" : /accept|written|pass/i.test(m.text) ? "good" : "");
    $("msgText").textContent = m.text;
    $("msgText").title = m.text;
    $("msgTime").textContent = new Date().toLocaleTimeString([], { hour12: false });
    el.classList.remove("fresh"); void el.offsetWidth; el.classList.add("fresh");
  }
}

// ---------------------------------------------------------------- the barcode
// The scanner is read on its COM port by the station (Manual or Auto in
// Settings > Barcode); keys typed here are not taken as a code.
document.addEventListener("keydown", (e) => {
  if (e.key === "F11") { e.preventDefault(); call("fullscreen"); }
  else if (e.key === "F6") { e.preventDefault(); call("scan_now").then(poll); }
  else if (e.key === "Escape") closeHistory();
});

// ---------------------------------------------------------------- history
// As Vision Station's History page: yield per job, the checks rejecting
// parts most, and every inspection with its barcode and saved picture.
let H = null;
function openHistory() {
  $("history").classList.add("on");
  $("history").setAttribute("aria-hidden", "false");
  loadHistory();
}
function closeHistory() {
  $("history").classList.remove("on");
  $("history").setAttribute("aria-hidden", "true");
}
function loadHistory() {
  if (window.DEMO_HISTORY) { H = window.DEMO_HISTORY; drawHistory(); return; }
  if (!vs) return;
  vs.history($("hPeriod").value, (txt) => { try { H = JSON.parse(txt); drawHistory(); } catch (e) { console.error(e); } });
}
const pct = (v) => v == null ? "-" : v.toFixed(1) + " %";
function drawHistory() {
  if (!H) return;
  $("hKpis").innerHTML = [["Inspected", H.total ?? 0, ""], ["Accepted", H.passed ?? 0, "ok"],
    ["Rejected", H.failed ?? 0, "ng"], ["Yield", pct(H.yield), ""]].map(([c, v, k]) =>
    `<div class="h-kpi"><div class="cap">${c}</div><div class="v ${k}">${esc(v)}</div></div>`).join("");
  $("hJobs").innerHTML = `<tr><th>Job</th><th>Inspected</th><th>Accepted</th><th>Yield</th><th>Avg cycle</th></tr>` +
    (H.jobs.length ? H.jobs.map((j) => `<tr><td>${esc(j.name)}</td><td>${j.total}</td><td>${j.passed}</td><td>${pct(j.yield)}</td><td>${fmtMs(j.avg_ms)}</td></tr>`).join("")
      : `<tr><td colspan="5" class="none">Nothing inspected in this period</td></tr>`);
  $("hPareto").innerHTML = `<tr><th>Job</th><th>Check</th><th>Rejected parts</th></tr>` +
    (H.pareto.length ? H.pareto.map((r) => `<tr><td>${esc(r.job)}</td><td>${esc(r.check)}</td><td><span class="bar-n"><i style="width:${Math.min(100, r.pct)}%"></i></span>${r.count}</td></tr>`).join("")
      : `<tr><td colspan="3" class="none">No rejected parts in this period</td></tr>`);
  drawRuns();
}
function drawRuns() {
  const q = $("hFind").value.trim().toUpperCase();
  const rows = H.runs.filter((r) => !q || (r.barcode || "").toUpperCase().includes(q));
  $("hRuns").innerHTML = `<tr><th>Time</th><th>Barcode</th><th>Job</th><th>Result</th><th>Cycle</th><th>Picture</th></tr>` +
    (rows.length ? rows.map((r) => `<tr><td class="mono">${esc(r.time)}</td><td class="mono">${esc(r.barcode || "-")}</td><td>${esc(r.job)}</td>
      <td><span class="pill ${esc(r.verdict)}">${r.verdict === "PASS" ? "PASS" : esc(r.verdict || "-")}</span></td><td>${fmtMs(r.ms)}</td>
      <td>${r.picture ? `<button class="link" data-pic="${esc(r.picture)}">Open</button>` : "-"}</td></tr>`).join("")
      : `<tr><td colspan="6" class="none">${q ? "No barcode matches " + esc(q) : "Nothing inspected in this period"}</td></tr>`);
  $("hRuns").querySelectorAll("[data-pic]").forEach((b) => b.onclick = () => call("open_picture", b.dataset.pic));
}
$("btnHistory").onclick = openHistory;
$("hClose").onclick = closeHistory;
$("history").addEventListener("click", (e) => { if (e.target === $("history")) closeHistory(); });
$("hPeriod").onchange = loadHistory;
$("hFind").oninput = () => H && drawRuns();
$("hExport").onclick = () => call("history_export", $("hPeriod").value);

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
