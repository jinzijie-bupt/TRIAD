/* TRIAD project page: the interval pile over a playing video, and a small lab for the level stack. */
(function () {
  "use strict";
  var $ = function (s) { return document.getElementById(s); };
  var C = { best: ["#1a73e8", "#1558b0"], list: ["#f29900", "#a35800"], hd: ["#0f9d8a", "#0b7366"], rl: ["#8a8f98", "#59606a"] };
  var STILL = matchMedia("(prefers-reduced-motion: reduce)").matches;
  var INK = "#1f2328", LINE = "#c9ced6", FONT = "system-ui,-apple-system,Segoe UI,Arial,sans-serif", SERIF = "Georgia,serif";

  /* Keep the reading indicator independent of the video timeline. */
  var nav = document.querySelector(".nav");
  var strip = nav.querySelector(".in");
  var links = Array.from(strip.querySelectorAll('a[href^="#"]'));
  var sections = links.map(function (link) { return $(link.hash.slice(1)); });
  var current, frame, lastWidth;
  function updateNav() {
    frame = 0;
    var viewport = document.documentElement.clientHeight;
    var range = document.documentElement.scrollHeight - viewport;
    var progress = range > 0 ? Math.min(1, Math.max(0, window.scrollY / range)) : 0;
    var line = nav.offsetHeight + Math.min(140, viewport * 0.18);
    var next = links[0];
    sections.forEach(function (section, i) {
      if (section.getBoundingClientRect().top <= line) next = links[i];
    });
    if (range > 0 && window.scrollY >= range - 1) {
      // Several anchors can share the last scroll position on tall screens.
      var target = links.findIndex(function (link) { return link.hash === location.hash; });
      next = target > 0 && sections[target].getBoundingClientRect().top >= nav.offsetHeight - 1
        ? links[target] : links[links.length - 1];
    }
    nav.style.setProperty("--progress", progress);
    if (current === next && lastWidth === strip.clientWidth) return;
    lastWidth = strip.clientWidth;
    if (current) current.removeAttribute("aria-current");
    current = next;
    current.setAttribute("aria-current", "location");
    if (strip.scrollWidth > strip.clientWidth) {
      var left = current.getBoundingClientRect().left - strip.getBoundingClientRect().left;
      strip.scrollBy({left: left + (current.offsetWidth - strip.clientWidth) / 2, behavior: STILL ? "instant" : "smooth"});
    }
  }
  function queueNav() {
    if (!frame) frame = requestAnimationFrame(updateNav);
  }
  window.addEventListener("scroll", queueNav, {passive: true});
  window.addEventListener("hashchange", queueNav);
  window.addEventListener("pageshow", queueNav);
  window.addEventListener("resize", queueNav);
  if (window.ResizeObserver) new ResizeObserver(queueNav).observe(document.body);
  queueNav();

  function fit(c) {
    var r = Math.min(window.devicePixelRatio || 1, 2), w = c.clientWidth, h = c.clientHeight;
    if (c.width !== Math.round(w * r) || c.height !== Math.round(h * r)) { c.width = Math.round(w * r); c.height = Math.round(h * r); }
    var g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, w, h); return { g: g, w: w, h: h };
  }
  function tint(hex, f) {
    var n = parseInt(hex.slice(1), 16), o = [n >> 16, (n >> 8) & 255, n & 255].map(function (v) { return Math.round(255 - f * (255 - v)); });
    return "rgb(" + o.join(",") + ")";
  }
  function press(box, attr, val) {
    [].forEach.call(box.querySelectorAll("button"), function (b) { b.setAttribute("aria-pressed", String(b.getAttribute(attr) === val)); });
  }

  /* ---------------------------------------------------------------- the stage */
  var EX = window.TRIAD_EXAMPLES || [], cur = 0, kind = "hd", model = "triad", grow = 1, t0 = 0, v = $("v"), cv = $("pile");

  function mapOf(e) { return model === "rl" ? e.maps.rl : e.maps[{ best: "recall", list: "set", hd: "hd" }[kind]]; }
  function layers(e) { return mapOf(e).top.slice().sort(function (a, b) { return (b[1] - b[0]) - (a[1] - a[0]); }); }
  function fmt(t) { return (Math.round(t * 10) / 10).toString(); }

  function say(e) {
    var r = e.read[model], s;
    if (kind === "best") s = "The best interval is <b>" + fmt(r.best[0]) + " to " + fmt(r.best[1]) + " s</b>, the one with the highest expected score under all likely answers.";
    else if (kind === "list") s = "The ranked list, each entry chosen to add the most new expected hits: <b>" + r.list.slice(0, 3).map(function (x) { return fmt(x[0]) + "–" + fmt(x[1]); }).join(", ") + " s</b>, and so on.";
    else s = "The score of a clip is the height of the pile above it. The best clip is at <b>" + r.top[0] + " to " + r.top[1] + " s</b>.";
    if (e.notes && e.notes[model + "_" + kind]) s += " " + e.notes[model + "_" + kind];
    $("say").innerHTML = s;
  }

  function draw() {
    var e = EX[cur], f = fit(cv), g = f.g, L = 46, R = 14, W = f.w - L - R, top = 16, base = f.h - 92, H = base - top;
    var x = function (t) { return L + W * t / e.dur; }, col = model === "rl" ? C.rl : C[kind], i, k;
    var m = mapOf(e), big = layers(e), cov = m.cover, peak = Math.max(.15, Math.max.apply(null, cov)), y = function (p) { return base - H * p / peak; };
    g.font = "13px " + FONT; g.textBaseline = "middle";
    g.strokeStyle = LINE; g.lineWidth = 1; g.fillStyle = "#59606a"; g.textAlign = "right";
    [0, peak / 2, peak].forEach(function (p) { g.beginPath(); g.moveTo(L, y(p)); g.lineTo(L + W, y(p)); g.globalAlpha = p ? .5 : 1; g.stroke(); g.globalAlpha = 1; g.fillText(p.toFixed(2), L - 7, y(p)); });
    /* layers, longest at the bottom, on a 0.5 s grid */
    var st = .5, n = Math.ceil(e.dur / st), b = new Float32Array(n), shown = grow * big.length;
    for (k = 0; k < big.length; k++) {
      var a = Math.max(0, Math.min(1, shown - k)); if (!a) break;
      var p = big[k][2] * a, s = Math.max(0, Math.round(big[k][0] / st)), en = Math.min(n, Math.round(big[k][1] / st));
      g.fillStyle = tint(col[0], .3 + .7 * k / Math.max(1, big.length - 1));
      for (i = s; i < en;) { var j = i; while (j < en && b[j] === b[i]) j++; var h0 = y(b[i]), h1 = y(b[i] + p); g.fillRect(x(i * st), h1, x(j * st) - x(i * st) + .3, h0 - h1); if (h0 - h1 > 3) { g.fillStyle = "#fff"; g.fillRect(x(i * st), h1, x(j * st) - x(i * st), .8); g.fillStyle = tint(col[0], .3 + .7 * k / Math.max(1, big.length - 1)); } i = j; }
      for (i = s; i < en; i++) b[i] += p;
    }
    /* outline: the full coverage, all intervals included */
    if (grow >= 1) {
      g.strokeStyle = col[1]; g.lineWidth = 1.8; g.beginPath();
      for (i = 0; i < cov.length; i++) { var xa = x(2 * i), xb = x(Math.min(e.dur, 2 * i + 2)), yy = y(cov[i]); i ? g.lineTo(xa, yy) : g.moveTo(xa, yy); g.lineTo(xb, yy); }
      g.stroke();
    }
    /* the answer */
    var r = e.read[model], ay = base + 12, c2 = C[kind];
    g.textAlign = "left"; g.fillStyle = INK;
    if (kind === "best") { g.fillStyle = c2[0]; g.fillRect(x(r.best[0]), ay, Math.max(3, x(r.best[1]) - x(r.best[0])), 20); }
    else if (kind === "list") r.list.slice(0, 5).forEach(function (q, z) { g.globalAlpha = 1 - .15 * z; g.fillStyle = c2[0]; g.fillRect(x(q[0]), ay + z * 9, Math.max(3, x(q[1]) - x(q[0])), 7); g.globalAlpha = 1; });
    else { var mx = Math.max.apply(null, cov); for (i = 0; i < cov.length; i++) { g.fillStyle = tint(c2[0], .06 + .94 * cov[i] / mx); g.fillRect(x(2 * i), ay, x(2) - x(0) + .3, 20); } }
    /* time axis and playhead */
    var step = e.dur > 100 ? 30 : e.dur > 50 ? 10 : 5; g.fillStyle = "#59606a"; g.textAlign = "center";
    for (i = 0; i <= e.dur + .01; i += step) g.fillText(i + " s", Math.min(x(i), f.w - 16), f.h - 12);
    var px = x(Math.min(v.currentTime || 0, e.dur));
    g.strokeStyle = INK; g.lineWidth = 1.5; g.beginPath(); g.moveTo(px, top - 8); g.lineTo(px, f.h - 24); g.stroke();
    g.fillStyle = INK; g.beginPath(); g.arc(px, top - 8, 4, 0, 7); g.fill();
    $("tc").textContent = (v.currentTime || 0).toFixed(1) + " s";
  }
  function loop(ts) {
    if (grow < 1) { if (!t0) t0 = ts; grow = Math.min(1, (ts - t0) / 900); }
    draw(); requestAnimationFrame(loop);
  }
  /* play the answer: start the clip a moment before it */
  function jump() { var e = EX[cur], r = e.read[model], s = kind === "best" ? r.best[0] : kind === "list" ? r.list[0][0] : r.top[0]; if (e.video) try { v.currentTime = Math.max(0, s - 1); } catch (x) {} }
  function restart() { grow = STILL ? 1 : 0; t0 = 0; say(EX[cur]); }
  function show(i) {
    cur = i; var e = EX[i]; $("q").textContent = "“" + e.query + "”"; $("credit").innerHTML = e.credit || "";
    v.poster = e.poster || ""; if (e.video && v.getAttribute("src") !== e.video) { v.src = e.video; if (!STILL) { var p = v.play(); if (p && p.catch) p.catch(function () {}); } else v.controls = true; }
    press($("ex"), "data-i", String(i)); restart();
  }
  if (EX.length) {
    if (EX.length > 1) EX.forEach(function (e, i) { var b = document.createElement("button"); b.type = "button"; b.setAttribute("data-i", i); b.textContent = e.name; b.onclick = function () { show(i); }; $("ex").appendChild(b); });
    $("seg").onclick = function (ev) { var b = ev.target.closest("button"); if (b) { kind = b.getAttribute("data-k"); press($("seg"), "data-k", kind); restart(); jump(); } };
    $("tog").onclick = function (ev) { var b = ev.target.closest("button"); if (b) { model = b.getAttribute("data-m"); press($("tog"), "data-m", model); restart(); } };
    cv.onclick = function (ev) { var r = cv.getBoundingClientRect(), t = (ev.clientX - r.left - 46) / (r.width - 60) * EX[cur].dur; v.currentTime = Math.max(0, Math.min(EX[cur].dur - .1, t)); };
    v.onclick = function () { v.paused ? v.play() : v.pause(); };
    v.addEventListener("loadedmetadata", jump);
    show(0); requestAnimationFrame(loop);
  } else $("stage").hidden = true;

  /* ---------------------------------------------------------------- the level stack lab */
  var h = [0, 0, 1, 1, 2, 3, 3, 1, 1, 0, 0, 0], rc = $("rate"), cc = $("cut");
  function stack() {
    var out = [], t, i;
    for (t = 1; t <= 3; t++) for (i = 0; i < h.length;) { if (h[i] >= t) { var s = i; while (i < h.length && h[i] >= t) i++; out.push([s, i, t]); } else i++; }
    return out;
  }
  function lab() {
    var f = fit(rc), g = f.g, n = h.length, w = f.w / n, B = f.h - 4, u = (B - 12) / 3, i;
    for (i = 0; i < n; i++) { g.fillStyle = "#dfe9e7"; g.fillRect(i * w + 2, B - 3, w - 4, 3); g.fillStyle = "#1f2328"; g.fillRect(i * w + 2, B - h[i] * u, w - 4, h[i] * u); }
    var s = stack(); f = fit(cc); g = f.g; w = f.w / n;
    g.fillStyle = "#dfe9e7"; g.fillRect(0, B - 3, f.w, 3); g.font = "700 14px " + SERIF; g.textAlign = "center"; g.textBaseline = "middle";
    s.forEach(function (q) { g.fillStyle = ["#9fd8d0", "#3fb3a3", "#0b7366"][q[2] - 1]; g.fillRect(q[0] * w + 2, B - q[2] * u + 2, (q[1] - q[0]) * w - 4, u - 4); g.fillStyle = q[2] === 3 ? "#fff" : "#1f2328"; g.fillText("1/" + s.length, (q[0] + q[1]) / 2 * w, B - (q[2] - .5) * u); });
    var mx = Math.max.apply(null, h);
    $("lab-s").textContent = s.length ? s.length + (s.length > 1 ? " intervals, each with probability 1/" + s.length : " interval with probability 1") + ". A clip rated " + mx + " is covered with probability " + (mx === s.length ? "1" : mx + "/" + s.length) + ", so the scores keep the shape of the ratings." : "Rate at least one clip.";
  }
  function set(ev) { var r = rc.getBoundingClientRect(), i = Math.floor((ev.clientX - r.left) / r.width * h.length); if (i >= 0 && i < h.length) { h[i] = Math.max(0, Math.min(3, Math.round((r.bottom - 4 - ev.clientY) / ((r.height - 16) / 3)))); lab(); } }
  rc.onpointerdown = function (ev) { rc.setPointerCapture(ev.pointerId); set(ev); rc.onpointermove = set; };
  rc.onpointerup = rc.onpointercancel = function () { rc.onpointermove = null; };
  [].forEach.call($("lab").querySelectorAll("[data-r]"), function (b) { b.onclick = function () { h = b.getAttribute("data-r").split(",").map(Number); lab(); }; });
  window.addEventListener("resize", lab); lab();

  $("copy").onclick = function () { navigator.clipboard.writeText($("bib").textContent).then(function () { $("copy").textContent = "Copied"; setTimeout(function () { $("copy").textContent = "Copy"; }, 1500); }); };
})();
