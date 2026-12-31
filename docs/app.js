"use strict";
/* Shared helpers, hero, pipeline player, links, contributors. Step figures are in steps.js. */
const $ = s => document.querySelector(s);
const C = { ink: "#111416", soft: "#4a5559", line: "#b9c2c2", ground: "#ebeeec", yellow: "#f3e11a", cyan: "#00809a", pink: "#b00c32",
  alpha: "#9c8300", eegnet: "#00809a", ubm_lr: "#a80a2e", bands_lr: "#7f898d", clench: "#7f898d", own: "#9c8300" };
const LOOK = { sheet: "#dfe3e1", yellow: "#f6ff00", green: "#00ff55", textGlitch: 200, borderGlitch: 1, ...window.CONTENT.look };
{ const root = document.documentElement.style; root.setProperty("--white", LOOK.sheet); root.setProperty("--g1", LOOK.yellow); root.setProperty("--g2", LOOK.green); }
const NAMES = { alpha: "Alpha rule", eegnet: "EEGNet", ubm_lr: "Universal Brain", bands_lr: "Band powers", clench: "Clench only", own: "Alpha rule" };
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = (x, a, b) => { x = clamp((x - a) / (b - a)); return x * x * (3 - 2 * x); };
const ease = (now, goal, dt, tau) => now + (goal - now) * (1 - Math.exp(-dt / tau));

/* ---------- motion: one loop, only for what is on screen ---------- */
let still = matchMedia("(prefers-reduced-motion:reduce)").matches;
const actors = new Map();
const seen = new IntersectionObserver(list => list.forEach(e => {
  const a = actors.get(e.target); a.on = e.isIntersecting; a.dirty = true;
}), { rootMargin: "80px" });
/* draw(t, dt) runs each frame while visible. busy() keeps it running for something the reader
   started, even when motion is paused. */
function act(el, draw, busy = () => false) {
  const a = { draw, busy, on: false, dirty: true, t: 0 };
  actors.set(el, a); seen.observe(el);
  return () => { a.dirty = true; };
}
let last = performance.now();
function frame(now) {
  const dt = Math.min(.05, (now - last) / 1000); last = now;
  for (const a of actors.values()) {
    if (!a.on) continue;
    const run = !still || a.busy();
    if (!run && !a.dirty) continue;
    if (run) a.t += dt;
    a.dirty = false; a.draw(a.t, run ? dt : 0);
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
function showMotion() {
  $("#motion").textContent = still ? "Play motion" : "Pause motion";
  $("#motion").setAttribute("aria-pressed", still);
  document.body.classList.toggle("still", still);
}
$("#motion").onclick = () => { still = !still; showMotion(); actors.forEach(a => a.dirty = true); if (still) showAll(); };
showMotion();

/* ---------- settings: the gear opens a panel; a click elsewhere or Escape closes it ---------- */
{
  const gear = $("#gear"), panel = $("#settings");
  const open = on => { panel.hidden = !on; gear.setAttribute("aria-expanded", on); };
  gear.onclick = () => open(panel.hidden);
  document.addEventListener("click", e => { if (!e.target.closest(".settings")) open(false); });
  document.addEventListener("keydown", e => { if (e.key === "Escape" && !panel.hidden) { open(false); gear.focus(); } });
}

/* A canvas that follows its CSS size. Returns {g, w, h}, already scaled. */
function board(canvas, redraw = () => {}) {
  const b = { g: canvas.getContext("2d"), w: 0, h: 0 };
  const ro = new ResizeObserver(() => {
    const r = Math.min(2, devicePixelRatio || 1);
    b.w = canvas.clientWidth; b.h = canvas.clientHeight;
    canvas.width = b.w * r; canvas.height = b.h * r; b.g.setTransform(r, 0, 0, r, 0, 0);
    b.g.lineJoin = b.g.lineCap = "round"; redraw();
    const a = actors.get(canvas); if (a) a.dirty = true;
  });
  ro.observe(canvas);
  return b;
}
function line(g, n, x, y) { g.beginPath(); for (let i = 0; i < n; i++) i ? g.lineTo(x(i), y(i)) : g.moveTo(x(i), y(i)); g.stroke(); }
function label(g, s, x, y, color = C.soft, align = "left", weight = 400) {
  g.font = `${weight} 14px "Be Vietnam Pro","Segoe UI",sans-serif`; g.textAlign = align; g.fillStyle = color; g.fillText(s, x, y);
}
/* A row of buttons, one pressed. */
function tabs(el, items, pick, first = 0) {
  el.innerHTML = items.map(([k, name]) => `<button data-k="${k}">${name}</button>`).join("");
  const set = k => { [...el.children].forEach(b => b.setAttribute("aria-pressed", b.dataset.k === k)); pick(k); };
  el.onclick = e => { const b = e.target.closest("button"); if (b) set(b.dataset.k); };
  set(items[first][0]);
  return set;
}
/* Redraw an SVG chart at the width it is shown, so its text never shrinks on a phone. */
function fitted(el, draw) {
  let was = 0;
  const ro = new ResizeObserver(() => { const w = Math.round(el.clientWidth); if (w && w !== was) { was = w; draw(w); } });
  ro.observe(el);
}
/* Tooltip for anything with data-tip, by mouse or keyboard. */
const tip = $("#tip");
function showTip(e) {
  const el = e.target.closest?.("[data-tip]");
  if (!el) { tip.hidden = true; return; }
  tip.textContent = el.dataset.tip; tip.hidden = false;
  const r = el.getBoundingClientRect(), x = e.clientX || r.left + r.width / 2, y = e.clientX ? e.clientY : r.top;
  tip.style.left = clamp(x + 14, 8, innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = Math.max(8, y - tip.offsetHeight - 12) + "px";
}
document.addEventListener("pointermove", showTip); document.addEventListener("focusin", showTip);
document.addEventListener("scroll", () => { tip.hidden = true; }, { passive: true });

/* ---------- background picture, set in content.js ---------- */
{
  const b = window.CONTENT.background || {}, el = $("#backdrop");
  if (b.image) el.style.backgroundImage = `url("${encodeURI(b.image)}")`;
  if (b.position) el.style.backgroundPosition = b.position;
  if (b.blur) { el.style.filter = `blur(${+b.blur}px)`; el.style.inset = `-${b.blur * 2}px`; }
  el.style.setProperty("--whiten", clamp(+b.whiten || 0));
}

/* ---------- buttons: glitch on hover, pop and shards on press ---------- */
const between = (a, b) => a + Math.random() * (b - a), neon = () => Math.random() < .5 ? LOOK.yellow : LOOK.green;
{
  const HOT = "button,.btn,.own a", TEXT = ".btn,.quiet,.tabs button,.key,.own a", running = new Set();
  /* Text glitch: 3 to 6 thin lines of the words jump sideways, each yellow or green at random. The lines
     are copies of the words on the button's own current colour (see .cut in style.css). */
  function glitch(host) {
    if (still || running.has(host)) return;
    const el = host.matches(".own a") ? host.querySelector("b") : host, lines = [];
    const wanted = () => host.isConnected && !still && (host.matches(":hover") || host.matches(":focus-visible"));
    const clear = () => lines.splice(0).forEach(l => l.remove());
    let end = 0; running.add(host);
    (function step() {
      clear();
      if (!wanted()) { running.delete(host); return; }
      const now = performance.now();
      if (!end) end = now + LOOK.textGlitch;
      else if (now >= end) { end = 0; if (host.matches(":hover")) setTimeout(step, between(900, 1900)); else running.delete(host); return; }
      const words = document.createRange(); words.selectNodeContents(el);
      const t = words.getBoundingClientRect(), r = el.getBoundingClientRect(), top = t.top - r.top - el.clientTop;
      const n = between(3, 7) | 0, band = t.height / n, copy = el.innerText.trim();
      for (let i = 0; i < n; i++) {
        const l = document.createElement("i"), thick = Math.min(band * .85, between(2, 5)), y = top + i * band + Math.random() * (band - thick);
        l.className = "cut"; l.dataset.t = copy; l.setAttribute("aria-hidden", "true");
        l.style.cssText = `color:${neon()};clip-path:inset(${y}px 0 ${el.clientHeight - y - thick}px 0);transform:translateX(${(Math.random() < .5 ? -1 : 1) * between(3, 12)}px)`;
        lines.push(l);
      }
      el.append(...lines);
      setTimeout(step, Math.min(between(40, 65), Math.max(0, end - now)));
    })();
  }
  document.addEventListener("pointerover", e => { const el = e.pointerType !== "touch" && e.target.closest?.(TEXT); if (el) glitch(el); });
  document.addEventListener("focusin", e => { if (e.target.matches?.(TEXT) && e.target.matches(":focus-visible")) glitch(e.target); });
  document.addEventListener("click", e => {
    const el = e.target.closest(HOT); if (!el || still) return;
    el.animate([{ scale: .88 }, { scale: 1.13, offset: .35 }, { scale: .96, offset: .65 }, { scale: 1 }], { duration: 420, easing: "ease-out" });
    const r = el.getBoundingClientRect(), x = e.clientX || r.left + r.width / 2, y = e.clientY || r.top + r.height / 2;
    for (let i = 0; i < 12; i++) {
      const s = document.createElement("i"), a = i / 12 * 6.283 + Math.random() * .5, far = 46 + Math.random() * 62, size = 5 + Math.random() * 9;
      s.className = "shard"; s.style.cssText = `left:${x}px;top:${y}px;width:${size * (i % 3 ? 1 : 2.4)}px;height:${size * .7}px;background:${[LOOK.yellow, LOOK.green, "#111416"][i % 3]}`;
      document.body.append(s);
      s.animate([{ transform: "translate(-50%,-50%) scale(1.3)" }, { transform: `translate(${Math.cos(a) * far}px,${Math.sin(a) * far}px) rotate(${Math.random() * 200 - 100}deg) scale(0)` }], { duration: 480 + Math.random() * 260, easing: "cubic-bezier(.12,.7,.3,1)" }).onfinish = () => s.remove();
    }
  }, true);
}

/* ---------- afterimages behind the mouse, set in content.js ---------- */
const TRAIL = { on: true, life: 500, overlap: .5, opacity: 1, colors: ["#00e0c6", "#1f6bff", "#9a2bff", "#ff8a00", "#ff1430"], distance: 8000, rest: 150, danger: 1000, ...window.CONTENT.cursorTrail };
const ghosts = [], heat = { now: 0, red: false };   // heat runs from 0 (first colour) to 1 (last colour)
let trailOff = false;   // the reader's choice in the settings
if (!(TRAIL.on && TRAIL.life > 0)) $("#afterimages").hidden = true;
else {
  $("#afterimages").onclick = e => { trailOff = !trailOff; e.currentTarget.textContent = `Turn ${trailOff ? "on" : "off"} cursor afterimages`; };
  const cv = document.createElement("canvas"), g = cv.getContext("2d");
  cv.id = "trail"; cv.setAttribute("aria-hidden", "true"); document.body.append(cv);
  // the two pointer shapes the page uses, drawn with the tip at 0,0
  const ARROW = new Path2D("M0 0V16.6L3.9 12.9L6.5 19L9.2 17.9L6.6 11.9H12Z");
  const HAND = new Path2D("M-1.6 1.6a1.6 1.6 0 0 1 3.2 0V8.2a1.5 1.5 0 0 1 2.9 .4a1.5 1.5 0 0 1 2.8 .6a1.4 1.4 0 0 1 2.7 .8V15c0 4-2 6.6-5.6 6.6H3.2c-2 0-3.2-.9-4.2-2.6L-5.3 13.2C-6.1 11.8-4.3 10.6-3.2 11.8L-1.6 13.6Z");
  /* Distance between copies: the pointer's own length in the direction of travel, less the covered share. */
  const measure = path => {
    const test = document.createElement("canvas").getContext("2d"), dots = [];
    for (let y = .25; y < 23; y += .5) for (let x = -7; x < 13; x += .5) if (test.isPointInPath(path, x, y)) dots.push([x, y]);
    return Array.from({ length: 32 }, (_, i) => {
      const a = i / 32 * 6.2832, along = dots.map(([x, y]) => x * Math.cos(a) + y * Math.sin(a));
      return Math.max(2, (Math.max(...along) - Math.min(...along)) * (1 - clamp(TRAIL.overlap, 0, .9)));
    });
  };
  const steps = new Map([[ARROW, measure(ARROW)], [HAND, measure(HAND)]]);
  const stops = TRAIL.colors.map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)));
  const blend = k => { const p = clamp(k) * (stops.length - 1), i = Math.min(p | 0, stops.length - 2), f = p - i; return stops.length < 2 ? TRAIL.colors[0] : `rgb(${stops[i].map((v, c) => Math.round(v + (stops[i + 1][c] - v) * f))})`; };
  // Each shape is drawn once per colour step and then only copied, so a long trail stays cheap.
  const SHADES = 96, PAD = 9, sprites = new Map();
  const sprite = (path, shade) => {
    const d = devicePixelRatio || 1, key = `${path === HAND}|${shade}|${d}`; let c = sprites.get(key);
    if (!c) {
      c = document.createElement("canvas"); c.width = 26 * d; c.height = 36 * d; const p = c.getContext("2d");
      p.scale(d, d); p.translate(PAD, PAD); p.fillStyle = blend(shade / SHADES); p.fill(path); p.lineWidth = 1; p.lineJoin = "round"; p.strokeStyle = "#111416"; p.stroke(path); sprites.set(key, c);
    }
    return c;
  };
  const veil = document.createElement("div"); veil.id = "danger"; veil.setAttribute("aria-hidden", "true"); document.body.append(veil);
  /* The last colour is reached: one soft red wash over the page (it never blinks), then back to the start. */
  function overheat() {
    const reset = () => { heat.now = 0; heat.red = false; };
    if (!(TRAIL.danger > 0)) return reset();
    heat.red = true;
    const fade = Math.min(.4, 180 / TRAIL.danger);
    veil.animate([{ opacity: 0 }, { opacity: 1, offset: fade }, { opacity: 1, offset: 1 - fade }, { opacity: 0 }], { duration: TRAIL.danger }).onfinish = reset;
  }
  let last = null, over = null, shape = ARROW, frame = 0, moved = 0;
  const fit = () => { const d = devicePixelRatio || 1; cv.width = innerWidth * d; cv.height = innerHeight * d; g.setTransform(d, 0, 0, d, 0, 0); };
  fit(); addEventListener("resize", fit);
  addEventListener("pointermove", e => {
    if (e.pointerType !== "mouse" || still || trailOff) { last = null; return; }
    const now = performance.now(), x = e.clientX, y = e.clientY;
    if (now - moved > TRAIL.rest && !heat.red) heat.now = 0;   // the mouse had stopped: back to the first colour
    moved = now;
    if (e.target !== over) { over = e.target; shape = getComputedStyle(over).cursor === "pointer" ? HAND : ARROW; }
    if (!last) { last = { x, y, t: now }; return; }
    // Fill the gap since the last event evenly in space and time, so afterimages also leave one by one.
    const far = Math.hypot(x - last.x, y - last.y), turn = Math.atan2(y - last.y, x - last.x);
    const gap = steps.get(shape)[Math.round((turn / 6.2832 + 1) * 32) % 32], n = Math.floor(far / gap); if (!n) return;
    const from = Math.max(last.t, now - 40), sx = last.x, sy = last.y;
    for (let i = 1; i <= n; i++) {
      const k = i * gap / far;
      last = { x: sx + (x - sx) * k, y: sy + (y - sy) * k, t: from + (now - from) * i / n };
      if (!heat.red) heat.now = Math.min(1, heat.now + gap / Math.max(1, TRAIL.distance));
      ghosts.push({ ...last, shape, shade: Math.round(heat.now * SHADES) });
    }
    if (heat.now >= 1 && !heat.red) overheat();
    if (!frame) frame = requestAnimationFrame(draw);
  }, { passive: true });
  document.documentElement.addEventListener("pointerleave", () => { last = null; });
  function draw() {
    const now = performance.now(); g.globalAlpha = 1; g.clearRect(0, 0, innerWidth, innerHeight);
    while (ghosts.length && (still || trailOff || now - ghosts[0].t >= TRAIL.life)) ghosts.shift();   // oldest leaves first
    for (const o of ghosts) {
      const rest = 1 - (now - o.t) / TRAIL.life;
      g.globalAlpha = TRAIL.opacity * clamp(rest / .35);
      g.drawImage(sprite(o.shape, o.shade), o.x - PAD, o.y - PAD, 26, 36);
    }
    frame = ghosts.length ? requestAnimationFrame(draw) : 0;
  }
}

/* ---------- simulated EEG, a plain function of time ---------- */
const WAVES = [[.7, 9], [1.3, 7], [2.1, 6], [3.4, 5], [4.9, 4], [6.3, 3.6], [15.2, 2.4], [19.7, 2.2], [23.1, 1.8], [28.6, 1.4]];
const BUZZ = [31, 37.3, 44.1, 52.7, 61.9, 70.3, 83.7];
function eeg(t, { alpha = 0, jaw = 0, seed = 0 } = {}) {
  let v = 0;
  for (let i = 0; i < WAVES.length; i++) v += WAVES[i][1] * Math.sin(6.283 * WAVES[i][0] * t + seed * (i + 1.7) + i * i);
  if (alpha) v += alpha * 24 * (.75 + .25 * Math.sin(1.9 * t + seed)) * Math.sin(6.283 * 10 * t + .5 * Math.sin(1.3 * t + seed));
  if (jaw) for (let i = 0; i < BUZZ.length; i++) v += jaw * 15 * Math.sin(6.283 * BUZZ[i] * t + seed + i * 2.1);
  return v;
}
const noise = (t, s) => Math.sin(t * 2.3 + s) * .5 + Math.sin(t * 5.1 + s * 2) * .3 + Math.sin(t * 9.7 + s * 3) * .2;

/* ---------- robot arm, side view; used in the hero and in step 8 ---------- */
function makeArm(svg, { x, y, k, front = "" }) {
  const body = (w, h, glow) => `<rect x="${-w / 2}" y="${-h}" width="${w}" height="${h}" rx="${w * .42}" fill="#ffffff"/><rect x="${-w / 2}" y="${-h}" width="${w * .42}" height="${h}" rx="${w * .2}" fill="#aeb9bd" stroke="none"/><rect x="${w * .28}" y="${-h + 14}" width="4" height="${h - 28}" rx="2" fill="${glow}" stroke="none"/>`;
  const joint = r => `<circle r="${r}" fill="#ffffff"/><path d="M0 ${-r}A${r} ${r} 0 0 0 0 ${r}A${r * 1.5} ${r * 1.5} 0 0 1 0 ${-r}" fill="#aeb9bd" stroke="none"/><circle r="${r * .42}" fill="#111416"/><circle r="${r * .2}" fill="#ffe600" stroke="none"/>`;
  svg.innerHTML += `<g transform="translate(${x} ${y}) scale(${k})" stroke="#111416" stroke-width="3" stroke-linejoin="round">
    <path d="M-74 0h148l-10-46h-128z" fill="#dfe5e7"/><path d="M-74 0h62l-4-46h-48z" fill="#8b979c"/><rect x="14" y="-30" width="36" height="8" rx="2" fill="#111416"/>
    <rect x="-34" y="-84" width="68" height="44" rx="10" fill="#ffffff"/><rect x="-34" y="-84" width="26" height="44" rx="10" fill="#aeb9bd" stroke="none"/>
    <g data-j transform="translate(0 -96)">${body(50, 158, "#19c8d8")}
      <g data-j transform="translate(0 -158)">${body(42, 146, "#ff3b55")}
        <g data-j transform="translate(0 -146)">${body(34, 78, "#ffe600")}
          <g transform="translate(0 -78)"><rect x="-21" y="-16" width="42" height="18" rx="5" fill="#8b979c"/>
            <g data-f><path d="M-19 -14v-28l9 -18v46z" fill="#ffffff"/></g><g data-f><path d="M19 -14v-28l-9 -18v46z" fill="#dfe5e7"/></g></g>
        ${joint(23)}</g>${joint(28)}</g>${joint(34)}</g>${front}</g>`;
  const g = [...svg.querySelectorAll("[data-j]")], f = [...svg.querySelectorAll("[data-f]")], at = [-96, -158, -146];
  return (a, open = 0) => {
    g.forEach((e, i) => e.setAttribute("transform", `translate(0 ${at[i]}) rotate(${a[i].toFixed(2)})`));
    f.forEach((e, i) => e.setAttribute("transform", `translate(${(i ? 1 : -1) * open * 12} 0)`));
  };
}

/* ---------- hero ---------- */
{
  $("#moon").innerHTML = `<circle cx="410" cy="250" r="200" fill="#f4f0d3"/><circle cx="410" cy="250" r="222" fill="none" stroke="#111416" stroke-opacity=".14" stroke-width="10"/>
    <circle id="ring" cx="410" cy="250" r="222" fill="none" stroke="#ff3b55" stroke-width="10" pathLength="100" stroke-dasharray="0 200" transform="rotate(-90 410 250)"/>`;
  let r = 7; const rnd = () => (r = r * 16807 % 2147483647) / 2147483647;
  const row = (color, low, high, wide, lit) => {
    let s = "", w = "";
    for (let x = -20; x < 1620;) {
      const bw = wide * (.6 + rnd() * .9), h = low + (high - low) * rnd() ** 1.5, y = 420 - h, k = rnd();
      s += k < .3 ? `M${x} 420V${y + 26}L${x + bw * .55} ${y}H${x + bw}V420z` : k < .55 ? `M${x} 420V${y}h${bw * .4}v-24h${bw * .22}v24H${x + bw}V420z` : `M${x} 420V${y}H${x + bw}V420z`;
      if (lit) for (let wy = y + 40; wy < 410; wy += 15) for (let wx = x + 10; wx < x + bw - 12; wx += 13)
        if (rnd() < lit) w += `<rect x="${wx | 0}" y="${wy | 0}" width="7" height="5" fill="${["#ffe600", "#19c8d8", "#ff3b55", "#ffffff"][rnd() * 4 | 0]}" opacity="${(.45 + rnd() * .5).toFixed(2)}"/>`;
      x += bw + (rnd() < .2 ? 10 : 0);
    }
    return `<path d="${s}" fill="${color}"/>${w}`;
  };
  $("#city").innerHTML = row("#e4cf08", 150, 400, 64, 0) + row("#c8b004", 90, 290, 84, 0) + row("#111416", 40, 170, 110, .12);
  const pose = makeArm($("#heroArm"), { x: 250, y: 640, k: 1, front: "" });
  $("#heroArm").insertAdjacentHTML("afterbegin", `<path d="M90 640h330v60H90z" fill="#111416"/><path d="M90 640h330v9H90z" fill="#566065"/>`);

  const REST = [-24, 78, 58], REACH = [4, 26, 22], now = [...REST];
  const s = { eyes: false, picked: false, score: 0, win: 0, jaw: 0, go: 0, open: 0, user: false, demo: 1.5, step: 0, x: 0 };
  const say = m => { $("#heroSay").textContent = m; };
  const setEyes = on => {
    s.eyes = on; if (!on) s.picked = false;
    $("#heroEyes").setAttribute("aria-pressed", on); $("#heroEyes span").textContent = on ? "Open your eyes" : "Close your eyes";
  };
  const clench = () => {
    s.jaw = 1; $("#heroJaw").classList.add("hit"); setTimeout(() => $("#heroJaw").classList.remove("hit"), 450);
    if (s.win > 0) { s.win = 0; s.go = 3.6; say("Both keys agree. The arm moves."); }
    else if (s.go <= 0) say(s.eyes ? "Too early: the alpha rhythm is still building up. Nothing moves." : "A clench alone does nothing. Key 1 has to come first.");
  };
  const take = () => { if (!s.user) { s.user = true; s.score = s.win = s.go = 0; setEyes(false); } }; // the reader takes over from the demo
  $("#heroEyes").onclick = () => { take(); setEyes(!s.eyes); say(s.eyes ? "Alpha waves are building up…" : "Eyes open. No proposal."); };
  $("#heroJaw").onclick = () => { take(); clench(); };
  const b = board($("#trace")), hist = [], N = 260;
  act($("#hero"), (t, dt) => {
    if (!s.user && dt && (s.demo -= dt) < 0) { // plays by itself until the reader takes over
      const [wait, run] = [[3.1, () => { setEyes(true); say("Eyes closed. Alpha waves are building up…"); }], [4.4, clench], [6, () => { setEyes(false); say("Try it yourself: press Key 1, wait for the ring, then Key 2."); }]][s.step];
      run(); s.demo = wait; s.step = (s.step + 1) % 3;
    }
    s.score = ease(s.score, +s.eyes, dt, .75); s.jaw = ease(s.jaw, 0, dt, .3);
    if (s.eyes && !s.picked && s.score > .85) { s.picked = true; s.win = 3; say("Key 1 accepted. Three seconds to clench."); }
    if (s.win > 0 && (s.win -= dt) <= 0) say("No clench in time. The proposal expires and nothing moves.");
    s.go = Math.max(0, s.go - dt);
    const goal = s.go > .9 ? REACH : REST;
    now.forEach((a, i) => { now[i] = ease(a, goal[i] + (goal === REST ? Math.sin(t * .7 + i) * 1.2 : 0), dt, .42 + i * .1); });
    s.open = ease(s.open, s.go > 1.9 || !s.go ? 1 : 0, dt, .25);
    pose(now, s.open);
    $("#ring").setAttribute("stroke-dasharray", `${Math.max(0, s.win) / 3 * 100} 200`); $("#ring").style.opacity = s.win > 0 ? 1 : 0;
    // the signal runs through the city
    s.x += dt * 34;
    while (s.x >= 0 && (hist.length < N || s.x >= 1)) { hist.push([s.score, s.jaw]); if (hist.length > N) { hist.shift(); s.x -= 1; } }
    s.n = (s.n || 0) + dt * 34;
    const { g, w, h } = b; g.clearRect(0, 0, w, h);
    const mid = h * .6, step = 3, count = Math.ceil(w / step) + 1, phase = t * 34 / N;
    g.lineWidth = 2.5; g.strokeStyle = C.ink;
    line(g, count, i => i * step, i => {
      const u = clamp(i * step / w), [a, j] = hist[Math.min(hist.length - 1, u * hist.length | 0)] || [0, 0];
      return mid - eeg((u + phase) * 3.6 * Math.max(.45, w / 1400), { alpha: a, jaw: j }) * h / 420;
    });
  }, () => s.user && (s.eyes || s.win > 0 || s.go > 0 || s.jaw > .02));
}

/* ---------- pipeline player ---------- */
const DECODER_TEXT = { alpha: "Alpha rule: 8–13 Hz share", eegnet: "EEGNet: small trained network", ubm_lr: "Universal Brain, frozen" };
{
  const nodes = {
    band: ["Muse 2 headband", "4 electrodes + motion", 1, "c3"], clean: ["Clean", "Filter the noise", 2, "c1"], read: ["Read Key 1", "", 4, "c1"],
    line: ["Eyes closed?", "", 5, "c1"], jaw: ["Listen to the jaw", "25–100 Hz at both ears", 6, "c2"], jawline: ["Clench?", "", 6, "c2"],
    head: ["Is the head moving?", "", 7, "c3"], gate: ["Two-key gate", "", 7, "go"], arm: ["Robot arm", "", 8, "go"],
  };
  $("#flow").insertAdjacentHTML("beforeend", Object.entries(nodes).map(([k, [name, sub, step, c]]) =>
    `<a class="node ${c}" id="n-${k}" style="grid-area:${k}" href="#step-${step}"><b>${name}</b><span>${sub}</span></a>`).join(""));
  const node = Object.fromEntries(Object.keys(nodes).map(k => [k, $("#n-" + k)]));
  const EDGES = [["band", "clean", C.cyan], ["clean", "read", C.cyan], ["read", "line", C.cyan], ["line", "gate", C.cyan], ["band", "jaw", C.pink], ["jaw", "jawline", C.pink], ["jawline", "gate", C.pink], ["band", "head", C.ink], ["head", "gate", C.ink], ["gate", "arm", C.ink]];

  /* Four situations, 12 s each. Signals are made up; the rules below decide what happens. */
  const LEN = 12, HOP = .05, THR = .42;
  const SCENES = {
    both: { name: "Close eyes, then clench", eyes: [2, 6.6], jaw: [5.2], move: [] },
    chew: { name: "Clench with eyes open", eyes: [], jaw: [2.6, 5.4, 8.2], move: [] },
    rest: { name: "Close eyes, no clench", eyes: [2, 8.5], jaw: [], move: [] },
    turn: { name: "Turn the head", eyes: [], jaw: [4.9], move: [3.6, 6.4] },
  };
  for (const s of Object.values(SCENES)) {
    const n = LEN / HOP + 1, inside = ([a, b] = [], t) => a !== undefined && t >= a && t <= b;
    s.score = []; s.power = []; s.motion = []; s.state = []; s.events = [];
    let v = 0, win = null, armed = true, over = 0, last = -9, go = -9;
    const note = (t, text) => s.events.push([t, text]);
    note(0, "At rest. The eyes are open, the alpha score is low, and the gate is locked.");
    for (let i = 0; i < n; i++) {
      const t = i * HOP, shut = inside(s.eyes, t), moves = inside(s.move, t);
      v = ease(v, shut ? .52 : moves ? .33 : 0, HOP, shut ? 2.2 : .6);
      s.score.push(.17 + v + .035 * noise(t, 2));
      s.power.push(1 + .25 * noise(t, 5) + s.jaw.reduce((p, j) => p + 21 * smooth(t, j, j + .12) * (1 - smooth(t, j + .55, j + 1)), 0) + (moves ? 1.5 : 0));
      s.motion.push(moves ? 1.7 + .5 * noise(t * 2, 1) : .22 + .1 * noise(t, 8));
      if (i && shut !== inside(s.eyes, t - HOP)) { note(t, shut ? "The eyes close. The 8–13 Hz rhythm starts to grow." : "The eyes open and the rhythm fades."); if (!shut) armed = true; }
      if (i && moves !== inside(s.move, t - HOP)) note(t, moves ? "The head turns. The motion sensors block both keys." : "The head is moving less. The block holds for one more second.");
      const veto = s.move.length && t >= s.move[0] && t <= s.move[1] + 1;
      const yes = s.score[i] >= THR;
      if (yes && armed && !veto && i % 10 === 0) { armed = false; win = t; note(t, "The score passes the threshold. Key 1 is accepted and three seconds start."); }
      if (win !== null && t - win > 3) { win = null; note(t, "No clench came in time. The proposal expires and the arm stays still."); }
      if (i * 2 % 5 === 0) over = s.power[i] >= 8 ? over + 1 : 0; // a check every 125 ms
      if (over === 2 && t - last > 1) {
        last = t;
        if (veto) note(t, "Something looks like a clench, and the alpha score jumps too. Both are ignored because the head is moving.");
        else if (win !== null) { go = t; win = null; note(t, "A clench inside the window. Both keys agree, so the command goes to the arm."); }
        else note(t, "The jaw clenches, but no proposal is open. Talking and chewing look like this. Nothing happens.");
      }
      s.state.push({ yes, hit: t - last < .9 && !veto, veto, win: win === null ? 0 : 3 - (t - win), go: t - go < 3 });
    }
    s.events.sort((a, b) => a[0] - b[0]);
  }

  let scene = SCENES.both, t = 0, playing = !still, shown = -1, flowT = 0;
  const say = m => { $("#say").textContent = m; }, setPlay = p => { playing = p; $("#play").textContent = p ? "Pause" : "Play"; };
  const wires = board($("#wires"), () => route()), b = board($("#scope"));
  let paths = [];
  function route() {
    const o = $("#flow").getBoundingClientRect(), tall = innerWidth <= 900;
    paths = EDGES.map(([a, z, color]) => {
      const p = node[a].getBoundingClientRect(), q = node[z].getBoundingClientRect(), pts = [];
      let x0, y0, x1, y1;
      if (tall) { y0 = p.bottom; y1 = q.top; x0 = p.width > q.width ? q.left + q.width / 2 : p.left + p.width / 2; x1 = q.width > p.width ? x0 : q.left + q.width / 2; }
      else { x0 = p.right; x1 = q.left; y0 = p.height > q.height ? q.top + q.height / 2 : p.top + p.height / 2; y1 = q.height > p.height ? y0 : q.top + q.height / 2; }
      for (let i = 0; i <= 20; i++) { const u = i / 20, e = u * u * (3 - 2 * u); pts.push(tall ? [x0 + (x1 - x0) * e - o.left, y0 + (y1 - y0) * u - o.top] : [x0 + (x1 - x0) * u - o.left, y0 + (y1 - y0) * e - o.top]); }
      return { a, z, color, pts };
    });
  }
  const text = (k, s) => { const e = node[k].lastChild; if (e.textContent !== s) e.textContent = s; };
  function paint() {
    const i = clamp(Math.round(t / HOP), 0, LEN / HOP), st = scene.state[i];
    // blocks
    node.line.classList.toggle("on", st.yes && !st.veto); node.jawline.classList.toggle("on", st.hit); node.head.classList.toggle("on", !!st.veto);
    node.gate.classList.toggle("on", st.win > 0 || st.go); node.arm.classList.toggle("on", st.go);
    text("line", st.veto ? "Ignored" : st.yes ? "Yes" : "No"); text("jawline", st.veto ? "Ignored" : st.hit ? "Yes, 8× rest" : "No");
    text("head", st.veto ? "Yes. Both keys blocked." : "No. Keys may pass.");
    text("gate", st.go ? "Both keys agree" : st.veto ? "Blocked" : st.win > 0 ? `Waiting for Key 2: ${st.win.toFixed(1)} s` : "Locked"); text("arm", st.go ? "Moving" : "Still");
    // links between blocks
    { const { g, w, h } = wires; g.clearRect(0, 0, w, h);
      const live = { line: st.yes && !st.veto, jawline: st.hit, head: !st.veto, gate: st.go };
      for (const p of paths) {
        const open = p.a in live ? live[p.a] : true;
        g.lineWidth = 2; g.strokeStyle = open ? p.color : C.line; g.globalAlpha = open ? .6 : 1; line(g, 21, k => p.pts[k][0], k => p.pts[k][1]); g.globalAlpha = 1;
        if (!open) continue;
        g.fillStyle = p.color;
        for (let k = 0; k < 2; k++) { const u = (flowT * .55 + k / 2) % 1, f = u * 19.99, q = p.pts[f | 0], z = p.pts[(f | 0) + 1], r = f % 1;
          g.globalAlpha = Math.min(1, u * 6, (1 - u) * 6); g.beginPath(); g.arc(q[0] + (z[0] - q[0]) * r, q[1] + (z[1] - q[1]) * r, 4, 0, 7); g.fill(); g.globalAlpha = 1; }
      } }
    // three tracks
    const { g, w, h } = b; g.clearRect(0, 0, w, h);
    const X = s => 9 + s / LEN * (w - 18), row = h / 3, n = scene.score.length;
    const win = scene.state.map(s => s.win > 0);
    for (let a = 0; a < n; a++) if (win[a] && !win[a - 1]) { let z = a; while (win[z]) z++; const from = a * HOP, to = Math.min(z * HOP, t); if (to > from) { g.fillStyle = "#fcee0a99"; g.fillRect(X(from), 0, X(to) - X(from), h); } }
    [["Alpha score", scene.score, C.cyan, THR, .8, "your threshold", v => v], ["Jaw power", scene.power, C.pink, 8, 24, "8× resting level", v => v], ["Head movement", scene.motion, C.ink, 1, 2.4, "limit", v => v]].forEach(([name, data, color, thr, top, thrName], k) => {
      const base = row * (k + 1) - 8, Y = v => base - clamp(v / top) * (row - 34);
      g.strokeStyle = C.line; g.lineWidth = 1; g.beginPath(); g.moveTo(X(0), base); g.lineTo(X(LEN), base); g.stroke();
      g.strokeStyle = C.soft; g.lineWidth = 1.5; g.setLineDash([6, 4]); g.beginPath(); g.moveTo(X(0), Y(thr)); g.lineTo(X(LEN), Y(thr)); g.stroke(); g.setLineDash([]);
      g.lineWidth = 2; g.strokeStyle = color; g.globalAlpha = .28; line(g, n, a => X(a * HOP), a => Y(data[a])); g.globalAlpha = 1;
      line(g, i + 1, a => X(a * HOP), a => Y(data[a]));
      g.fillStyle = color; g.beginPath(); g.arc(X(t), Y(data[i]), 5, 0, 7); g.fill();
      label(g, name, X(0), row * k + 17, C.ink, "left", 600); label(g, thrName, X(LEN), row * k + 17, C.soft, "right");
    });
    g.strokeStyle = C.ink; g.lineWidth = 1.5; g.beginPath(); g.moveTo(X(t), 0); g.lineTo(X(t), h); g.stroke();
    $("#scrub").value = t;
    let e = scene.events.length - 1; while (e > 0 && scene.events[e][0] > t + 1e-6) e--;
    if (e !== shown) { shown = e; say(scene.events[e][1]); }
  }
  let hold = 0;
  const dirty = act($(".stage"), (_, dt) => {
    if (playing && dt) { flowT += dt; t += dt * .8; if (t >= LEN) { t = LEN; if ((hold += dt) > 2) { hold = 0; t = 0; } } }
    paint();
  }, () => playing);
  const go = to => { t = clamp(to, 0, LEN); hold = 0; dirty(); };
  $("#play").onclick = () => { if (t >= LEN) t = 0; setPlay(!playing); };
  $("#again").onclick = () => { go(0); setPlay(true); };
  $("#next").onclick = () => { setPlay(false); const e = scene.events.find(e => e[0] > t + .01); go(e ? e[0] + .001 : 0); };
  $("#scrub").oninput = e => { setPlay(false); go(+e.target.value); };
  tabs($("#scenes"), Object.entries(SCENES).map(([k, s]) => [k, s.name]), k => { scene = SCENES[k]; shown = -1; go(0); });
  tabs($("#swap"), [["alpha", "Alpha rule"], ["eegnet", "EEGNet"], ["ubm_lr", "Universal Brain"]], k => {
    node.read.lastChild.textContent = DECODER_TEXT[k]; node.clean.lastChild.textContent = { alpha: "Raw window, no filter", eegnet: "1–40 Hz, no mains hum", ubm_lr: "0.1–75 Hz, 200 Hz" }[k];
    window.setDecoder?.(k); dirty();
  });
  setPlay(playing);
  document.fonts?.ready.then(() => { route(); dirty(); });
}

/* ---------- fireworks over the whole screen, for contributors with fireworks: true ---------- */
const fireworks = (() => {
  const HUES = [350, 28, 50, 135, 188, 222, 275, 318];
  let cv = null, g, w, h, last, clock, queue = [], rockets = [], sparks = [];
  const fit = () => { const r = Math.min(devicePixelRatio || 1, 1.5); w = innerWidth; h = innerHeight; cv.width = w * r; cv.height = h * r; g.setTransform(r, 0, 0, r, 0, 0); };
  const stop = () => { removeEventListener("resize", fit); cv.remove(); cv = null; queue = []; rockets = []; sparks = []; };
  function burst(r) {
    const n = 80, power = between(.75, 1.15) * clamp(Math.min(w, h) / 800, .5, 1.3) * 520, ring = Math.random() < .3, second = Math.random() < .5 ? r.hue : HUES[Math.random() * 8 | 0];
    for (let i = 0; i < n; i++) {
      const a = i / n * 6.283 + Math.random() * .08, v = power * (ring ? (i % 4 ? 1 : .45) : Math.sqrt(between(.04, 1)));
      sparks.push({ x: r.x, y: r.y, vx: Math.cos(a) * v, vy: Math.sin(a) * v, age: 0, life: between(.5, .9), hue: i % 2 ? r.hue : second, size: between(1.6, 3) });
    }
  }
  function line(x, y, dx, dy, width, color) { g.lineWidth = width; g.strokeStyle = color; g.beginPath(); g.moveTo(x, y); g.lineTo(x - dx, y - dy); g.stroke(); }
  function frame(now) {
    if (!cv) return;
    if (still) return stop();   // "Pause motion" ends the show
    const dt = Math.min(.04, Math.max(0, (now - last) / 1000)); last = now; clock += dt;
    queue = queue.filter(r => r.at > clock || !rockets.push(r));
    const busy = queue.length || rockets.length;
    g.clearRect(0, 0, w, h); g.lineCap = "round";   // the page keeps its brightness, so the colours below are deep enough for a light ground
    rockets = rockets.filter(r => {
      r.t += dt / r.rise; const k = 1 - (1 - Math.min(1, r.t)) ** 2, y = h + (r.top * h - h) * k;
      line(r.fx * w, y, 0, -46 * (1.1 - k), 3, `hsl(${r.hue} 100% 50%)`);
      if (r.t < 1) return true;
      burst({ x: r.fx * w, y, hue: r.hue }); return false;
    });
    sparks = sparks.filter(p => {
      p.age += dt; if (p.age >= p.life) return false;
      const drag = Math.exp(-2.1 * dt); p.vx *= drag; p.vy = p.vy * drag + 130 * dt; p.x += p.vx * dt; p.y += p.vy * dt;
      const left = 1 - p.age / p.life, a = Math.min(1, left * 1.8) * (left < .4 ? between(.35, 1) : 1), dx = p.vx * .07, dy = p.vy * .07;
      line(p.x, p.y, dx, dy, p.size * 3.2, `hsl(${p.hue} 100% 55% / ${a * .22})`);
      line(p.x, p.y, dx, dy, p.size, `hsl(${p.hue} 100% ${46 + 10 * left}% / ${a})`);
      return true;
    });
    if (!busy && !sparks.length) return stop();
    requestAnimationFrame(frame);
  }
  const start = () => {
    if (still || queue.length > 16) return;   // many quick clicks do not pile up
    if (!cv) {
      cv = document.createElement("canvas"); cv.id = "fireworks"; cv.setAttribute("aria-hidden", "true"); document.body.append(cv);
      g = cv.getContext("2d"); fit(); addEventListener("resize", fit); clock = 0; last = performance.now(); requestAnimationFrame(frame);
    }
    const n = 11, shift = Math.random() * n | 0;   // one rocket per slice of the width, in mixed order
    for (let i = 0; i < n; i++) queue.push({ at: clock + i * .07 + Math.random() * .05, t: 0, rise: between(.35, .5), fx: ((i * 5 + shift) % n + between(.2, .8)) / n, top: between(.1, .55), hue: HUES[(i * 3 + shift) % 8] });
  };
  return { start, stop: () => { if (cv) stop(); } };
})();

/* ---------- a name across the whole screen, glitching in and out, for contributors with bigName: true ---------- */
const bigName = (() => {
  const IN = 450, HOLD = 1150, OUT = 1400, STRIPS = 9;   // milliseconds: glitch in, stand, glitch out
  // Our own angular letters: [width, path], cap height 0 to 100. A name with any other letter uses the page's heading font.
  const LETTERS = {
    T: [66, "M-16 0H78L64 20H43V90L22 116V20H-4Z"],
    R: [66, "M0 0H54L66 12V46L55 58H50L80 108 54 100 29 60H20V100L0 88ZM20 19V41H46V19Z"],
    A: [70, "M0 100V22L22 0H70V114L50 97V68H20V88ZM20 49H50V19H31L20 30Z"],
    N: [70, "M0-12 22 4 50 56V0H70V100H53L20 40V100L0 112Z"],
    C: [62, "M15 0H72L59 20H27L20 27V73L27 80H70L56 100H15L0 85V15Z"],
    O: [70, "M15 0H70V85L55 100H0V15ZM20 27V80H43L50 73V20H27Z"],
    G: [68, "M15 0H78L65 20H27L20 27V73L27 80H48V62H34L46 44H68V116L52 100H15L0 85V15Z"],
    M: [92, "M0-12 21 0 46 38 71 0H92V118L72 99V37L46 76 20 37V100H0Z"],
    I: [20, "M0 0H20V98L0 114Z"],
    H: [70, "M0 0 20-14V40H50V0H70V100L50 116V60H20V100H0Z"],
  };
  const MARKS = { "\u0302": "M-23-11 0-35 23-11H7L0-19-7-11Z", "\u0300": "M4-56H22L36-36H21Z" };   // circumflex, grave
  function draw(lines) {
    const rows = lines.map(line => {
      let x = 0, out = "", middle = 0;
      for (const c of line.toUpperCase().normalize("NFD")) {
        if (c === " ") { x += 30; continue; }
        if (MARKS[c]) { out += `<path transform="translate(${middle})" d="${MARKS[c]}"/>`; continue; }
        if (!LETTERS[c]) return null;
        out += `<path transform="translate(${x})" d="${LETTERS[c][1]}"/>`; middle = x + LETTERS[c][0] / 2; x += LETTERS[c][0] + 11;
      }
      return { out, w: x - 11 };
    });
    if (rows.includes(null)) return "";
    const w = Math.max(...rows.map(r => r.w)) + 36, h = rows.length * 180;
    return `<svg viewBox="-18 -60 ${w} ${h}" style="width:${w / 100}em;height:${h / 100}em">${rows.map((r, i) => `<g transform="translate(${(w - 36 - r.w) / 2} ${i * 180})">${r.out}</g>`).join("")}</svg>`;
  }
  let el = null, night = null, timer = 0;
  const stop = () => { clearTimeout(timer); el?.remove(); el = null; };
  const dusk = on => {   // the page darkens behind the name and the fireworks
    if (!night) { night = document.createElement("div"); night.id = "night"; night.setAttribute("aria-hidden", "true"); document.body.append(night); night.offsetWidth; }
    night.classList.toggle("on", on);
  };
  const show = name => {
    stop(); dusk(true);
    // On an upright phone each word gets its own line.
    const lines = innerWidth < innerHeight ? name.trim().split(/\s+/) : [name.trim()], text = draw(lines) || esc(lines.join("\n"));
    el = document.createElement("div"); el.id = "bigname"; el.setAttribute("aria-hidden", "true");
    el.innerHTML = `<div><span class="shade">${text}</span><span class="ghost cy">${text}</span><span class="ghost rd">${text}</span>${`<span class="strip">${text}</span>`.repeat(STRIPS)}<span class="size">${text}</span>${"<i></i>".repeat(6)}</div>`;
    document.body.append(el);
    const box = el.firstChild, strips = [...el.querySelectorAll(".strip")], ghosts = [...el.querySelectorAll(".ghost")], bars = [...el.querySelectorAll("i")];
    box.style.fontSize = Math.min(innerWidth * .86 / box.offsetWidth, innerHeight * .7 / box.offsetHeight) * 100 + "px";
    // Cuts the name into strips and pushes some of them sideways. power 0 = whole and at rest.
    const cut = power => {
      const at = [0, ...Array.from({ length: STRIPS - 1 }, () => between(8, 92)).sort((a, b) => a - b), 100];
      strips.forEach((s, i) => {
        const top = i ? at[i] + "%" : "-.3em", bottom = i < STRIPS - 1 ? 100 - at[i + 1] + "%" : "-.3em";
        s.style.visibility = power || !i ? "" : "hidden";   // at rest one uncut copy, so no seams show
        s.style.clipPath = power ? `inset(${top} -2em ${bottom} -2em)` : "none";
        s.style.transform = `translateX(${power && Math.random() < .3 + power * .4 ? between(-.55, .55) * power : 0}em)`;
      });
      ghosts.forEach((g, i) => {
        const a = between(0, 70);
        g.style.opacity = power ? 1 : 0;
        g.style.clipPath = `inset(${a}% -2em ${Math.max(0, 100 - a - between(25, 60))}% -2em)`;
        g.style.transform = `translate(${(i ? 1 : -1) * between(.04, .2) * power}em,${between(-.03, .03) * power}em)`;
      });
    };
    const noise = power => bars.forEach(b => {   // short bright bars around the name
      b.style.opacity = Math.random() < power * .8 ? 1 : 0;
      Object.assign(b.style, { left: between(-4, 92) + "%", top: between(4, 96) + "%", width: between(.15, 1.6) + "em", height: between(.02, .08) + "em", background: ["#fcee0a", "var(--cyan)", "var(--red)"][Math.random() * 3 | 0] });
    });
    const from = performance.now(), pulses = [800];
    (function step() {
      const t = performance.now() - from;
      if (t >= OUT) return stop();
      // "Pause motion" and reduced motion: the name just stands there.
      const power = still ? 0 : t < IN ? 1 - .75 * t / IN : t > HOLD ? .3 + .7 * (t - HOLD) / (OUT - HOLD) : pulses.some(p => t > p && t < p + 130) ? .35 : 0;
      cut(power); noise(power);
      if (t > HOLD) dusk(false);
      timer = setTimeout(step, between(45, 80));   // uneven jumps, no smooth movement
    })();
  };
  return { show, stop: () => { if (el) { stop(); dusk(false); } } };
})();

/* ---------- electric static on an avatar click, for contributors with glitchSound: true ---------- */
const glitchSound = (() => {
  const VOLUME = .3, LENGTH = 1.45;   // 0 to 1; seconds
  let ctx = null, now = null, off = false;
  // Loud while the name glitches in and out, a faint hum with one short crackle while it stands (same times as bigName).
  const power = t => t < .45 ? 1 - .7 * t / .45 : t > 1.15 ? .4 + .6 * Math.min(1, (t - 1.15) / .2) : t > .8 && t < .94 ? .6 : .07;
  function make(rate) {
    const out = new Float32Array(LENGTH * rate | 0);
    let next = 0, hold = 1, hz = 60, mix = .5, gate = 1, level = 0, held = 0, phase = 0, warm = 0, soft = 0;
    for (let i = 0; i < out.length; i++) {
      const t = i / rate;
      if (i >= next) {   // every few milliseconds the static changes its grain, pitch and loudness, or drops out
        next = i + between(.012, .055) * rate; hold = between(1, 14) | 0; hz = [120, 160, 220, 300, 400][Math.random() * 5 | 0];
        mix = between(.25, .9); gate = Math.random() < .15 ? .15 : between(.55, .9);
      }
      if (i % hold === 0) held = Math.random() * 2 - 1;
      phase = (phase + hz / rate) % 1;
      level += (gate * power(t) - level) * .005;   // a few milliseconds, so the cuts stay soft
      warm += (Math.tanh(1.4 * (mix * held + (1 - mix) * (phase * 2 - 1))) - warm) * .42; soft += (warm - soft) * .42;   // takes off the sharp top
      out[i] = 1.55 * soft * level * Math.min(1, (LENGTH - t) / .04);
    }
    return out;
  }
  const stop = () => { now?.stop(); now = null; };
  $("#sound").hidden = !window.CONTENT.team.some(p => p.glitchSound);
  $("#sound").onclick = e => { off = !off; if (off) stop(); e.currentTarget.textContent = `Turn ${off ? "on" : "off"} sound`; };
  const play = () => {
    stop(); if (off) return;   // a new click starts the sound again
    ctx ??= new AudioContext(); ctx.resume();
    const data = make(ctx.sampleRate), b = ctx.createBuffer(1, data.length, ctx.sampleRate), g = ctx.createGain();
    b.copyToChannel(data, 0); g.gain.value = VOLUME; now = ctx.createBufferSource(); now.buffer = b; now.connect(g).connect(ctx.destination); now.start();
  };
  return { play, stop, make };
})();

/* ---------- links, related work, citation ---------- */
{
  const { links, related } = window.CONTENT;
  const out = 'target="_blank" rel="noopener"';
  const safe = u => /^(https?:|mailto:|[\w./#-]+$)/i.test(u) ? esc(u) : "";
  $("#own").innerHTML = links.map(l => safe(l.url) ? `<a href="${safe(l.url)}" ${out}><b>${esc(l.name)}</b><span>${esc(l.note)}</span></a>` : `<div><b>${esc(l.name)}</b><span>Link coming soon</span></div>`).join("");
  $("#works").innerHTML = related.map(w => { const inner = `<small>${esc(w.kind)}</small><b>${esc(w.title)}</b><small>${esc(w.by)}</small>`; return safe(w.url) ? `<li><a href="${safe(w.url)}" ${out}>${inner}</a></li>` : `<li class="open"><div>${inner}</div></li>`; }).join("");
  [["#goPaper", links[0]], ["#goCode", links[1]]].forEach(([id, l]) => { if (l && safe(l.url)) { $(id).href = l.url; $(id).target = "_blank"; $(id).rel = "noopener"; } });
  $("#copy").onclick = async () => {
    try { await navigator.clipboard.writeText($("#bib").textContent); $("#copy").textContent = "Copied"; }
    catch { getSelection().selectAllChildren($("#bib")); $("#copy").textContent = "Selected, press Ctrl+C"; }
    setTimeout(() => { $("#copy").textContent = "Copy BibTeX"; }, 2200);
  };

  /* ---------- contributors: avatars, and one drawer with the details ---------- */
  const team = window.CONTENT.team, GROUNDS = ["#ffe600", "#19c8d8", "#ff5a6e", "#ffffff"];
  // Without a photo, each person gets a signal pattern grown from the letters of their name.
  const face = (p, i) => {
    if (p.photo) return `<img class="face" src="${safe(p.photo)}" alt="">`;
    const bg = GROUNDS[i % 4]; let seed = 0; for (const c of p.name) seed = (seed * 31 + c.codePointAt(0)) % 9973;
    let d = "";
    for (let r = 0; r < 8; r++) { let l = ""; for (let x = -4; x <= 154; x += 3) { const env = Math.exp(-(((x - 75 - 24 * Math.sin(seed + r * .5)) / 34) ** 2)); l += `${l ? "L" : "M"}${x} ${(40 + r * 14 - 30 * env * Math.abs(Math.sin(x * (.06 + seed % 7 * .014) + r * 1.1 + seed))).toFixed(1)}`; } d += `<path d="${l}V160H-4z" fill="${bg}" stroke="#111416" stroke-width="2.5"/>`; }
    return `<svg class="face" viewBox="0 0 150 150" preserveAspectRatio="xMidYMid slice" aria-hidden="true"><path d="M0 0h150v150H0z" fill="${bg}"/>${d}</svg>`;
  };
  const badge = p => p.badge === "diamond" ? '<svg class="badge" viewBox="0 0 32 28" aria-hidden="true"><path d="M8 2H24L30 10 16 26 2 10Z" fill="#7fe9f5"/><path d="M8 2 11 10H2ZM24 2 21 10H30Z" fill="#19c8d8"/><path d="M11 10H21L16 26Z" fill="#fff"/><path d="M8 2H24L30 10 16 26 2 10ZM2 10H30M8 2 11 10 16 2 21 10 24 2M11 10 16 26 21 10" fill="none" stroke="#111416" stroke-width="1.6" stroke-linejoin="round"/></svg>' : "";
  // Twinkling stars for sparkle: true. `rim` white ones sit on the border, `dust` small coloured ones lie behind the content.
  const glitter = (rim, dust) => {
    const star = (cls, x, y, size, color) => `<svg class="spark ${cls}" viewBox="-1 -1 22 22" style="left:${x.toFixed(1)}%;top:${y.toFixed(1)}%;width:${size.toFixed(1)}px;color:${color};animation-duration:${between(1.4, 3).toFixed(2)}s;animation-delay:-${between(0, 3).toFixed(2)}s"><path d="M10 0Q11 9 20 10 11 11 10 20 9 11 0 10 9 9 10 0Z"/></svg>`;
    let s = "";
    for (let i = 0; i < rim; i++) { const at = (i + Math.random() * .7) / rim * 4, k = at % 1 * 90 + 2; s += star("rim", ...[[k, 0], [100, k * .85], [k, 100], [0, k]][at | 0], between(11, 20), "#fff"); }
    for (let i = 0; i < dust; i++) s += star("dust", between(3, 97), between(5, 95), between(5, 12), `hsl(${Math.random() * 360 | 0} 95% 58%)`);
    return `<span class="glitter" aria-hidden="true">${s}</span>`;
  };
  const todo = '<p class="todo">To be added</p>', mail = u => /^[^/:]+@[^/]+$/.test(u) ? "mailto:" + u : u;
  const value = v => {
    if (Array.isArray(v)) { v = v.filter(Boolean); return v.length ? `<ul>${v.map(x => `<li>${esc(x)}</li>`).join("")}</ul>` : todo; }
    if (v && typeof v === "object") { v = Object.entries(v).filter(([, u]) => u && safe(mail(u))); return v.length ? `<p class="stack">${v.map(([n, u]) => `<a href="${safe(mail(u))}" ${out}>${esc(n)}</a>`).join("")}</p>` : todo; }
    return v ? `<p>${esc(v)}</p>` : todo;
  };
  const kind = v => Array.isArray(v) ? "has-list" : v && typeof v === "object" ? "has-links" : "has-text";
  $("#people").innerHTML = team.map((p, i) => `<button class="avatar${p.sparkle ? " shiny" : ""}" data-p="${i}" data-tip="${esc(p.name)}" aria-label="${esc(p.name)}" aria-expanded="false" aria-controls="person">${face(p, i)}${badge(p)}${[p.rank || []].flat().slice(0, 4).filter(safe).map((r, k, all) => `<img class="rank${all.length > 1 ? " at" + k : ""}" src="${safe(r)}" alt="">`).join("")}${p.sparkle ? glitter(8, 0) : ""}</button>`).join("");
  let openOne = -1;
  function show(i) {
    openOne = i;
    [...$("#people").children].forEach((b, k) => b.setAttribute("aria-expanded", k === i));
    $("#drawer").classList.toggle("open", i >= 0);
    if (i < 0) return;
    const p = team[i];
    const border = [...$("#person").querySelectorAll(":scope > .edge")];
    $("#person").innerHTML = `<div class="who"><h3>${esc(p.name)}</h3><p>${esc(p.role) || "Role to be added"}</p></div><div class="about">${Object.entries(p.details || {}).map(([h, v]) => `<section class="${kind(v)}"><h4>${esc(h)}</h4>${value(v)}</section>`).join("")}</div>`;
    $("#person").classList.toggle("shiny", !!p.sparkle);
    if (p.sparkle) $("#person").insertAdjacentHTML("beforeend", glitter(18, 34));
    $("#person").prepend(...border);
    if (!still) $("#person").animate([{ opacity: 0, transform: "translateX(-14px)" }, { opacity: 1, transform: "none" }], { duration: 380, easing: "cubic-bezier(.22,.8,.3,1)" });
  }
  document.addEventListener("click", e => {
    const el = e.target.closest("[data-p]"); if (!el) return;
    const i = +el.dataset.p, p = team[i];
    if (i === openOne) { fireworks.stop(); bigName.stop(); glitchSound.stop(); return show(-1); }   // closing is quiet
    if (p.fireworks) fireworks.start();
    if (p.bigName) bigName.show(p.name);
    if (p.glitchSound) glitchSound.play();
    show(i);
  });
}

/* ---------- boxes: drawn borders; the outer ones glitch now and then ---------- */
const boxes = new Map(), boxesInView = new Set();
{
  const NS = "http://www.w3.org/2000/svg";
  const make = (cls, n) => { const s = document.createElementNS(NS, "svg"); s.setAttribute("class", "edge " + cls); s.setAttribute("aria-hidden", "true"); for (let i = 0; i < n; i++) s.append(document.createElementNS(NS, "path")); return s; };
  const size = new ResizeObserver(list => list.forEach(({ target: el }) => {
    const b = boxes.get(el), w = el.offsetWidth, h = el.offsetHeight, c = b.sheet ? (innerWidth <= 560 ? 24 : 44) : 22; if (!w || !h) return;
    const d = b.sheet ? `M0 0H${w - c}L${w} ${c}V${h}H${c}L0 ${h - c}Z` : `M0 0H${w}V${h - c}L${w - c} ${h}H0Z`;
    b.fill.setAttribute("d", d); b.line.setAttribute("d", d); Object.assign(b, { w, h, corner: c });
  }));
  const view = new IntersectionObserver(list => list.forEach(e => boxesInView[e.isIntersecting ? "add" : "delete"](e.target)));
  document.querySelectorAll(".hero,.band:not(footer),.slab,.stage,figure,#person").forEach(el => {
    const back = make("back", 1), front = make("front", 1), sheet = el.matches(".hero,.band");
    const bars = sheet ? Array.from({ length: 6 }, () => front.appendChild(document.createElementNS(NS, "rect"))) : [];
    boxes.set(el, { fill: back.firstChild, line: front.firstChild, bars, sheet, busy: false });
    el.prepend(back, front); el.classList.add("framed"); size.observe(el); view.observe(el);
  });
}
/* One burst on an outer border: 3 to 6 thin neon lines, always horizontal, on one stretch of one side.
   Corners are kept clear, and only the part of the border that is on screen is used. */
function crackle(el) {
  const b = boxes.get(el); if (!b || !b.sheet || b.busy || !b.w || still) return;
  const box = el.getBoundingClientRect(), clear = b.corner + 34, ceiling = $(".nav").getBoundingClientRect().bottom + 14, floor = innerHeight - 14;
  const y0 = Math.max(clear, ceiling - box.top), y1 = Math.min(b.h - clear, floor - box.top), sides = [];
  if (y1 - y0 > 150) sides.push(["x", 0, y1 - y0], ["x", b.w, y1 - y0]);
  if (b.w > 2 * clear + 120) for (const y of [0, b.h]) if (box.top + y > ceiling && box.top + y < floor) sides.push(["y", y, b.w - 2 * clear]);
  if (!sides.length) return;
  let pick = Math.random() * sides.reduce((a, s) => a + s[2], 0), side = sides.find(s => (pick -= s[2]) < 0) || sides[0];
  const [axis, edge] = side, span = axis === "x" ? between(50, 130) : Math.min(b.w - 2 * clear, between(160, 340));
  const start = axis === "x" ? between(y0, y1 - span) : between(clear, b.w - clear - span);
  let left = between(6, 11) | 0; b.busy = true;
  (function step() {
    b.bars.forEach(r => { r.style.opacity = 0; });
    if (!left-- || still) { b.busy = false; return; }
    const n = between(3, 7) | 0;
    for (let i = 0; i < n; i++) {
      const r = b.bars[i], tall = between(2, 4.5), wide = axis === "x" ? between(14, 62) : between(.15, .5) * span;
      const inside = Math.min(wide * between(.3, .7), b.corner < 44 ? 11 : 40);   // never reaches the text
      const x = axis === "x" ? (edge ? edge - inside : inside - wide) : start + Math.random() * (span - wide);
      const y = axis === "x" ? start + (i + Math.random() * .7) * span / n : edge + between(-10, 8);
      for (const [k, v] of Object.entries({ x, y, width: wide, height: tall })) r.setAttribute(k, v.toFixed(1));
      r.style.color = neon(); r.style.opacity = 1;
    }
    setTimeout(step, between(45, 80));
  })();
}
if (LOOK.borderGlitch > 0) (function again() {
  setTimeout(() => {
    const list = [...boxesInView].filter(el => boxes.get(el).sheet && !el.closest(".rv"));
    if (list.length && !document.hidden) crackle(list[Math.random() * list.length | 0]);
    again();
  }, (450 + Math.random() * 1300) / LOOK.borderGlitch);
})();

/* ---------- parts appear as they scroll into view, once each ---------- */
const PARTS = ".band:not(footer),.head,.slab,.prose,.facts div,#scenes,.stage,.swap,.step>h3,.step>.say,.step>figure,.two>div,.ends>div,.own>*,.links>h3,.works li,.cite,.avatar";
const arrive = new IntersectionObserver(list => {
  let k = 0;
  for (const e of list) if (e.isIntersecting) appear(e.target, e.target.matches(".band") ? 0 : 120 + 75 * k++);
}, { rootMargin: "0px 0px -11% 0px" });
function appear(el, delay = 0) {
  if (!el.classList.contains("rv")) return;
  el.classList.remove("rv"); arrive.unobserve(el);
  if (still) return;
  const from = el.matches(".band") ? "0 90px" : el.matches(".step>figure") ? "48px 0" : el.matches(".step>.say,.step>h3") ? "-32px 0" : "0 36px";
  el.animate([{ opacity: 0, translate: from }, { opacity: 1, translate: "0 0" }], { duration: 750, delay, fill: "backwards", easing: "cubic-bezier(.2,.75,.25,1)" });
  el.querySelectorAll(".bar i").forEach((b, i) => b.animate([{ transform: "scaleX(0)" }, { transform: "none" }], { duration: 800, delay: delay + 200 + i * 70, fill: "backwards", easing: "cubic-bezier(.2,.75,.25,1)" }));
  if (boxes.has(el)) setTimeout(crackle, delay + 520, el);
}
function showAll() { document.querySelectorAll(".rv").forEach(el => el.classList.remove("rv")); arrive.disconnect(); }
if (!still) document.querySelectorAll(PARTS).forEach(el => { el.classList.add("rv"); arrive.observe(el); });
// reached by keyboard before it was scrolled to: show it at once
document.addEventListener("focusin", e => { for (let el = e.target.closest?.(".rv"); el; el = el.parentElement?.closest(".rv")) appear(el); });

/* ---------- which section is on screen ---------- */
{
  const mark = (links, root) => {
    const map = new Map(links.map(a => [document.querySelector(a.getAttribute("href")), a]));
    const inside = new Set();
    const io = new IntersectionObserver(list => {
      list.forEach(e => inside[e.isIntersecting ? "add" : "delete"](e.target));
      const now = [...map.keys()].filter(el => inside.has(el)).pop();
      if (now) links.forEach(a => a.classList.toggle("on", a === map.get(now)));
    }, { rootMargin: root });
    map.forEach((_, el) => io.observe(el));
  };
  $("#rail").innerHTML = [...document.querySelectorAll(".step")].map((s, i) => `<a href="#${s.id}"><i>${i + 1}</i>${s.querySelector("h3").textContent}</a>`).join("");
  mark([...document.querySelectorAll(".nav nav a")], "-40% 0px -55%"); mark([...$("#rail").children], "-30% 0px -60%");
}
