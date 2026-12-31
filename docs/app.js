"use strict";
/* Shared helpers, hero, pipeline player, links, contributors. Step figures are in steps.js. */
const $ = s => document.querySelector(s);
const C = { ink: "#f1edfb", soft: "#bdb4d8", line: "#453a75", night: "#17122e", dusk: "#211a40", panel: "#2a2250",
  yellow: "#f5e642", cyan: "#5fdbe2", pink: "#ff7a9f", alpha: "#a99a00", eegnet: "#0fa3b1", ubm_lr: "#f2487e", bands_lr: "#8d84b0", clench: "#8d84b0", own: "#a99a00" };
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
$("#motion").onclick = () => { still = !still; showMotion(); actors.forEach(a => a.dirty = true); };
showMotion();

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
  const body = (w, h, glow) => `<rect x="${-w / 2}" y="${-h}" width="${w}" height="${h}" rx="${w * .42}" fill="#d9d2ec"/><rect x="${-w / 2}" y="${-h}" width="${w * .42}" height="${h}" rx="${w * .2}" fill="#9d92c4"/><rect x="${w * .28}" y="${-h + 14}" width="4" height="${h - 28}" rx="2" fill="${glow}"/>`;
  const joint = r => `<circle r="${r}" fill="#efeaf9"/><path d="M0 ${-r}A${r} ${r} 0 0 0 0 ${r}A${r * 1.5} ${r * 1.5} 0 0 1 0 ${-r}" fill="#9d92c4"/><circle r="${r * .42}" fill="#2a2250"/><circle r="${r * .2}" fill="#f5e642"/>`;
  svg.innerHTML += `<g transform="translate(${x} ${y}) scale(${k})">
    <path d="M-74 0h148l-10-46h-128z" fill="#bdb3da"/><path d="M-74 0h62l-4-46h-48z" fill="#857ab0"/><rect x="14" y="-30" width="36" height="8" rx="2" fill="#2a2250"/>
    <rect x="-34" y="-84" width="68" height="44" rx="10" fill="#d9d2ec"/><rect x="-34" y="-84" width="26" height="44" rx="10" fill="#9d92c4"/>
    <g data-j transform="translate(0 -96)">${body(50, 158, "#5fdbe2")}
      <g data-j transform="translate(0 -158)">${body(42, 146, "#ff7a9f")}
        <g data-j transform="translate(0 -146)">${body(34, 78, "#f5e642")}
          <g transform="translate(0 -78)"><rect x="-21" y="-16" width="42" height="18" rx="5" fill="#857ab0"/>
            <g data-f><path d="M-19 -14v-28l9 -18v46z" fill="#efeaf9"/></g><g data-f><path d="M19 -14v-28l-9 -18v46z" fill="#bdb3da"/></g></g>
        ${joint(23)}</g>${joint(28)}</g>${joint(34)}</g>${front}</g>`;
  const g = [...svg.querySelectorAll("[data-j]")], f = [...svg.querySelectorAll("[data-f]")], at = [-96, -158, -146];
  return (a, open = 0) => {
    g.forEach((e, i) => e.setAttribute("transform", `translate(0 ${at[i]}) rotate(${a[i].toFixed(2)})`));
    f.forEach((e, i) => e.setAttribute("transform", `translate(${(i ? 1 : -1) * open * 12} 0)`));
  };
}

/* ---------- hero ---------- */
{
  $("#moon").innerHTML = `<defs><linearGradient id="mg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fdf6b8"/><stop offset="1" stop-color="#f3b98f"/></linearGradient><clipPath id="mc"><circle cx="410" cy="250" r="200"/></clipPath></defs>
    <circle cx="410" cy="250" r="200" fill="url(#mg)"/><g clip-path="url(#mc)" fill="#d99a86" opacity=".38"><circle cx="330" cy="180" r="52"/><circle cx="470" cy="130" r="30"/><circle cx="520" cy="270" r="66"/><circle cx="390" cy="330" r="36"/><circle cx="300" cy="300" r="22"/><circle cx="440" cy="215" r="16"/><path d="M210 250a200 200 0 0 0 400 0a215 215 0 0 1-400 0z"/></g>
    <circle cx="410" cy="250" r="224" fill="none" stroke="#f1edfb" stroke-opacity=".16" stroke-width="7"/>
    <circle id="ring" cx="410" cy="250" r="224" fill="none" stroke="#5fdbe2" stroke-width="7" stroke-linecap="round" pathLength="100" stroke-dasharray="0 200" transform="rotate(-90 410 250)"/>`;
  let r = 7; const rnd = () => (r = r * 16807 % 2147483647) / 2147483647;
  const row = (color, low, high, wide, lit) => {
    let s = "", w = "";
    for (let x = -20; x < 1620;) {
      const bw = wide * (.6 + rnd() * .9), h = low + (high - low) * rnd() ** 1.5, y = 420 - h, k = rnd();
      s += k < .3 ? `M${x} 420V${y + 26}L${x + bw * .55} ${y}H${x + bw}V420z` : k < .55 ? `M${x} 420V${y}h${bw * .4}v-24h${bw * .22}v24H${x + bw}V420z` : `M${x} 420V${y}H${x + bw}V420z`;
      if (lit) for (let wy = y + 40; wy < 410; wy += 15) for (let wx = x + 10; wx < x + bw - 12; wx += 13)
        if (rnd() < lit) w += `<rect x="${wx | 0}" y="${wy | 0}" width="7" height="5" fill="${["#f5e642", "#5fdbe2", "#ff7a9f", "#ffd3a8"][rnd() * 4 | 0]}" opacity="${(.45 + rnd() * .5).toFixed(2)}"/>`;
      x += bw + (rnd() < .2 ? 10 : 0);
    }
    return `<path d="${s}" fill="${color}"/>${w}`;
  };
  $("#city").innerHTML = row("#74356f", 150, 400, 64, 0) + row("#4a2762", 90, 290, 84, .05) + row("#251a45", 40, 190, 110, .1);
  const pose = makeArm($("#heroArm"), { x: 250, y: 640, k: 1, front: "" });
  $("#heroArm").insertAdjacentHTML("afterbegin", `<path d="M90 640h330v60H90z" fill="#17122e"/><path d="M90 640h330v9H90z" fill="#5a3a80"/><path d="M60 676h400v24H60z" fill="#120e25"/>`);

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
    g.lineWidth = 2.5; g.strokeStyle = C.yellow;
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
  const EDGES = [["band", "clean", C.cyan], ["clean", "read", C.cyan], ["read", "line", C.cyan], ["line", "gate", C.cyan], ["band", "jaw", C.pink], ["jaw", "jawline", C.pink], ["jawline", "gate", C.pink], ["band", "head", C.ink], ["head", "gate", C.ink], ["gate", "arm", C.yellow]];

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
        g.lineWidth = 2; g.strokeStyle = open ? p.color : C.line; g.globalAlpha = open ? .55 : 1; line(g, 21, k => p.pts[k][0], k => p.pts[k][1]); g.globalAlpha = 1;
        if (!open) continue;
        g.fillStyle = p.color;
        for (let k = 0; k < 2; k++) { const u = (flowT * .55 + k / 2) % 1, f = u * 19.99, q = p.pts[f | 0], z = p.pts[(f | 0) + 1], r = f % 1;
          g.globalAlpha = Math.min(1, u * 6, (1 - u) * 6); g.beginPath(); g.arc(q[0] + (z[0] - q[0]) * r, q[1] + (z[1] - q[1]) * r, 4, 0, 7); g.fill(); g.globalAlpha = 1; }
      } }
    // three tracks
    const { g, w, h } = b; g.clearRect(0, 0, w, h);
    const X = s => 9 + s / LEN * (w - 18), row = h / 3, n = scene.score.length;
    const win = scene.state.map(s => s.win > 0);
    for (let a = 0; a < n; a++) if (win[a] && !win[a - 1]) { let z = a; while (win[z]) z++; const from = a * HOP, to = Math.min(z * HOP, t); if (to > from) { g.fillStyle = "#5fdbe22e"; g.fillRect(X(from), 0, X(to) - X(from), h); } }
    [["Alpha score", scene.score, C.cyan, THR, .8, "your threshold", v => v], ["Jaw power", scene.power, C.pink, 8, 24, "8× resting level", v => v], ["Head movement", scene.motion, C.ink, 1, 2.4, "limit", v => v]].forEach(([name, data, color, thr, top, thrName], k) => {
      const base = row * (k + 1) - 8, Y = v => base - clamp(v / top) * (row - 34);
      g.strokeStyle = C.line; g.lineWidth = 1; g.beginPath(); g.moveTo(X(0), base); g.lineTo(X(LEN), base); g.stroke();
      g.strokeStyle = C.soft; g.lineWidth = 1.5; g.setLineDash([6, 4]); g.beginPath(); g.moveTo(X(0), Y(thr)); g.lineTo(X(LEN), Y(thr)); g.stroke(); g.setLineDash([]);
      g.lineWidth = 2; g.strokeStyle = color; g.globalAlpha = .28; line(g, n, a => X(a * HOP), a => Y(data[a])); g.globalAlpha = 1;
      line(g, i + 1, a => X(a * HOP), a => Y(data[a]));
      g.fillStyle = color; g.beginPath(); g.arc(X(t), Y(data[i]), 5, 0, 7); g.fill();
      label(g, name, X(0), row * k + 17, C.ink, "left", 600); label(g, thrName, X(LEN), row * k + 17, C.soft, "right");
    });
    g.strokeStyle = C.yellow; g.lineWidth = 1.5; g.beginPath(); g.moveTo(X(t), 0); g.lineTo(X(t), h); g.stroke();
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

  /* ---------- contributors ---------- */
  const team = window.CONTENT.team, GROUNDS = [["#5fdbe2", "#17122e"], ["#ff7a9f", "#17122e"], ["#f5e642", "#17122e"], ["#8d6fd6", "#f1edfb"]];
  // Without a photo, each person gets a signal pattern grown from the letters of their name.
  const face = (p, i) => {
    if (p.photo) return `<img class="face" src="${safe(p.photo)}" alt="">`;
    const [bg, fg] = GROUNDS[i % 4]; let seed = 0; for (const c of p.name) seed = (seed * 31 + c.codePointAt(0)) % 9973;
    let d = "";
    for (let r = 0; r < 9; r++) { let l = ""; for (let x = -4; x <= 204; x += 4) { const env = Math.exp(-(((x - 100 - 34 * Math.sin(seed + r * .5)) / 46) ** 2)); l += `${l ? "L" : "M"}${x} ${(34 + r * 13 - 30 * env * Math.abs(Math.sin(x * (.05 + seed % 7 * .012) + r * 1.1 + seed))).toFixed(1)}`; } d += `<path d="${l}V160H-4z" fill="${bg}" stroke="${fg}" stroke-width="2"/>`; }
    return `<svg class="face" viewBox="0 0 200 150" preserveAspectRatio="xMidYMid slice" aria-hidden="true"><path d="M0 0h200v150H0z" fill="${bg}"/>${d}</svg>`;
  };
  $("#people").innerHTML = team.map((p, i) => `<button class="card" data-p="${i}" aria-haspopup="dialog">${face(p, i)}<div><b>${esc(p.name)}</b><span>${esc(p.role || "Role to be added")}</span></div></button>`).join("");
  $("#authors").innerHTML = team.map((p, i) => `<button data-p="${i}" aria-haspopup="dialog">${esc(p.name)}</button>`).join(", ");
  const box = $("#person"), todo = '<span class="todo">To be added</span>';
  document.addEventListener("click", e => {
    const el = e.target.closest("[data-p]"); if (!el) return;
    const p = team[el.dataset.p], contacts = Object.entries(p.links || {}).filter(([, u]) => u && safe(u));
    box.innerHTML = `<div class="sheet">${face(p, +el.dataset.p)}<div><h2 id="pName">${esc(p.name)}</h2><p>${esc(p.role) || todo}${p.affiliation ? `, ${esc(p.affiliation)}` : ""}</p>
      <div><h3>About</h3><p>${esc(p.bio) || todo}</p></div><div><h3>Worked on</h3>${p.work?.length ? `<ul>${p.work.map(w => `<li>${esc(w)}</li>`).join("")}</ul>` : todo}</div>
      <div><h3>Find them</h3><p>${contacts.map(([n, u]) => `<a href="${safe(u.includes("@") && !/^mailto:/i.test(u) ? "mailto:" + u : u)}" ${out}>${esc(n)}</a>`).join(" &nbsp; ") || todo}</p></div>
      <div><button class="btn" data-close>Close</button></div></div></div>`;
    box.showModal();
  });
  box.onclick = e => { if (e.target === box || e.target.closest("[data-close]")) box.close(); };
}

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
