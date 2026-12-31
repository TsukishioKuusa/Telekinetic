"use strict";
/* The figure of each pipeline step, and the results charts. Uses the helpers in app.js. */
const D = window.DATA, THREE = ["alpha", "eegnet", "ubm_lr"];
const legend = (keys, names = NAMES) => `<ul class="legend">${keys.map(k => `<li><i style="background:${C[k]}"></i>${names[k]}</li>`).join("")}</ul>`;
/* One row per decoder: a dot on a 0.5 to 1 scale, with its interval if there is one. */
function dots(el, rows) {
  const at = v => clamp((v - .5) / .5) * 100;
  if (!el.children.length) el.innerHTML = rows.map(r => `<div class="dot-row" tabindex="0"><span class="dot-name"><i style="background:${C[r.k]}"></i>${NAMES[r.k]}</span><div class="track"><u style="background:${C[r.k]}"></u><i style="background:${C[r.k]}"></i></div><output></output></div>`).join("") + `<div class="axis"><span>0.5 coin flip</span><span>1 perfect</span></div>`;
  rows.forEach((r, i) => {
    const row = el.children[i], [bar, dot] = row.querySelector(".track").children;
    dot.style.left = at(r.v) + "%"; row.lastChild.textContent = r.v.toFixed(2);
    if (r.ci) { bar.style.left = at(r.ci[0]) + "%"; bar.style.width = at(r.ci[1]) - at(r.ci[0]) + "%"; }
    row.dataset.tip = `${NAMES[r.k]}: ${r.v.toFixed(2)}` + (r.ci ? `\n95% interval ${r.ci[0].toFixed(2)} to ${r.ci[1].toFixed(2)}` : "");
  });
}
/* Horizontal bars, zero based. */
function bars(rows, max, unit) {
  return rows.map(([k, v, name]) => `<div class="bar" tabindex="0" data-tip="${name || NAMES[k]}: ${v} ${unit}"><span>${name || NAMES[k]}</span><div><i style="width:${v / max * 100}%;background:${C[k]}"></i><b>${v}</b></div></div>`).join("");
}

/* 1. Headband */
{
  const SITES = [["TP9", 52, 196, "behind the left ear", 1], ["AF7", 98, 86, "on the left forehead", 0], ["AF8", 202, 86, "on the right forehead", 0], ["TP10", 248, 196, "behind the right ear", 1]];
  $("#scalp").innerHTML = `<path d="M132 34l18 -26l18 26" fill="#f6f8f5" stroke="#111416" stroke-width="2"/><path d="M36 146q-22 26 0 62M264 146q22 26 0 62" fill="none" stroke="#111416" stroke-width="2"/><ellipse cx="150" cy="164" rx="115" ry="136" fill="#f6f8f5" stroke="#111416" stroke-width="2"/>
    <path d="M52 196C54 120 74 88 98 86Q150 58 202 86C226 88 246 120 248 196" fill="none" stroke="#111416" stroke-width="13" stroke-linecap="round" opacity=".9"/>
    ${SITES.map(([n, x, y], i) => `<g class="site" data-i="${i}" tabindex="0" role="button" aria-label="${n}"><circle cx="${x}" cy="${y}" r="15" stroke="#111416" stroke-width="3"/><text x="${x + (i < 2 ? 1 : -1) * (i % 3 ? 8 : 25)}" y="${y + (i % 3 ? 40 : 7)}" text-anchor="${i % 3 ? "middle" : i ? "end" : "start"}">${n}</text></g>`).join("")}<text x="150" y="262" text-anchor="middle" style="font:19px var(--body);fill:#111416">Back of the head</text>`;
  let on = 0;
  const groups = [...document.querySelectorAll(".site")], b = board($("#four"));
  const pick = i => {
    on = i; const [n, , , where, ear] = SITES[i];
    groups.forEach((g, k) => { g.firstChild.setAttribute("fill", k === i ? "#ff3b55" : "#f3e11a"); g.firstChild.setAttribute("r", k === i ? 19 : 13); g.setAttribute("aria-pressed", k === i); });
    $("#siteSay").textContent = `${n} sits ${where}. ` + (ear ? "It is one of the two closest to the back of the head, where the alpha rhythm is strongest, and close to the jaw muscles. Both the alpha rule and the clench detector listen here." : "Close to the eyes, so blinks show up strongly. The alpha rule leaves it out. The learned decoders use all four channels.");
    dirty();
  };
  const dirty = act($("#four"), t => {
    const { g, w, h } = b; g.clearRect(0, 0, w, h);
    SITES.forEach(([n, , , , ear], i) => {
      const mid = h * (i + .5) / 4;
      g.strokeStyle = i === on ? C.pink : C.soft; g.globalAlpha = i === on ? 1 : .6; g.lineWidth = i === on ? 2.2 : 1.5;
      line(g, Math.ceil((w - 48) / 2) + 1, k => 48 + k * 2, k => {
        const s = k * 2 / 150 + t * .3, blink = ear ? 0 : 60 * Math.exp(-((((s % 2.7) - 1.4) / .09) ** 2));
        return mid - (eeg(s, { alpha: ear ? .5 + .5 * Math.sin(s * .8) : .12, seed: i * 1.3 }) + blink) * h / 1150;
      });
      g.globalAlpha = 1; label(g, n, 0, mid + 5, i === on ? C.ink : C.soft, "left", i === on ? 600 : 400);
    });
  });
  groups.forEach((g, i) => { g.onclick = () => pick(i); g.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(i); } }; });
  pick(0);
}

/* 2. Filters: real second-order sections run over a simulated recording */
{
  const FS = 256, N = FS * 14;
  const raw = Array.from({ length: N }, (_, i) => { const t = i / FS; return eeg(t, { alpha: .8, seed: 3 }) + 46 * Math.sin(1.1 * t) + 30 * Math.sin(2.6 * t + 1) + 17 * Math.sin(6.283 * 50 * t); });
  const pass = (x, type, f, q = .707) => { // RBJ biquad, causal
    const w = 2 * Math.PI * f / FS, c = Math.cos(w), a = Math.sin(w) / (2 * q), a0 = 1 + a;
    const [b0, b1, b2] = { hp: [(1 + c) / 2, -(1 + c), (1 + c) / 2], lp: [(1 - c) / 2, 1 - c, (1 - c) / 2], notch: [1, -2 * c, 1] }[type];
    let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    return x.map(v => { const y = (b0 * v + b1 * x1 + b2 * x2 + 2 * c * y1 - (1 - a) * y2) / a0; x2 = x1; x1 = v; y2 = y1; y1 = y; return y; });
  };
  const chain = (...f) => f.reduce((x, a) => pass(x, ...a), raw);
  const OUT = {
    eegnet: [chain(["notch", 50, 30], ["hp", 1, .54], ["hp", 1, 1.31], ["lp", 40, .54], ["lp", 40, 1.31]), "For EEGNet, only 1–40 Hz passes and a notch removes the mains frequency. Drift and hum are gone, the rhythm stays."],
    ubm_lr: [chain(["notch", 50, 30], ["notch", 60, 30], ["hp", .1], ["lp", 75]), "For Universal Brain the filter is wider, 0.1–75 Hz with notches at 50 and 60 Hz, close to what it was pretrained on. Slow drift largely stays. The signal is then resampled to 200 Hz and scaled per channel."],
    alpha: [raw, "The alpha rule skips this step. It compares two frequency bands inside the same window, so it works on the unfiltered signal."],
  };
  let data = raw; const b = board($("#clean"));
  const dirty = act($("#clean"), t => {
    const { g, w, h } = b, from = FS * 4 + (t * 34) % (N - FS * 8), cut = w * $("#wipe").value / 100, n = Math.ceil(w / 1.5) + 1;
    const val = (x, i) => { const p = from + i * 1.5 * (FS * 3 / Math.max(w, 420)), k = p | 0; return x[k] + (x[k + 1] - x[k]) * (p - k); };
    g.clearRect(0, 0, w, h); g.lineWidth = 1.8;
    [[raw, C.soft, 0, cut], [data, C.cyan, cut, w]].forEach(([x, color, a, z]) => {
      g.save(); g.beginPath(); g.rect(a, 0, z - a, h); g.clip(); g.strokeStyle = color;
      line(g, n, i => i * 1.5, i => h / 2 + 6 - val(x, i) * h / 330); g.restore();
    });
    g.strokeStyle = C.ink; g.lineWidth = 2; g.beginPath(); g.moveTo(cut, 0); g.lineTo(cut, h); g.stroke();
    if (cut > 60) label(g, "Raw", cut - 10, 16, C.ink, "right", 600);
    if (w - cut > 90) label(g, "Filtered", cut + 10, 16, C.ink, "left", 600);
  });
  $("#wipe").oninput = dirty;
  tabs($("#filters"), [["eegnet", "EEGNet"], ["ubm_lr", "Universal Brain"], ["alpha", "Alpha rule"]], k => { data = OUT[k][0]; $("#filterSay").textContent = OUT[k][1]; dirty(); });
}

/* 3. Windows */
{
  let len = 2, shown = 2; const b = board($("#windows"));
  const dirty = act($("#windows"), (t, dt) => {
    const { g, w, h } = b, SPAN = 8, X = s => s / SPAN * w; g.clearRect(0, 0, w, h);
    shown = dt ? ease(shown, len, dt, .25) : len;
    const steps = (SPAN - 4) / .5 + 1, beat = t * .55, k = (beat | 0) % steps, moved = 4 + (k + (k === steps - 1 ? 0 : smooth(beat % 1, .55, 1))) * .5;
    const top = h * .1, base = h * .74;
    g.fillStyle = "#fcee0a99"; g.fillRect(X(moved - shown), top, X(shown), base - top);
    g.strokeStyle = C.ink; g.lineWidth = 2; g.strokeRect(X(moved - shown), top, X(shown) - 1, base - top);
    g.strokeStyle = C.soft; g.lineWidth = 1.4; line(g, Math.ceil(w / 1.5), i => i * 1.5, i => (top + base) / 2 - eeg(i * 1.5 / w * SPAN, { alpha: smooth(i * 1.5 / w * SPAN, 3, 4.5), seed: 1 }) * h / 420);
    for (let i = 0; i < steps; i++) { const x = X(4 + i * .5), done = i <= k; g.fillStyle = done ? C.ink : C.line; g.beginPath(); g.arc(Math.min(x, w - 6), h * .84, done ? 5 : 4, 0, 7); g.fill(); }
    label(g, "A score every 0.5 s", 0, h * .84 + 5, C.soft);
    label(g, `${len} s window`, X(moved - shown / 2), top - 6 < 14 ? 15 : top - 6, C.ink, "center", 600);
  });
  tabs($("#lengths"), [["1", "1 second"], ["2", "2 seconds"], ["4", "4 seconds"]], k => { len = +k; dots($("#lengthDots"), THREE.map(d => ({ k: d, v: D.auroc[k].A_subject[d] }))); dirty(); }, 1);
}

/* 4. Decoders */
{
  const SAY = {
    alpha: `<p><b>A rule written by hand.</b> Close your eyes and a rhythm of 8–13 Hz grows at the back of the head. The score is the share of 4–30 Hz power that falls in that band, averaged over the two ear electrodes.</p><p>It has no trained weights, so nothing goes stale with a new person or headband. It fails where the rhythm is not visible, as for several people recording unsupervised at home.</p>`,
    eegnet: `<p><b>A small network, trained from scratch.</b> EEGNet learns its own frequency filters, then how to weigh the four electrodes, directly from labelled examples.</p><p>It is small enough to train on one person’s session, and it can learn that person’s talking and chewing as counter-examples. That fits its lead once the wearer has been recorded.</p>`,
    ubm_lr: `<p><b>A large model, used as it comes.</b> Meta trained Universal Brain on a large body of EEG. We freeze it and train only a small logistic regression on top.</p><p>It turns each half second of each electrode into a token. It has already met many kinds of EEG, which may be why it copes best with people it has never seen.</p>`,
  };
  let shut = true, mix = 1;
  const FIG = {
    alpha: `<canvas id="spec" role="img" aria-label="Simulated power spectrum with the 8 to 13 hertz band marked"></canvas><div class="row"><button class="btn" id="lids">Open the eyes</button><span id="ratio" role="status"></span></div><figcaption>Simulated spectrum. The score is the filled area divided by the whole 4–30 Hz area.</figcaption>`,
    eegnet: `<div class="net"><ol><li><b>Input</b><span>4 channels × 256 samples: one second, filtered to 1–40 Hz</span></li><li><b>Time filters</b><span>Learned filters find useful rhythms</span></li><li><b>Electrode weights</b><span>For each rhythm, learn which electrodes to trust</span></li><li><b>Combine</b><span>A compact convolution summarises the second</span></li><li><b>Score</b><span>Averaged over the 1 s parts of the window</span></li></ol></div><figcaption>Every layer is trained. One network takes about 45 seconds on a laptop processor.</figcaption>`,
    ubm_lr: `<div class="net"><div class="cells" aria-label="Sixteen tokens: four electrodes by four half seconds">${["TP9", "AF7", "AF8", "TP10"].map((n, r) => `<span>${n}</span>` + [0, 1, 2, 3].map(c => `<i style="animation-delay:${(c * .5 + r * .12).toFixed(2)}s"></i>`).join("")).join("")}</div><ol><li><b>Tokens</b><span>One per electrode and half second: 16 in a 2 s window</span></li><li class="frozen"><b>Encoder, frozen</b><span>Its weights never change</span></li><li><b>Average</b><span>One vector of 192 numbers per window</span></li><li><b>Logistic regression</b><span>The only trained part. Gives the score</span></li></ol></div><figcaption>The encoder needs about 29 ms per 2 s window on one processor thread.</figcaption>`,
  };
  function spectrum() {
    const c = $("#spec"), b = board(c);
    const P = f => 60 / (f + 2) + mix * 26 * Math.exp(-(((f - 10) / 1.15) ** 2)) + (1 - mix) * 2 * Math.exp(-(((f - 10) / 1.6) ** 2)) + 1.6 * Math.exp(-(((f - 20) / 4) ** 2));
    const area = (a, z) => { let s = 0; for (let f = a; f < z; f += .1) s += P(f) * .1; return s; };
    const dirty = act(c, (_, dt) => {
      mix = dt ? ease(mix, +shut, dt, .4) : +shut;
      const { g, w, h } = b, X = f => (f - 2) / 30 * w, Y = v => h - 26 - v / 34 * (h - 50); g.clearRect(0, 0, w, h);
      const fill = (a, z, color) => { g.fillStyle = color; g.beginPath(); g.moveTo(X(a), Y(0)); for (let f = a; f <= z + .01; f += .1) g.lineTo(X(f), Y(P(f))); g.lineTo(X(z), Y(0)); g.fill(); };
      fill(4, 30, "#d3d9d8"); fill(8, 13, C.yellow);
      g.strokeStyle = C.ink; g.lineWidth = 2; line(g, 301, i => X(2 + i / 10), i => Y(P(2 + i / 10)));
      g.strokeStyle = C.line; g.lineWidth = 1; g.beginPath(); g.moveTo(0, Y(0)); g.lineTo(w, Y(0)); g.stroke();
      [4, 8, 13, 20, 30].forEach(f => label(g, f + (f === 30 ? " Hz" : ""), X(f), h - 6, C.soft, "center"));
      label(g, "Alpha, 8–13 Hz", X(13) + 8, 34, C.ink, "left", 600);
      $("#ratio").textContent = `Alpha share ${(area(8, 13) / area(4, 30)).toFixed(2)}`;
    }, () => Math.abs(mix - +shut) > .004);
    $("#lids").onclick = () => { shut = !shut; $("#lids").textContent = shut ? "Open the eyes" : "Close the eyes"; dirty(); };
    $("#lids").textContent = shut ? "Open the eyes" : "Close the eyes";
  }
  tabs($("#decoders"), [["alpha", "Alpha rule"], ["eegnet", "EEGNet"], ["ubm_lr", "Universal Brain"]], k => {
    const old = $("#spec"); if (old) { actors.delete(old); seen.unobserve(old); }
    $("#decoderSay").innerHTML = SAY[k]; $("#decoderFig").innerHTML = `<div class="net">${FIG[k]}</div>`; if (k === "alpha") spectrum();
  });
}

/* 5. Threshold trade-off, measured */
{
  const H = 330, L = 48, B = 48, Y = v => H - B - v / .8 * (H - B - 12);
  let W = 560, design = "B_calibrated";
  const X = v => L + v / 2.6 * (W - L - 12);
  $("#trade").innerHTML = legend(THREE) + `<div class="plot"></div>`;
  const plot = $("#trade .plot");
  const draw = () => {
    const i = +$("#tradeAt").value, rows = THREE.map(k => [k, D.sweep[design][k][i]]);
    THREE.forEach(k => $(`[data-l=${k}]`).setAttribute("d", D.sweep[design][k].map((p, n) => `${n ? "L" : "M"}${X(p[1]).toFixed(1)} ${Y(p[2]).toFixed(1)}`).join("")));
    rows.forEach(([k, p]) => { const c = $(`[data-c=${k}]`); c.style.cx = X(p[1]) + "px"; c.style.cy = Y(p[2]) + "px"; c.dataset.tip = `${NAMES[k]}\n${(p[2] * 100).toFixed(0)}% carried out\n${p[1].toFixed(2)} unintended per minute`; });
    const level = rows[0][1][0]; $("#tradeOut").textContent = `at the ${level}th percentile${level === 95 ? " (our setting)" : ""}`;
    $("#tradeRead").innerHTML = `<div><span></span><span>Carried out</span><span>Unintended per min</span></div>` + rows.map(([k, p]) => `<div><span><i style="background:${C[k]}"></i>${NAMES[k]}</span><span>${(p[2] * 100).toFixed(0)}%</span><span>${p[1].toFixed(2)}</span></div>`).join("");
  };
  const frame = w => {
    W = w;
    plot.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Commands carried out against unintended commands per minute, one curve per decoder">
    ${[0, .2, .4, .6, .8].map(v => `<path d="M${L} ${Y(v)}H${W - 12}" stroke="${C.line}"/><text x="${L - 8}" y="${Y(v) + 5}" text-anchor="end">${v * 100 | 0}%</text>`).join("")}
    ${[0, 1, 2].map(v => `<text x="${X(v)}" y="${H - B + 20}" text-anchor="middle">${v}</text>`).join("")}<text x="${W - 12}" y="${H - 5}" text-anchor="end">Unintended per minute, eyes open</text><text x="${L + 6}" y="${Y(.8) + 18}">Commands carried out</text>
    ${THREE.map(k => `<path data-l="${k}" fill="none" stroke="${C[k]}" stroke-width="2" stroke-linejoin="round"/>`).join("")}${THREE.map(k => `<circle data-c="${k}" r="8" fill="${C[k]}" stroke="${C.ground}" stroke-width="2" style="transition:cx .5s var(--ease),cy .5s var(--ease)"/>`).join("")}</svg>`;
    draw();
  };
  frame(W); fitted(plot, frame);
  $("#tradeAt").oninput = draw;
  tabs($("#tradeTabs"), [["B_calibrated", "Calibrated on the person"], ["A_to_B", "Trained on other data"]], k => { design = k; draw(); });
}

/* 6. Clench detector: the project's rule on a simulated power trace */
{
  const b = board($("#jaw")), hist = Array(300).fill(1); let hits = [], push = 0, power = 1, acc = 0, check = 0, over = 0, T = 0, lock = 0;
  const dirty = act($("#jaw"), (_, dt) => {
    push = Math.max(0, push - dt); lock = Math.max(0, lock - dt); T += dt; acc += dt;
    power = ease(power, push ? 24 : 1, dt, push ? .06 : .16);
    while (acc >= .02) {
      acc -= .02; const v = power * (1 + .22 * noise(T * 3, 4)); hist.push(v); hist.shift(); hits = hits.map(x => x - 1).filter(x => x > -40);
      if ((check += .02) >= .125) { check = 0; over = v >= 8 ? over + 1 : 0; if (over === 2 && !lock) { hits.push(299); lock = .8; $("#jawSay").textContent = "Two checks above 8×: clench detected."; } }
    }
    const { g, w, h } = b, Y = v => h - 12 - Math.log2(Math.max(.5, v) * 2) / 6 * (h - 24), X = i => i / 299 * (w - 8); g.clearRect(0, 0, w, h);
    g.setLineDash([6, 4]); g.lineWidth = 1.5; g.strokeStyle = C.soft; g.beginPath(); g.moveTo(0, Y(8)); g.lineTo(w, Y(8)); g.stroke(); g.setLineDash([]);
    g.strokeStyle = C.pink; g.lineWidth = 2; line(g, 300, X, i => Y(hist[i]));
    hits.forEach(x => { g.fillStyle = C.yellow; g.beginPath(); g.arc(X(x), Y(hist[clamp(x, 0, 299)]), 6, 0, 7); g.fill(); g.strokeStyle = C.ink; g.stroke(); label(g, "Key 2", X(x) - 10, 18, C.ink, "right", 600); });
    label(g, "8× resting level", 0, Y(8) - 8); label(g, "At rest", 0, Y(1) - 14);
  }, () => push > 0 || power > 1.2 || (still && hits.length > 0));
  $("#jawBtn").onclick = () => { push = .55; dirty(); };

  const H = 240, L = 48, B = 48, lo = Math.log10(12), hi = Math.log10(5000), Y = v => H - B - v * (H - B - 14);
  fitted($("#clenchDots"), W => {
  const X = v => L + (Math.log10(v) - lo) / (hi - lo) * (W - L - 12);
  $("#clenchDots").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="group" aria-label="Share of clenches found against resting noise, 26 people">${[0, .5, 1].map(v => `<path d="M${L} ${Y(v)}H${W - 12}" stroke="${C.line}"/><text x="${L - 8}" y="${Y(v) + 5}" text-anchor="end">${v * 100}%</text>`).join("")}${[20, 100, 1000].map(v => `<text x="${X(v)}" y="${H - B + 20}" text-anchor="middle">${v.toLocaleString("en")}</text>`).join("")}<text x="${W - 12}" y="${H - 4}" text-anchor="end">Resting noise, µV² (log scale)</text><text x="${W - 12}" y="${Y(.5) - 8}" text-anchor="end">Clenches found</text>
    ${D.clench.map(([f, s]) => `<circle cx="${X(f).toFixed(1)}" cy="${Y(s).toFixed(1)}" r="6" fill="${C.pink}" stroke="${C.ground}" stroke-width="2" data-tip="${Math.round(s * 100)}% of clenches found\nresting noise ${Math.round(f)} µV²"/>`).join("")}</svg>`;
  });
}

/* 7. Head-movement check on our own recordings */
{
  const rows = ["own", "ubm_lr", "eegnet"], el = $("#veto");
  el.innerHTML = bars(rows.map(k => [k, D.pilot.free[k]]), 96, "unintended commands");
  tabs($("#vetoTabs"), [["free", "Check off"], ["veto", "Check on"]], m => rows.forEach((k, i) => {
    const v = D.pilot[m][k], r = el.children[i]; r.querySelector("i").style.width = v / 96 * 100 + "%"; r.querySelector("b").textContent = v; r.dataset.tip = `${NAMES[k]}: ${v} unintended commands`;
  }), 1);
}

/* 8. Arm server */
{
  const POSES = { home: [0, 0, 0, 0], ready: [0, -20, -30, 45], wave_left: [25, -20, -30, 45], wave_right: [-25, -20, -30, 45] };
  const DEMO = ["ready", "wave_left", "wave_right", "wave_left", "ready", "home"];
  const svg = $("#arm"), log = $("#log");
  svg.innerHTML = `<path d="M0 318h360v12H0z" fill="#b9c2c2"/>`;
  const pose = makeArm(svg, { x: 140, y: 318, k: .56 });
  svg.insertAdjacentHTML("beforeend", `<g transform="translate(306 262)"><circle r="38" fill="#f6f8f5"/><path d="M0 0L-14.8 -31.7A35 35 0 0 1 14.8 -31.7z" fill="#b9c2c2"/><path id="dial" d="M-3.500 0L0 -34L3.500 0z" fill="#111416"/><circle r="5" fill="#111416"/><text y="-50" text-anchor="middle" style="font:19px var(--body);fill:#111416">Base turn</text></g>`);
  const now = [0, 0, 0, 0]; let seq = 0, queue = [], linked = true, wait = 0;
  const lines = [];
  const write = s => { lines.push(s); log.textContent = lines.slice(-9).join("\n"); };
  write("Laptop connected.");
  const dirty = act(svg, (_, dt) => {
    if (queue.length) {
      const goal = POSES[queue[0]]; now.forEach((v, i) => { now[i] = ease(v, goal[i], dt, .32); });
      if (goal.every((v, i) => Math.abs(v - now[i]) < 1) && (wait += dt) > .25) { wait = 0; queue.shift(); if (!queue.length) write(`< {"seq": ${seq}, "status": "done"}`); }
    }
    pose([-now[1], -now[2], -now[3]], 1); $("#dial").setAttribute("transform", `rotate(${-now[0]})`);
  }, () => queue.length > 0);
  $("#send").onclick = () => {
    const n = seq + 1; write(`> {"seq": ${n}, "command": "demo"}`);
    if (queue.length) write(`< {"seq": ${n}, "status": "rejected", "reason": "busy"}`);
    else { seq = n; queue = [...DEMO]; write(`< {"seq": ${n}, "status": "started"}`); }
    dirty();
  };
  $("#cut").onclick = () => {
    linked = !linked; $("#send").disabled = !linked; $("#cut").textContent = linked ? "Cut the link" : "Reconnect";
    write(linked ? "Laptop connected." : queue.length ? "Link lost. The arm stops where it is." : "Link lost. The arm stays still."); if (!linked) queue = [];
  };
}

/* Results */
{
  const ALL = ["alpha", "bands_lr", "eegnet", "ubm_lr"];
  const DESIGNS = {
    A_subject: ["A new person", "Trained on other people, tested on someone never seen. Universal Brain is highest on average. Its lead over the alpha rule holds after correction for multiple tests; its lead over EEGNet does not."],
    A_session: ["A new session", "Trained on the same person’s earlier sessions. The three trained decoders are close, all above the alpha rule in these mostly unsupervised home recordings."],
    B_calibrated: ["After calibration", "Calibrated on one recording of the person, in a laboratory. The alpha rule and Universal Brain are level."],
    A_to_B: ["A new dataset", "Trained on dataset A only, tested on B. The alpha rule wins clearly: it has no weights to carry over wrongly."],
  };
  tabs($("#designs"), Object.entries(DESIGNS).map(([k, v]) => [k, v[0]]), k => {
    dots($("#auroc"), ALL.map(d => ({ k: d, v: D.auroc["2"][k][d], ci: D.ci[k][d] })));
    $("#designSay").textContent = `${DESIGNS[k][1]} ${D.people[k]} people; pale bars are 95% intervals.`;
  });
  const T = D.twokey, order = ["clench", "alpha", "eegnet", "ubm_lr"], name = k => k === "clench" ? "Clench only" : NAMES[k];
  $("#both").innerHTML = `<h4>Commands carried out, of ${T.cues} (more is better)</h4>${bars(order.map(k => [k, T.done[k], name(k)]), 520, "of 520 carried out")}<h4>Unintended commands (fewer is better)</h4>${bars(order.map(k => [k, T.unintended[k], name(k)]), 230, "unintended commands")}`;
  $("#table").innerHTML = `<thead><tr><th>AUROC, 2 s windows</th>${ALL.map(k => `<th>${NAMES[k]}</th>`).join("")}</tr></thead><tbody>${Object.entries(DESIGNS).map(([d, v]) => `<tr><th>${v[0]}</th>${ALL.map(k => `<td>${D.auroc["2"][d][k].toFixed(2)}<small>${D.ci[d][k].map(x => x.toFixed(2)).join(" to ")}</small></td>`).join("")}</tr>`).join("")}</tbody>`;
}
