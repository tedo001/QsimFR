/* QsimFR Studio front end: dependency-free circuit composer and result views. */
"use strict";
(() => {
  const SVGNS = "http://www.w3.org/2000/svg";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

  // ------------------------------------------------------------------ DOM helpers
  function svg(tag, attrs = {}, parent = null) {
    const n = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  }
  function h(tag, attrs = {}, ...children) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "class") n.className = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) {
      if (c === null || c === undefined || c === false) continue;
      n.appendChild(typeof c === "string" || typeof c === "number" ? document.createTextNode(String(c)) : c);
    }
    return n;
  }
  function stext(parent, x, y, str, attrs = {}) {
    const t = svg("text", { x, y, ...attrs }, parent);
    t.textContent = str;
    return t;
  }
  const cssVar = (name) => getComputedStyle(document.body).getPropertyValue(name).trim();
  const clear = (n) => { while (n.firstChild) n.removeChild(n.firstChild); return n; };
  const fmt = (v, d = 3) => {
    if (v === null || v === undefined || Number.isNaN(v)) return "–";
    const a = Math.abs(v);
    if (a < 1e-12) return (0).toFixed(d);
    if (a >= 1e4 || a < 10 ** -d) return Number(v).toExponential(2);
    const t = Number(v).toFixed(d);
    return /^-0\.?0*$/.test(t) ? t.slice(1) : t;
  };
  const fmtInt = (v) => Number(v).toLocaleString("en-US");

  // ------------------------------------------------------------------ colour maths (OKLab interpolation)
  function hexToRgb(hex) {
    const m = hex.replace("#", "");
    return [0, 2, 4].map((i) => parseInt(m.slice(i, i + 2), 16) / 255);
  }
  const toLin = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  const toGam = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
  function rgbToOklab([r, g, b]) {
    [r, g, b] = [toLin(r), toLin(g), toLin(b)];
    const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
    const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
    const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
    return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
      1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
      0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
  }
  function oklabToHex([L, a, b]) {
    const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
    const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
    const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
    const rgb = [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
      -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
      -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s];
    return "#" + rgb.map((c) => Math.round(Math.min(1, Math.max(0, toGam(c))) * 255).toString(16).padStart(2, "0")).join("");
  }
  function mix(c1, c2, t) {
    const a = rgbToOklab(hexToRgb(c1)), b = rgbToOklab(hexToRgb(c2));
    return oklabToHex(a.map((v, i) => v + (b[i] - v) * t));
  }
  const luminance = (hex) => {
    const [r, g, b] = hexToRgb(hex).map(toLin);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const inkOn = (hex) => (luminance(hex) > 0.35 ? "#0b0b0b" : "#ffffff");
  function diverging(v, lo, hi) {  // gray midpoint at the centre of [lo, hi]
    const mid = (lo + hi) / 2, half = (hi - lo) / 2 || 1;
    const t = Math.max(-1, Math.min(1, (v - mid) / half));
    return t < 0 ? mix(cssVar("--div-mid"), cssVar("--div-neg"), -t) : mix(cssVar("--div-mid"), cssVar("--div-pos"), t);
  }
  const sequential = (t) => mix(cssVar("--seq-100"), cssVar("--seq-700"), Math.max(0, Math.min(1, t)));

  // ------------------------------------------------------------------ tooltip
  const tip = $("#tooltip");
  function showTip(evt, title, rows) {
    clear(tip);
    if (title) tip.appendChild(h("div", { class: "t-title" }, title));
    for (const r of rows) {
      const row = h("div", { class: "t-row" });
      if (r.color) row.appendChild(h("span", { class: "t-key", style: `background:${r.color}` }));
      row.appendChild(h("span", { class: "t-val" }, r.value));
      if (r.name) row.appendChild(h("span", { class: "t-name" }, r.name));
      tip.appendChild(row);
    }
    tip.hidden = false;
    const pad = 14, w = tip.offsetWidth, ht = tip.offsetHeight;
    let x = evt.clientX + pad, y = evt.clientY + pad;
    if (x + w > window.innerWidth - 8) x = evt.clientX - w - pad;
    if (y + ht > window.innerHeight - 8) y = evt.clientY - ht - pad;
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }
  const hideTip = () => { tip.hidden = true; };
  function focusTip(node, title, rows) {
    node.setAttribute("tabindex", "0");
    node.addEventListener("focus", () => {
      const r = node.getBoundingClientRect();
      showTip({ clientX: r.right, clientY: r.top }, title, rows);
    });
    node.addEventListener("blur", hideTip);
  }

  // ------------------------------------------------------------------ chart cards
  function chartCard(container, { title, subtitle, legend, table, draw, ariaLabel }) {
    clear(container);
    const head = h("div", { class: "card-head" }, h("h3", {}, title));
    const toggle = h("button", { type: "button", class: "ghost", "aria-pressed": "false" }, "Table");
    head.appendChild(toggle);
    container.appendChild(head);
    if (subtitle) container.appendChild(h("p", { class: "card-sub" }, subtitle));
    if (legend && legend.length) {
      const lg = h("div", { class: "legend" });
      for (const it of legend) {
        const key = it.kind === "line" ? h("span", { class: "line", style: `background:${it.color}` })
          : it.kind === "shape" ? it.node : h("span", { class: "swatch", style: `background:${it.color}` });
        lg.appendChild(h("span", { class: "key" }, key, it.name));
      }
      container.appendChild(lg);
    }
    const chart = h("div", { class: "chart", role: "img", "aria-label": ariaLabel || title });
    const tableWrap = h("div", { class: "table-wrap", hidden: true });
    container.appendChild(chart);
    container.appendChild(tableWrap);
    if (table) {
      const t = h("table", { class: "data" });
      t.appendChild(h("thead", {}, h("tr", {}, table.columns.map((c) => h("th", {}, c)))));
      const tb = h("tbody");
      for (const row of table.rows) tb.appendChild(h("tr", {}, row.map((c) => h("td", {}, String(c)))));
      t.appendChild(tb);
      tableWrap.appendChild(t);
    }
    toggle.addEventListener("click", () => {
      const on = toggle.getAttribute("aria-pressed") !== "true";
      toggle.setAttribute("aria-pressed", String(on));
      tableWrap.hidden = !on;
      chart.hidden = on;
    });
    draw(chart);
    return chart;
  }

  function niceTicks(lo, hi, count = 5) {
    if (lo === hi) { hi = lo + 1; }
    const span = hi - lo, step0 = span / count, mag = 10 ** Math.floor(Math.log10(step0));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count) || 10 * mag;
    const ticks = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) ticks.push(+v.toFixed(12));
    return ticks;
  }
  const chartWidth = (div) => Math.max(320, Math.min(900, div.clientWidth || div.parentElement.clientWidth || 640));

  function roundedBar(x, y0, y1, w) {  // 4px rounded data end, square at the baseline
    const up = y1 < y0, len = Math.abs(y1 - y0), r = Math.min(4, len, w / 2);
    if (len < 0.5) return `M${x},${y0}h${w}`;
    if (up) return `M${x},${y0}V${y1 + r}Q${x},${y1} ${x + r},${y1}H${x + w - r}Q${x + w},${y1} ${x + w},${y1 + r}V${y0}Z`;
    return `M${x},${y0}V${y1 - r}Q${x},${y1} ${x + r},${y1}H${x + w - r}Q${x + w},${y1} ${x + w},${y1 - r}V${y0}Z`;
  }

  function barChart(div, { categories, series, yTitle, yFormat = (v) => fmt(v, 2), height = 220, symmetric = false }) {
    const W = chartWidth(div), H = height, m = { l: 52, r: 12, t: 10, b: 28 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const all = series.flatMap((s) => s.values);
    let lo = Math.min(0, ...all), hi = Math.max(0, ...all);
    if (symmetric) { const a = Math.max(Math.abs(lo), Math.abs(hi)) || 1; lo = -a; hi = a; }
    if (hi === lo) hi = lo + 1;
    const ticks = niceTicks(lo, hi, 4);
    lo = Math.min(lo, ticks[0]); hi = Math.max(hi, ticks[ticks.length - 1]);
    const y = (v) => m.t + ph - ((v - lo) / (hi - lo)) * ph;
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H }, div);
    for (const t of ticks) {
      svg("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), class: "gridline" }, root);
      stext(root, m.l - 6, y(t), yFormat(t), { "text-anchor": "end", "dominant-baseline": "middle", class: "tick" });
    }
    if (yTitle) stext(root, 12, m.t + ph / 2, yTitle, { transform: `rotate(-90 12 ${m.t + ph / 2})`, "text-anchor": "middle" });
    const band = pw / Math.max(1, categories.length), k = series.length, gap = 2;
    const barW = Math.max(1, Math.min(24, (band * 0.72 - gap * (k - 1)) / k));
    const groupW = barW * k + gap * (k - 1);
    const labelStep = Math.max(1, Math.ceil(44 / band));
    const groups = [];
    categories.forEach((cat, i) => {
      const g = svg("g", { class: "mark" }, root);
      groups.push(g);
      const x0 = m.l + i * band + (band - groupW) / 2;
      series.forEach((s, j) => {
        const v = s.values[i];
        svg("path", { d: roundedBar(x0 + j * (barW + gap), y(0), y(v), barW), fill: s.color }, g);
      });
      if (i % labelStep === 0) stext(root, m.l + i * band + band / 2, H - m.b + 16, cat, { "text-anchor": "middle", class: "tick" });
      const hit = svg("rect", { x: m.l + i * band, y: m.t, width: band, height: ph, fill: "transparent" }, root);
      const rows = series.map((s) => ({ color: s.color, value: yFormat(s.values[i]), name: s.name }));
      hit.addEventListener("pointermove", (e) => {
        groups.forEach((gg, gi) => gg.classList.toggle("dim", gi !== i));
        showTip(e, cat, rows);
      });
      hit.addEventListener("pointerleave", () => { groups.forEach((gg) => gg.classList.remove("dim")); hideTip(); });
      focusTip(hit, cat, rows);
    });
    svg("line", { x1: m.l, x2: W - m.r, y1: y(0), y2: y(0), class: "baseline" }, root);
    return root;
  }

  function lineChart(div, { x, series, logY = false, xTitle, yTitle, yFormat = (v) => fmt(v, 3), xFormat = (v) => String(v), height = 230, yDomain }) {
    const W = chartWidth(div), H = height, m = { l: 56, r: 90, t: 12, b: 40 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const tf = logY ? (v) => Math.log10(Math.max(v, 1e-300)) : (v) => v;
    const vals = series.flatMap((s) => s.values.filter((v) => v !== null && Number.isFinite(v)).map(tf));
    let lo = yDomain ? tf(yDomain[0]) : Math.min(...vals), hi = yDomain ? tf(yDomain[1]) : Math.max(...vals);
    if (!logY && !yDomain) { lo = Math.min(lo, 0 <= lo && lo < hi * 0.3 ? 0 : lo); }
    if (hi === lo) { hi += 1; lo -= logY ? 1 : 0; }
    let ticks;
    if (logY) { ticks = []; for (let e = Math.floor(lo); e <= Math.ceil(hi); e++) ticks.push(e); lo = ticks[0]; hi = ticks[ticks.length - 1]; }
    else { ticks = niceTicks(lo, hi, 4); lo = Math.min(lo, ticks[0]); hi = Math.max(hi, ticks[ticks.length - 1]); }
    const xlo = Math.min(...x), xhi = Math.max(...x);
    const xs = (v) => m.l + (xhi === xlo ? pw / 2 : ((v - xlo) / (xhi - xlo)) * pw);
    const ys = (v) => m.t + ph - ((tf(v) - lo) / (hi - lo)) * ph;
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H }, div);
    for (const t of ticks) {
      const yy = m.t + ph - ((t - lo) / (hi - lo)) * ph;
      svg("line", { x1: m.l, x2: m.l + pw, y1: yy, y2: yy, class: "gridline" }, root);
      stext(root, m.l - 6, yy, logY ? `1e${t}` : yFormat(t), { "text-anchor": "end", "dominant-baseline": "middle", class: "tick" });
    }
    svg("line", { x1: m.l, x2: m.l + pw, y1: m.t + ph, y2: m.t + ph, class: "baseline" }, root);
    const intX = x.every(Number.isInteger);
    const xticks = x.length <= 12 ? x : niceTicks(xlo, xhi, 6).filter((v) => v >= xlo && v <= xhi && (!intX || Number.isInteger(v)));
    for (const t of xticks) stext(root, xs(t), H - m.b + 16, xFormat(t), { "text-anchor": "middle", class: "tick" });
    if (xTitle) stext(root, m.l + pw / 2, H - 6, xTitle, { "text-anchor": "middle" });
    if (yTitle) stext(root, 12, m.t + ph / 2, yTitle, { transform: `rotate(-90 12 ${m.t + ph / 2})`, "text-anchor": "middle" });
    const markers = x.length <= 16;
    const ends = [];
    for (const s of series) {
      const pts = x.map((xv, i) => [xs(xv), s.values[i]]).filter((p) => p[1] !== null && Number.isFinite(p[1]));
      const d = pts.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(2)},${ys(p[1]).toFixed(2)}`).join("");
      svg("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round", class: "mark" }, root);
      if (markers) for (const p of pts) svg("circle", { cx: p[0], cy: ys(p[1]), r: 4, fill: s.color, stroke: cssVar("--surface-1"), "stroke-width": 2 }, root);
      const last = pts[pts.length - 1];
      if (last) ends.push({ y: ys(last[1]), x: last[0], name: s.name });
    }
    ends.sort((a, b) => a.y - b.y);
    const apart = ends.every((e, i) => i === 0 || e.y - ends[i - 1].y >= 14);
    if (series.length > 1 && series.length <= 4 && apart) {
      for (const e of ends) stext(root, e.x + 8, e.y, e.name, { "dominant-baseline": "middle", class: "end-label" });
    }
    const cross = svg("line", { y1: m.t, y2: m.t + ph, class: "crosshair", visibility: "hidden" }, root);
    const overlay = svg("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent" }, root);
    overlay.addEventListener("pointermove", (e) => {
      const r = root.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W;
      let best = 0;
      x.forEach((xv, i) => { if (Math.abs(xs(xv) - px) < Math.abs(xs(x[best]) - px)) best = i; });
      cross.setAttribute("x1", xs(x[best])); cross.setAttribute("x2", xs(x[best])); cross.setAttribute("visibility", "visible");
      showTip(e, `${xTitle || "x"} ${xFormat(x[best])}`, series.map((s) => ({ color: s.color, value: yFormat(s.values[best]), name: s.name })));
    });
    overlay.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
    return root;
  }

  function heatmap(div, { matrix, rowLabels, colLabels, lo, hi, color, valueFormat = (v) => fmt(v, 3), cellTitle, maxSize = 420 }) {
    const R = matrix.length, C = matrix[0].length;
    const showLabels = R <= 16;
    const m = { l: showLabels ? 52 : 12, t: showLabels ? 44 : 12, r: 8, b: 8 };
    const cell = Math.max(4, Math.min(36, Math.floor((Math.min(maxSize, chartWidth(div)) - m.l - m.r) / C)));
    const gap = cell >= 12 ? 2 : 1;
    const W = m.l + C * cell + m.r, H = m.t + R * cell + m.b;
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, style: `max-width:${W}px` }, div);
    if (showLabels) {
      rowLabels.forEach((l, i) => stext(root, m.l - 6, m.t + i * cell + cell / 2, l, { "text-anchor": "end", "dominant-baseline": "middle", class: "tick" }));
      colLabels.forEach((l, j) => {
        const cx = m.l + j * cell + cell / 2, cy = m.t - 6;
        stext(root, cx, cy, l, { "text-anchor": "start", transform: `rotate(-60 ${cx} ${cy})`, class: "tick" });
      });
    }
    for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) {
      const v = matrix[i][j];
      const rect = svg("rect", { x: m.l + j * cell + gap / 2, y: m.t + i * cell + gap / 2, width: cell - gap, height: cell - gap, rx: cell >= 12 ? 2 : 0, fill: color(v), class: "mark" }, root);
      const title = cellTitle ? cellTitle(i, j) : `${rowLabels[i]} · ${colLabels[j]}`;
      rect.addEventListener("pointermove", (e) => { rect.setAttribute("stroke", cssVar("--text-primary")); showTip(e, title, [{ value: valueFormat(v) }]); });
      rect.addEventListener("pointerleave", () => { rect.removeAttribute("stroke"); hideTip(); });
    }
    const leg = h("div", { class: "scale-legend" });
    const stops = [0, 0.25, 0.5, 0.75, 1].map((t) => `${color(lo + t * (hi - lo))} ${t * 100}%`).join(",");
    leg.append(h("span", {}, valueFormat(lo)), h("span", { class: "bar", style: `background:linear-gradient(90deg,${stops})` }), h("span", {}, valueFormat(hi)));
    div.appendChild(leg);
    return root;
  }

  function tiles(container, items) {
    clear(container);
    for (const it of items) {
      container.appendChild(h("div", { class: "tile" }, h("div", { class: "label" }, it.label), h("div", { class: "value" }, it.value),
        it.sub ? h("div", { class: "sub" }, it.sub) : null));
    }
  }

  // ------------------------------------------------------------------ API
  async function api(path, body) {
    const res = await fetch(path, body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    const doc = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(doc.error || (doc.detail && JSON.stringify(doc.detail)) || `HTTP ${res.status}`);
    return doc;
  }
  function setStatus(msg, error = false) {
    const s = $("#status");
    s.textContent = msg;
    s.classList.toggle("error", error);
  }

  // ------------------------------------------------------------------ state
  const CONTROLLED = { cx: 1, cy: 1, cz: 1, ch: 1, crx: 1, cry: 1, crz: 1, cp: 1, ccx: 2, cswap: 1 };
  const LABEL = { sdg: "S†", tdg: "T†", sx: "√X", u3: "U", p: "P", iswap: "iSW" };
  const EXTRA_TOOLS = [
    { name: "measure", group: "other", num_qubits: 1, num_params: 0, label: "M" },
    { name: "reset", group: "other", num_qubits: 1, num_params: 0, label: "|0⟩" },
    { name: "barrier", group: "other", num_qubits: 1, num_params: 0, label: "▏" },
  ];
  const state = {
    n: 3,
    ops: [
      { type: "gate", name: "h", qubits: [0], params: [] },
      { type: "gate", name: "cx", qubits: [0, 1], params: [] },
      { type: "gate", name: "ry", qubits: [2], params: ["theta"] },
      { type: "gate", name: "cz", qubits: [1, 2], params: [] },
      { type: "gate", name: "rx", qubits: [0], params: ["0.5*theta"] },
    ],
    bindings: { theta: 0.6 },
    parameters: ["theta"],
    gates: {},
    tool: null,
    pending: [],
    selected: null,
    target: "ideal",
    qasmOverride: null,
    last: null,
    tab: "state",
    topoMetric: "readout_error",
    diag: null,
    pipe: null,
  };

  // ------------------------------------------------------------------ composer
  const COL_W = 54, ROW_H = 46, LEFT = 46, TOP = 18;
  function layout(ops) {
    const next = new Array(state.n).fill(0), cols = [];
    for (const op of ops) {
      const lo = Math.min(...op.qubits), hi = Math.max(...op.qubits);
      let c = 0;
      for (let q = lo; q <= hi; q++) c = Math.max(c, next[q]);
      for (let q = lo; q <= hi; q++) next[q] = c + 1;
      cols.push(c);
    }
    return { cols, width: Math.max(0, ...next) };
  }
  const paramText = (p) => (typeof p === "number" ? (Math.abs(p) < 1e-3 && p !== 0 ? p.toExponential(1) : p.toFixed(2)) : String(p));

  function drawCircuit() {
    const root = $("#circuit");
    clear(root);
    const { cols, width } = layout(state.ops);
    const W = LEFT + (width + 2) * COL_W + 20, H = TOP + state.n * ROW_H + 8;
    root.setAttribute("width", W); root.setAttribute("height", H); root.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const yq = (q) => TOP + q * ROW_H + ROW_H / 2, xc = (c) => LEFT + c * COL_W + COL_W / 2;
    for (let q = 0; q < state.n; q++) {
      stext(root, 8, yq(q), `q${q}`, { "dominant-baseline": "middle", class: "qlabel" });
      svg("line", { x1: LEFT - 6, x2: W - 10, y1: yq(q), y2: yq(q), class: "wire" }, root);
      const hit = svg("rect", { x: LEFT - 6, y: yq(q) - ROW_H / 2 + 2, width: W - LEFT - 4, height: ROW_H - 4, class: "hit" }, root);
      hit.addEventListener("click", () => placeOn(q));
    }
    state.ops.forEach((op, idx) => drawOp(root, op, idx, xc(cols[idx]), yq));
    if (state.pending.length) {
      for (const q of state.pending) svg("circle", { cx: xc(width), cy: yq(q), r: 14, class: "pending" }, root);
    }
    if (!state.qasmOverride) $("#qubit-label").textContent = `${state.n} qubit${state.n === 1 ? "" : "s"}`;
  }

  function rowAt(root, evt) {
    const r = root.getBoundingClientRect();
    const y = ((evt.clientY - r.top) / r.height) * Number(root.getAttribute("height"));
    return Math.max(0, Math.min(state.n - 1, Math.floor((y - TOP) / ROW_H)));
  }

  function gateBox(g, x, y, label, sub) {
    const w = sub ? 46 : 34;
    svg("rect", { x: x - w / 2, y: y - 16, width: w, height: 32, rx: 4, class: "box" }, g);
    stext(g, x, sub ? y - 6 : y, label);
    if (sub) stext(g, x, y + 8, sub.length > 7 ? sub.slice(0, 6) + "…" : sub, { style: "font-size:9px" });
  }

  function drawOp(root, op, idx, x, yq) {
    const g = svg("g", { class: "gate" + (state.selected === idx ? " selected" : "") }, root);
    g.addEventListener("click", (e) => {
      e.stopPropagation();
      if (state.tool) placeOn(rowAt(root, e));  // with a tool active, a click anywhere on a row places
      else select(idx);
    });
    const qs = op.qubits, lo = Math.min(...qs), hi = Math.max(...qs);
    svg("rect", { x: x - 24, y: yq(lo) - 20, width: 48, height: yq(hi) - yq(lo) + 40, rx: 6, class: "sel" }, g);
    if (op.type === "measure") { gateBox(g, x, yq(qs[0]), "M", `→c${qs[0]}`); return; }
    if (op.type === "reset") { gateBox(g, x, yq(qs[0]), "|0⟩"); return; }
    if (op.type === "barrier") {
      svg("line", { x1: x, x2: x, y1: yq(lo) - 18, y2: yq(hi) + 18, class: "ink", "stroke-dasharray": "4 3" }, g);
      return;
    }
    const name = op.name, nc = CONTROLLED[name] || 0, sub = op.params.length ? op.params.map(paramText).join(",") : null;
    if (qs.length > 1) svg("line", { x1: x, x2: x, y1: yq(lo), y2: yq(hi), class: "ink" }, g);
    for (let i = 0; i < nc; i++) svg("circle", { cx: x, cy: yq(qs[i]), r: 5, class: "dot" }, g);
    const targets = qs.slice(nc);
    const base = nc ? name.slice(name === "ccx" ? 2 : 1) : name;
    if (base === "x" && nc) {
      const ty = yq(targets[0]);
      svg("circle", { cx: x, cy: ty, r: 11, class: "ink", fill: cssVar("--gate-bg") }, g);
      svg("line", { x1: x - 11, x2: x + 11, y1: ty, y2: ty, class: "ink" }, g);
      svg("line", { x1: x, x2: x, y1: ty - 11, y2: ty + 11, class: "ink" }, g);
    } else if (base === "z" && nc) {
      svg("circle", { cx: x, cy: yq(targets[0]), r: 5, class: "dot" }, g);
    } else if (base === "swap") {
      for (const t of targets) {
        const ty = yq(t);
        svg("line", { x1: x - 7, x2: x + 7, y1: ty - 7, y2: ty + 7, class: "ink" }, g);
        svg("line", { x1: x - 7, x2: x + 7, y1: ty + 7, y2: ty - 7, class: "ink" }, g);
      }
    } else {
      const label = (LABEL[base] || base.toUpperCase());
      for (const t of targets) gateBox(g, x, yq(t), label, sub);
    }
    const title = `${name}(${op.params.map(paramText).join(", ")}) q[${qs.join(", ")}]`;
    g.addEventListener("pointermove", (e) => showTip(e, null, [{ value: title }]));
    g.addEventListener("pointerleave", hideTip);
  }

  function toolInfo(name) { return state.gates[name] || EXTRA_TOOLS.find((t) => t.name === name); }

  function placeOn(q) {
    if (!state.tool) { select(null); return; }
    const info = toolInfo(state.tool);
    if (state.pending.includes(q)) return;
    state.pending.push(q);
    if (state.pending.length < info.num_qubits) { drawCircuit(); return; }
    const qubits = state.pending.slice();
    state.pending = [];
    let op;
    if (["measure", "reset", "barrier"].includes(info.name)) op = { type: info.name, name: info.name, qubits, params: [] };
    else op = { type: "gate", name: info.name, qubits, params: new Array(info.num_params).fill(0).map((_, i) => (i === 0 && info.num_params ? "theta" : 0)) };
    state.ops.push(op);
    state.selected = state.ops.length - 1;
    changed();
  }

  function select(idx) {
    state.selected = idx;
    drawCircuit();
    renderInspector();
  }

  function renderInspector() {
    const box = clear($("#inspector"));
    if (state.selected === null || !state.ops[state.selected]) return;
    const idx = state.selected, op = state.ops[idx];
    const row = h("div", { class: "row" }, h("strong", {}, op.name), h("span", { class: "muted" }, `q[${op.qubits.join(", ")}]`));
    const info = toolInfo(op.name);
    op.params.forEach((p, i) => {
      const name = (info && info.param_names && info.param_names[i]) || `p${i}`;
      const input = h("input", { type: "text", value: String(p), "aria-label": `${op.name} ${name}`, spellcheck: "false" });
      input.addEventListener("change", () => {
        const v = input.value.trim();
        op.params[i] = v !== "" && !Number.isNaN(Number(v)) ? Number(v) : v || 0;
        changed();
      });
      row.appendChild(h("label", { class: "muted" }, `${name} `, input));
    });
    row.appendChild(h("button", { type: "button", class: "ghost", onclick: () => move(idx, -1), disabled: idx === 0 }, "← Earlier"));
    row.appendChild(h("button", { type: "button", class: "ghost", onclick: () => move(idx, 1), disabled: idx === state.ops.length - 1 }, "Later →"));
    row.appendChild(h("button", { type: "button", class: "ghost", onclick: () => removeOp(idx) }, "Delete"));
    box.appendChild(row);
  }
  function move(idx, d) {
    const j = idx + d;
    [state.ops[idx], state.ops[j]] = [state.ops[j], state.ops[idx]];
    state.selected = j;
    changed();
  }
  function removeOp(idx) {
    state.ops.splice(idx, 1);
    state.selected = null;
    changed();
  }

  function renderPalette() {
    const pal = clear($("#palette"));
    const groups = {};
    for (const g of [...Object.values(state.gates), ...EXTRA_TOOLS]) (groups[g.group] = groups[g.group] || []).push(g);
    for (const name of ["single", "rotation", "two", "three", "other"]) {
      if (!groups[name]) continue;
      const grp = h("div", { class: "group", role: "group", "aria-label": `${name} gates` });
      for (const g of groups[name]) {
        const b = h("button", { type: "button", "aria-pressed": String(state.tool === g.name), title: `${g.name} (${g.num_qubits} qubit${g.num_qubits > 1 ? "s" : ""})` }, g.label || LABEL[g.name] || g.name);
        b.addEventListener("click", () => {
          state.tool = state.tool === g.name ? null : g.name;
          state.pending = [];
          renderPalette();
          drawCircuit();
          $("#hint").textContent = state.tool ? `${state.tool}: click ${toolInfo(state.tool).num_qubits > 1 ? `${toolInfo(state.tool).num_qubits} wires (controls first)` : "a wire"}. Esc cancels.` : "Pick a gate, then click a wire.";
        });
        grp.appendChild(b);
      }
      pal.appendChild(grp);
    }
  }

  function circuitSpec() {
    const measured = state.ops.some((o) => o.type === "measure");
    return {
      qregs: [["q", state.n]],
      cregs: measured ? [["c", state.n]] : [],
      ops: state.ops.map((o) => o.type === "gate" ? { type: "gate", name: o.name, qubits: o.qubits, params: o.params }
        : o.type === "measure" ? { type: "measure", qubit: o.qubits[0], clbit: o.qubits[0] }
        : o.type === "reset" ? { type: "reset", qubit: o.qubits[0] }
        : { type: "barrier", qubits: o.qubits }),
    };
  }
  function programPayload() {
    return state.qasmOverride ? { qasm: state.qasmOverride } : { circuit: circuitSpec() };
  }
  function targetPayload() {
    const t = { kind: state.target };
    if (state.target === "noisy") {
      t.p1 = Number($("#p1").value); t.p2 = Number($("#p2").value); t.readout = Number($("#readout").value);
      if ($("#t1").value && $("#t2").value) { t.t1_us = Number($("#t1").value); t.t2_us = Number($("#t2").value); }
    } else if (state.target === "emulated") {
      t.topology = $("#topology").value;
      t.quality = Number($("#quality").value);
      const dq = Number($("#device-qubits").value);
      if (t.topology === "heavy_hex") { t.rows = dq > 21 ? 2 : 1; t.cols = dq > 12 ? 2 : 1; }
      else if (t.topology === "grid") { const r = Math.max(1, Math.floor(Math.sqrt(dq))); t.rows = r; t.cols = Math.ceil(dq / r); }
      else t.device_qubits = dq;
    }
    return t;
  }

  // ------------------------------------------------------------------ run
  let timer = null, seq = 0;
  function changed() {
    drawCircuit();
    renderInspector();
    schedule();
  }
  function schedule(delay = 250) {
    clearTimeout(timer);
    timer = setTimeout(run, delay);
  }
  async function run() {
    const my = ++seq;
    const shots = Number($("#shots").value) || null;
    const observables = $("#observables").value.split(",").map((s) => s.trim()).filter(Boolean);
    const payload = { ...programPayload(), bindings: state.bindings, target: targetPayload(), shots, seed: Number($("#seed").value), observables };
    setStatus("Running…");
    $(".results").style.opacity = "0.6";
    try {
      const res = await api("/api/simulate", payload);
      if (my !== seq) return;
      state.last = res;
      syncParameters(res.parameters);
      renderResults();
      setStatus(`${res.method} · ${res.elapsed_ms} ms`);
      if (state.tab === "export") refreshExport();
    } catch (err) {
      if (my === seq) setStatus(err.message, true);
    } finally {
      if (my === seq) $(".results").style.opacity = "";
    }
  }

  function syncParameters(params) {
    const names = params.map((p) => p.name);
    const same = names.length === state.parameters.length && names.every((n, i) => n === state.parameters[i]);
    state.parameters = names;
    for (const p of params) if (!(p.name in state.bindings)) state.bindings[p.name] = p.value;
    if (same && $("#bindings .binding")) return;
    const box = clear($("#bindings"));
    if (!names.length) {
      box.appendChild(h("p", { class: "muted" }, "Type a name such as theta into a rotation angle to create a parameter."));
      return;
    }
    for (const name of names) {
      const v = state.bindings[name] ?? 0;
      const range = h("input", { type: "range", min: -6.2832, max: 6.2832, step: 0.01, value: v, "aria-label": `${name} slider` });
      const num = h("input", { type: "number", step: 0.01, value: v, "aria-label": `${name} value` });
      const update = (val) => { state.bindings[name] = Number(val); range.value = val; num.value = val; schedule(120); };
      range.addEventListener("input", () => update(range.value));
      num.addEventListener("change", () => update(num.value));
      box.appendChild(h("div", { class: "binding" }, h("code", {}, name), range, num));
    }
  }

  // ------------------------------------------------------------------ result views
  const basis = (i, n) => i.toString(2).padStart(n, "0");

  function renderResults() {
    const r = state.last;
    if (!r) return;
    renderState(r);
    renderDensity(r);
    renderCounts(r);
    renderDevice(r);
  }

  function renderState(r) {
    $("#reference-note").hidden = !r.reference_state;
    const s1 = cssVar("--series-1"), s2 = cssVar("--series-2");
    tiles($("#state-tiles"), [
      { label: "Purity", value: fmt(r.purity, 4), sub: r.purity > 0.9999 ? "pure state" : "mixed state" },
      { label: "Depth", value: fmtInt(r.depth) },
      { label: "Operations", value: fmtInt(Object.values(r.ops).reduce((a, b) => a + b, 0)) },
      { label: "Method", value: r.method.replace("_", " "), sub: `${r.elapsed_ms} ms` },
    ]);
    const bl = clear($("#bloch"));
    r.bloch.forEach((v, q) => bl.appendChild(blochSphere(q, v)));
    const n = r.num_qubits, N = 2 ** n;
    if (r.statevector) {
      let idx = [...Array(N).keys()];
      let sub = "Real and imaginary parts of each basis amplitude (qubit 0 is the leftmost bit).";
      if (N > 32) {
        idx = idx.sort((a, b) => r.probabilities[b] - r.probabilities[a]).slice(0, 32).sort((a, b) => a - b);
        sub = "The 32 most probable basis states; the table lists all of them.";
      }
      chartCard($("#amp-card"), {
        title: "Amplitudes", subtitle: sub,
        legend: [{ name: "Re", color: s1 }, { name: "Im", color: s2 }],
        table: { columns: ["basis", "Re", "Im", "probability"], rows: [...Array(N).keys()].map((i) => [basis(i, n), fmt(r.statevector[i][0], 4), fmt(r.statevector[i][1], 4), fmt(r.probabilities[i], 4)]) },
        draw: (div) => barChart(div, {
          categories: idx.map((i) => basis(i, n)),
          series: [{ name: "Re", color: s1, values: idx.map((i) => r.statevector[i][0]) }, { name: "Im", color: s2, values: idx.map((i) => r.statevector[i][1]) }],
          yTitle: "amplitude", symmetric: true,
        }),
      });
    } else {
      chartCard($("#amp-card"), {
        title: "Basis-state probabilities", subtitle: "The state is mixed, so probabilities replace amplitudes.",
        table: { columns: ["basis", "probability"], rows: r.probabilities.map((p, i) => [basis(i, n), fmt(p, 4)]) },
        draw: (div) => barChart(div, { categories: r.probabilities.map((_, i) => basis(i, n)), series: [{ name: "probability", color: s1, values: r.probabilities }], yTitle: "probability" }),
      });
    }
    const ec = clear($("#expect-card"));
    ec.appendChild(h("div", { class: "card-head" }, h("h3", {}, "Expectation values")));
    if (r.expectations && r.expectations.length) {
      const t = h("table", { class: "data" }, h("thead", {}, h("tr", {}, h("th", {}, "observable"), h("th", {}, "value"))));
      const tb = h("tbody");
      for (const e of r.expectations) {
        tb.appendChild(h("tr", {}, h("td", {}, h("code", {}, e.observable)),
          h("td", {}, e.error ? h("span", { class: "muted" }, e.error) : fmt(e.value, 6))));
      }
      t.appendChild(tb);
      ec.appendChild(t);
    } else ec.appendChild(h("p", { class: "muted" }, "Add observables in the composer panel."));
  }

  function blochSphere(q, [bx, by, bz]) {
    const S = 120, R = 46, c = S / 2, az = Math.PI / 6, el = Math.PI / 9;
    const proj = (x, y, z) => [c + R * (-x * Math.sin(az) + y * Math.cos(az)), c - R * (z * Math.cos(el) - (x * Math.cos(az) + y * Math.sin(az)) * Math.sin(el))];
    const root = svg("svg", { width: S, height: S, viewBox: `0 0 ${S} ${S}`, role: "img", "aria-label": `qubit ${q} Bloch vector x ${fmt(bx, 2)}, y ${fmt(by, 2)}, z ${fmt(bz, 2)}` });
    svg("circle", { cx: c, cy: c, r: R, class: "sphere" }, root);
    const eq = [];
    for (let k = 0; k <= 48; k++) { const t = (2 * Math.PI * k) / 48; eq.push(proj(Math.cos(t), Math.sin(t), 0)); }
    svg("path", { d: eq.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(""), class: "equator" }, root);
    for (const [a, b] of [[[0, 0, -1], [0, 0, 1]], [[-1, 0, 0], [1, 0, 0]], [[0, -1, 0], [0, 1, 0]]]) {
      const p = proj(...a), p2 = proj(...b);
      svg("line", { x1: p[0], y1: p[1], x2: p2[0], y2: p2[1], class: "axis" }, root);
    }
    const top = proj(0, 0, 1), bot = proj(0, 0, -1);
    stext(root, top[0], top[1] - 6, "|0⟩", { class: "pole" });
    stext(root, bot[0], bot[1] + 13, "|1⟩", { class: "pole" });
    const tipP = proj(bx, by, bz);
    svg("line", { x1: c, y1: c, x2: tipP[0], y2: tipP[1], class: "vec" }, root);
    svg("circle", { cx: tipP[0], cy: tipP[1], r: 4.5, class: "tip" }, root);
    const len = Math.hypot(bx, by, bz);
    const wrap = h("div", { class: "bloch" }, h("div", { class: "name" }, `q${q}`), root,
      h("div", { class: "mono" }, `(${fmt(bx, 2)}, ${fmt(by, 2)}, ${fmt(bz, 2)})`), h("div", {}, `|r| = ${fmt(len, 3)}`));
    root.addEventListener("pointermove", (e) => showTip(e, `qubit ${q}`, [{ value: fmt(bx, 4), name: "⟨X⟩" }, { value: fmt(by, 4), name: "⟨Y⟩" }, { value: fmt(bz, 4), name: "⟨Z⟩" }, { value: fmt(len, 4), name: "|r|" }]));
    root.addEventListener("pointerleave", hideTip);
    return wrap;
  }

  function renderDensity(r) {
    const n = r.num_qubits;
    if (!r.density_matrix) {
      for (const id of ["#dm-re-card", "#dm-im-card"]) clear($(id)).appendChild(h("p", { class: "muted" }, `The full density matrix is shown for up to 6 qubits (this circuit has ${n}).`));
      return;
    }
    const labels = [...Array(2 ** n).keys()].map((i) => basis(i, n));
    for (const [part, id, title] of [["re", "#dm-re-card", "Re ρ"], ["im", "#dm-im-card", "Im ρ"]]) {
      const M = r.density_matrix[part];
      const a = Math.max(1e-9, ...M.flat().map(Math.abs));
      chartCard($(id), {
        title, subtitle: "Diverging scale centred on zero; hover a cell for its value.",
        table: { columns: ["row \\ col", ...labels], rows: M.map((row, i) => [labels[i], ...row.map((v) => fmt(v, 4))]) },
        draw: (div) => heatmap(div, { matrix: M, rowLabels: labels, colLabels: labels, lo: -a, hi: a, color: (v) => diverging(v, -a, a), cellTitle: (i, j) => `ρ[${labels[i]}, ${labels[j]}]` }),
      });
    }
  }

  function renderCounts(r) {
    const s1 = cssVar("--series-1"), s2 = cssVar("--series-2");
    const card = $("#hist-card");
    if (!r.counts) {
      tiles($("#count-tiles"), []);
      clear(card).appendChild(h("p", { class: "muted" }, "Set a shot count above zero to sample measurement outcomes."));
      return;
    }
    const shots = Object.values(r.counts).reduce((a, b) => a + b, 0);
    let ref = r.classical_distribution;
    const nbits = Object.keys(r.counts)[0].length;
    if (!ref) ref = Object.fromEntries(r.probabilities.map((p, i) => [basis(i, nbits), p]));
    const noisyExact = r.target === "noisy" && !!r.classical_distribution;
    const refName = noisyExact ? "Exact (noise model)" : "Ideal";
    const ideal = r.target === "noisy" && r.ideal_probabilities && !r.classical_distribution
      ? Object.fromEntries(r.ideal_probabilities.map((p, i) => [basis(i, nbits), p])) : ref;
    let keys = Array.from(new Set([...Object.keys(r.counts), ...Object.keys(ideal).filter((k) => ideal[k] > 1e-9)])).sort();
    let sub = noisyExact ? "Sampled frequencies next to the exact distribution under the noise model."
      : "Sampled frequencies next to the noiseless distribution of the same program.";
    if (keys.length > 32) {
      keys = keys.sort((a, b) => (r.counts[b] || 0) - (r.counts[a] || 0)).slice(0, 32).sort();
      sub = "The 32 most frequent outcomes; the table lists all of them.";
    }
    const items = [{ label: "Shots", value: fmtInt(shots) }, { label: "Distinct outcomes", value: fmtInt(Object.keys(r.counts).length) }];
    if (r.hellinger_fidelity !== undefined) items.push({ label: "Hellinger fidelity", value: fmt(r.hellinger_fidelity, 4), sub: "emulated vs ideal" });
    tiles($("#count-tiles"), items);
    const allKeys = Array.from(new Set([...Object.keys(r.counts), ...Object.keys(ideal)])).sort();
    chartCard(card, {
      title: "Measurement histogram", subtitle: sub,
      legend: [{ name: "Sampled", color: s1 }, { name: refName, color: s2 }],
      table: { columns: ["outcome", "count", "frequency", refName.toLowerCase()], rows: allKeys.map((k) => [k, r.counts[k] || 0, fmt((r.counts[k] || 0) / shots, 4), fmt(ideal[k] || 0, 4)]) },
      draw: (div) => barChart(div, {
        categories: keys,
        series: [{ name: "Sampled", color: s1, values: keys.map((k) => (r.counts[k] || 0) / shots) }, { name: refName, color: s2, values: keys.map((k) => ideal[k] || 0) }],
        yTitle: "frequency",
      }),
    });
  }

  // ------------------------------------------------------------------ device view
  async function renderDevice(r) {
    let topo = r && r.device;
    const t = targetPayload();
    if (!topo) {
      const tp = state.target === "emulated" ? t : { topology: $("#topology").value, quality: Number($("#quality").value), rows: 1, cols: 1, device_qubits: Number($("#device-qubits").value) };
      try {
        const q = new URLSearchParams({ name: tp.topology || "heavy_hex", quality: tp.quality ?? 1 });
        if (tp.rows) q.set("rows", tp.rows);
        if (tp.cols) q.set("cols", tp.cols);
        if (tp.device_qubits) q.set("device_qubits", tp.device_qubits);
        topo = await api(`/api/topology?${q}`);
      } catch (err) { setStatus(err.message, true); return; }
    }
    const comp = r && r.compiled;
    tiles($("#device-tiles"), [
      { label: "Device", value: `${topo.num_qubits} qubits`, sub: `${topo.name} · ${topo.edges.length} couplers` },
      { label: "Two-qubit gates", value: comp ? fmtInt(comp.two_qubit_gates) : "–", sub: comp ? "after routing" : "run on the emulated QPU" },
      { label: "Compiled depth", value: comp ? fmtInt(comp.depth) : "–" },
      { label: "Schedule length", value: comp ? `${fmt(comp.duration_us, 2)} µs` : "–", sub: comp ? `emulated in ${fmt(comp.emulation_ms, 1)} ms` : null },
    ]);
    $("#compiled-qasm").textContent = comp ? comp.qasm : "Run on the emulated QPU to see the routed, basis-translated program.";
    drawTopology(topo, comp ? comp.active_qubits : []);
  }

  const METRICS = {
    readout_error: { label: "Readout error", key: "readout_error", f: (v) => fmt(v, 4) },
    error_1q: { label: "1q gate error", key: "error_1q", f: (v) => fmt(v, 5) },
    t1_us: { label: "T1 (µs)", key: "t1_us", f: (v) => (v === null ? "∞" : fmt(v, 1)) },
    t2_us: { label: "T2 (µs)", key: "t2_us", f: (v) => (v === null ? "∞" : fmt(v, 1)) },
  };

  function drawTopology(topo, active) {
    const card = clear($("#topo-card"));
    const head = h("div", { class: "card-head" }, h("h3", {}, "Coupling graph"));
    const sel = h("select", { "aria-label": "Node colour metric" }, Object.entries(METRICS).map(([k, m]) => h("option", { value: k, selected: state.topoMetric === k }, m.label)));
    sel.addEventListener("change", () => { state.topoMetric = sel.value; drawTopology(topo, active); });
    const toggle = h("button", { type: "button", class: "ghost", "aria-pressed": "false" }, "Table");
    head.append(h("label", { class: "muted" }, "Colour by ", sel), toggle);
    card.appendChild(head);
    card.appendChild(h("p", { class: "card-sub" }, "Node shade encodes the selected calibration value on the scale below; a ring marks qubits used by the last emulated run."));
    const metric = METRICS[state.topoMetric], vals = topo[metric.key];
    const finite = vals.filter((v) => v !== null);
    const lo = finite.length ? Math.min(...finite) : 0, hi = finite.length ? Math.max(...finite) : 1;
    const norm = (v) => (v === null ? 1 : hi > lo ? (v - lo) / (hi - lo) : 0.5);
    const chart = h("div", { class: "chart" });
    const pos = topo.positions, xs = pos.map((p) => p[0]), ys = pos.map((p) => p[1]);
    const minx = Math.min(...xs), maxx = Math.max(...xs), miny = Math.min(...ys), maxy = Math.max(...ys);
    const W = chartWidth(card) - 24, pad = 22;
    const scale = Math.min((W - 2 * pad) / Math.max(1, maxx - minx), 64);
    const H = Math.max(80, (maxy - miny) * scale + 2 * pad);
    const px = (p) => [pad + (p[0] - minx) * scale + (W - 2 * pad - (maxx - minx) * scale) / 2, pad + (p[1] - miny) * scale];
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": `${topo.name} coupling graph` }, chart);
    topo.edges.forEach(([a, b], i) => {
      const [x1, y1] = px(pos[a]), [x2, y2] = px(pos[b]);
      svg("line", { x1, y1, x2, y2, stroke: cssVar("--baseline"), "stroke-width": 2 }, root);
      const hit = svg("line", { x1, y1, x2, y2, stroke: "transparent", "stroke-width": 12 }, root);
      hit.addEventListener("pointermove", (e) => showTip(e, `coupler ${a}–${b}`, [{ value: fmt(topo.error_2q[i], 5), name: "2q error" }]));
      hit.addEventListener("pointerleave", hideTip);
    });
    const act = new Set(active);
    const r = Math.max(7, Math.min(13, scale * 0.32));
    pos.forEach((p, q) => {
      const [cx, cy] = px(p), fill = sequential(norm(vals[q]));
      const g = svg("g", { class: "mark" }, root);
      if (act.has(q)) svg("circle", { cx, cy, r: r + 3.5, fill: "none", stroke: cssVar("--text-primary"), "stroke-width": 2 }, g);
      svg("circle", { cx, cy, r, fill, stroke: cssVar("--surface-1"), "stroke-width": 2 }, g);
      if (r >= 10) stext(g, cx, cy, String(q), { "text-anchor": "middle", "dominant-baseline": "central", style: `fill:${inkOn(fill)};font-size:9px` });
      const rows = Object.values(METRICS).map((m) => ({ value: m.f(topo[m.key][q]), name: m.label }));
      g.addEventListener("pointermove", (e) => showTip(e, `qubit ${q}${act.has(q) ? " (used)" : ""}`, rows));
      g.addEventListener("pointerleave", hideTip);
      focusTip(g, `qubit ${q}`, rows);
    });
    card.appendChild(chart);
    const leg = h("div", { class: "scale-legend" }, h("span", {}, finite.length ? metric.f(lo) : "–"),
      h("span", { class: "bar", style: `background:linear-gradient(90deg,${sequential(0)},${sequential(0.5)},${sequential(1)})` }),
      h("span", {}, finite.length ? metric.f(hi) : "∞"));
    card.appendChild(leg);
    const tw = h("div", { class: "table-wrap", hidden: true });
    const t = h("table", { class: "data" }, h("thead", {}, h("tr", {}, h("th", {}, "qubit"), ...Object.values(METRICS).map((m) => h("th", {}, m.label)), h("th", {}, "used"))));
    const tb = h("tbody");
    pos.forEach((_, q) => tb.appendChild(h("tr", {}, h("td", {}, String(q)), ...Object.values(METRICS).map((m) => h("td", {}, m.f(topo[m.key][q]))), h("td", {}, act.has(q) ? "yes" : ""))));
    t.appendChild(tb); tw.appendChild(t); card.appendChild(tw);
    toggle.addEventListener("click", () => {
      const on = toggle.getAttribute("aria-pressed") !== "true";
      toggle.setAttribute("aria-pressed", String(on));
      tw.hidden = !on; chart.hidden = on; leg.hidden = on;
    });
  }

  // ------------------------------------------------------------------ diagnostics
  async function runDiagnostics(e) {
    if (e) e.preventDefault();
    const f = new FormData($("#diag-form"));
    const payload = { ansatz: f.get("ansatz"), layers: f.get("layers"), qubits: String(f.get("qubits")).split(",").map((s) => Number(s.trim())).filter((v) => v > 0), samples: Number(f.get("samples")), seed: Number($("#seed").value) };
    setStatus("Analysing trainability…");
    try {
      state.diag = await api("/api/diagnostics", payload);
      renderDiagnostics();
      setStatus(`diagnostics · ${state.diag.elapsed_ms} ms`);
    } catch (err) { setStatus(err.message, true); }
  }
  function renderDiagnostics() {
    const d = state.diag;
    if (!d) {
      clear($("#bp-card")).appendChild(h("p", { class: "muted" }, "Choose an ansatz and press Analyse to estimate gradient variance, expressibility and entangling capability."));
      clear($("#expr-card")).hidden = true;
      return;
    }
    $("#expr-card").hidden = false;
    const s1 = cssVar("--series-1"), s2 = cssVar("--series-2");
    const g = d.barren_plateau.global, l = d.barren_plateau.local;
    chartCard($("#bp-card"), {
      title: "Gradient variance vs qubits",
      subtitle: `Log scale. Fitted decay per qubit: global ${fmt(g.decay_rate, 3)}, local ${fmt(l.decay_rate, 3)} (ln Var). An exponential fall signals a barren plateau.`,
      legend: [{ name: "Global cost (Z on every qubit)", color: s1, kind: "line" }, { name: "Local cost (Z0 Z1)", color: s2, kind: "line" }],
      table: { columns: ["qubits", "Var (global)", "Var (local)", "mean (global)", "mean (local)"], rows: d.qubits.map((n, i) => [n, fmt(g.variances[i], 6), fmt(l.variances[i], 6), fmt(g.means[i], 5), fmt(l.means[i], 5)]) },
      draw: (div) => lineChart(div, { x: d.qubits, series: [{ name: "global", color: s1, values: g.variances }, { name: "local", color: s2, values: l.variances }], logY: true, xTitle: "qubits", yTitle: "Var ∂C/∂θ", yFormat: (v) => fmt(v, 5) }),
    });
    const card = clear($("#expr-card"));
    chartCard(card, {
      title: "Expressibility and entanglement",
      subtitle: "KL divergence from the Haar fidelity distribution (lower is more expressive) and mean Meyer–Wallach entanglement, each on its own chart.",
      table: { columns: ["qubits", "parameters", "expressibility (KL)", "entangling capability"], rows: d.per_size.map((r) => [r.num_qubits, r.num_parameters, fmt(r.expressibility_kl, 4), fmt(r.entangling_capability, 4)]) },
      draw: (div) => {
        const grid = h("div", { style: "display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px" });
        const a = h("div", {}), b = h("div", {});
        grid.append(a, b);
        div.appendChild(grid);
        a.appendChild(h("div", { class: "muted", style: "font-size:12px" }, "Expressibility (KL)"));
        b.appendChild(h("div", { class: "muted", style: "font-size:12px" }, "Entangling capability"));
        lineChart(a, { x: d.qubits, series: [{ name: "KL", color: s1, values: d.per_size.map((r) => r.expressibility_kl) }], xTitle: "qubits", height: 190, yFormat: (v) => fmt(v, 2) });
        lineChart(b, { x: d.qubits, series: [{ name: "Q", color: s1, values: d.per_size.map((r) => r.entangling_capability) }], xTitle: "qubits", yDomain: [0, 1], height: 190, yFormat: (v) => fmt(v, 2) });
      },
    });
  }

  // ------------------------------------------------------------------ pipeline
  function renderStages(stages) {
    const box = clear($("#stages"));
    stages.forEach((s, i) => {
      if (i) box.appendChild(h("span", { class: "stage-arrow", "aria-hidden": "true" }, "→"));
      box.appendChild(h("div", { class: `stage ${s.kind}` }, h("span", { class: "kind" }, s.kind), h("strong", {}, s.name), h("div", { class: "muted" }, s.detail)));
    });
  }
  function defaultStages() {
    const f = new FormData($("#pipe-form"));
    renderStages([
      { name: "scale", kind: "classical", detail: "min-max to [0, π]" },
      { name: f.get("encoding"), kind: "quantum", detail: "data encoding" },
      { name: f.get("ansatz"), kind: "quantum", detail: `${f.get("layers")} layers` },
      { name: "measure", kind: "quantum", detail: "⟨Z_i⟩" },
      { name: "linear", kind: "classical", detail: "readout + sigmoid" },
    ]);
  }
  async function runPipeline(e) {
    if (e) e.preventDefault();
    const f = new FormData($("#pipe-form"));
    const payload = Object.fromEntries(f.entries());
    for (const k of ["layers", "num_qubits", "epochs", "lr"]) payload[k] = Number(payload[k]);
    payload.seed = Number($("#seed").value);
    payload.target = state.target === "emulated" ? { kind: "ideal" } : targetPayload();
    setStatus("Training hybrid model…");
    $("#pipeline-wait") && $("#pipeline-wait").remove();
    try {
      state.pipe = await api("/api/pipeline", payload);
      renderPipeline();
      setStatus(`pipeline · ${state.pipe.elapsed_ms} ms`);
    } catch (err) { setStatus(err.message, true); }
  }
  function renderPipeline() {
    const p = state.pipe;
    if (!p) {
      defaultStages();
      clear($("#loss-card")).appendChild(h("p", { class: "muted" }, "Press Train to fit the hybrid classifier; the noisy target trains on the density-matrix simulator."));
      clear($("#acc-card")).hidden = true;
      clear($("#map-card")).hidden = true;
      tiles($("#pipe-tiles"), []);
      return;
    }
    $("#acc-card").hidden = false;
    $("#map-card").hidden = false;
    renderStages(p.stages);
    const s1 = cssVar("--series-1"), s2 = cssVar("--series-2");
    const last = p.history[p.history.length - 1], ep = p.history.map((r) => r.epoch);
    tiles($("#pipe-tiles"), [
      { label: "Final loss", value: fmt(last.loss, 4) },
      { label: "Train accuracy", value: `${(100 * last.train_accuracy).toFixed(1)}%` },
      { label: "Test accuracy", value: `${(100 * last.test_accuracy).toFixed(1)}%`, sub: "held-out 25%" },
      { label: "Training time", value: `${(p.elapsed_ms / 1000).toFixed(2)} s` },
    ]);
    chartCard($("#loss-card"), {
      title: "Training loss", subtitle: "Binary cross-entropy on the training split.",
      table: { columns: ["epoch", "loss"], rows: p.history.map((r) => [r.epoch, fmt(r.loss, 5)]) },
      draw: (div) => lineChart(div, { x: ep, series: [{ name: "loss", color: s1, values: p.history.map((r) => r.loss) }], xTitle: "epoch", yFormat: (v) => fmt(v, 3) }),
    });
    chartCard($("#acc-card"), {
      title: "Accuracy",
      legend: [{ name: "Train", color: s1, kind: "line" }, { name: "Test", color: s2, kind: "line" }],
      table: { columns: ["epoch", "train", "test"], rows: p.history.map((r) => [r.epoch, fmt(r.train_accuracy, 3), fmt(r.test_accuracy, 3)]) },
      draw: (div) => lineChart(div, { x: ep, series: [{ name: "train", color: s1, values: p.history.map((r) => r.train_accuracy) }, { name: "test", color: s2, values: p.history.map((r) => r.test_accuracy) }], xTitle: "epoch", yDomain: [0, 1], yFormat: (v) => `${Math.round(v * 100)}%` }),
    });
    const neg = cssVar("--div-neg"), pos = cssVar("--div-pos");
    const shape = (cls) => {
      const s = svg("svg", { width: 12, height: 12, viewBox: "0 0 12 12", class: "shape" });
      if (cls === 0) svg("circle", { cx: 6, cy: 6, r: 4.5, fill: neg }, s);
      else svg("path", { d: "M6 1.5 L10.5 10 L1.5 10 Z", fill: pos }, s);
      return s;
    };
    chartCard($("#map-card"), {
      title: "Decision map",
      subtitle: "Shade is the model's probability of class 1 (gray = 0.5). Markers are the data; hover for details.",
      legend: [{ name: "class 0", kind: "shape", node: shape(0) }, { name: "class 1", kind: "shape", node: shape(1) }],
      table: { columns: ["x", "y", "label", "split"], rows: p.points.map((q) => [fmt(q.x, 3), fmt(q.y, 3), q.label, q.split]) },
      draw: (div) => decisionMap(div, p),
    });
  }
  function decisionMap(div, p) {
    const gx = p.grid.x, gy = p.grid.y, P = p.grid.p, n = gx.length;
    const size = Math.min(420, chartWidth(div)), m = 28, W = size, H = size, cw = (W - 2 * m) / n, chh = (H - 2 * m) / n;
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, style: `max-width:${W}px` }, div);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      svg("rect", { x: m + j * cw, y: H - m - (i + 1) * chh, width: cw + 0.5, height: chh + 0.5, fill: diverging(P[i][j], 0, 1) }, root);
    }
    const sx = (x) => m + ((x - gx[0]) / (gx[n - 1] - gx[0])) * (W - 2 * m - cw) + cw / 2;
    const sy = (y) => H - m - ((y - gy[0]) / (gy[n - 1] - gy[0])) * (H - 2 * m - chh) - chh / 2;
    const ring = cssVar("--surface-1");
    for (const q of p.points) {
      const x = sx(q.x), y = sy(q.y);
      const g = svg("g", {}, root);
      if (q.label === 0) svg("circle", { cx: x, cy: y, r: 4.5, fill: cssVar("--div-neg"), stroke: ring, "stroke-width": 2 }, g);
      else svg("path", { d: `M${x} ${y - 5.5} L${x + 5} ${y + 4} L${x - 5} ${y + 4} Z`, fill: cssVar("--div-pos"), stroke: ring, "stroke-width": 2 }, g);
      const hit = svg("circle", { cx: x, cy: y, r: 12, fill: "transparent" }, g);
      hit.addEventListener("pointermove", (e) => showTip(e, `class ${q.label} · ${q.split}`, [{ value: `(${fmt(q.x, 2)}, ${fmt(q.y, 2)})` }]));
      hit.addEventListener("pointerleave", hideTip);
    }
    const leg = h("div", { class: "scale-legend" }, h("span", {}, "p = 0"), h("span", { class: "bar", style: `background:linear-gradient(90deg,${diverging(0, 0, 1)},${diverging(0.5, 0, 1)},${diverging(1, 0, 1)})` }), h("span", {}, "p = 1"));
    div.appendChild(leg);
  }

  // ------------------------------------------------------------------ export / import
  async function refreshExport() {
    try {
      const body = { ...programPayload(), bindings: state.bindings, shots: Number($("#shots").value) || 1024 };
      const [q, py] = await Promise.all([api("/api/qasm/export", body), api("/api/export/python", body)]);
      $("#qasm-out").textContent = q.qasm;
      $("#py-out").textContent = py.python;
    } catch (err) { setStatus(err.message, true); }
  }
  async function importQasm() {
    const text = $("#qasm-in").value;
    try {
      const r = await api("/api/qasm/import", { qasm: text });
      if (r.composable) {
        state.n = r.num_qubits;
        state.ops = r.circuit.ops.map((o) => o.type === "gate"
          ? { type: "gate", name: o.name, qubits: o.qubits, params: o.params.map((p) => (typeof p === "object" ? p.expr.replace(/[{}]/g, "") : p)) }
          : o.type === "measure" ? { type: "measure", name: "measure", qubits: [o.qubit], params: [] }
          : o.type === "reset" ? { type: "reset", name: "reset", qubits: [o.qubit], params: [] }
          : { type: "barrier", name: "barrier", qubits: o.qubits, params: [] });
        state.qasmOverride = null;
      } else {
        state.qasmOverride = text;
      }
      setOverride(state.qasmOverride, r.num_qubits);
      state.selected = null;
      changed();
      setStatus(r.composable ? "Program loaded into the composer" : "Program loaded (runs as imported)");
    } catch (err) { setStatus(err.message, true); }
  }

  function setOverride(text, nq) {
    state.qasmOverride = text || null;
    const on = !!state.qasmOverride;
    $(".composer").classList.toggle("override", on);
    $("#qasm-banner").hidden = !on;
    $("#override-program").hidden = !on;
    $("#override-program").textContent = on ? state.qasmOverride : "";
    if (on) {
      state.tool = null; state.pending = [];
      renderPalette();
      $("#qubit-label").textContent = `${nq} qubit${nq === 1 ? "" : "s"}`;
    }
  }

  // ------------------------------------------------------------------ wiring
  function setTarget(kind) {
    state.target = kind;
    $$(".segmented button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.target === kind)));
    $$(".ctl-group[data-for]").forEach((g) => { g.hidden = g.dataset.for !== kind; });
    schedule(0);
  }
  function setTab(name) {
    state.tab = name;
    $$(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
    $$(".tab").forEach((p) => { p.hidden = p.dataset.panel !== name; });
    if (name === "export") refreshExport();
    rerender();
  }
  function rerender() {
    if (state.tab === "diagnostics") renderDiagnostics();
    else if (state.tab === "pipeline") renderPipeline();
    else renderResults();
  }
  function applyTheme(mode) {
    if (mode === "system") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = mode;
    $("#theme-toggle").textContent = `Theme: ${mode}`;
    try { localStorage.setItem("qsimfr-theme", mode); } catch (_) { /* storage unavailable */ }
    drawCircuit();
    rerender();
  }

  async function init() {
    try {
      const [info, gates] = await Promise.all([api("/api/info"), api("/api/gates")]);
      $("#version").textContent = `v${info.version}`;
      for (const g of gates) state.gates[g.name] = g;
    } catch (err) { setStatus(err.message, true); }
    renderPalette();
    drawCircuit();
    let theme = "system";
    try { theme = localStorage.getItem("qsimfr-theme") || "system"; } catch (_) { /* ignore */ }
    if (theme !== "system") document.documentElement.dataset.theme = theme;
    $("#theme-toggle").textContent = `Theme: ${theme}`;
    $("#theme-toggle").addEventListener("click", () => {
      const cur = document.documentElement.dataset.theme || "system";
      applyTheme({ system: "light", light: "dark", dark: "system" }[cur]);
    });
    $$(".segmented button").forEach((b) => b.addEventListener("click", () => setTarget(b.dataset.target)));
    $$(".tabs button").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
    for (const id of ["p1", "p2", "readout", "t1", "t2", "topology", "device-qubits", "shots", "seed"]) $(`#${id}`).addEventListener("change", () => schedule(0));
    $("#quality").addEventListener("input", () => { $("#quality-out").textContent = Number($("#quality").value).toFixed(2); schedule(200); });
    $("#observables").addEventListener("change", () => schedule(0));
    $("#run").addEventListener("click", () => schedule(0));
    $("#qubit-plus").addEventListener("click", () => { if (state.n < 12) { state.n++; changed(); } });
    $("#qubit-minus").addEventListener("click", () => {
      if (state.n <= 1) return;
      state.n--;
      state.ops = state.ops.filter((o) => o.qubits.every((q) => q < state.n));
      state.selected = null; state.pending = [];
      changed();
    });
    $("#clear").addEventListener("click", () => { state.ops = []; state.selected = null; state.pending = []; setOverride(null); changed(); });
    $("#back-to-composer").addEventListener("click", () => { setOverride(null); changed(); });
    $("#diag-form").addEventListener("submit", runDiagnostics);
    $("#pipe-form").addEventListener("submit", runPipeline);
    $("#pipe-form").addEventListener("change", () => { if (!state.pipe) defaultStages(); });
    $("#import").addEventListener("click", importQasm);
    $$("[data-copy]").forEach((b) => b.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText($(`#${b.dataset.copy}`).textContent); setStatus("Copied"); } catch (_) { setStatus("Copy is not available here", true); }
    }));
    document.addEventListener("keydown", (e) => {
      if (e.target.matches("input, textarea, select")) return;
      if (e.key === "Escape") { state.tool = null; state.pending = []; renderPalette(); drawCircuit(); }
      if ((e.key === "Delete" || e.key === "Backspace") && state.selected !== null) { e.preventDefault(); removeOp(state.selected); }
    });
    let rt = null;
    window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(rerender, 150); });
    if (window.matchMedia) window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { drawCircuit(); rerender(); });
    syncParameters([{ name: "theta", value: 0.6 }]);
    renderDiagnostics();
    renderPipeline();
    run();
  }
  init();
})();
