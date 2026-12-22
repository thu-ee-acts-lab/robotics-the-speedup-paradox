/**
 * Sliding-window SVG execution-shape renderer + full-episode minimap.
 *
 * Keeps individual inference & execution blocks large and crystal-clear
 * around the current playhead even on 250+ step real experiment episodes,
 * while the slim minimap underneath shows overall progress and supports
 * click-to-seek across the entire run.
 */

const SVG_NS = "http://www.w3.org/2000/svg";

const C = {
  paper: "#faf9f5",
  surface: "#f2f0e8",
  ink: "#141413",
  muted: "#64625b",
  mid: "#b0aea5",
  rule: "rgba(20, 20, 19, 0.13)",
  infer: "#6a9bcc",
  inferStroke: "#4d7aa8",
  exec: "#788c5d",
  execStroke: "#5b6d45",
  overlap: "#566840",
  cost: "#d97757",
  costTint: "#f8ebe5",
};

function el(tag, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v != null) node.setAttribute(k, String(v));
  }
  if (parent) parent.appendChild(node);
  return node;
}

function chooseWindowMs(side) {
  const avgInf =
    side.inferBlocks.length > 0
      ? side.inferBlocks.reduce((s, b) => s + (b.end - b.start), 0) /
        side.inferBlocks.length
      : 100;
  // Choose a legible window spanning ~3-5 cycles so shapes are unmistakably clear
  if (side.totalMs <= 1600) return side.totalMs;
  if (avgInf <= 40) return Math.min(side.totalMs, 720); // KINETIX (ms-level)
  if (avgInf >= 2000) return Math.min(side.totalMs, 20000); // LingBot (~7s/call)
  return Math.min(side.totalMs, 3600); // Cosmos / DynamicVLA
}

const LANE_TEXT = {
  zh: {
    infer: "模型推理",
    virtual: "虚拟时延",
    waiting: "等待释放",
    exec: "机器执行",
    full: "全程",
    inferOn: "推理中",
    inferOff: "空闲",
    states: {
      exec: "执行中",
      overlap: "重叠执行",
      idle: "等待",
      wait: "边界等待",
      hold: "保持",
      stale: "旧队列",
      blend: "边界混合",
    },
  },
  en: {
    infer: "Inference",
    virtual: "Virtual",
    waiting: "Pending",
    exec: "Execution",
    full: "Full",
    inferOn: "Running",
    inferOff: "Idle",
    states: {
      exec: "Executing",
      overlap: "Overlap",
      idle: "Frozen",
      wait: "Wait",
      hold: "Hold",
      stale: "Stale",
      blend: "Blend",
    },
  },
};

export class ExecutionTimeline {
  constructor(container, { onSeekMs }) {
    this.container = container;
    this.onSeekMs = onSeekMs;
    this.side = null;
    this.lang = "zh";
    this.uid = `tl_${Math.random().toString(36).slice(2, 8)}`;
    this.W = 640;
    this.H = 178;
    this.padL = 74;
    this.padR = 14;
    this.inferY = 22;
    this.inferH = 38;
    this.execY = 82;
    this.execH = 38;
    this.miniY = 148;
    this.miniH = 14;
    this.draggingMini = false;
  }

  setSide(side) {
    if (!side.totalMs) {
      this.side = null;
      this.container.replaceChildren();
      return;
    }
    this.side = side;
    this.windowMs = chooseWindowMs(side);
    this._buildShell();
    this.update(0);
  }

  setLang(lang, currentMs) {
    this.lang = lang;
    const t = LANE_TEXT[lang] ?? LANE_TEXT.zh;
    if (this.inferTitleEl) this.inferTitleEl.textContent = this.side?.virtual ? t.virtual : t.infer;
    if (this.execTitleEl) this.execTitleEl.textContent = t.exec;
    if (this.miniTitleEl) this.miniTitleEl.textContent = t.full;
    if (this.side) this.update(currentMs ?? 0);
  }

  _buildShell() {
    this.container.innerHTML = "";
    const { W, H, padL, padR, inferY, inferH, execY, execH, miniY, miniH } = this;
    const plotW = W - padL - padR;

    const svg = el(
      "svg",
      { class: "timeline-svg", viewBox: `0 0 ${W} ${H}` },
      this.container
    );
    this.svg = svg;

    const defs = el("defs", {}, svg);
    // Clip zoomed region
    const clip = el("clipPath", { id: `clip-${this.uid}` }, defs);
    el("rect", { x: padL, y: 0, width: plotW, height: execY + execH + 10 }, clip);

    // Idle hatch
    const idlePat = el(
      "pattern",
      { id: `idle-${this.uid}`, width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" },
      defs
    );
    el("rect", { width: 7, height: 7, fill: C.paper }, idlePat);
    el("line", { x1: 0, y1: 0, x2: 0, y2: 7, stroke: C.mid, "stroke-width": 1.6 }, idlePat);

    // Cost hatch (wait / hold / stale)
    const costPat = el(
      "pattern",
      { id: `cost-${this.uid}`, width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(-45)" },
      defs
    );
    el("rect", { width: 7, height: 7, fill: C.costTint }, costPat);
    el("line", { x1: 0, y1: 0, x2: 0, y2: 7, stroke: C.cost, "stroke-width": 1.7 }, costPat);

    // Lane backgrounds
    el("rect", { x: padL, y: inferY, width: plotW, height: inferH, fill: C.surface, stroke: C.rule }, svg);
    el("rect", { x: padL, y: execY, width: plotW, height: execH, fill: C.surface, stroke: C.rule }, svg);

    // Left gutter titles + live state sublabels
    const lt = LANE_TEXT[this.lang] ?? LANE_TEXT.zh;
    this.inferTitleEl = el("text", { x: padL - 10, y: inferY + 16, "text-anchor": "end", class: "svg-lane" }, svg);
    this.inferTitleEl.textContent = this.side.virtual ? lt.virtual : lt.infer;
    this.inferStateEl = el("text", { x: padL - 10, y: inferY + 30, "text-anchor": "end", class: "svg-state" }, svg);

    this.execTitleEl = el("text", { x: padL - 10, y: execY + 16, "text-anchor": "end", class: "svg-lane" }, svg);
    this.execTitleEl.textContent = lt.exec;
    this.execStateEl = el("text", { x: padL - 10, y: execY + 30, "text-anchor": "end", class: "svg-state" }, svg);

    // Dynamic clipped viewport layer
    this.viewLayer = el("g", { "clip-path": `url(#clip-${this.uid})` }, svg);
    this.axisLayer = el("g", {}, svg);

    // Playhead line + tag
    this.playLine = el("line", { y1: 12, y2: execY + execH + 4, stroke: C.ink, "stroke-width": 1.5 }, svg);
    this.playTagBg = el("rect", { y: 1, width: 46, height: 14, fill: C.ink }, svg);
    this.playTagTxt = el("text", { y: 11, "text-anchor": "middle", class: "svg-tag" }, svg);

    // Full-episode minimap underneath
    this.miniTitleEl = el("text", { x: padL - 10, y: miniY + 11, "text-anchor": "end", class: "svg-state" }, svg);
    this.miniTitleEl.textContent = lt.full;
    el("rect", { x: padL, y: miniY, width: plotW, height: miniH, fill: C.surface, stroke: C.rule }, svg);

    const totalMs = Math.max(1, this.side.totalMs);
    const mx = (ms) => padL + (Math.min(ms, totalMs) / totalMs) * plotW;

    // Draw full-episode overview inside minimap
    for (const b of this.side.execBlocks) {
      const x1 = mx(b.start);
      const bw = Math.max(0.8, mx(b.end) - x1);
      const fill =
        b.kind === "exec"
          ? C.exec
          : b.kind === "overlap"
            ? C.overlap
            : b.kind === "idle"
              ? C.mid
              : C.cost;
      el("rect", { x: x1, y: miniY + miniH / 2, width: bw, height: miniH / 2 - 0.5, fill, opacity: 0.78 }, svg);
    }
    for (const b of this.side.inferBlocks) {
      const x1 = mx(b.start);
      const bw = Math.max(1, mx(b.end) - x1);
      el("rect", { x: x1, y: miniY + 0.5, width: bw, height: miniH / 2 - 1, fill: C.infer, opacity: 0.9 }, svg);
    }

    this.miniWinRect = el(
      "rect",
      { y: miniY - 1, height: miniH + 2, fill: "rgba(20, 20, 19, 0.08)", stroke: C.ink, "stroke-width": 1.2 },
      svg
    );
    this.miniCursor = el(
      "line",
      { y1: miniY - 2, y2: miniY + miniH + 2, stroke: C.cost, "stroke-width": 1.6 },
      svg
    );

    // Click / drag on minimap or main plot to seek
    const seekAt = (ev) => {
      const r = svg.getBoundingClientRect();
      const sx = ((ev.clientX - r.left) / Math.max(1, r.width)) * W;
      const sy = ((ev.clientY - r.top) / Math.max(1, r.height)) * H;
      const frac = Math.max(0, Math.min(1, (sx - padL) / plotW));
      if (sy >= miniY - 10) {
        this.onSeekMs(frac * this.side.totalMs);
      } else if (this.lastWin) {
        this.onSeekMs(this.lastWin.start + frac * (this.lastWin.end - this.lastWin.start));
      }
    };
    svg.addEventListener("pointerdown", (ev) => {
      this.draggingMini = true;
      svg.setPointerCapture(ev.pointerId);
      seekAt(ev);
    });
    svg.addEventListener("pointermove", (ev) => {
      if (this.draggingMini) seekAt(ev);
    });
    svg.addEventListener("pointerup", () => {
      this.draggingMini = false;
    });
  }

  update(tMs) {
    if (!this.side) return;
    const { W, padL, padR, inferY, inferH, execY, execH } = this;
    const plotW = W - padL - padR;
    const totalMs = Math.max(1, this.side.totalMs);
    const t = Math.max(0, Math.min(totalMs, tMs));

    // Compute sliding window centered around playhead (clamped to [0, totalMs])
    const winW = Math.min(totalMs, this.windowMs);
    let winStart = t - winW * 0.35;
    if (winStart < 0) winStart = 0;
    if (winStart + winW > totalMs) winStart = Math.max(0, totalMs - winW);
    const winEnd = winStart + winW;
    this.lastWin = { start: winStart, end: winEnd };

    const xOf = (ms) => padL + ((ms - winStart) / Math.max(1e-6, winW)) * plotW;

    this.viewLayer.innerHTML = "";
    this.axisLayer.innerHTML = "";

    // Window time ticks (4 clean ticks)
    for (let i = 0; i <= 4; i += 1) {
      const tickMs = winStart + (winW * i) / 4;
      const x = xOf(tickMs);
      el(
        "line",
        { x1: x, y1: inferY, x2: x, y2: execY + execH, stroke: C.rule, "stroke-dasharray": i === 0 || i === 4 ? null : "2 3" },
        this.viewLayer
      );
      const lbl = el(
        "text",
        { x, y: execY + execH + 14, "text-anchor": i === 0 ? "start" : i === 4 ? "end" : "middle", class: "svg-tick" },
        this.axisLayer
      );
      lbl.textContent = totalMs >= 2000 ? `${(tickMs / 1000).toFixed(2)}s` : `${Math.round(tickMs)}ms`;
    }

    // Draw visible connectors + inference blocks
    let activeInfer = false;
    for (const b of this.side.inferBlocks) {
      if (t >= b.start && t <= b.end) activeInfer = true;
      if (b.end < winStart - 20 || b.start > winEnd + 20) continue;

      const x1 = xOf(b.start);
      const x2 = xOf(b.end);
      const bw = Math.max(2.5, x2 - x1);

      // Subtle vertical connector lines: observation ↑ and release ↓
      const ox = xOf(b.obsTime);

      el(
        "line",
        { x1: ox, y1: execY, x2: x1, y2: inferY + inferH, stroke: C.muted, "stroke-width": 1, "stroke-dasharray": "2 2" },
        this.viewLayer
      );
      if (b.releaseTime != null) {
        el(
          "line",
          { x1: x2, y1: inferY + inferH, x2: xOf(b.releaseTime), y2: execY, stroke: C.inferStroke, "stroke-width": 1.15 },
          this.viewLayer
        );
      }

      el(
        "rect",
        {
          x: x1,
          y: inferY + 4,
          width: bw,
          height: inferH - 8,
          rx: 2,
          fill: C.infer,
          stroke: C.inferStroke,
          "stroke-width": 1,
        },
        this.viewLayer
      );

      // Progress shading inside active inference block
      if (t > b.start) {
        const done = Math.min(1, (t - b.start) / Math.max(1e-6, b.end - b.start));
        el(
          "rect",
          { x: x1, y: inferY + 4, width: bw * done, height: inferH - 8, fill: "rgba(20, 20, 19, 0.16)" },
          this.viewLayer
        );
      }
    }

    // Draw visible execution blocks
    let activeExecKind = "exec";
    for (const b of this.side.execBlocks) {
      if (t >= b.start && t <= b.end) activeExecKind = b.kind;
      if (b.end < winStart - 20 || b.start > winEnd + 20) continue;

      const x1 = xOf(b.start);
      const x2 = xOf(b.end);
      const bw = Math.max(1.5, x2 - x1);
      const y = execY + 4;
      const bh = execH - 8;

      if (b.kind === "blend") {
        const oldW = bw * (b.oldRatio ?? 0.5);
        el("rect", { x: x1, y, width: oldW, height: bh, fill: C.cost }, this.viewLayer);
        el("rect", { x: x1 + oldW, y, width: Math.max(0, bw - oldW), height: bh, fill: C.exec }, this.viewLayer);
        el("line", { x1: x1 + oldW, y1: y - 1, x2: x1 + oldW, y2: y + bh + 1, stroke: C.ink, "stroke-width": 1.3 }, this.viewLayer);
      } else {
        let fill = C.exec;
        let stroke = C.execStroke;
        let dash = null;
        if (b.kind === "overlap") {
          fill = C.overlap;
          stroke = C.overlap;
        } else if (b.kind === "idle") {
          fill = `url(#idle-${this.uid})`;
          stroke = C.mid;
          dash = "3 2";
        } else if (b.kind === "wait" || b.kind === "hold" || b.kind === "stale") {
          fill = `url(#cost-${this.uid})`;
          stroke = C.cost;
          dash = b.kind === "wait" ? "3 2" : null;
        }
        el(
          "rect",
          { x: x1, y, width: bw, height: bh, rx: 1, fill, stroke, "stroke-width": 0.9, "stroke-dasharray": dash },
          this.viewLayer
        );
      }
    }

    // Update live state text in left gutter (calm, zero HUD pills on video)
    const lt = LANE_TEXT[this.lang] ?? LANE_TEXT.zh;
    const busy = this.side.virtual ? lt.waiting : lt.inferOn;
    this.inferStateEl.textContent = activeInfer ? busy : lt.inferOff;
    this.inferStateEl.setAttribute("fill", activeInfer ? C.inferStroke : C.muted);

    this.execStateEl.textContent = lt.states[activeExecKind] ?? lt.states.exec;
    this.execStateEl.setAttribute(
      "fill",
      activeExecKind === "wait" || activeExecKind === "hold" || activeExecKind === "stale" || activeExecKind === "blend"
        ? C.cost
        : activeExecKind === "idle"
          ? C.muted
          : C.execStroke
    );

    // Playhead cursor
    const px = xOf(t);
    this.playLine.setAttribute("x1", px);
    this.playLine.setAttribute("x2", px);
    const tx = Math.max(padL + 23, Math.min(W - padR - 23, px));
    this.playTagBg.setAttribute("x", tx - 23);
    this.playTagTxt.setAttribute("x", tx);
    this.playTagTxt.textContent =
      totalMs >= 2000 ? `${(t / 1000).toFixed(2)}s` : `${Math.round(t)}ms`;

    // Minimap window bracket & cursor
    const mx = (ms) => padL + (Math.min(ms, totalMs) / totalMs) * plotW;
    const mwX = mx(winStart);
    const mwW = Math.max(8, mx(winEnd) - mwX);
    this.miniWinRect.setAttribute("x", mwX);
    this.miniWinRect.setAttribute("width", mwW);
    const mcX = mx(t);
    this.miniCursor.setAttribute("x1", mcX);
    this.miniCursor.setAttribute("x2", mcX);
  }
}
