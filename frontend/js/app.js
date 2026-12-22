import { DomCrView } from "./dom-cr.js";
import { DomStudyView } from "./dom-study.js";
import { ExecutionTimeline } from "./timeline.js";

const UI_TEXT = {
  zh: {
    docTitle: "模型推理与机器执行 · The Speedup Paradox",
    pageTitle: "模型推理与机器执行",
    tabStatic: "静态",
    tabDynamic: "动态",
    play: "播放",
    pause: "暂停",
    reset: "重置",
    refill: "整块生成",
    virtual: "虚拟时延",
    service: "生成至释放",
    hold: "保持上一条指令",
    mediaError: "浏览器无法播放此录像",
    lgInfer: "模型推理",
    lgExec: "机器执行",
    lgOverlap: "异步重叠执行",
    lgIdle: "静态推理等待",
    lgCost: "边界等待 / Hold-Last / 旧队列",
    lgBlend: "Fine 边界混合",
    langButton: "EN",
  },
  en: {
    docTitle: "Inference & Execution · The Speedup Paradox",
    pageTitle: "Model Inference & Robot Execution",
    tabStatic: "Static",
    tabDynamic: "Dynamic",
    play: "Play",
    pause: "Pause",
    reset: "Reset",
    refill: "Chunk refill",
    virtual: "Virtual latency",
    service: "Generation to release",
    hold: "Hold last command",
    mediaError: "Recording unavailable",
    lgInfer: "Model Inference",
    lgExec: "Robot Execution",
    lgOverlap: "Async Overlap",
    lgIdle: "Static Idle Wait",
    lgCost: "Boundary Wait / Hold-Last / Stale Queue",
    lgBlend: "Fine Duty-Cycle Blend",
    langButton: "中文",
  },
};

const state = {
  data: null,
  lang: "zh",
  domain: "static",
  caseIdx: 0,
  variantIdx: 0,
  paired: null,
  playing: true,
  speed: 1,
  timeMs: 0,
  lastWall: null,
};

const els = {
  tabStatic: document.getElementById("tab-static"),
  tabDynamic: document.getElementById("tab-dynamic"),
  langToggle: document.getElementById("lang-toggle"),
  caseTabs: document.getElementById("case-tabs"),
  variantSelect: document.getElementById("variant-select"),
  btnPlay: document.getElementById("btn-play"),
  btnReset: document.getElementById("btn-reset"),
  scrub: document.getElementById("scrub"),
  timeReadout: document.getElementById("time-readout"),
  speed: document.getElementById("speed"),
  cols: {
    left: colRefs("col-left"),
    right: colRefs("col-right"),
  },
};

const domCr = new DomCrView(document.getElementById("dom-cr"), mountVariant);

const study = new DomStudyView(document.getElementById("dom-study"), mountVariant);

function pickText(field) {
  if (field && typeof field === "object") {
    return field[state.lang] ?? field.zh ?? field.en ?? "";
  }
  return String(field ?? "");
}

function colRefs(id) {
  const root = document.getElementById(id);
  const video = root.querySelector("video");
  const col = {
    title: root.querySelector("[data-title]"),
    meta: root.querySelector("[data-meta]"),
    timelineEl: root.querySelector("[data-timeline]"),
    video,
    placeholder: root.querySelector("[data-placeholder]"),
    currentVideoSrc: "",
    pendingSeek: null,
    execTotalMs: 1,
  };
  video.addEventListener("error", () => {
    if (!col.currentVideoSrc) return;
    col.placeholder.textContent = UI_TEXT[state.lang].mediaError;
    col.placeholder.hidden = false;
  });
  video.addEventListener("seeked", () => {
    if (col.pendingSeek != null) {
      const next = col.pendingSeek;
      col.pendingSeek = null;
      if (Math.abs(video.currentTime - next) > 0.04) {
        video.currentTime = next;
      }
    }
  });
  return col;
}

function activeCase() {
  const list = state.data?.[state.domain] ?? [];
  return list[state.caseIdx] ?? list[0] ?? null;
}

function activeVariant() {
  if (state.paired) return state.paired;
  const c = activeCase();
  if (!c) return null;
  const list = c.variants ?? [];
  return list[state.variantIdx] ?? list[0] ?? null;
}

function seekToMs(ms) {
  const cur = activeVariant();
  if (!cur) return;
  const maxMs = Math.max(cur.left.totalMs, cur.right.totalMs, 1);
  state.timeMs = Math.max(0, Math.min(maxMs, ms));
  syncFrame(true);
}

const timelines = {
  left: new ExecutionTimeline(els.cols.left.timelineEl, { onSeekMs: seekToMs }),
  right: new ExecutionTimeline(els.cols.right.timelineEl, { onSeekMs: seekToMs }),
};

function computeExecTotalMs(side) {
  let total = 0;
  for (const b of side.execBlocks) {
    if (b.kind === "exec" || b.kind === "overlap") {
      total += Math.max(0, b.end - b.start);
    }
  }
  return Math.max(1, total);
}

function sampleVideoMotion(col, side, tMs) {
  if (tMs >= side.totalMs) {
    return { frac: 1, moving: false, naturalSpanSec: side.totalMs / 1000 };
  }
  if (side.videoSyncMode !== "step_freeze") {
    return {
      frac: Math.max(0, Math.min(1, tMs / Math.max(1, side.totalMs))),
      moving: true,
      naturalSpanSec: Math.max(0.05, side.totalMs / 1000),
    };
  }

  let execDoneMs = 0;
  let moving = false;
  for (const b of side.execBlocks) {
    if (b.kind !== "exec" && b.kind !== "overlap") continue;
    const len = Math.max(0, b.end - b.start);
    if (tMs > b.start) {
      execDoneMs += Math.min(len, tMs - b.start);
    }
    if (tMs >= b.start && tMs < b.end) {
      moving = true;
    }
  }
  return {
    frac: Math.max(0, Math.min(1, execDoneMs / col.execTotalMs)),
    moving,
    naturalSpanSec: Math.max(0.05, col.execTotalMs / 1000),
  };
}

function safeSeek(col, targetSec) {
  const vid = col.video;
  if (vid.seeking) {
    col.pendingSeek = targetSec;
    return;
  }
  col.pendingSeek = null;
  try {
    vid.currentTime = targetSec;
  } catch {
    // Synced once loadeddata fires.
  }
}

function syncVideo(col, side, tMs, forceSeek) {
  if (!side.video) return;
  const vid = col.video;
  const dur = vid.duration;
  if (!Number.isFinite(dur) || dur <= 0 || vid.readyState < 1) return;

  const { frac, moving, naturalSpanSec } = sampleVideoMotion(col, side, tMs);
  const targetSec = frac * Math.max(0.01, dur - 0.03);
  const shouldPlay = state.playing && moving;

  if (shouldPlay) {
    const desiredRate = Math.max(0.1, Math.min(8, (dur / naturalSpanSec) * state.speed));
    if (Math.abs(vid.playbackRate - desiredRate) > 0.03) {
      vid.playbackRate = desiredRate;
    }
    if (forceSeek || Math.abs(vid.currentTime - targetSec) > 0.22) {
      safeSeek(col, targetSec);
    }
    if (vid.paused) {
      const p = vid.play();
      if (p && typeof p.catch === "function") p.catch(() => {});
    }
  } else {
    if (!vid.paused) {
      vid.pause();
    }
    if (forceSeek || Math.abs(vid.currentTime - targetSec) > 0.08) {
      safeSeek(col, targetSec);
    }
  }
}

function syncFrame(forceSeek = false) {
  const cur = activeVariant();
  if (!cur) return;
  const maxMs = Math.max(cur.left.totalMs, cur.right.totalMs, 1);

  timelines.left.update(state.timeMs);
  timelines.right.update(state.timeMs);
  syncVideo(els.cols.left, cur.left, state.timeMs, forceSeek);
  syncVideo(els.cols.right, cur.right, state.timeMs, forceSeek);

  els.scrub.value = String(Math.round((state.timeMs / maxMs) * 1000));
  els.timeReadout.textContent = `${(state.timeMs / 1000).toFixed(2)}s / ${(maxMs / 1000).toFixed(2)}s`;
}

function renderVariantSelect() {
  const c = activeCase();
  const list = c?.variants ?? [];
  if (list.length <= 1) {
    els.variantSelect.hidden = true;
    els.variantSelect.innerHTML = "";
    return;
  }
  els.variantSelect.hidden = false;
  els.variantSelect.innerHTML = "";
  list.forEach((v, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = pickText(v.label);
    opt.selected = idx === state.variantIdx;
    els.variantSelect.appendChild(opt);
  });
}

function applyLanguage() {
  const t = UI_TEXT[state.lang];
  document.documentElement.lang = state.lang === "en" ? "en" : "zh-CN";
  document.title = t.docTitle;
  els.langToggle.textContent = t.langButton;
  els.btnPlay.textContent = state.playing ? t.pause : t.play;

  for (const node of document.querySelectorAll("[data-i18n]")) {
    const key = node.dataset.i18n;
    if (t[key]) node.textContent = t[key];
  }

  renderCaseTabs();
  renderVariantSelect();
  renderComparison();
  const cur = activeVariant();
  if (cur) {
    for (const sideKey of ["left", "right"]) {
      const side = cur[sideKey];
      const col = els.cols[sideKey];
      col.title.textContent = pickText(side.title);
      col.meta.textContent = pickText(side.meta);
      if (!side.video) col.placeholder.textContent = side.placeholder;
      else if (col.video.error) col.placeholder.textContent = t.mediaError;
      timelines[sideKey].setLang(state.lang, state.timeMs);
    }
  }
}

function showActiveTab() {
  const tabs = els.caseTabs;
  if (!state.paired || tabs.scrollWidth <= tabs.clientWidth) return;
  const bar = tabs.getBoundingClientRect();
  const active = tabs.children[state.caseIdx].getBoundingClientRect();
  if (active.left < bar.left) tabs.scrollLeft += active.left - bar.left;
  if (active.right > bar.right) tabs.scrollLeft += active.right - bar.right;
}

function renderComparison() {
  const paired = domCr.render(activeCase(), state.lang);
  const review = study.render(activeCase(), state.lang);
  state.paired = review ?? paired;
  const t = UI_TEXT[state.lang];
  const service = review && activeCase().summary[0].delay_mode === "virtual" ? t.virtual : t.service;
  document.querySelector('[data-i18n="lgInfer"]').textContent = review ? service : paired ? t.refill : t.lgInfer;
  showActiveTab();
  document.querySelector('[data-i18n="lgCost"]').textContent = state.paired ? t.hold : t.lgCost;
}

function mountVariant() {
  renderComparison();
  const cur = activeVariant();
  if (!cur) return;
  state.timeMs = 0;
  state.lastWall = null;

  for (const sideKey of ["left", "right"]) {
    const side = cur[sideKey];
    const col = els.cols[sideKey];
    col.title.textContent = pickText(side.title);
    col.meta.textContent = pickText(side.meta);
    col.execTotalMs = computeExecTotalMs(side);
    col.pendingSeek = null;
    timelines[sideKey].lang = state.lang;
    timelines[sideKey].setSide(side);

    const vid = col.video;
    col.timelineEl.hidden = !side.totalSteps && !!state.paired;
    col.placeholder.textContent = side.placeholder ?? "";
    col.placeholder.hidden = !!side.video;
    vid.hidden = !side.video;
    vid.muted = true;
    vid.playsInline = true;
    if (col.currentVideoSrc !== side.video) {
      vid.pause();
      col.currentVideoSrc = side.video;
      if (side.video) vid.src = side.video;
      else vid.removeAttribute("src");
      vid.load();
      vid.onloadeddata = () => syncFrame(true);
    }
  }

  for (const btn of els.caseTabs.querySelectorAll("button")) {
    btn.classList.toggle("is-active", Number(btn.dataset.idx) === state.caseIdx);
  }
  renderVariantSelect();
  syncFrame(true);
}

function renderCaseTabs() {
  els.caseTabs.innerHTML = "";
  const list = state.data?.[state.domain] ?? [];
  list.forEach((c, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "case-btn";
    btn.dataset.idx = String(idx);
    btn.textContent = c.id === "dom_avocado"
      ? pickText({ zh: "DynamicVLA · 流式控制", en: "DynamicVLA · Streaming" })
      : pickText(c.label);
    btn.classList.toggle("is-active", idx === state.caseIdx);
    btn.addEventListener("click", () => {
      state.caseIdx = idx;
      state.variantIdx = c.defaultVariant ?? 0;
      mountVariant();
    });
    els.caseTabs.appendChild(btn);
  });
}

function setDomain(domain, id) {
  state.domain = domain;
  state.caseIdx = Math.max(0, state.data[domain].findIndex(c => c.id === id));
  const first = activeCase();
  state.variantIdx = first?.defaultVariant ?? 0;
  els.tabStatic.setAttribute("aria-selected", String(domain === "static"));
  els.tabDynamic.setAttribute("aria-selected", String(domain === "dynamic"));
  renderCaseTabs();
  mountVariant();
}

function tick(now) {
  if (state.playing && state.data) {
    const cur = activeVariant();
    if (cur && state.lastWall != null) {
      const dtMs = Math.min(80, now - state.lastWall);
      const maxMs = Math.max(cur.left.totalMs, cur.right.totalMs, 1);
      const nextMs = state.timeMs + dtMs * state.speed;
      const wrapped = nextMs >= maxMs;
      state.timeMs = wrapped ? nextMs % maxMs : nextMs;
      syncFrame(wrapped);
    }
    state.lastWall = now;
  } else {
    state.lastWall = null;
  }
  requestAnimationFrame(tick);
}

function bindEvents() {
  window.addEventListener("resize", showActiveTab);
  els.tabStatic.addEventListener("click", () => setDomain("static"));
  els.tabDynamic.addEventListener("click", () => setDomain("dynamic"));
  els.langToggle.addEventListener("click", () => {
    state.lang = state.lang === "zh" ? "en" : "zh";
    applyLanguage();
  });
  els.variantSelect.addEventListener("change", () => {
    state.variantIdx = Number(els.variantSelect.value);
    mountVariant();
  });
  els.btnPlay.addEventListener("click", () => {
    state.playing = !state.playing;
    state.lastWall = null;
    const t = UI_TEXT[state.lang];
    els.btnPlay.textContent = state.playing ? t.pause : t.play;
    syncFrame(false);
  });
  els.btnReset.addEventListener("click", () => {
    state.timeMs = 0;
    state.lastWall = null;
    syncFrame(true);
  });
  els.scrub.addEventListener("input", () => {
    const cur = activeVariant();
    if (!cur) return;
    const maxMs = Math.max(cur.left.totalMs, cur.right.totalMs, 1);
    seekToMs((Number(els.scrub.value) / 1000) * maxMs);
  });
  els.speed.addEventListener("change", () => {
    state.speed = Number(els.speed.value);
    syncFrame(false);
  });
}

function pollStudy() {
  const index = state.data.dynamic.findIndex(c => c.id === "dom-study");
  const current = state.data.dynamic[index];
  if (!current?.watching) return;
  setTimeout(async () => {
    try {
      if (document.hidden || current !== activeCase()) return;
      const response = await fetch("./data/cases.json", {cache: "no-cache"});
      if (!response.ok) throw new Error(response.statusText);
      const latest = (await response.json()).dynamic.find(c => c.id === "dom-study");
      if (!latest) throw new Error("Study unavailable");
      if (latest.updated === current.updated && !study.stale) return;
      study.stale = false;
      if (latest.created !== current.created) {
        state.data.dynamic[index] = latest;
        if (latest === activeCase()) mountVariant();
      } else {
        // Confirmed trials never change. Keep playing while other trials arrive.
        const changed = study.keys.some(k =>
          !current.trials[study.trial].runs[k] && latest.trials[study.trial].runs[k]);
        Object.assign(current, latest);
        if (current === activeCase()) {
          if (changed) mountVariant();
          else study.draw();
        }
      }
    } catch (error) {
      console.warn("DOM study refresh", error);
      study.stale = true;
      if (current === activeCase()) study.draw();
    } finally {
      pollStudy();
    }
  }, 10000);
}

async function init() {
  bindEvents();
  const resp = await fetch("./data/cases.json", { cache: "no-store" });
  if (!resp.ok) return;
  state.data = await resp.json();
  applyLanguage();
  const id = location.hash.slice(1);
  const openDynamic = state.data.dynamic.some(c => c.id === id);
  els.tabStatic.disabled = !state.data.static.length;
  els.tabDynamic.disabled = !state.data.dynamic.length;
  setDomain(openDynamic || !state.data.static.length ? "dynamic" : "static", id);
  window.addEventListener("hashchange", () => {
    const tab = location.hash.slice(1);
    if (state.data.dynamic.some(c => c.id === tab)) setDomain("dynamic", tab);
  });
  pollStudy();
  requestAnimationFrame(tick);
}

init();
