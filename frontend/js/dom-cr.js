// Paired DOM-CR playback. A row compares speeds, a column compares against s=10.
const STEPS = [1, 2, 5, 10];
const SPEEDS = [100, 125];
const LABELS = {
  zh: {
    speed: "对比物速", sampling: "对照 10 步", steps: "采样步数",
    metrics: {
      refill: "整块生成 Tinf · ms", cache_pop: "缓存取动作 · ms",
      amortized: "单动作摊销 · ms", chunk: "名义块周期 · ms", success: "成功率",
    },
    note: "墙钟均值含预处理和节奏补偿。",
    chunk: "名义周期 = Tinf + 20 × 40 ms。",
    amortized: "按调用次数合并整块生成与缓存取动作的墙钟耗时。",
    counts: "分数为成功回合数 / 已完成回合数。",
    protocol: "每块 20 个动作，每步 40 ms。等待新动作时保持上一条指令，物体继续运动。",
    camera: "相机视角", cameras: ["腕部", "正面", "侧面", "全景"],
    trial: "配对回合", shared: "单卡", split: "双卡",
    pilot: "试跑", full: "完整矩阵", missing: "待采集", noVideo: "无录像",
    ok: "成功", fail: "未成功", held: "保持", unit: "步",
    seed: "种子", time: "时间轴使用仿真时间",
  },
  en: {
    speed: "Compare speeds", sampling: "vs 10 steps", steps: "Steps",
    metrics: {
      refill: "Chunk refill Tinf · ms", cache_pop: "Cache pop · ms",
      amortized: "Per-action mean · ms", chunk: "Nominal cycle · ms", success: "Success rate",
    },
    note: "Wall times include preprocessing and pacing.",
    chunk: "Nominal cycle = Tinf + 20 × 40 ms.",
    amortized: "Mean wall time across all refill and cache calls.",
    counts: "Fractions show successes / completed trials.",
    protocol: "20 actions per chunk, 40 ms per step. The last command stays active while the object moves during a refill.",
    camera: "Camera", cameras: ["Wrist", "Front", "Side", "All"],
    trial: "Paired trial", shared: "Single GPU", split: "Dual GPU",
    pilot: "Pilot", full: "Full matrix", missing: "Pending", noVideo: "No recording",
    ok: "Success", fail: "Failed", held: "Held", unit: "steps",
    seed: "Seed", time: "Timelines use simulation time",
  },
};

function aggregate(trials, key, metric) {
  const runs = trials.map(t => t.runs[key]).filter(Boolean);
  const wins = runs.filter(run => run.success).length;
  const n = runs.length;
  if (!n) return { n, value: null };
  if (metric === "success") return { n, wins, value: 100 * wins / n };
  // A phase mean is weighted by calls, including calls in failed episodes.
  const phase = metric === "chunk" ? "refill" : metric;
  const samples = runs.flatMap(r => metric === "amortized"
    ? Object.values(r.phases) : [r.phases[phase]]).filter(Boolean);
  const count = samples.reduce((sum, x) => sum + x.count, 0);
  const total = samples.reduce((sum, x) => sum + x.meanMs * x.count, 0);
  const execution = metric === "chunk" ? 20 * 40 : 0;
  return { n, wins, value: count ? total / count + execution : null };
}

function describeSide(trial, key, lang) {
  const t = LABELS[lang];
  const [s, speed] = key.split("-").map(Number);
  const title = `${s} ${lang === "en" && s === 1 ? "step" : t.unit} · ${speed / 100}×`;
  const run = trial.runs[key];
  if (!run) return { title, meta: t.missing, totalMs: 0, video: null, execBlocks: [], inferBlocks: [], placeholder: t.missing };
  const meta = `${run.success ? t.ok : t.fail} · ${t.held} ${run.held}/${run.totalSteps}`;
  return { ...run, title, meta, placeholder: t.noVideo };
}

export class DomCrView {
  constructor(root, onCompare) {
    this.root = root;
    this.onCompare = onCompare;
    this.metric = "refill";
    this.camera = 1;
    this.bySpeed = true;
    this.trial = 0;
    root.addEventListener("change", e => {
      if (e.target.id === "cr-metric") {
        this.metric = e.target.value;
        this.draw();
        root.querySelector("#cr-metric").focus();
      } else if (e.target.id === "cr-trial") {
        this.trial = Number(e.target.value);
        this.chooseDefault();
        this.onCompare();
        root.querySelector("#cr-trial").focus();
      }
    });
    root.addEventListener("click", e => {
      const button = e.target.closest("button");
      if (!button || button.disabled) return;
      const { camera, mode, key } = button.dataset;
      if (camera != null) {
        this.camera = Number(camera);
        this.draw();
      } else {
        if (mode) this.bySpeed = mode === "speed";
        if (key) [this.step, this.speed] = key.split("-").map(Number);
        if (!this.bySpeed && this.step === 10) {
          this.step = STEPS.find(s => s !== 10 && this.current.runs[`${s}-${this.speed}`]) ?? 1;
        }
        this.onCompare();
      }
      root.querySelector(`#${button.id}`)?.focus({ preventScroll: true });
    });
  }

  get current() { return this.data.trials[this.trial]; }

  chooseDefault() {
    const keys = Object.keys(this.current.runs);
    const matched = [10, 1, 2, 5].find(s => SPEEDS.every(v => keys.includes(`${s}-${v}`)));
    [this.step, this.speed] = matched ? [matched, 100] : keys[0].split("-").map(Number);
    this.bySpeed = true;
  }

  render(data, lang) {
    const enabled = data?.id === "dom-cr";
    this.root.hidden = !enabled;
    document.body.classList.toggle("is-dom-cr", enabled);
    if (!enabled) return null;
    if (this.data !== data) {
      this.data = data;
      this.chooseDefault();
    }
    this.lang = lang;
    const [left, right] = this.bySpeed
      ? SPEEDS.map(v => `${this.step}-${v}`)
      : [10, this.step].map(s => `${s}-${this.speed}`);
    this.keys = [left, right];
    this.draw();
    return {
      left: describeSide(this.current, left, lang),
      right: describeSide(this.current, right, lang),
    };
  }

  draw() {
    const t = LABELS[this.lang];
    const { trials, sharedGpu } = this.data;
    const cells = STEPS.flatMap(s => SPEEDS.map(v => {
      const key = `${s}-${v}`;
      return { key, ...aggregate(trials, key, this.metric) };
    }));
    const scenes = new Set(trials.map(r => r.task));
    const full = scenes.size === 10
      && [...scenes].every(scene => trials.filter(r => r.task === scene).length === 5)
      && cells.every(c => c.n === 50);
    const max = this.metric === "success" ? 100 : Math.max(...cells.map(c => c.value ?? 0), 1);
    const explanation = this.metric === "success" ? "" : t[this.metric] ?? t.note;
    const cell = ({ key, value, n, wins }) => {
      const side = this.keys.indexOf(key);
      const display = value == null ? "—" : this.metric === "success"
        ? `${+value.toFixed(1)}%` : value.toFixed(1);
      const [s, v] = key.split("-");
      const enabled = this.bySpeed
        ? SPEEDS.some(speed => this.current.runs[`${s}-${speed}`])
        : !!this.current.runs[key];
      return `<td><button id="cr-${key}" type="button" data-key="${key}"
        aria-pressed="${side >= 0}" data-side="${side}" ${enabled ? "" : "disabled"}
        aria-label="${t.steps} ${s}, ${v}%, ${t.metrics[this.metric]} ${display}, ${n ? wins + '/' + n : t.missing}">
        <strong>${display}</strong><small>${n ? wins + '/' + n : t.missing}</small>
        <i style="width:${100 * (value ?? 0) / max}%"></i>
      </button></td>`;
    };
    this.root.innerHTML = `
      <div class="cr-heading"><h2>DOM-CR</h2><span>${full ? t.full : t.pilot} · ${sharedGpu ? t.shared : t.split}</span></div>
      <p class="cr-protocol"><b>A-last</b> ${t.protocol}</p>
      <div class="cr-toggle">
        <button type="button" id="cr-speed" data-mode="speed" aria-pressed="${this.bySpeed}">${t.speed}</button>
        <button type="button" id="cr-steps" data-mode="steps" aria-pressed="${!this.bySpeed}">${t.sampling}</button>
      </div>
      <select id="cr-metric" aria-label="${t.metrics[this.metric]}"></select>
      <table class="cr-grid">
        <thead><tr><th scope="col">${t.steps}</th><th scope="col">1×</th><th scope="col">1.25×</th></tr></thead>
        <tbody>${STEPS.map((s, i) => `<tr><th scope="row">${s}</th>${cells.slice(2*i, 2*i+2).map(cell).join("")}</tr>`).join("")}</tbody>
      </table>
      <p class="cr-note">${explanation} ${t.counts}</p>
      <label for="cr-trial">${t.trial}</label>
      <select id="cr-trial"></select>
      <div class="cr-toggle cr-cameras" role="group" aria-label="${t.camera}">
        ${t.cameras.map((label, i) => `<button type="button" id="cr-camera-${i}" data-camera="${i}" aria-pressed="${this.camera === i}">${label}</button>`).join("")}
      </div>
      <p class="cr-clock">${t.time}</p>`;
    const metric = this.root.querySelector("#cr-metric");
    for (const [k, v] of Object.entries(t.metrics)) metric.add(new Option(v, k, false, k === this.metric));
    const trialSelect = this.root.querySelector("#cr-trial");
    trials.forEach(({ task, seed }, i) => {
      const object = task.split("_")[3]?.replace(/\d+d$/, "") || task;
      const label = `${this.lang === "zh" && object === "avocado" ? "牛油果" : object} · ${t.seed} ${seed}`;
      trialSelect.add(new Option(label, i, false, i === this.trial));
    });
    trialSelect.disabled = trials.length === 1;
    document.querySelector(".split").dataset.camera = this.camera;
  }
}
