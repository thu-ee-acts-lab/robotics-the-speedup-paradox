// Rows share a stable condition index across the pooled and per-scene tables.
const text = {
  zh: {
    title: "DOM-CR 正式实验", total: "总进度", complete: "已完成", confirmed: "已确认", pending: "待确认",
    failed: "异常批次", snapshot: "更新于", watch: "自动刷新", stale: "刷新失败，保留上次数据",
    profile: "硬件档位", source: "时延设置", scene: "统计场景", all: "全部场景", trial: "配对回合", seed: "种子",
    fixed: "固定时延", measured: "本机实测", additive: "附加延迟", target_total: "目标时延", virtual: "虚拟时钟",
    sequential: "顺序控制", streaming: "流式控制", demand: "按需渲染",
    pair: "对照", steps: "步数", speed: "物速", delay: "时延", completed: "完成 / 计划",
    wins: "成功 / 完成", rate: "成功率", ci: "95% 区间", chunks: "生成 / 执行块",
    sim: "仿真", wall: "墙钟", penalty: "惩罚后", unit: "步",
    hint: "区间为 Wilson 95% 置信区间。动作块、仿真和墙钟为成功回合均值。惩罚后为全部回合的平均仿真时间，失败按场景预算计。",
    compare: "在表中点选 A 和 B，对照相同场景与种子。", noVideo: "未录像",
    success: "成功", timeout: "超时", native_failure: "任务失败", held: "保持",
    missing: "此回合尚未确认", cameras: ["腕部", "正面", "侧面", "全景"],
    clock: "按仿真时间同步", camera: "视角",
  },
  en: {
    title: "DOM-CR study", total: "Overall", complete: "Complete", confirmed: "Confirmed", pending: "Pending",
    failed: "Failed batches", snapshot: "Updated", watch: "Auto-refresh", stale: "Refresh failed. Showing last snapshot.",
    profile: "Hardware profile", source: "Latency", scene: "Scope", all: "All scenes", trial: "Paired trial", seed: "Seed",
    fixed: "Fixed latency", measured: "Measured", additive: "Added delay", target_total: "Target latency", virtual: "Virtual clock",
    sequential: "Sequential", streaming: "Streaming", demand: "On-demand rendering",
    pair: "Pair", steps: "Steps", speed: "Speed", delay: "Delay", completed: "Done / plan",
    wins: "Success / done", rate: "Success", ci: "95% CI", chunks: "Chunks made / used",
    sim: "Sim", wall: "Wall", penalty: "Penalized", unit: "steps",
    hint: "Intervals show 95% Wilson bounds. Chunks, sim and wall time average successful trials. Penalized sim time includes all trials and charges failures the full budget.",
    compare: "Pick A and B in the table to compare the same scene and seed.", noVideo: "No recording",
    success: "Success", timeout: "Timeout", native_failure: "Task failure", held: "Held",
    missing: "Trial pending confirmation", cameras: ["Wrist", "Front", "Side", "All"],
    clock: "Synced in simulation time", camera: "Camera",
  },
};

const sceneName = task => task.match(/^1-1_place_franka_([^_]+)_/)?.[1] ?? task;
const pct = v => v == null ? "—" : `${+(100 * v).toFixed(1)}%`;
const value = v => v == null ? "—" : v.toFixed(2);
const pairLabel = (row, t) => `${row.sampling_steps} ${t.unit === "steps" && row.sampling_steps === 1 ? "step" : t.unit} · ${row.object_speed_scale}×`;

function ratePlot(row) {
  if (row.success_rate == null) return "—";
  const {success_rate: rate, ci95_low: low, ci95_high: high} = row;
  return `<span class="study-range" aria-hidden="true">
    <i style="left:${100*low}%;width:${100*(high-low)}%"></i>
    <b style="left:${100*rate}%"></b></span>
    <span>${pct(low)} – ${pct(high)}</span>`;
}

function tableRow(row, i, picks, t) {
  const {episodes: n, expected_episodes: expected} = row;
  const chosen = picks.indexOf(i);
  const buttons = picks.map((current, slot) => {
    const name = slot ? "B" : "A";
    return `<button type="button" data-slot="${slot}" data-index="${i}" aria-pressed="${current === i}"
      aria-label="${name} · ${pairLabel(row, t)}">${name}</button>`;
  });
  return `<tr data-chosen="${chosen}">
    <td>${buttons.join("")}</td>
    <td>${row.sampling_steps}</td><td>${row.object_speed_scale}×</td>
    <td><strong>${pct(row.success_rate)}</strong></td>
    <td>${n ? `${row.successes} / ${n}` : "—"}</td>
    <td>${n} / ${expected}</td>
    <td class="study-ci">${ratePlot(row)}</td>
    <td>${row.delay_mode === "measured" ? "—" : row.latency_ms}</td>
    <td>${row.successes ? `${value(row.mean_chunks_success)} / ${value(row.mean_applied_chunks_success)}` : "—"}</td>
    <td>${value(row.mean_sim_s_success)}</td><td>${value(row.mean_wall_s_success)}</td>
    <td>${value(row.mean_penalized_sim_s)}</td></tr>`;
}

function side(row, run, t) {
  const title = pairLabel(row, t) + (row.delay_mode === "measured" ? "" : ` · ${row.latency_ms} ms`);
  if (!run) return {title, meta: t.pending, placeholder: t.missing, totalMs: 0,
    inferBlocks: [], execBlocks: [], video: null};
  const meta = `${t[run.reason]} · ${t.held} ${run.held}/${run.totalSteps}`;
  const placeholder = `${t.noVideo} · ${t.sim} ${value(run.totalMs / 1000)} s · ${t.wall} ${value(run.wallSeconds)} s · ${t.chunks} ${run.chunks}/${run.applied}`;
  return {...run, title, meta, placeholder};
}

export class DomStudyView {
  constructor(root, compare) {
    this.root = root;
    this.camera = 1;
    root.addEventListener("change", event => {
      const select = event.target;
      const i = select.selectedIndex;
      if (select.id === "study-profile") this.profile = i;
      if (select.id === "study-scope") {
        this.scope = i;
        this.preferMatch();
      }
      if (select.id === "study-trial") this.trial = Number(select.value);
      compare();
      root.querySelector("#" + select.id).focus({preventScroll:true});
    });
    root.addEventListener("click", event => {
      const btn = event.target.closest("button");
      if (!btn) return;
      if (btn.dataset.camera != null) {
        this.camera = Number(btn.dataset.camera);
        this.draw();
      } else {
        const slot = Number(btn.dataset.slot);
        const index = Number(btn.dataset.index);
        if (this.picks[1 - slot] === index) this.picks.reverse();
        else this.picks[slot] = index;
        compare();
      }
      const selector = btn.dataset.camera != null ? `button[data-camera="${this.camera}"]`
        : `button[data-slot="${btn.dataset.slot}"][data-index="${btn.dataset.index}"]`;
      root.querySelector(selector)?.focus({preventScroll:true});
    });
  }

  get rows() {
    const all = this.scope ? this.data.perScene.filter(r => r.task === this.scenes[this.scope-1]) : this.data.summary;
    return all.filter(r => r.hardware === this.profiles[this.profile]);
  }

  get candidates() {
    return this.data.trials.map((v, i) => i).filter(i =>
      !this.scope || this.data.trials[i].task === this.scenes[this.scope-1]);
  }

  get keys() {
    const indices = this.data.summary.flatMap((r, i) => r.hardware === this.profiles[this.profile] ? [i] : []);
    return this.picks.map(i => indices[i]);
  }

  preferMatch() {
    const ids = this.candidates;
    const keys = this.keys;
    const has = (id, key) => this.data.trials[id].runs[key];
    this.trial = ids.find(id => keys.every(key => has(id, key)))
      ?? ids.find(id => keys.some(key => has(id, key))) ?? ids[0];
  }

  render(data, lang) {
    const active = data?.id === "dom-study";
    this.root.hidden = !active;
    document.body.classList.toggle("is-study", active);
    if (!active) return null;
    document.body.classList.add("is-dom-cr");
    this.lang = lang;
    if (this.data !== data) {
      this.data = data;
      this.scenes = [...new Set(data.trials.map(v => v.task))];
      this.profiles = [...new Set(data.summary.map(v => v.hardware))];
      this.scope = this.profile = 0;
      const rows = this.rows;
      const base = rows.findIndex(r => r.sampling_steps === 10);
      this.picks = rows.length === 1 ? [0] : base > 0 ? [base, 0] : [0, 1];
      this.preferMatch();
    }
    this.draw();
    const t = text[lang];
    const runs = data.trials[this.trial].runs;
    const [left, right] = this.keys.map(k => side(data.summary[k], runs[k], t));
    const empty = {title: "", meta: "", totalMs: 0, inferBlocks: [], execBlocks: [], video: null};
    return {left, right: right ?? empty};
  }

  draw() {
    const t = text[this.lang];
    const {summary, completed, expected, updated, failedAttempts, watching} = this.data;
    const row = summary[0];
    const stamp = new Date(updated).toLocaleTimeString(this.lang === "zh" ? "zh-CN" : "en-GB");
    const header = [t.pair, t.steps, t.speed, t.rate, t.wins, t.completed, t.ci, `${t.delay} (ms)`,
      t.chunks, `${t.sim} (s)`, `${t.wall} (s)`, `${t.penalty} (s)`];
    const mode = row.mode.endsWith("-non-streaming") ? t.sequential : t.streaming;
    const keys = this.keys;
    const video = keys.some(k => this.data.trials[this.trial].runs[k]?.video);
    const x = this.root.querySelector(".study-table")?.scrollLeft ?? 0;
    this.root.innerHTML = `
      <div class="study-heading">
        <div><h2>${t.title}</h2><span>${mode} · ${t[row.delay_mode]} · ${row.rendering_mode}${row.on_demand_render ? " · "+t.demand : ""}</span></div>
        <div class="study-progress" role="status">
          <strong>${t.total} ${completed} / ${expected} ${completed === expected ? t.complete : t.confirmed}</strong>
          <progress value="${completed}" max="${expected}" aria-label="${t.confirmed}"></progress>
          <span>${t.pending} ${expected-completed} · ${t.failed} ${failedAttempts}</span>
          <span id="study-stamp">${this.stale ? t.stale : `${watching ? t.watch+" · " : ""}${t.snapshot} ${stamp}`}</span>
        </div>
      </div>
      <div class="study-filters">
        <label>${row.hardware == null ? t.source : t.profile}<select id="study-profile"></select></label>
        <label>${t.scene}<select id="study-scope"></select></label>
        <span>${this.picks.length > 1 ? t.compare : ""}</span>
      </div>
      <div class="study-table" tabindex="0" role="region" aria-label="${t.title}">
        <table><thead><tr>${header.map(h => `<th scope="col">${h}</th>`).join("")}</tr></thead>
        <tbody>${this.rows.map((r, i) => tableRow(r, i, this.picks, t)).join("")}</tbody></table>
      </div>
      <p class="study-note">${t.hint}</p>
      <div class="study-controls">
        <label>${t.trial}<select id="study-trial"></select></label>
        ${video ? `<div class="cr-toggle" role="group" aria-label="${t.camera}">
          ${t.cameras.map((label, i) => `<button data-camera="${i}" aria-pressed="${this.camera === i}">${label}</button>`).join("")}
        </div>` : `<span>${t.clock}</span>`}
      </div>`;
    this.root.querySelector(".study-table").scrollLeft = x;
    const profiles = this.root.querySelector("#study-profile");
    this.profiles.forEach((v, i) => profiles.add(new Option(v ?? (row.delay_mode === "virtual" ? t.fixed : t[row.delay_mode]), i, false, this.profile === i)));
    profiles.disabled = profiles.length === 1;
    const scope = this.root.querySelector("#study-scope");
    scope.add(new Option(t.all, 0, false, this.scope === 0));
    this.scenes.forEach((task, i) => {
      const option = new Option(sceneName(task), i + 1, false, this.scope === i + 1);
      option.title = task;
      scope.add(option);
    });
    const trials = this.root.querySelector("#study-trial");
    for (const i of this.candidates) {
      const trial = this.data.trials[i];
      const count = keys.filter(k => trial.runs[k]).length;
      const label = `${sceneName(trial.task)} · ${t.seed} ${trial.seed} (${count}/${this.picks.length})`;
      const option = new Option(label, i, false, this.trial === i);
      option.title = trial.task;
      trials.add(option);
    }
    trials.disabled = trials.length === 1;
    const pending = !keys.some(k => this.data.trials[this.trial].runs[k]);
    document.querySelector(".player").classList.toggle("pending", pending);
    const split = document.querySelector(".split");
    split.dataset.camera = this.camera;
    split.classList.toggle("only-left", this.picks.length === 1);
    split.classList.toggle("no-video", !video);
  }
}
