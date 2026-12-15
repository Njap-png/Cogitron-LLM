/* Cogitron dashboard — live, self-updating command deck */

const routes = {
  "/": "tpl-home",
  "/data": "tpl-data",
  "/ingest": "tpl-data",
  "/train": "tpl-train",
  "/pretrain": "tpl-train",
  "/evolve": "tpl-evolve",
  "/generate": "tpl-generate",
  "/metrics": "tpl-metrics",
};

const navFor = {
  "/": null,
  "/data": "data",
  "/ingest": "data",
  "/train": "train",
  "/pretrain": "train",
  "/evolve": "evolve",
  "/generate": "generate",
  "/metrics": "metrics",
};

const app = document.getElementById("app");
const state = {
  status: null,
  presets: null,
  budget: { steps: 400, gens: 3, rsi: 16 },
  igniteMaxSamples: null,
  jobId: null,
  job: null,
  jobTimer: null,
  onJobDone: null,
  prev: { params: null, generation: null },
  sig: { org: null, timeline: null, evoTimeline: null, table: null, spark: null, loss: null, params: null },
  firstStatus: true,
  policyLoaded: false,
  trainPrefilled: false,
  statusBusy: false,
};

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function path() {
  return window.location.pathname.replace(/\/$/, "") || "/";
}

function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtInt(n) {
  const v = Number(n);
  if (!Number.isFinite(v)) return "—";
  return v.toLocaleString("en-US");
}

function fmtParams(n) {
  const v = Number(n);
  if (!Number.isFinite(v) || v <= 0) return "—";
  if (v >= 1e9) return (v / 1e9).toFixed(2) + "B";
  if (v >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (v >= 1e3) return (v / 1e3).toFixed(1) + "K";
  return String(v);
}

function fmtLoss(v, digits = 4) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(digits) : "—";
}

function timeAgo(ts) {
  if (!ts) return "—";
  const seconds = Math.max(0, Date.now() / 1000 - Number(ts));
  if (seconds < 45) return "just now";
  if (seconds < 3600) return `${Math.round(seconds / 60)}m ago`;
  if (seconds < 86400) return `${Math.round(seconds / 3600)}h ago`;
  return `${Math.round(seconds / 86400)}d ago`;
}

function setText(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = value;
}

function setHTML(id, value) {
  const el = document.getElementById(id);
  if (el) el.innerHTML = value;
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || data.message || res.statusText);
  return data;
}

/* ------------------------------------------------------------------ toasts */
function toast(message, kind = "info", ttl = 4200) {
  const host = document.getElementById("toasts");
  if (!host) return;
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = message;
  host.appendChild(el);
  window.setTimeout(() => {
    el.classList.add("out");
    window.setTimeout(() => el.remove(), 320);
  }, ttl);
}

/* ------------------------------------------------------------------- nav */
function setActiveNav() {
  const key = navFor[path()];
  $$(".nav a").forEach((a) => a.classList.toggle("active", a.dataset.nav === key));
}

function render() {
  const key = routes[path()] || "tpl-home";
  const tpl = document.getElementById(key);
  if (!tpl) return;
  app.innerHTML = "";
  app.appendChild(tpl.content.cloneNode(true));
  state.policyLoaded = false;
  state.trainPrefilled = false;
  // The DOM was replaced, so every cached render signature is stale.
  state.sig = {};
  setActiveNav();
  wirePage();
  if (state.status) applyStatus(state.status);
  refreshStatus();
}

/* ---------------------------------------------------------------- console */
function openConsole(kind = "job") {
  const box = document.getElementById("console");
  const title = document.getElementById("console-kind");
  if (title) title.textContent = kind;
  if (box) {
    box.classList.add("open");
    box.setAttribute("aria-hidden", "false");
  }
  if (state.job) updateConsole(state.job);
}

function closeConsole() {
  const box = document.getElementById("console");
  if (box) {
    box.classList.remove("open");
    box.setAttribute("aria-hidden", "true");
  }
}

function updateConsole(job) {
  if (!job) return;
  state.job = job;
  const status = document.getElementById("console-status");
  if (status) {
    status.textContent = job.status;
    status.className = `console-status ${job.status}`;
  }
  setText("console-kind", job.kind);
  const meta = document.getElementById("console-meta");
  if (meta) {
    const bits = [`${job.id}`, `${job.elapsed ?? 0}s`];
    if (job.message) bits.push(job.message);
    if (job.cancel_requested && job.status === "running") bits.push("cancelling…");
    meta.textContent = bits.join(" · ");
  }
  const log = document.getElementById("console-log");
  if (log) {
    const lines = job.logs || [];
    log.textContent = lines.length ? lines.join("\n") : "waiting for output…";
    log.scrollTop = log.scrollHeight;
  }
  const cancel = document.getElementById("console-cancel");
  if (cancel) {
    cancel.disabled = !["queued", "running"].includes(job.status);
    cancel.textContent = job.cancel_requested ? "stopping…" : "stop";
  }
}

async function startJob(url, body, opts = {}) {
  openConsole(opts.kind || "job");
  try {
    const job = await api(url, { method: "POST", body: JSON.stringify(body || {}) });
    updateConsole(job);
    watchJob(job.id, opts);
    return job;
  } catch (err) {
    toast(String(err.message || err), "error", 6500);
    return null;
  }
}

function watchJob(jobId, opts = {}) {
  window.clearInterval(state.jobTimer);
  state.jobId = jobId;
  state.onJobDone = opts.onDone || null;

  const tick = async () => {
    try {
      const job = await api(`/api/jobs/${jobId}`);
      updateConsole(job);
      if (["done", "error", "cancelled"].includes(job.status)) {
        window.clearInterval(state.jobTimer);
        state.jobTimer = null;
        state.jobId = null;
        state.job = job;
        if (job.status === "done") toast(`${job.kind} complete`, "ok");
        if (job.status === "error") toast(job.error || `${job.kind} failed`, "error", 7000);
        if (job.status === "cancelled") toast(`${job.kind} cancelled`, "warn");
        await refreshStatus(true);
        const cb = state.onJobDone;
        state.onJobDone = null;
        if (cb) await cb(job);
      }
    } catch (err) {
      window.clearInterval(state.jobTimer);
      state.jobTimer = null;
      toast(String(err.message || err), "error");
    }
  };
  tick();
  state.jobTimer = window.setInterval(tick, 1000);
}

/* ------------------------------------------------------------- status poll */
async function refreshStatus(force = false) {
  if (state.statusBusy && !force) return;
  state.statusBusy = true;
  try {
    const data = await api("/api/status");
    state.status = data;
    applyStatus(data);
    const pill = document.getElementById("health-pill");
    if (pill) {
      pill.classList.add("online");
      pill.classList.remove("offline");
    }
  } catch (err) {
    const pill = document.getElementById("health-pill");
    if (pill) {
      pill.textContent = "offline";
      pill.classList.add("offline");
      pill.classList.remove("online");
    }
  } finally {
    state.statusBusy = false;
  }
}

function applyStatus(s) {
  // The checkpoint is the organism's real body; the config is its growth target.
  // Prefer checkpoint metadata when a sidecar is available so every view shows
  // the architecture that is actually on disk.
  const ck = s.checkpoint || {};
  if (ck.exists && ck.model && ck.params && ck.params.total) {
    s.config = s.config || {};
    s.config.config = { ...(s.config.config || {}), model: ck.model };
    s.config.parameters = ck.params;
    s.config.checkpoint_backed = true;
  }

  const health = s.health || {};
  const cfg = (s.config && s.config.config) || {};
  const model = cfg.model || {};
  const params = (s.config && s.config.parameters && s.config.parameters.total) || 0;
  const gen = Number((s.evolution && s.evolution.state && s.evolution.state.generation) || 0);

  const hp = document.getElementById("health-pill");
  if (hp) {
    hp.textContent = `${health.device || "cpu"} · torch ${String(health.pytorch || "").split("+")[0]}`;
    hp.title = health.cuda ? "CUDA available" : "CPU only";
  }

  const active = (s.jobs && s.jobs.active) || [];
  const jp = document.getElementById("job-pill");
  if (jp) {
    if (active.length) {
      jp.textContent = `${active[0].kind} · ${active[0].status}`;
      jp.className = "job-pill running";
    } else {
      jp.textContent = "idle";
      jp.className = "job-pill";
    }
  }

  if (!state.firstStatus) {
    if (gen > (state.prev.generation ?? 0)) {
      toast(
        `Cogitron evolved → generation ${gen}. Weights transplanted into a larger architecture.`,
        "grow",
        9000
      );
      flashOrganism();
    } else if (params > (state.prev.params ?? 0)) {
      toast(`Capacity increased → ${fmtParams(params)} parameters`, "grow", 7000);
      flashOrganism();
    }
  }
  state.prev = { params, generation: gen };
  state.firstStatus = false;

  renderHome(s);
  renderDataPage(s);
  renderTrainPage(s);
  renderEvolvePage(s);
  renderGeneratePage(s);
  renderMetricsPage(s);
  renderJobLogs(s);
}

function jobFor(s, kinds) {
  const active = (s.jobs && s.jobs.active) || [];
  const recent = (s.jobs && s.jobs.recent) || [];
  return (
    active.find((j) => kinds.includes(j.kind)) ||
    recent.find((j) => kinds.includes(j.kind)) ||
    null
  );
}

function renderJobLogs(s) {
  const targets = [
    { kinds: ["ingest"], log: "ingest-log" },
    { kinds: ["pretrain"], log: "pretrain-log" },
    { kinds: ["evolve", "rsi", "autopilot"], log: "evolve-log" },
  ];
  targets.forEach((t) => {
    const pre = document.getElementById(t.log);
    if (!pre) return;
    const job = jobFor(s, t.kinds);
    const key = `${job ? job.id : ""}:${job ? job.logs.length : 0}:${job ? job.status : ""}`;
    const sigKey = `log:${t.log}`;
    if (state.sig[sigKey] === key) return;
    state.sig[sigKey] = key;
    if (!job) {
      pre.innerHTML = '<span class="console-empty">no job yet — start one above</span>';
      return;
    }
    const lines = job.logs || [];
    pre.textContent = lines.length
      ? lines.slice(-150).join("\n")
      : `${job.kind} · ${job.status}…`;
    pre.scrollTop = pre.scrollHeight;
  });
}

function flashOrganism() {
  const card = document.getElementById("organism-card");
  if (!card) return;
  card.classList.remove("flash");
  void card.offsetWidth;
  card.classList.add("flash");
  window.setTimeout(() => card.classList.remove("flash"), 1900);
}

/* -------------------------------------------------------------- home page */
function renderHome(s) {
  if (!$("#org-canvas")) return;
  const cfg = (s.config && s.config.config) || {};
  const model = cfg.model || {};
  const gen = Number((s.evolution && s.evolution.state && s.evolution.state.generation) || 0);
  const params = (s.config && s.config.parameters && s.config.parameters.total) || 0;
  const events = (s.evolution && s.evolution.events) || [];
  const layers = Number(model.n_layers) || 0;
  const emb = Number(model.emb_dim) || 0;
  const heads = Number(model.n_heads) || 0;
  const ctx = Number(model.context_length) || 0;

  setText("gen-badge", `gen ${gen}`);
  setText("org-gen", `gen ${gen}`);
  setText("org-params", fmtParams(params));
  const orgParams = document.getElementById("org-params");
  if (orgParams) orgParams.title = `${fmtInt(params)} parameters`;

  const lastGrow = [...events].reverse().find((e) => e.action === "grow");
  if (lastGrow) {
    const delta = Number(lastGrow.params_after || 0) - Number(lastGrow.params_before || 0);
    setText("org-delta", `+${fmtParams(delta)} last evolution`);
  } else {
    setText("org-delta", events.length ? "baseline learning" : "awaiting evolution");
  }

  const sig = `${layers}:${emb}:${heads}:${ctx}:${gen}`;
  if (state.sig.org !== sig) {
    renderOrganism(model);
    state.sig.org = sig;
  }

  setText(
    "org-meta",
    `${layers} layers · ${emb}d · ${heads} heads · ctx ${ctx}`
  );
  setText("org-ctx", `ctx ${ctx} · vocab ${fmtInt(model.vocab_size)}`);

  const ckpt = s.checkpoint || {};
  setText(
    "org-ckpt",
    ckpt.exists ? `ckpt ${ckpt.size_mb} MB · ${timeAgo(ckpt.updated)}` : "no checkpoint yet"
  );

  const latest = (s.metrics && s.metrics.latest) || {};
  setText("stat-loss", fmtLoss(latest.val_loss));
  setText(
    "stat-loss-sub",
    latest.val_loss != null
      ? `step ${latest.step ?? "—"} · ${latest.source || "train"}`
      : "no validation loss yet"
  );
  const lossValues = ((s.metrics && s.metrics.series) || [])
    .map((r) => (typeof r.val_loss === "number" ? r.val_loss : null))
    .filter((v) => v !== null);
  const lossSig = `${lossValues.length}:${lossValues[lossValues.length - 1] ?? ""}`;
  if (state.sig.spark !== lossSig) {
    sparkline(document.getElementById("loss-spark"), lossValues.slice(-80));
    state.sig.spark = lossSig;
  }

  setText("stat-params", fmtParams(params));
  setText("stat-params-sub", `${fmtInt(params)} parameters · ${layers}L/${emb}d`);
  setHTML(
    "growth-steps",
    [
      ["L", layers],
      ["emb", emb],
      ["heads", heads],
      ["ctx", ctx],
    ]
      .map(([k, v]) => `<span class="step">${k} <b>${esc(v)}</b></span>`)
      .join("")
  );

  const data = s.data || {};
  const meta = data.meta || null;
  setText("stat-data", meta ? fmtInt(meta.num_texts) : data.ready ? "ready" : "—");
  setText(
    "stat-data-sub",
    meta
      ? `documents · vocab ${fmtInt(meta.vocab_size)}`
      : data.ready
        ? "data prepared"
        : "paste a URL above"
  );
  setHTML(
    "data-pills",
    [
      data.ready
        ? '<span class="pill ok">train + val</span>'
        : '<span class="pill bad">no data</span>',
      data.tokenizer_ready
        ? '<span class="pill ok">tokenizer</span>'
        : '<span class="pill bad">no tokenizer</span>',
    ].join("")
  );

  setText("stat-device", healthDevice(s));
  setText(
    "stat-runtime",
    `torch ${String((s.health && s.health.pytorch) || "").split("+")[0]} · ${(s.health && s.health.cuda) ? "cuda" : "cpu"}`
  );
  setHTML(
    "system-pills",
    [
      ckpt.exists
        ? `<span class="pill ok" title="${esc(ckpt.path)}">checkpoint</span>`
        : '<span class="pill warn">untrained</span>',
      `<span class="pill">${esc((s.jobs && s.jobs.active && s.jobs.active.length) || 0)} active jobs</span>`,
    ].join("")
  );

  const tl = document.getElementById("home-timeline");
  if (tl) {
    const last = events[events.length - 1];
    const sig2 = `${events.length}:${last ? last.ts : ""}`;
    if (state.sig.timeline !== sig2) {
      renderTimeline(tl, events.slice(-8));
      state.sig.timeline = sig2;
    }
  }

  const mini = document.getElementById("home-console-mini");
  if (mini) {
    const activeJob = (s.jobs && s.jobs.active && s.jobs.active[0]) || null;
    const recentJob = (s.jobs && s.jobs.recent && s.jobs.recent[0]) || null;
    if (activeJob) {
      const tail = (activeJob.logs || []).slice(-8).join("\n");
      mini.textContent = tail || `${activeJob.kind} running…`;
    } else if (state.job && !["queued", "running"].includes(state.job.status)) {
      mini.textContent = (state.job.logs || []).slice(-8).join("\n") || "job finished";
    } else if (recentJob) {
      const tail = (recentJob.logs || []).slice(-8).join("\n");
      mini.textContent = tail || `${recentJob.kind} · ${recentJob.status}`;
    } else {
      mini.innerHTML = '<div class="console-empty">No job running. Paste a URL above and ignite.</div>';
    }
  }
}

function healthDevice(s) {
  const device = (s.health && s.health.device) || "cpu";
  return device.length > 10 ? device.slice(0, 10) : device;
}

function renderOrganism(model) {
  const el = document.getElementById("org-canvas");
  if (!el) return;
  const layers = Math.max(1, Math.min(Number(model.n_layers) || 1, 32));
  const emb = Number(model.emb_dim) || 64;
  const heads = Math.max(1, Math.min(Number(model.n_heads) || 1, 12));
  const width = 34 + 66 * Math.min(1, emb / 1024);
  const nodes = Array.from({ length: heads }, () => '<span class="org-node"></span>').join("");
  let html = "";
  for (let i = 0; i < layers; i += 1) {
    const delay = Math.min(i * 22, 480);
    html += `
      <div class="org-layer" style="animation-delay:${delay}ms">
        <span class="org-idx">${String(i + 1).padStart(2, "0")}</span>
        <div class="org-bar" style="--w:${width.toFixed(1)}%;animation-delay:${delay}ms">
          ${nodes}<span class="org-ff"></span>
        </div>
      </div>`;
  }
  el.innerHTML = html;
}

/* -------------------------------------------------------------- data page */
function renderDataPage(s) {
  const panel = document.getElementById("data-panel");
  if (!panel) return;
  const data = s.data || {};
  const meta = data.meta || null;

  const rows = [
    ["status", data.ready ? "ready" : "missing data", data.ready ? "v ok" : "v bad"],
    ["tokenizer", data.tokenizer_ready ? "ready" : "missing", data.tokenizer_ready ? "v ok" : "v bad"],
    ["source", meta ? meta.source : "—", ""],
    ["documents", meta ? fmtInt(meta.num_texts) : "—", ""],
    ["train / val", meta ? `${fmtInt(meta.num_train)} / ${fmtInt(meta.num_val)}` : "—", ""],
    ["vocab", meta ? fmtInt(meta.vocab_size) : "—", ""],
    ["processed dir", data.processed_dir || "—", ""],
  ];

  panel.innerHTML = `
    <div class="status-banner ${data.ready ? "ok" : "bad"}">
      ${data.ready ? "✓ dataset prepared — ready to train" : "no dataset prepared yet"}
    </div>
    <div class="meta-list">
      ${rows
        .map(
          ([k, v, cls]) => `
        <div class="meta-row">
          <span class="k">${esc(k)}</span>
          <span class="${esc(cls)}">${esc(v)}</span>
        </div>`
        )
        .join("")}
    </div>`;

  const note = document.getElementById("ingest-note");
  if (note) {
    const active = (s.jobs.active || []).find((j) => j.kind === "ingest");
    note.textContent = active ? `${active.status} · ${active.message || ""}` : "idle";
  }
}

/* ------------------------------------------------------------- train page */
function renderTrainPage(s) {
  const pre = document.getElementById("train-preflight");
  if (!pre) return;
  const cfg = (s.config && s.config.config) || {};
  const model = cfg.model || {};
  const params = (s.config && s.config.parameters && s.config.parameters.total) || 0;
  const data = s.data || {};
  const meta = data.meta || null;
  const ckpt = s.checkpoint || {};

  const rows = [
    ["dataset", data.ready ? "ready" : "missing", data.ready ? "v ok" : "v bad"],
    ["documents", meta ? fmtInt(meta.num_texts) : "—", ""],
    ["tokenizer", data.tokenizer_ready ? "ready" : "missing", data.tokenizer_ready ? "v ok" : "v bad"],
    ["checkpoint", ckpt.exists ? `${ckpt.size_mb} MB` : "none", ckpt.exists ? "v ok" : ""],
    ["device", (s.health && s.health.device) || "cpu", ""],
  ];

  pre.innerHTML = `
    <div class="status-banner ${data.ready ? "ok" : "bad"}">
      ${data.ready ? "✓ preflight passed" : "✗ ingest data before training"}
    </div>
    <div class="meta-list">
      ${rows
        .map(
          ([k, v, cls]) => `
        <div class="meta-row"><span class="k">${esc(k)}</span><span class="${esc(cls)}">${esc(v)}</span></div>`
        )
        .join("")}
    </div>`;

  setText(
    "train-model",
    `${model.n_layers || 0} layers · ${model.emb_dim || 0}d · ${model.n_heads || 0} heads · ctx ${model.context_length || 0}\n${fmtInt(params)} parameters`
  );

  if (!state.trainPrefilled) prefillTrain(cfg.train || {});
  const note = document.getElementById("pretrain-note");
  if (note) {
    const active = (s.jobs.active || []).find((j) => ["pretrain", "autopilot"].includes(j.kind));
    note.textContent = active ? `${active.kind} · ${active.message || active.status}` : "idle";
  }
}

function prefillTrain(train) {
  const form = document.getElementById("pretrain-form");
  if (!form) return;
  const map = {
    max_steps: train.max_steps ?? 200,
    batch_size: train.batch_size ?? 4,
    learning_rate: train.learning_rate ?? 0.0003,
    device: train.device || "auto",
    eval_every: train.eval_every ?? 50,
    save_every: train.save_every ?? 100,
  };
  for (const [name, value] of Object.entries(map)) {
    const input = form.elements[name];
    if (input && !input.value) input.value = value;
  }
  state.trainPrefilled = true;
}

/* ------------------------------------------------------------ evolve page */
function renderEvolvePage(s) {
  const title = document.getElementById("evo-state-title");
  if (!title) return;
  const cfg = (s.config && s.config.config) || {};
  const evo = s.evolution || {};
  const evState = evo.state || {};
  const events = evo.events || [];
  const gen = Number(evState.generation || 0);
  const params = (s.config && s.config.parameters && s.config.parameters.total) || 0;
  const baseline = evState.baseline_val_loss;

  if (gen === 0) {
    title.textContent = "seed the baseline";
    setText(
      "evo-state-sub",
      "run the autonomous loop once — the first generation establishes the loss baseline, then it grows."
    );
  } else {
    title.textContent = `generation ${gen} · ${fmtParams(params)} params`;
    setText(
      "evo-state-sub",
      `baseline val ${fmtLoss(baseline)} · weights are transplanted on every growth step`
    );
  }

  setText("evo-state-note", `gen ${gen}`);
  const last = events[events.length - 1];
  setText("evo-count", `${events.length} events`);

  const stateEl = document.getElementById("evo-state");
  if (stateEl) {
    const stats = [
      ["generation", gen],
      ["parameters", fmtInt(params)],
      ["baseline val", fmtLoss(baseline)],
      ["last action", last ? String(last.action).replace(/_/g, " ") : "—"],
      ["grown ckpt", evState.grown_checkpoint ? "transplanted" : "—"],
      ["updated", evState.updated ? timeAgo(evState.updated) : "—"],
    ];
    stateEl.innerHTML = `
      <div class="evo-stat-grid">
        ${stats
          .map(
            ([k, v]) => `<div class="evo-stat"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`
          )
          .join("")}
      </div>`;
  }

  const tl = document.getElementById("evo-timeline");
  if (tl) {
    const lastEv = events[events.length - 1];
    const sig = `${events.length}:${lastEv ? lastEv.ts : ""}:${gen}`;
    if (state.sig.evoTimeline !== sig) {
      renderTimeline(tl, events.slice(-20));
      state.sig.evoTimeline = sig;
    }
  }

  if (!state.policyLoaded) prefillPolicy(cfg.evolve || {});
  const note = document.getElementById("evolve-note");
  if (note) {
    const active = (s.jobs.active || []).find((j) => ["evolve", "rsi", "autopilot"].includes(j.kind));
    note.textContent = active ? `${active.kind} · ${active.message || active.status}` : "idle";
  }
}

function prefillPolicy(evo) {
  const form = document.getElementById("policy-form");
  if (!form) return;
  const map = {
    min_val_loss_improvement: evo.min_val_loss_improvement ?? 0.02,
    lr_scale_on_grow: evo.lr_scale_on_grow ?? 0.85,
    emb_dim_step: evo.emb_dim_step ?? 64,
    n_layers_step: evo.n_layers_step ?? 1,
    context_step: evo.context_step ?? 64,
    max_emb_dim: evo.max_emb_dim ?? 1024,
    max_n_layers: evo.max_n_layers ?? 24,
    max_context_length: evo.max_context_length ?? 1024,
  };
  for (const [name, value] of Object.entries(map)) {
    const input = form.elements[name];
    if (input) input.value = value;
  }
  const rsi = form.elements["run_rsi_each_gen"];
  if (rsi) rsi.checked = evo.run_rsi_each_gen !== false;
  const maxGen = document.getElementById("max-gen");
  if (maxGen && evo.max_generations) maxGen.value = evo.max_generations;
  state.policyLoaded = true;
}

/* ---------------------------------------------------------- generate page */
function renderGeneratePage(s) {
  if (!document.getElementById("gen-meta")) return;
  const ckpt = s.checkpoint || {};
  setText(
    "gen-meta",
    ckpt.exists ? `checkpoint ${ckpt.path} · ${ckpt.size_mb} MB` : "no checkpoint yet — train first"
  );
}

/* ----------------------------------------------------------- metrics page */
function renderMetricsPage(s) {
  const summary = document.getElementById("metrics-summary");
  if (!summary) return;
  const series = (s.metrics && s.metrics.series) || [];
  const valLosses = series.map((r) => r.val_loss).filter((v) => typeof v === "number");
  const best = valLosses.length ? Math.min(...valLosses) : null;
  const params = (s.config && s.config.parameters && s.config.parameters.total) || 0;
  const gen = Number((s.evolution && s.evolution.state && s.evolution.state.generation) || 0);

  summary.innerHTML = `
    <div class="summary-item"><div class="k">best val loss</div><div class="v">${esc(fmtLoss(best))}</div></div>
    <div class="summary-item"><div class="k">current params</div><div class="v">${esc(fmtParams(params))}</div></div>
    <div class="summary-item"><div class="k">generations</div><div class="v">${esc(gen)}</div></div>
    <div class="summary-item"><div class="k">metric rows</div><div class="v">${esc(series.length)}</div></div>`;

  const lossEl = document.getElementById("loss-chart");
  if (lossEl) {
    const sig = `${series.length}:${series[series.length - 1]?.step ?? ""}`;
    if (state.sig.loss !== sig) {
      const val = series.map((r) => (typeof r.val_loss === "number" ? r.val_loss : null));
      const train = series.map((r) => (typeof r.train_loss === "number" ? r.train_loss : null));
      lineChart(lossEl, [
        { name: "val", color: "#3ee6c4", values: val },
        { name: "train", color: "#f0a868", values: train },
      ]);
      state.sig.loss = sig;
    }
  }

  const paramsEl = document.getElementById("params-chart");
  if (paramsEl) {
    const events = (s.evolution && s.evolution.events) || [];
    const values = [];
    const before = events.find((e) => e.action === "grow");
    if (before && before.params_before) values.push(Number(before.params_before));
    events
      .filter((e) => e.action === "grow" && typeof e.params_after === "number")
      .forEach((e) => values.push(Number(e.params_after)));
    if (!values.length) values.push(params);
    if (values.length === 1) values.push(params);
    const sig = values.join(",");
    if (state.sig.params !== sig) {
      lineChart(paramsEl, [{ name: "params", color: "#f0a868", values }], {
        format: (v) => fmtParams(v),
      });
      state.sig.params = sig;
    }
  }

  const tbody = document.querySelector("#metrics-table tbody");
  if (tbody) {
    const rows = series.slice(-30).reverse();
    const sig = `${rows.length}:${rows[0] ? rows[0].step ?? rows[0].cycle ?? rows[0].generation : ""}`;
    if (state.sig.table !== sig) {
      tbody.innerHTML = rows
        .map((r) => {
          const action = r.action || "";
          return `<tr>
            <td>${esc(r._source || "")}</td>
            <td>${esc(r.step ?? r.cycle ?? r.generation ?? "")}</td>
            <td>${esc(typeof r.val_loss === "number" ? r.val_loss.toFixed(4) : "")}</td>
            <td>${esc(typeof r.train_loss === "number" ? r.train_loss.toFixed(4) : "")}</td>
            <td>${esc(typeof r.params === "number" ? fmtInt(r.params) : "")}</td>
            <td class="${action === "grow" ? "grow" : ""}">${esc(action)}</td>
          </tr>`;
        })
        .join("");
      state.sig.table = sig;
    }
  }
  setText("metrics-count", `${series.length} rows`);
}

/* ------------------------------------------------------------------ charts */
function sparkline(el, values) {
  if (!el) return;
  const vals = (values || []).filter((v) => typeof v === "number" && Number.isFinite(v));
  if (vals.length < 2) {
    el.innerHTML = "";
    return;
  }
  const W = 240;
  const H = 42;
  const pad = 3;
  const min = Math.min(...vals);
  const max = Math.max(...vals);
  const span = max - min || 1;
  const x = (i) => pad + (i / (vals.length - 1)) * (W - pad * 2);
  const y = (v) => pad + (1 - (v - min) / span) * (H - pad * 2);
  const pts = vals.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const area = `${x(0).toFixed(1)},${H - pad} ${pts} ${x(vals.length - 1).toFixed(1)},${H - pad}`;
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    <defs><linearGradient id="spark-fill" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#3ee6c4" stop-opacity=".32"/>
      <stop offset="1" stop-color="#3ee6c4" stop-opacity="0"/>
    </linearGradient></defs>
    <polygon points="${area}" fill="url(#spark-fill)"/>
    <polyline points="${pts}" fill="none" stroke="#3ee6c4" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/>
    <circle cx="${x(vals.length - 1).toFixed(1)}" cy="${y(vals[vals.length - 1]).toFixed(1)}" r="2.4" fill="#3ee6c4"/>
  </svg>`;
}

function lineChart(el, series, opts = {}) {
  if (!el) return;
  const format = opts.format || ((v) => Number(v).toFixed(3));
  const all = series.flatMap((s) => s.values).filter((v) => typeof v === "number" && Number.isFinite(v));
  if (!all.length) {
    el.innerHTML = '<div class="chart-empty">no data yet</div>';
    return;
  }
  const W = 720;
  const H = 220;
  const L = 42;
  const R = 12;
  const T = 14;
  const B = 28;
  const min = Math.min(...all);
  const max = Math.max(...all);
  const span = max - min || Math.abs(max) || 1;
  const pad = span * 0.08;
  const lo = min - pad;
  const hi = max + pad;
  const n = Math.max(...series.map((s) => s.values.length), 2);
  const x = (i) => L + (n === 1 ? 0 : (i / (n - 1)) * (W - L - R));
  const y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);

  let grid = "";
  for (let g = 0; g <= 4; g += 1) {
    const gy = T + (g * (H - T - B)) / 4;
    const val = hi - ((hi - lo) * g) / 4;
    grid += `<line x1="${L}" y1="${gy.toFixed(1)}" x2="${W - R}" y2="${gy.toFixed(1)}" stroke="rgba(196,232,222,.08)" stroke-width="1"/>`;
    grid += `<text x="${L - 7}" y="${(gy + 3).toFixed(1)}" fill="#5d716e" font-size="9" text-anchor="end" font-family="JetBrains Mono, monospace">${esc(format(val))}</text>`;
  }

  let paths = "";
  series.forEach((s, si) => {
    let d = "";
    let started = false;
    s.values.forEach((v, i) => {
      if (typeof v !== "number" || !Number.isFinite(v)) {
        started = false;
        return;
      }
      const px = x(i).toFixed(1);
      const py = y(v).toFixed(1);
      d += started ? ` L${px},${py}` : ` M${px},${py}`;
      started = true;
    });
    if (!d) return;
    if (d) {
      let lastValid = null;
      s.values.forEach((v, i) => {
        if (typeof v === "number" && Number.isFinite(v)) lastValid = i;
      });
      if (lastValid != null) {
        paths += `<circle cx="${x(lastValid).toFixed(1)}" cy="${y(s.values[lastValid]).toFixed(1)}" r="2.6" fill="${s.color}"/>`;
      }
    }
    const gid = `chart-${el.id || "c"}-${si}`;
    paths += `<defs><linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="${s.color}" stop-opacity=".28"/>
      <stop offset="1" stop-color="${s.color}" stop-opacity="0"/>
    </linearGradient></defs>`;
    if (si === 0) {
      paths += `<path d="${d} L${x(n - 1).toFixed(1)},${(H - B).toFixed(1)} L${x(0).toFixed(1)},${(H - B).toFixed(1)} Z" fill="url(#${gid})"/>`;
    }
    paths += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
  });

  const legend = series
    .map(
      (s, i) =>
        `<circle cx="${L + i * 74 + 4}" cy="${H - 8}" r="3" fill="${s.color}"/>` +
        `<text x="${L + i * 74 + 12}" y="${H - 5}" fill="#8ea3a0" font-size="9" font-family="JetBrains Mono, monospace">${esc(s.name)}</text>`
    )
    .join("");

  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${grid}${paths}${legend}</svg>`;
}

/* ---------------------------------------------------------------- timeline */
function renderTimeline(el, events) {
  if (!el) return;
  if (!events.length) {
    el.innerHTML = `
      <div class="evt hold">
        <span class="evt-badge">idle</span>
        <div class="evt-body">
          <div class="evt-title">No evolution events yet</div>
          <div class="evt-detail">Run the autonomous loop to seed a baseline, then grow when learning improves.</div>
        </div>
        <span class="evt-time">—</span>
      </div>`;
    return;
  }
  el.innerHTML = events
    .slice()
    .reverse()
    .map((ev) => {
      const action = ev.action || "hold";
      const cls =
        action === "grow"
          ? "grow"
          : action === "seed_baseline"
            ? "seed"
            : action === "cap_reached"
              ? "cap"
              : action === "stopped"
                ? "stop"
                : "hold";
      let title = "";
      let detail = "";

      if (action === "grow") {
        title = `Generation ${ev.generation ?? "?"} · architecture grew`;
        const b = ev.before || {};
        const a = ev.after || {};
        detail = `${fmtInt(ev.params_before)} → ${fmtInt(ev.params_after)} params · ${b.n_layers}L/${b.emb_dim}d → ${a.n_layers}L/${a.emb_dim}d`;
      } else if (action === "seed_baseline") {
        title = "Baseline seeded";
        detail = `val ${fmtLoss(ev.val_loss)} · next generation must improve by the policy threshold`;
      } else if (action === "cap_reached") {
        title = `Generation ${ev.generation ?? "?"} · growth cap reached`;
        detail = `val ${fmtLoss(ev.val_loss)} · raise the caps on the evolve page to keep growing`;
      } else if (action === "skip_no_metrics") {
        title = "Waiting for metrics";
        detail = "no validation loss recorded yet";
      } else if (action === "stopped") {
        title = "Autonomous loop stopped";
        detail = "stop flag detected";
      } else {
        title = `Generation ${ev.generation ?? "?"} · holding`;
        detail = `val ${fmtLoss(ev.val_loss)} vs baseline ${fmtLoss(ev.baseline_val_loss)} · below growth threshold`;
      }

      const ts = ev.ts
        ? new Date(Number(ev.ts) * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
        : "—";
      return `
        <div class="evt ${cls}">
          <span class="evt-badge">${esc(action.replace(/_/g, " "))}</span>
          <div class="evt-body">
            <div class="evt-title">${esc(title)}</div>
            <div class="evt-detail">${esc(detail)}</div>
          </div>
          <span class="evt-time">${esc(ts)}</span>
        </div>`;
    })
    .join("");
}

/* ----------------------------------------------------------------- presets */
async function getPresets() {
  if (state.presets) return state.presets;
  try {
    const data = await api("/api/presets");
    state.presets = data.presets || [];
  } catch {
    state.presets = [];
  }
  return state.presets;
}

async function fillPresets(containerId, onPick) {
  const el = document.getElementById(containerId);
  if (!el) return;
  const presets = await getPresets();
  if (!presets.length) return;
  el.innerHTML = presets
    .map(
      (p, i) =>
        `<button type="button" class="chip" data-idx="${i}" title="${esc(p.note || "")}">${esc(p.name)}</button>`
    )
    .join("");
  $$("button", el).forEach((btn) => {
    btn.addEventListener("click", () => {
      $$("button", el).forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      onPick(presets[Number(btn.dataset.idx)]);
    });
  });
}

/* -------------------------------------------------------------- page wiring */
function wirePage() {
  const p = path();

  const jobPill = document.getElementById("job-pill");
  if (jobPill) {
    jobPill.addEventListener("click", () => {
      if (state.jobId) {
        openConsole(state.job ? state.job.kind : "job");
      } else if (state.job) {
        openConsole(state.job.kind);
      } else if (state.status && state.status.jobs.active.length) {
        const job = state.status.jobs.active[0];
        openConsole(job.kind);
        watchJob(job.id, {});
      } else {
        toast("no active job — start one from Data or Train", "warn");
      }
    });
  }

  const consoleClose = document.getElementById("console-close");
  if (consoleClose) consoleClose.addEventListener("click", closeConsole);
  const consoleCancel = document.getElementById("console-cancel");
  if (consoleCancel) {
    consoleCancel.addEventListener("click", async () => {
      if (state.jobId) {
        try {
          await api(`/api/jobs/${state.jobId}/cancel`, { method: "POST", body: "{}" });
          toast("cancel requested — the loop stops at the next safe step", "warn");
        } catch (err) {
          toast(String(err.message || err), "error");
        }
      } else {
        await stopEverything();
      }
    });
  }

  if (p === "/") wireHome();
  if (p === "/data" || p === "/ingest") wireData();
  if (p === "/train" || p === "/pretrain") wireTrain();
  if (p === "/evolve") wireEvolve();
  if (p === "/generate") wireGenerate();
}

function wireHome() {
  const seg = document.getElementById("budget-seg");
  const hint = document.getElementById("ignite-hint");
  if (seg) {
    const update = () => {
      const btn = $("button.active", seg);
      if (!btn) return;
      state.budget = {
        steps: Number(btn.dataset.steps),
        gens: Number(btn.dataset.gens),
        rsi: Number(btn.dataset.rsi || 16),
      };
      if (hint) {
        hint.textContent = `${state.budget.steps} steps · ${state.budget.gens} generation${state.budget.gens > 1 ? "s" : ""} · ${state.budget.rsi} RSI samples · resume enabled`;
      }
    };
    $$("button", seg).forEach((btn) =>
      btn.addEventListener("click", () => {
        $$("button", seg).forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        update();
      })
    );
    update();
  }

  const input = document.getElementById("source-input");
  if (input) {
    input.addEventListener("input", () => {
      state.igniteMaxSamples = null;
      $$("#preset-chips .chip").forEach((c) => c.classList.remove("active"));
    });
  }

  fillPresets("preset-chips", (preset) => {
    if (input) input.value = preset.source;
    state.igniteMaxSamples = preset.max_samples ?? null;
  });

  const form = document.getElementById("ignite-form");
  if (form) {
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const source = (input?.value || "").trim();
      if (!source && !(state.status && state.status.data.ready)) {
        toast("Paste a dataset URL first — or use a preset chip.", "warn");
        return;
      }
      const body = {
        source: source || null,
        max_steps: state.budget.steps,
        max_generations: state.budget.gens,
        run_rsi: true,
        rsi_cycles: 1,
        rsi_samples: state.budget.rsi,
      };
      if (state.igniteMaxSamples != null) body.max_samples = state.igniteMaxSamples;
      startJob("/api/autopilot", body, { kind: "autopilot" });
    });
  }

  const openBtn = document.getElementById("home-open-console");
  if (openBtn) openBtn.addEventListener("click", () => openConsole(state.job?.kind || "console"));

  const quickTrain = document.getElementById("home-quick-train");
  if (quickTrain) {
    quickTrain.addEventListener("click", () =>
      startJob("/api/pretrain", { max_steps: 200 }, { kind: "pretrain" })
    );
  }
  const quickEvolve = document.getElementById("home-quick-evolve");
  if (quickEvolve) {
    quickEvolve.addEventListener("click", () =>
      startJob(
        "/api/evolve",
        { autonomous: true, max_generations: 2, run_rsi: true },
        { kind: "evolve" }
      )
    );
  }
}

function wireData() {
  const form = document.getElementById("ingest-form");
  if (!form) return;
  const sourceInput = form.elements["source"];
  const maxInput = form.elements["max_samples"];

  fillPresets("data-presets", (preset) => {
    sourceInput.value = preset.source;
    if (maxInput) maxInput.value = preset.max_samples ?? "";
  });

  const payload = () => ({
    source: sourceInput.value.trim(),
    max_samples: maxInput.value ? Number(maxInput.value) : null,
    split: form.elements["split"].value.trim() || null,
    text_column: form.elements["text_column"].value.trim() || null,
    tokenizer: form.elements["tokenizer"].value || null,
    train_ratio: form.elements["train_ratio"].value
      ? Number(form.elements["train_ratio"].value)
      : null,
  });

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const body = payload();
    if (!body.source) {
      toast("Paste a dataset URL or pick a preset.", "warn");
      return;
    }
    startJob("/api/ingest", body, { kind: "ingest" });
  });

  const chain = document.getElementById("btn-ingest-train");
  if (chain) {
    chain.addEventListener("click", () => {
      const body = payload();
      if (!body.source) {
        toast("Paste a dataset URL or pick a preset.", "warn");
        return;
      }
      startJob("/api/ingest", body, {
        kind: "ingest",
        onDone: () =>
          startJob(
            "/api/autopilot",
            { max_steps: 300, max_generations: 2, run_rsi: true },
            { kind: "autopilot" }
          ),
      });
    });
  }
}

function wireTrain() {
  const form = document.getElementById("pretrain-form");
  if (form) {
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const body = {
        max_steps: Number(form.elements["max_steps"].value),
        batch_size: Number(form.elements["batch_size"].value),
        learning_rate: Number(form.elements["learning_rate"].value),
        device: form.elements["device"].value,
        eval_every: Number(form.elements["eval_every"].value),
        save_every: Number(form.elements["save_every"].value),
      };
      startJob("/api/pretrain", body, { kind: "pretrain" });
    });
  }
  const auto = document.getElementById("btn-train-autopilot");
  if (auto) {
    auto.addEventListener("click", () =>
      startJob(
        "/api/autopilot",
        { max_steps: 200, max_generations: 3, run_rsi: true },
        { kind: "autopilot" }
      )
    );
  }
}

async function stopEverything() {
  try {
    const res = await api("/api/stop", { method: "POST", body: "{}" });
    toast(
      res.cancelled && res.cancelled.length
        ? `stop requested for ${res.cancelled.length} job(s)`
        : "stop flag written — loops will stop at the next check",
      "warn"
    );
    await refreshStatus(true);
  } catch (err) {
    toast(String(err.message || err), "error");
  }
}

function wireEvolve() {
  const maxGen = document.getElementById("max-gen");
  const gens = () => Number(maxGen?.value || 3);

  const auto = document.getElementById("btn-autonomous");
  if (auto) {
    auto.addEventListener("click", () =>
      startJob(
        "/api/evolve",
        { autonomous: true, max_generations: gens(), run_rsi: true },
        { kind: "evolve" }
      )
    );
  }
  const rsi = document.getElementById("btn-rsi");
  if (rsi) {
    rsi.addEventListener("click", () =>
      startJob("/api/rsi", { cycles: 1 }, { kind: "rsi" })
    );
  }
  const once = document.getElementById("btn-evolve-once");
  if (once) {
    once.addEventListener("click", () =>
      startJob("/api/evolve", { autonomous: false }, { kind: "evolve" })
    );
  }
  const stop = document.getElementById("btn-stop");
  if (stop) stop.addEventListener("click", stopEverything);

  const policy = document.getElementById("policy-form");
  if (policy) {
    policy.addEventListener("submit", async (e) => {
      e.preventDefault();
      const num = (name) => Number(policy.elements[name].value);
      const patch = {
        evolve: {
          min_val_loss_improvement: num("min_val_loss_improvement"),
          lr_scale_on_grow: num("lr_scale_on_grow"),
          emb_dim_step: num("emb_dim_step"),
          n_layers_step: num("n_layers_step"),
          context_step: num("context_step"),
          max_emb_dim: num("max_emb_dim"),
          max_n_layers: num("max_n_layers"),
          max_context_length: num("max_context_length"),
          run_rsi_each_gen: policy.elements["run_rsi_each_gen"].checked,
          max_generations: gens(),
        },
      };
      try {
        await api("/api/config", { method: "POST", body: JSON.stringify({ patch }) });
        setText("policy-status", "saved to live config");
        toast("growth policy saved — live evolution will use it", "ok");
        await refreshStatus(true);
      } catch (err) {
        toast(String(err.message || err), "error");
      }
    });
  }
}

function wireGenerate() {
  const form = document.getElementById("gen-form");
  if (!form) return;

  const prompts = [
    "Once upon a time",
    "The purpose of learning is",
    "Cogitron is a model that",
    "In the beginning, the researchers",
  ];
  const chips = document.getElementById("gen-chips");
  if (chips) {
    chips.innerHTML = prompts
      .map((p) => `<button type="button" class="chip">${esc(p)}</button>`)
      .join("");
    $$("button", chips).forEach((btn) =>
      btn.addEventListener("click", () => {
        const area = form.elements["prompt"];
        if (area) area.value = btn.textContent;
      })
    );
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const out = document.getElementById("gen-out");
    const body = {
      prompt: form.elements["prompt"].value,
      max_new_tokens: Number(form.elements["max_new_tokens"].value),
      temperature: Number(form.elements["temperature"].value),
      top_k: Number(form.elements["top_k"].value),
    };
    if (out) out.innerHTML = '<span class="output-empty">sampling from the latest checkpoint…</span>';
    try {
      const data = await api("/api/generate", { method: "POST", body: JSON.stringify(body) });
      if (out) out.textContent = data.text;
    } catch (err) {
      const message = String(err.message || err);
      if (out) out.innerHTML = `<span class="output-empty">${esc(message)}</span>`;
      toast(message, "error");
    }
  });
}

/* --------------------------------------------------------------- bootstrap */
document.addEventListener("click", (e) => {
  const a = e.target.closest("a[data-link]");
  if (!a) return;
  const url = new URL(a.href, window.location.origin);
  if (url.origin !== window.location.origin) return;
  if (url.pathname === window.location.pathname) return;
  e.preventDefault();
  history.pushState({}, "", url.pathname);
  window.scrollTo({ top: 0, behavior: "instant" });
  render();
});

window.addEventListener("popstate", render);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refreshStatus();
});

render();
refreshStatus();
window.setInterval(() => {
  if (!document.hidden) refreshStatus();
}, 3000);
