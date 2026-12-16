// Replays test-period transactions one by one with the model's verdict.
// The decision threshold is fixed (chosen on the validation period, see data/demo.json).
(() => {
  "use strict";

  const BASE_INTERVAL_MS = 1100; // at speed ×1
  const MAX_ROWS = 12;

  const $ = (id) => document.getElementById(id);
  const fmt = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 0 });
  const fmt2 = new Intl.NumberFormat("fr-FR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const fmt3 = new Intl.NumberFormat("fr-FR", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
  const pct = new Intl.NumberFormat("fr-FR", { style: "percent", maximumFractionDigits: 1 });

  const LABELS = {
    blocked: "Fraude bloquée",
    false: "Fausse alerte",
    missed: "Fraude manquée",
    legit: "Validée",
  };

  const state = {
    tx: [],
    idx: 0,
    seen: [],
    thr: 0.718,
    speed: 3,
    playing: false,
    timer: null,
    pinned: false, // the visitor selected a row: stop auto-showing new alerts
    selected: null,
    started: false,
    run: 0, // incremented on restart to discard pending verdicts
  };

  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function status(t) {
    const alert = t.score >= state.thr;
    if (t.fraud) return alert ? "blocked" : "missed";
    return alert ? "false" : "legit";
  }

  // ------------------------------------------------------------------ journal rows
  function addRow(t) {
    const li = document.createElement("li");
    li.tabIndex = 0;
    li._tx = t;
    li.setAttribute("aria-label",
      `Jour ${t.day}, ${t.hour} h, ${t.type} de ${fmt.format(t.amount)} unités, score ${fmt2.format(t.score)}`);
    li.innerHTML = `
      <span class="f-when">J${t.day}, ${String(t.hour).padStart(2, "0")} h</span>
      <span class="f-type">${t.type}</span>
      <span class="f-amt">${fmt.format(t.amount)}</span>
      <span class="f-score">…</span>
      <span class="stamp pending">En analyse</span>`;
    li.addEventListener("click", () => select(t, true));
    li.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(t, true); }
    });
    const feed = $("feed");
    feed.prepend(li);
    while (feed.children.length > MAX_ROWS) feed.lastElementChild.remove();

    // The verdict lands shortly after the transaction appears.
    const delay = reducedMotion ? 0 : Math.max(120, 450 / state.speed);
    const run = state.run;
    setTimeout(() => {
      if (run !== state.run) return; // demo restarted meanwhile
      state.seen.push(t);
      const s = status(t);
      li.classList.add(`s-${s}`);
      li.querySelector(".f-score").textContent = fmt2.format(t.score);
      const stamp = li.querySelector(".stamp");
      stamp.className = `stamp ${s} press`;
      stamp.textContent = LABELS[s];
      updateCounters();
      if (!state.pinned && s !== "legit") select(t, false);
    }, delay);
  }

  // ------------------------------------------------------------------ counters
  function updateCounters() {
    let mTP = 0, mFN = 0, mFP = 0, rTP = 0, rFN = 0, rFP = 0;
    let fraudAmt = 0, modelAmt = 0, ruleAmt = 0;
    for (const t of state.seen) {
      const alert = t.score >= state.thr;
      if (t.fraud) {
        fraudAmt += t.amount;
        if (alert) { mTP++; modelAmt += t.amount; } else mFN++;
        if (t.rule) { rTP++; ruleAmt += t.amount; } else rFN++;
      } else {
        if (alert) mFP++;
        if (t.rule) rFP++;
      }
    }
    $("cSeen").textContent = fmt.format(state.seen.length);
    for (const [id, v] of Object.entries({ mTP, mFN, mFP, rTP, rFN, rFP })) $(id).textContent = fmt.format(v);
    const pm = fraudAmt ? modelAmt / fraudAmt : 0;
    const pr = fraudAmt ? ruleAmt / fraudAmt : 0;
    $("bModel").style.width = `${pm * 100}%`;
    $("bRule").style.width = `${pr * 100}%`;
    $("pModel").textContent = fraudAmt ? pct.format(pm) : "–";
    $("pRule").textContent = fraudAmt ? pct.format(pr) : "–";
  }

  // ------------------------------------------------------------------ explanation panel
  function select(t, byVisitor) {
    if (byVisitor) state.pinned = true;
    state.selected = t;
    for (const li of $("feed").children) li.classList.toggle("selected", li._tx === t);
    renderDetail(t);
  }

  function renderDetail(t) {
    const s = state.seen.includes(t) ? status(t) : null;
    const maxC = Math.max(...t.shap.map((d) => Math.abs(d.c)), 1);
    const drivers = t.shap.map((d) => {
      const w = (Math.abs(d.c) / maxC) * 50;
      return `<div class="driver">
          <span>${d.f} : <b>${d.v}</b></span>
          <span class="driver-bar" aria-hidden="true"><i class="${d.c >= 0 ? "up" : "down"}" style="width:${w}%"></i></span>
        </div>`;
    }).join("");
    const up = t.shap.filter((d) => d.c > 0.15).map((d) => `${d.f.toLowerCase()} (${d.v})`);
    const down = t.shap.filter((d) => d.c < -0.15).map((d) => `${d.f.toLowerCase()} (${d.v})`);
    const parts = [];
    if (up.length) parts.push(`Le risque augmente avec : ${up.join(", ")}.`);
    if (down.length) parts.push(`Il diminue avec : ${down.join(", ")}.`);
    if (t.fraud) parts.push(t.rule ? "La règle en place l'avait aussi repérée." : "La règle en place ne l'aurait pas repérée.");

    $("detail").innerHTML = `
      <p class="detail-head"><span class="stamp ${s || "pending"}">${s ? LABELS[s] : "En analyse"}</span></p>
      <p class="detail-meta">${t.type} de ${fmt.format(t.amount)} unités, jour ${t.day} à ${t.hour} h.
        Score ${fmt3.format(t.score)} pour un seuil de ${fmt3.format(state.thr)}.
        En réalité : ${t.fraud ? "une fraude" : "une transaction honnête"}.</p>
      ${drivers}
      <p class="detail-text">${parts.join(" ")}</p>`;
  }

  // ------------------------------------------------------------------ playback
  function tick() {
    if (state.idx >= state.tx.length) { finish(); return; }
    addRow(state.tx[state.idx++]);
    state.timer = setTimeout(tick, BASE_INTERVAL_MS / state.speed);
  }

  function play() {
    if (state.idx >= state.tx.length) restart();
    state.playing = true;
    $("play").textContent = "Pause";
    clearTimeout(state.timer);
    tick();
  }

  function pause() {
    state.playing = false;
    clearTimeout(state.timer);
    $("play").textContent = "Lecture";
  }

  function finish() {
    pause();
    $("play").textContent = "Rejouer";
  }

  function restart() {
    clearTimeout(state.timer);
    state.run++;
    state.idx = 0;
    state.seen = [];
    state.pinned = false;
    state.selected = null;
    $("feed").innerHTML = "";
    $("detail").innerHTML =
      '<p class="detail-empty">Sélectionnez une transaction du journal pour voir ce qui a pesé dans la décision.</p>';
    updateCounters();
  }

  function renderImportance(items) {
    const box = $("importance");
    if (!box || !items) return;
    const max = Math.max(...items.map((d) => d.v));
    box.innerHTML = items.map((d) => `
      <div class="imp-row">
        <span>${d.f}</span>
        <span class="imp-bar"><i style="width:${(d.v / max) * 100}%"></i></span>
        <span>${fmt2.format(d.v)}</span>
      </div>`).join("");
  }

  // ------------------------------------------------------------------ wiring
  function init(data) {
    renderImportance(data.summary.global_importance);
    state.tx = data.transactions;
    state.thr = data.summary.threshold;
    $("cTotal").textContent = fmt.format(state.tx.length);
    updateCounters();

    $("play").addEventListener("click", () => (state.playing ? pause() : play()));
    $("restart").addEventListener("click", () => { restart(); if (state.playing) tick(); });
    document.querySelectorAll("[data-speed]").forEach((b) =>
      b.addEventListener("click", () => {
        state.speed = Number(b.dataset.speed);
        document.querySelectorAll("[data-speed]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
        if (state.playing) { clearTimeout(state.timer); state.timer = setTimeout(tick, BASE_INTERVAL_MS / state.speed); }
      }));

    // Hidden tabs freeze CSS animations: pause and resume on return.
    let resumeOnShow = false;
    document.addEventListener("visibilitychange", () => {
      if (document.hidden && state.playing) { resumeOnShow = true; pause(); }
      else if (!document.hidden && resumeOnShow) { resumeOnShow = false; play(); }
    });

    // Start once the journal is on screen; stay paused if the visitor prefers less motion.
    if (reducedMotion) return;
    const obs = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting) && !state.started) {
        state.started = true;
        play();
        obs.disconnect();
      }
    }, { threshold: 0.3 });
    obs.observe($("feed"));
  }

  fetch("data/demo.json")
    .then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json(); })
    .then(init)
    .catch(() => {
      $("feed").innerHTML =
        '<li class="feed-error">Les transactions de démonstration n\'ont pas pu être chargées. Rechargez la page.</li>';
    });
})();
