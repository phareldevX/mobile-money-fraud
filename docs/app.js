// Replays test-period transactions one by one with the model's verdict.
(() => {
  "use strict";

  const BASE_INTERVAL_MS = 1100; // at speed ×1
  const MAX_ROWS = 12;

  const $ = (id) => document.getElementById(id);
  const fmt = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 0 });
  const fmt3 = new Intl.NumberFormat("fr-FR", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
  const pct = new Intl.NumberFormat("fr-FR", { style: "percent", maximumFractionDigits: 1 });

  const LABELS = {
    blocked: "Fraude bloquée",
    false: "Fausse alerte",
    missed: "Fraude manquée",
    legit: "Légitime",
  };

  const state = {
    tx: [],
    idx: 0,
    seen: [],
    thr: 0.718,
    speed: 3,
    playing: false,
    timer: null,
    pinned: false, // user clicked a row: stop auto-showing new alerts
    selected: null,
    started: false,
    run: 0, // incremented on restart to discard pending verdicts
  };

  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function status(t, thr = state.thr) {
    const alert = t.score >= thr;
    if (t.fraud) return alert ? "blocked" : "missed";
    return alert ? "false" : "legit";
  }

  // ------------------------------------------------------------------ feed rows
  function renderRow(t, li) {
    const s = status(t);
    li.className = `s-${s}` + (state.selected === t ? " selected" : "");
    li.querySelector(".scorebar i").style.width = `${(t.score * 100).toFixed(1)}%`;
    li.querySelector(".scorebar b").style.left = `${(state.thr * 100).toFixed(1)}%`;
    const badge = li.querySelector(".badge");
    badge.className = `badge ${s}`;
    badge.textContent = LABELS[s];
  }

  function addRow(t) {
    const li = document.createElement("li");
    li.tabIndex = 0;
    li._tx = t;
    li.innerHTML = `
      <span class="t-when">J${t.day} · ${String(t.hour).padStart(2, "0")} h</span>
      <span class="t-type">${t.type}</span>
      <span class="t-amt">${fmt.format(t.amount)}</span>
      <span class="scorebar" title="Score ${fmt3.format(t.score)}"><i style="width:0"></i><b></b></span>
      <span class="badge pending">analyse…</span>`;
    li.querySelector(".scorebar b").style.left = `${(state.thr * 100).toFixed(1)}%`;
    li.addEventListener("click", () => select(t, true));
    li.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(t, true); }
    });
    const feed = $("feed");
    feed.prepend(li);
    while (feed.children.length > MAX_ROWS) feed.lastElementChild.remove();

    // Verdict arrives shortly after the transaction appears.
    const delay = reducedMotion ? 0 : Math.max(120, 450 / state.speed);
    const run = state.run;
    setTimeout(() => {
      if (run !== state.run) return; // demo was restarted meanwhile
      state.seen.push(t);
      renderRow(t, li);
      li.querySelector(".badge").classList.add("pop");
      updateCounters(true);
      const s = status(t);
      if (!state.pinned && (s === "blocked" || s === "missed" || s === "false")) select(t, false);
    }, delay);
  }

  function refreshRows() {
    for (const li of $("feed").children) {
      if (li._tx && state.seen.includes(li._tx)) renderRow(li._tx, li);
      else if (li._tx) li.querySelector(".scorebar b").style.left = `${(state.thr * 100).toFixed(1)}%`;
    }
  }

  // ------------------------------------------------------------------ counters
  const prev = {};
  function setCount(id, value, animate) {
    const el = $(id);
    if (animate && prev[id] !== undefined && value !== prev[id] && !reducedMotion) {
      el.classList.remove("bump");
      void el.offsetWidth; // restart animation
      el.classList.add("bump");
    }
    prev[id] = value;
    el.textContent = fmt.format(value);
  }

  function updateCounters(animate = false) {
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
    setCount("mTP", mTP, animate); setCount("mFN", mFN, animate); setCount("mFP", mFP, animate);
    setCount("rTP", rTP, animate); setCount("rFN", rFN, animate); setCount("rFP", rFP, animate);
    const pm = fraudAmt ? modelAmt / fraudAmt : 0;
    const pr = fraudAmt ? ruleAmt / fraudAmt : 0;
    $("bModel").style.width = `${pm * 100}%`;
    $("bRule").style.width = `${pr * 100}%`;
    $("pModel").textContent = fraudAmt ? pct.format(pm) : "–";
    $("pRule").textContent = fraudAmt ? pct.format(pr) : "–";
    $("progress").firstElementChild.style.width = `${(state.idx / state.tx.length) * 100}%`;
  }

  // ------------------------------------------------------------------ detail panel
  function select(t, byUser) {
    if (byUser) state.pinned = true;
    state.selected = t;
    for (const li of $("feed").children) li.classList.toggle("selected", li._tx === t);
    renderDetail(t);
  }

  function renderDetail(t) {
    const s = state.seen.includes(t) ? status(t) : null;
    const maxC = Math.max(...t.shap.map((d) => Math.abs(d.c)), 1);
    const rows = t.shap.map((d) => {
      const w = (Math.abs(d.c) / maxC) * 50;
      const dir = d.c >= 0 ? "up" : "down";
      return `<div class="shap-row">
          <span class="lbl">${d.f} = <b>${d.v}</b></span>
          <span class="shap-bar" title="${d.c >= 0 ? "+" : "−"}${Math.abs(d.c).toFixed(2)}"><i class="${dir}" style="width:${w}%"></i></span>
        </div>`;
    }).join("");
    const up = t.shap.filter((d) => d.c > 0.15).map((d) => `${d.f.toLowerCase()} (${d.v})`);
    const down = t.shap.filter((d) => d.c < -0.15).map((d) => `${d.f.toLowerCase()} (${d.v})`);
    let text = "";
    if (up.length) text += `Ce qui fait monter le risque : ${up.join(", ")}. `;
    if (down.length) text += `Ce qui le fait baisser : ${down.join(", ")}. `;
    text += t.rule
      ? "La règle existante l'avait aussi signalée."
      : t.fraud ? "La règle existante ne l'aurait pas signalée." : "";
    const truth = t.fraud ? "fraude réelle" : "transaction légitime";

    $("detail").innerHTML = `
      <h3><span class="badge ${s || "pending"}">${s ? LABELS[s] : "analyse…"}</span></h3>
      <p class="detail-meta">
        Jour ${t.day}, ${t.hour} h · <span>${t.type}</span> de <span>${fmt.format(t.amount)}</span> u.<br>
        Score <span>${fmt3.format(t.score)}</span> pour un seuil de <span>${fmt3.format(state.thr)}</span> · en réalité : ${truth}
      </p>
      ${rows}
      <p class="legend">Barre rouge : pousse vers « fraude ». Barre bleue : pousse vers « légitime » (valeurs SHAP).</p>
      <p class="detail-text">${text}</p>`;
  }

  // ------------------------------------------------------------------ playback
  function tick() {
    if (state.idx >= state.tx.length) { finish(); return; }
    addRow(state.tx[state.idx++]);
    updateCounters();
    state.timer = setTimeout(tick, BASE_INTERVAL_MS / state.speed);
  }

  function play() {
    if (state.idx >= state.tx.length) restart();
    state.playing = true;
    $("play").textContent = "⏸ Pause";
    clearTimeout(state.timer);
    tick();
  }

  function pause() {
    state.playing = false;
    clearTimeout(state.timer);
    $("play").textContent = "▶ Lecture";
  }

  function finish() {
    pause();
    $("play").textContent = "▶ Rejouer";
  }

  function restart() {
    clearTimeout(state.timer);
    state.run++;
    state.idx = 0;
    state.seen = [];
    state.pinned = false;
    state.selected = null;
    $("feed").innerHTML = "";
    $("detail").innerHTML = '<p class="detail-empty">Cliquez sur une transaction pour afficher l\'explication du modèle.</p>';
    updateCounters();
  }

  // ------------------------------------------------------------------ wiring
  function init(data) {
    state.tx = data.transactions;
    state.thr = Math.round(data.summary.threshold * 1000) / 1000;
    $("thr").value = state.thr;
    $("thrOut").textContent = fmt3.format(state.thr);
    $("cTotal").textContent = fmt.format(state.tx.length);
    updateCounters();

    $("play").addEventListener("click", () => (state.playing ? pause() : play()));
    $("restart").addEventListener("click", () => { restart(); if (state.playing) tick(); });
    document.querySelectorAll("[data-speed]").forEach((b) =>
      b.addEventListener("click", () => {
        state.speed = Number(b.dataset.speed);
        document.querySelectorAll("[data-speed]").forEach((x) => x.classList.toggle("active", x === b));
        if (state.playing) { clearTimeout(state.timer); state.timer = setTimeout(tick, BASE_INTERVAL_MS / state.speed); }
      }));
    $("thr").addEventListener("input", (e) => {
      state.thr = Number(e.target.value);
      $("thrOut").textContent = fmt3.format(state.thr);
      refreshRows();
      updateCounters();
      if (state.selected) renderDetail(state.selected);
    });

    // Hidden tabs freeze CSS animations: pause the feed and resume on return.
    let resumeOnShow = false;
    document.addEventListener("visibilitychange", () => {
      if (document.hidden && state.playing) { resumeOnShow = true; pause(); }
      else if (!document.hidden && resumeOnShow) { resumeOnShow = false; play(); }
    });

    // Start when the demo scrolls into view (paused if the user prefers less motion).
    $("play").textContent = "▶ Lecture";
    if (reducedMotion) return;
    const obs = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting) && !state.started) {
        state.started = true;
        play();
        obs.disconnect();
      }
    }, { threshold: 0.25 });
    obs.observe($("demo"));
  }

  fetch("data/demo.json")
    .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then(init)
    .catch(() => {
      $("feed").innerHTML = '<li class="error">Impossible de charger les données de démonstration.</li>';
    });
})();
