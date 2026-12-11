/* EdgeFocus dashboard: subscribes to the edge node's server-sent events. */
(() => {
  const $ = (id) => document.getElementById(id);
  const css = getComputedStyle(document.documentElement);
  const color = (s) => css.getPropertyValue(`--${s}`).trim() || "#8a9bb8";
  const LABEL = { normal: "Focused", fatigued: "Fatigued", drowsy: "Drowsy", distracted: "Distracted",
                  bad_posture: "Bad posture", no_face: "No face", starting: "Starting" };
  let muted = false, lastAlertKey = "", audioCtx = null, lastMode = null;

  // ---------------------------------------------------------------- charts
  Chart.defaults.color = "#8a9bb8";
  Chart.defaults.borderColor = "#22304d";
  Chart.defaults.font.family = css.getPropertyValue("font-family");
  const timeline = new Chart($("timeline"), {
    type: "line",
    data: { labels: [], datasets: [{ data: [], borderColor: "#38bdf8", backgroundColor: "rgba(56,189,248,.12)",
            fill: true, tension: .3, pointRadius: 0, borderWidth: 2,
            segment: { borderColor: (c) => c.p1.raw >= .6 ? color("fatigued") : "#38bdf8" } }] },
    options: { animation: false, maintainAspectRatio: false, plugins: { legend: { display: false } },
      scales: { y: { min: 0, max: 1, title: { display: true, text: "fatigue score" } },
                x: { ticks: { maxTicksLimit: 6 } } } },
  });
  const latency = new Chart($("latency"), {
    type: "line",
    data: { labels: [], datasets: [{ data: [], borderColor: "#22c55e", pointRadius: 0, borderWidth: 2, tension: .2 }] },
    options: { animation: false, maintainAspectRatio: false, plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, title: { display: true, text: "ms" } }, x: { display: false } } },
  });

  // --------------------------------------------------------------- helpers
  const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(d);
  const bytes = (b) => b < 1024 ? `${b.toFixed(0)} B` : b < 1048576 ? `${(b / 1024).toFixed(1)} KB` : `${(b / 1048576).toFixed(2)} MB`;
  const setBar = (id, frac) => { $(id).style.width = `${Math.max(0, Math.min(1, frac || 0)) * 100}%`; };

  function beep() {
    if (muted) return;
    try {
      audioCtx = audioCtx || new AudioContext();
      const o = audioCtx.createOscillator(), g = audioCtx.createGain();
      o.frequency.value = 880; o.connect(g); g.connect(audioCtx.destination);
      g.gain.setValueAtTime(.15, audioCtx.currentTime);
      g.gain.exponentialRampToValueAtTime(.001, audioCtx.currentTime + .5);
      o.start(); o.stop(audioCtx.currentTime + .5);
    } catch (e) { /* audio unavailable */ }
  }

  function renderState(r) {
    const s = r.state || "starting";
    const chip = $("state-chip");
    chip.style.setProperty("--state", color(s === "starting" ? "no_face" : s));
    $("state-text").textContent = LABEL[s] || s;
    $("reasons").innerHTML = (r.reasons || []).map((x) => `<span class="reason">${x}</span>`).join("");
    $("calib-hint").classList.toggle("hidden", !(r.flags && r.flags.calibrated === false && s !== "no_face"));

    const f = r.fatigue_score;
    const fg = $("gauge-fg");
    fg.style.strokeDashoffset = 251.3 * (1 - (f ?? 0));
    fg.style.stroke = f >= .85 ? color("drowsy") : f >= .6 ? color("fatigued") : color("normal");
    $("gauge-val").textContent = f === null || f === undefined ? "…" : f.toFixed(2);
    if (r.probs && r.classes) {
      $("probs").innerHTML = r.classes.map((c, i) => `<div class="prob">${c.replace("_", " ")} · ${(r.probs[i] * 100).toFixed(0)}%
        <div class="bar"><i style="width:${r.probs[i] * 100}%;background:${[color("normal"), color("fatigued"), color("drowsy")][i] || "#38bdf8"}"></i></div></div>`).join("");
    } else {
      $("probs").innerHTML = `<p class="muted">Collecting 10 s of history before the first prediction…</p>`;
    }

    if (r.model_mode) {
      const bp = r.baseline_progress;
      $("model-name").textContent = r.model_mode === "personal" ? "personalised model · TFLite"
        : bp !== null && bp !== undefined ? `generic model · personal baseline ${(bp * 100).toFixed(0)}%` : "generic model · TFLite";
    }
    const sg = r.signals || {};
    $("s-ear").textContent = fmt(sg.ear, 3); setBar("b-ear", (sg.ear || 0) / .4);
    $("s-closed").textContent = `${fmt(r.flags?.eyes_closed_s, 1)} s`; setBar("b-closed", (sg.blink || 0));
    $("s-jaw").textContent = fmt(sg.jaw_open, 2); setBar("b-jaw", sg.jaw_open || 0);
    $("s-pose").textContent = `${fmt(sg.yaw, 0)}° / ${fmt(sg.pitch, 0)}°`;
    $("s-neck").textContent = sg.pose_ok ? `${fmt(sg.neck_incl, 0)}°` : "shoulders not visible";
    $("s-yawns").textContent = r.flags?.yawns ?? 0;
  }

  function renderPerf(st) {
    const p = st.perf || {};
    $("pill-fps").textContent = `${fmt(p.fps, 1)} fps`;
    $("pill-lat").textContent = `${fmt(p.latency_ms_p50, 0)} ms`;
    $("pill-mode").textContent = st.mode;
    $("k-lat").textContent = `${fmt(p.latency_ms_p50, 0)} / ${fmt(p.latency_ms_p95, 0)} ms`;
    $("k-fps").textContent = `${fmt(p.fps, 1)} fps`;
    $("k-cpu").textContent = `${fmt(p.cpu_pct, 0)} % of ${fmt(p.cores, 1)} cores`;
    $("k-ram").textContent = `${fmt(p.rss_mb, 0)} MB`;
    $("k-up").textContent = bytes(p.bytes_up_per_frame || 0);
    $("k-total").textContent = bytes(p.bytes_up || 0);
    $("k-total").style.color = (p.bytes_up || 0) > 0 ? color("fatigued") : color("normal");

    const rec = p.recent || [];
    latency.data.labels = rec.map((_, i) => i);
    latency.data.datasets[0].data = rec;
    latency.data.datasets[0].borderColor = st.mode === "edge" ? color("normal") : "#38bdf8";
    latency.update("none");

    const bd = p.breakdown || {};
    const keys = ["face_ms", "pose_ms", "features_ms", "encode_ms", "network_ms", "server_ms", "classify_ms", "decide_ms", "total_ms"]
      .filter((k) => bd[k] !== undefined && bd[k] > 0.005);
    const max = Math.max(...keys.map((k) => bd[k]), 1);
    const names = { face_ms: "Face landmarks", pose_ms: "Pose landmarks", features_ms: "Feature extraction", encode_ms: "JPEG encode",
                    network_ms: "Network (RTT)", server_ms: "Cloud server", classify_ms: "TFLite classifier", decide_ms: "Window + rules", total_ms: "Total" };
    $("breakdown").innerHTML = keys.map((k) => `<div class="bd-row"><span>${names[k]}</span>
      <div class="bar"><i style="width:${bd[k] / max * 100}%;background:${k === "total_ms" ? "#38bdf8" : k === "network_ms" ? color("fatigued") : color("normal")}"></i></div><b>${bd[k].toFixed(1)}</b></div>`).join("");

    const d = st.device || {};
    $("device-name").textContent = `${d.device_name || "device"} · ${d.machine || ""} · ${d.classifier || ""}`;
    if (!d.model) $("model-name").textContent = "classifier not loaded";
    $("version").textContent = `v${st.version}`;
    $("conn-dot").className = `dot ${st.error ? "err" : "ok"}`;
    if (st.mode !== lastMode) {
      lastMode = st.mode;
      document.querySelectorAll(".seg").forEach((b) => b.classList.toggle("active", b.dataset.mode === st.mode));
    }
    $("privacy").checked = !!st.privacy;
  }

  function renderEvents(evts) {
    $("alert-count").textContent = evts.length;
    if (!evts.length) return;
    $("events").innerHTML = evts.map((e) => `<li style="border-left-color:${color(e.state)}"><span>${e.message}</span>
      <span class="muted">${new Date(e.wall * 1000).toLocaleTimeString()}</span></li>`).join("");
    const top = evts[0];
    const key = `${top.kind}-${top.wall}`;
    if (key !== lastAlertKey && Date.now() / 1000 - top.wall < 3) {
      lastAlertKey = key;
      const ban = $("alert-banner");
      ban.textContent = top.message;
      ban.style.background = color(top.state);
      ban.classList.remove("hidden");
      clearTimeout(ban._t);
      ban._t = setTimeout(() => ban.classList.add("hidden"), 4000);
      if (["microsleep", "drowsy"].includes(top.kind)) beep();
    }
  }

  // ------------------------------------------------------------ streaming
  function render(st) {
    renderState(st.result || {});
    renderPerf(st);
    renderEvents(st.events || []);
    if (st.error) $("reasons").innerHTML = `<span class="reason" style="color:${color("drowsy")}">${st.error}</span>`;
  }

  // Server-sent events, with an automatic fallback to polling when the stream
  // delivers nothing (e.g. behind a buffering proxy or in some headless browsers).
  let polling = false;
  function poll() {
    fetch("/api/state").then((r) => r.json()).then(render)
      .catch(() => { $("conn-dot").className = "dot err"; })
      .finally(() => setTimeout(poll, 400));
  }
  function connect() {
    let got = false;
    const es = new EventSource("/api/events");
    es.onmessage = (m) => { got = true; render(JSON.parse(m.data)); };
    es.onerror = () => { $("conn-dot").className = "dot err"; es.close(); if (!polling) setTimeout(connect, 2000); };
    setTimeout(() => { if (!got && !polling) { polling = true; es.close(); poll(); } }, 3000);
  }

  async function refreshHistory() {
    try {
      const h = await (await fetch("/api/history")).json();
      const last = h.slice(-300);
      timeline.data.labels = last.map((x) => new Date(x.wall * 1000).toLocaleTimeString());
      timeline.data.datasets[0].data = last.map((x) => x.fatigue);
      timeline.update("none");
    } catch (e) { /* node restarting */ }
  }

  // ------------------------------------------------------------- controls
  document.querySelectorAll(".seg").forEach((b) => b.addEventListener("click", async () => {
    await fetch("/api/mode", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode: b.dataset.mode }) });
  }));
  $("privacy").addEventListener("change", (e) => fetch("/api/privacy", { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ privacy: e.target.checked }) }));
  $("calibrate").addEventListener("click", () => fetch("/api/calibrate", { method: "POST" }));
  $("mute").addEventListener("click", (e) => { muted = !muted; e.target.textContent = muted ? "Sound off" : "Sound on"; e.target.setAttribute("aria-pressed", muted); });
  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
    $("tab-live").classList.toggle("hidden", t.dataset.tab !== "live");
    $("tab-bench").classList.toggle("hidden", t.dataset.tab !== "bench");
    if (t.dataset.tab === "bench") loadBench();
  }));

  async function loadBench() {
    try {
      const r = await fetch("/api/bench");
      const b = await r.json();
      if (!b.rows || !b.rows.length) throw new Error("no results");
      const cols = b.columns;
      $("bench-table").innerHTML = `<table><thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${
        b.rows.map((row) => `<tr>${cols.map((c) => `<td>${typeof row[c] === "number" ? row[c].toFixed(c.includes("KB") || c.includes("MB") ? 2 : 1) : row[c]}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
      $("figs").innerHTML = (b.figures || []).map((f) => `<figure><img src="/figures/${f.file}" alt="${f.caption}"><figcaption>${f.caption}</figcaption></figure>`).join("");
    } catch (e) {
      $("bench-table").innerHTML = `<p class="muted">No benchmark results found. Run <code>python -m benchmark.run_all</code> then <code>python -m benchmark.analyze</code>.</p>`;
    }
  }

  connect();
  refreshHistory();
  setInterval(refreshHistory, 2000);
})();
