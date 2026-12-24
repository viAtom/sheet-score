/* Sheet Score frontend: upload / YouTube -> ABC score -> playback with per-line instruments. */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    abc: "",
    title: "",
    audioUrl: "",
    instruments: [],            // [{id, name}]
    tune: null,                 // abcjs visualObj
    timings: [],                // abcjs timing events
    events: [],                 // only type === "event"
    tracks: [],                 // [{index, name, isChords, notes, instrument, color, gain}]
    spw: 1.8,                   // seconds per whole note
    totalSec: 0,
    transpose: 0,               // semitones, applies to notation + playback
    cached: false,              // response came from the local cache
    trackPrefs: {},             // track index -> {instrument, name}
    // playback
    ctx: null,
    playing: false,
    startedAt: 0,               // ctx time when playback (from offset) started
    offsetSec: 0,
    sources: [],
    raf: 0,
    activeEvent: null,
    activeLine: -1,
    bufferCache: new Map(),     // "inst|note" -> AudioBuffer
    sampleJsonCache: new Map(), // inst -> {note: dataURI}
    masterGain: null,
    trackGains: [],
  };

  const COLORS = ["#7a4b2a", "#2f6f8f", "#3f8f4f", "#8f3f7a", "#b0602a", "#555"];

  // ------------------------------------------------------------------ helpers

  function fmtTime(sec) {
    sec = Math.max(0, sec || 0);
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return m + ":" + String(s).padStart(2, "0");
  }

  const NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];

  function midiToName(midi) {
    midi = Math.round(midi);
    const oct = Math.floor(midi / 12) - 1;
    return NOTE_NAMES_FLAT[((midi % 12) + 12) % 12] + oct;
  }

  function nameToMidi(name) {
    const m = /^([A-G])(b|#)?(-?\d)$/.exec(name);
    if (!m) return null;
    const base = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 }[m[1]];
    const acc = m[2] === "b" ? -1 : m[2] === "#" ? 1 : 0;
    const oct = parseInt(m[3], 10);
    return (oct + 1) * 12 + base + acc;
  }

  function showError(msg) {
    const el = $("error");
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  function clearError() {
    $("error").classList.add("hidden");
    $("error").textContent = "";
  }

  function setStatus(main, detail) {
    const box = $("status");
    if (!main) {
      box.classList.add("hidden");
      return;
    }
    box.classList.remove("hidden");
    $("statusMain").textContent = main;
    $("statusDetail").textContent = detail || "";
  }

  // ------------------------------------------------------------------ health

  let healthTimer = 0;

  async function checkHealth() {
    const el = $("health");
    try {
      const r = await fetch("/api/health");
      const j = await r.json();
      if (j.ready) {
        el.textContent = "Backend ready";
        el.className = "health ok";
        el.title = "The transcription model is loaded and ready";
        clearTimeout(healthTimer);
        return;
      }
      if (!j.worker_reachable) {
        el.textContent = "Backend starting…";
        el.className = "health wait";
        el.title = "Starting the transcription backend";
      } else if (j.downloading) {
        el.textContent = "Downloading model… " + Math.round((j.download_progress || 0) * 100) + "%";
        el.className = "health wait";
        el.title = "The transcription model is being downloaded (one time)";
      } else if (j.loading) {
        el.textContent = "Backend loading…";
        el.className = "health wait";
        el.title = "The transcription model is loading";
      } else if (!j.model_exists) {
        el.textContent = "Backend not installed";
        el.className = "health bad";
        el.title = "The transcription model is missing — run download_model.py";
      } else {
        el.textContent = "Backend error";
        el.className = "health bad";
        el.title = j.error || "The transcription backend reported an error";
      }
      clearTimeout(healthTimer);
      healthTimer = setTimeout(checkHealth, 2000);
    } catch (e) {
      el.textContent = "Backend offline";
      el.className = "health bad";
      clearTimeout(healthTimer);
      healthTimer = setTimeout(checkHealth, 4000);
    }
  }

  // ------------------------------------------------------------------ input

  function initTabs() {
    document.querySelectorAll(".tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        const name = tab.dataset.tab;
        $("tab-upload").classList.toggle("hidden", name !== "upload");
        $("tab-youtube").classList.toggle("hidden", name !== "youtube");
      });
    });
  }

  let chosenFile = null;

  function initUpload() {
    const input = $("fileInput");
    const drop = $("dropzone");
    const btn = $("uploadBtn");

    function setFile(file) {
      chosenFile = file || null;
      $("fileName").textContent = file ? file.name + " (" + (file.size / 1048576).toFixed(1) + " MB)" : "";
      btn.disabled = !file;
    }

    input.addEventListener("change", () => setFile(input.files[0]));
    ["dragenter", "dragover"].forEach((ev) =>
      drop.addEventListener(ev, (e) => {
        e.preventDefault();
        drop.classList.add("drag");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      drop.addEventListener(ev, (e) => {
        e.preventDefault();
        drop.classList.remove("drag");
      })
    );
    drop.addEventListener("drop", (e) => {
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) setFile(f);
    });

    btn.addEventListener("click", () => {
      if (!chosenFile) return;
      analyzeFile(chosenFile);
    });
  }

  function initYouTube() {
    $("ytBtn").addEventListener("click", () => {
      const url = $("ytUrl").value.trim();
      if (!url) return;
      analyzeYouTube(url);
    });
  }

  async function analyzeFile(file) {
    clearError();
    $("resultPanel").classList.add("hidden");
    setStatus("Reading the music…", file.name + " — this can take a little while");
    try {
      const r = await fetch("/api/analyze", {
        method: "POST",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-Filename": encodeURIComponent(file.name),
        },
        body: file,
      });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || ("HTTP " + r.status));
      onAnalyzed(j);
    } catch (e) {
      setStatus(null);
      showError("Analysis failed: " + e.message);
    }
  }

  async function analyzeYouTube(url) {
    clearError();
    $("resultPanel").classList.add("hidden");
    setStatus("Downloading from YouTube & reading the music…", "The audio is downloaded, then turned into a score");
    try {
      const r = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url }),
      });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || ("HTTP " + r.status));
      onAnalyzed(j);
    } catch (e) {
      setStatus(null);
      showError("Analysis failed: " + e.message);
    }
  }

  function onAnalyzed(j) {
    setStatus(null);
    state.abc = j.abc || "";
    state.title = j.title || "Score";
    state.audioUrl = j.audio || "";
    state.cached = !!j.cached;
    state.transpose = 0;
    state.trackPrefs = {};
    $("transposeVal").value = "0";
    document.querySelector(".semis").textContent = "semitones";
    $("resultPanel").classList.remove("hidden");
    renderScore();
    $("resultPanel").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // Re-render (transpose / rename) while keeping playback position and instrument choices.
  function rerenderKeepingPosition() {
    const wasPlaying = state.playing;
    const pos = currentPosition();
    renderScore();
    state.offsetSec = Math.min(pos, Math.max(0, state.totalSec - 0.05));
    $("progress").value = state.totalSec ? Math.round((state.offsetSec / state.totalSec) * 1000) : 0;
    $("curTime").textContent = fmtTime(state.offsetSec);
    if (wasPlaying) playFrom(state.offsetSec);
  }

  // ------------------------------------------------------------------ score rendering

  function renderScore() {
    stopPlayback();
    const container = $("score");
    container.innerHTML = "";
    $("abcSource").textContent = state.abc;

    const tunes = ABCJS.renderAbc("score", state.abc, {
      staffwidth: Math.max(700, Math.min(1050, container.clientWidth || 1000)),
      scale: 1.12,
      add_classes: true,
      responsive: "resize",
      visualTranspose: state.transpose || undefined,
    });
    const tune = tunes && tunes[0];
    if (!tune) {
      showError("Could not render the ABC score.");
      return;
    }
    state.tune = tune;

    // timing + audio tracks
    const timings = tune.setTiming() || [];
    state.timings = timings;
    state.events = timings.filter((e) => e.type === "event");

    const mf = tune.getMeterFraction();
    const mpm = tune.millisecondsPerMeasure();
    state.spw = (mpm / 1000) / (mf.num / mf.den || 1);

    const audio = tune.setUpAudio({ midiTranspose: state.transpose });
    state.tracks = [];
    audio.tracks.forEach((tr, idx) => {
      const notes = tr.filter((x) => x.cmd === "note");
      if (!notes.length) return;
      // abcjs omits silent voices from the audio track list, so renaming matches the
      // voice's declared name rather than its position in this list.
      const nameCmd = tr.find((x) => x.cmd === "text" && x.type === "name");
      const isChords = notes.every((n) => n.startChar === undefined);
      let name = nameCmd && nameCmd.text ? nameCmd.text : isChords ? "Chords" : "Track " + (idx + 1);
      if (isChords) name = "Chord symbols (audio only)";
      const pref = state.trackPrefs[idx] || {};
      state.tracks.push({
        index: idx,
        abcVoice: nameCmd && nameCmd.text ? nameCmd.text : null,
        name: pref.name || name,
        isChords,
        notes,
        instrument: pref.instrument || (isChords ? "acoustic_guitar_nylon" : "acoustic_grand_piano"),
        color: COLORS[state.tracks.length % COLORS.length],
        gain: isChords ? 0.45 : 0.9,
      });
    });

    // total duration: end of last timing event
    const last = timings[timings.length - 1];
    state.totalSec = last ? last.milliseconds / 1000 : 0;
    if (!state.totalSec) {
      let maxEnd = 0;
      for (const t of state.tracks)
        for (const n of t.notes) maxEnd = Math.max(maxEnd, (n.start + n.duration) * state.spw);
      state.totalSec = maxEnd;
    }

    // title + meta
    const meta = tune.metaText || {};
    const title = (meta.title || state.title || "Score").trim();
    $("scoreTitle").textContent = title;
    const meter = mf.num + "/" + mf.den;
    const bpm = tune.getBpm ? tune.getBpm() : "";
    const parts = [];
    if (bpm) parts.push("♩=" + Math.round(bpm));
    parts.push(meter);
    // Displayed key: getKeySignature() reflects the visual transpose (root + acc + mode).
    let keyText = "";
    const ks = tune.getKeySignature ? tune.getKeySignature() : null;
    if (ks && ks.root) {
      keyText = ks.root + (ks.acc || "") + (ks.mode === "m" || ks.mode === "min" ? "m" : "");
    } else {
      const km = /^K:\s*([^\r\n]+)/m.exec(state.abc || "");
      if (km) keyText = km[1].trim().replace(/\s+/g, " ");
    }
    if (keyText) parts.push("key " + keyText);
      if (state.transpose) parts.push((state.transpose > 0 ? "+" : "") + state.transpose + " semitone" + (Math.abs(state.transpose) === 1 ? "" : "s"));
    parts.push(Math.round(state.totalSec) + " s");
    const staffCount = state.tracks.filter((t) => !t.isChords).length;
    const hasChords = state.tracks.length > staffCount;
    parts.push(staffCount + " line" + (staffCount === 1 ? "" : "s") + (hasChords ? " + chords" : ""));
    if (state.cached) parts.push("from cache");
    $("scoreMeta").textContent = parts.join(" · ");

    // reset transport
    state.offsetSec = 0;
    $("progress").value = 0;
    $("curTime").textContent = "0:00";
    $("totalTime").textContent = fmtTime(state.totalSec);

    buildTrackControls();
    setPlayEnabled(true);
  }

  function buildTrackControls() {
    const wrap = $("tracks");
    wrap.innerHTML = "";
    state.tracks.forEach((tr, ti) => {
      const chip = document.createElement("div");
      chip.className = "track-chip";

      const sw = document.createElement("span");
      sw.className = "swatch";
      sw.style.background = tr.color;
      chip.appendChild(sw);

      if (tr.isChords) {
        // Chord accompaniment is synthesized from the chord symbols printed above the staves;
        // it has no staff of its own, so its label is not editable.
        const nm = document.createElement("span");
        nm.className = "tname static";
        nm.textContent = tr.name;
        nm.title = "Synthesized from the chord symbols above the staves — not a staff of its own";
        chip.appendChild(nm);
      } else {
        // Rename the line: edits the V: name in the ABC so the staff label in the score updates too.
        const nm = document.createElement("input");
        nm.type = "text";
        nm.className = "tname";
        nm.value = tr.name;
        nm.title = "Rename this line (updates the score)";
        nm.setAttribute("aria-label", "Line name");
        nm.size = Math.max(8, tr.name.length + 1);
        nm.dataset.track = String(ti);
        nm.addEventListener("change", () => {
          const newName = nm.value.trim();
          if (!newName || newName === tr.name) {
            nm.value = tr.name;
            return;
          }
          if (tr.abcVoice) {
            state.abc = renameVoiceInAbc(state.abc, tr.abcVoice, newName);
          }
          state.trackPrefs[tr.index] = Object.assign({}, state.trackPrefs[tr.index], { name: newName });
          rerenderKeepingPosition();
        });
        nm.addEventListener("keydown", (e) => {
          if (e.key === "Enter") nm.blur();
        });
        chip.appendChild(nm);
      }

      const sel = document.createElement("select");
      sel.dataset.track = String(ti);
      sel.title = "Instrument for this line";
      for (const inst of state.instruments) {
        const o = document.createElement("option");
        o.value = inst.id;
        o.textContent = inst.name;
        sel.appendChild(o);
      }
      sel.value = tr.instrument;
      sel.addEventListener("change", () => {
        tr.instrument = sel.value;
        state.trackPrefs[tr.index] = Object.assign({}, state.trackPrefs[tr.index], { instrument: sel.value });
        state.bufferCache.clear();
        if (state.playing) {
          const pos = currentPosition();
          stopPlayback();
          playFrom(pos);
        }
      });
      chip.appendChild(sel);

      const cnt = document.createElement("span");
      cnt.className = "tcount";
      cnt.textContent = tr.notes.length + " notes";
      chip.appendChild(cnt);

      wrap.appendChild(chip);
    });
  }

  function setPlayEnabled(on) {
    $("playBtn").disabled = !on;
    $("stopBtn").disabled = !on;
  }

  // Rename the voice whose declared `name="..."` equals `oldName` (first match) in the ABC source.
  function renameVoiceInAbc(abc, oldName, newName) {
    const lines = String(abc).split(/\r?\n/);
    const esc = String(newName).replace(/"/g, "'");
    for (let i = 0; i < lines.length; i++) {
      const m = /^V:\s*(\S+)(.*)$/.exec(lines[i]);
      if (!m || !/\bname=/.test(m[2])) continue;
      const nm = /\bname="([^"]*)"/.exec(lines[i]);
      if (!nm || nm[1] !== oldName) continue;
      if (/name="[^"]*"/.test(lines[i])) lines[i] = lines[i].replace(/name="[^"]*"/, 'name="' + esc + '"');
      else if (/\bname=[^\s]+/.test(lines[i])) lines[i] = lines[i].replace(/\bname=[^\s]+/, 'name="' + esc + '"');
      else lines[i] += ' name="' + esc + '"';
      // abcjs prints `name` on the first system and `snm` (short name) on later systems;
      // keep both in sync so the rename applies to every system.
      if (/snm="[^"]*"/.test(lines[i])) lines[i] = lines[i].replace(/snm="[^"]*"/, 'snm="' + esc + '"');
      else if (/\bsnm=[^\s]+/.test(lines[i])) lines[i] = lines[i].replace(/\bsnm=[^\s]+/, 'snm="' + esc + '"');
      break;
    }
    return lines.join("\n");
  }

  // ------------------------------------------------------------------ audio samples

  async function getSampleJson(inst) {
    if (state.sampleJsonCache.has(inst)) return state.sampleJsonCache.get(inst);
    const r = await fetch("/static/samples/" + encodeURIComponent(inst) + ".json");
    if (!r.ok) throw new Error("Missing samples for " + inst);
    const j = await r.json();
    state.sampleJsonCache.set(inst, j);
    return j;
  }

  function dataUriToArrayBuffer(uri) {
    const idx = uri.indexOf(",");
    const b64 = uri.slice(idx + 1);
    const bin = atob(b64);
    const len = bin.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
    return bytes.buffer;
  }

  async function getBuffer(ctx, inst, noteName) {
    const key = inst + "|" + noteName;
    if (state.bufferCache.has(key)) return state.bufferCache.get(key);
    const json = await getSampleJson(inst);
    let name = noteName;
    let rate = 1;
    if (!json[name]) {
      // find nearest available sample
      const want = nameToMidi(name);
      let best = null;
      for (const k of Object.keys(json)) {
        const km = nameToMidi(k);
        if (km === null) continue;
        if (best === null || Math.abs(km - want) < Math.abs(best.midi - want)) best = { k, midi: km };
      }
      if (!best) throw new Error("No samples in " + inst);
      name = best.k;
      rate = Math.pow(2, (want - best.midi) / 12);
    }
    const ab = dataUriToArrayBuffer(json[name]);
    const buf = await ctx.decodeAudioData(ab);
    const entry = { buffer: buf, rate };
    state.bufferCache.set(key, entry);
    return entry;
  }

  async function preloadTrackSamples(ctx) {
    const jobs = [];
    for (const tr of state.tracks) {
      const names = new Set();
      for (const n of tr.notes) names.add(midiToName(n.pitch));
      for (const nm of names) jobs.push(getBuffer(ctx, tr.instrument, nm));
    }
    await Promise.all(jobs);
  }

  // ------------------------------------------------------------------ playback

  function ensureContext() {
    if (!state.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      state.ctx = new AC();
      state.masterGain = state.ctx.createGain();
      state.masterGain.gain.value = ($("volume").value || 80) / 100;
      state.masterGain.connect(state.ctx.destination);
    }
    if (state.ctx.state === "suspended") state.ctx.resume();
    return state.ctx;
  }

  function currentPosition() {
    if (!state.playing || !state.ctx) return state.offsetSec;
    return state.offsetSec + (state.ctx.currentTime - state.startedAt);
  }

  async function playFrom(offsetSec) {
    offsetSec = Math.max(0, Math.min(offsetSec, state.totalSec - 0.02));
    stopPlayback(true);
    clearError();

    const ctx = ensureContext();
    $("scoreLoading").classList.remove("hidden");
    try {
      await preloadTrackSamples(ctx);
    } catch (e) {
      $("scoreLoading").classList.add("hidden");
      showError("Could not load instrument samples: " + e.message);
      return;
    }
    $("scoreLoading").classList.add("hidden");

    state.offsetSec = offsetSec;
    state.startedAt = ctx.currentTime + 0.08;
    state.playing = true;
    $("playBtn").classList.add("playing");
    setPlayEnabled(true);

    const base = state.startedAt;
    for (const tr of state.tracks) {
      const trackGain = ctx.createGain();
      trackGain.gain.value = tr.gain;
      trackGain.connect(state.masterGain);
      state.trackGains.push(trackGain);

      for (const n of tr.notes) {
        const t0 = n.start * state.spw;
        const dur = n.duration * state.spw;
        if (t0 + dur < offsetSec - 0.03) continue;
        const noteName = midiToName(n.pitch);
        const entry = state.bufferCache.get(tr.instrument + "|" + noteName);
        if (!entry) continue;
        const src = ctx.createBufferSource();
        src.buffer = entry.buffer;
        src.playbackRate.value = entry.rate;
        const g = ctx.createGain();
        const vol = Math.max(0.05, Math.min(1, (n.volume || 90) / 127));
        g.gain.value = vol;
        src.connect(g).connect(trackGain);
        let when = base + (t0 - offsetSec);
        let skip = 0;
        if (when < ctx.currentTime) {
          skip = ctx.currentTime - when;
          when = ctx.currentTime;
        }
        if (skip > dur) continue;
        const playDur = Math.max(0.04, dur - skip - 0.02);
        src.start(when, skip / entry.rate, playDur);
        src.stop(when + playDur + 0.05);
        state.sources.push(src);
      }
    }
    startClock();
  }

  function stopPlayback(keepOffset) {
    if (state.raf) {
      cancelAnimationFrame(state.raf);
      state.raf = 0;
    }
    for (const s of state.sources) {
      try {
        s.stop();
      } catch (e) {}
      try {
        s.disconnect();
      } catch (e) {}
    }
    state.sources = [];
    state.trackGains = [];
    if (!keepOffset) state.offsetSec = 0;
    state.playing = false;
    $("playBtn").classList.remove("playing");
    clearHighlight();
  }

  function togglePlay() {
    if (state.playing) {
      state.offsetSec = currentPosition();
      stopPlayback(true);
    } else {
      playFrom(state.offsetSec >= state.totalSec - 0.05 ? 0 : state.offsetSec);
    }
  }

  function startClock() {
    const tick = () => {
      if (!state.playing) return;
      const pos = currentPosition();
      if (pos >= state.totalSec) {
        stopPlayback();
        state.offsetSec = 0;
        $("progress").value = 0;
        $("curTime").textContent = "0:00";
        return;
      }
      $("curTime").textContent = fmtTime(pos);
      $("progress").value = Math.round((pos / state.totalSec) * 1000);
      updateHighlight(pos * 1000);
      state.raf = requestAnimationFrame(tick);
    };
    state.raf = requestAnimationFrame(tick);
  }

  // ------------------------------------------------------------------ highlight

  function findEventAt(ms) {
    const ev = state.events;
    if (!ev.length) return null;
    let lo = 0,
      hi = ev.length - 1,
      ans = 0;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (ev[mid].milliseconds <= ms) {
        ans = mid;
        lo = mid + 1;
      } else hi = mid - 1;
    }
    return ev[ans];
  }

  function clearHighlight() {
    document.querySelectorAll("#score .ss-note-active").forEach((n) => n.classList.remove("ss-note-active"));
    document.querySelectorAll("#score .ss-line-band").forEach((n) => n.remove());
    document.querySelectorAll("#score .ss-line-active").forEach((n) => n.classList.remove("ss-line-active"));
    document.querySelectorAll("#score .ss-playhead").forEach((n) => n.remove());
    state.activeEvent = null;
    state.activeLine = -1;
  }

  // Thin dotted red vertical line at the played note, spanning that staff row.
  function updatePlayhead(e) {
    const svg = document.querySelector("#score svg");
    if (!svg) return;
    let pick = pickEventElement(e);
    if (!pick || !pick.wrapper) {
      // rests still give a position via the event elements' text/anchor
      return;
    }
    // x: prefer the note element's own box (notehead); rests have no note element.
    let x = null;
    if (pick.node) {
      try {
        const b = pick.node.getBBox();
        const ctm = pick.node.getCTM();
        const svgCtm = svg.getCTM();
        if (ctm && svgCtm) {
          const p = svg.createSVGPoint();
          p.x = b.x + b.width / 2;
          p.y = b.y;
          const q = p.matrixTransform(ctm).matrixTransform(svgCtm.inverse());
          x = q.x;
        } else {
          x = b.x + b.width / 2;
        }
      } catch (err) {}
    }
    // vertical extent = the highlighted staff band (covers ledger-line notes too)
    const band = document.querySelector("#score .ss-line-band");
    let y0 = null, y1 = null;
    if (band) {
      y0 = parseFloat(band.getAttribute("y"));
      y1 = y0 + parseFloat(band.getAttribute("height"));
    } else {
      try {
        const b = pick.wrapper.getBBox();
        const wctm = pick.wrapper.getCTM();
        const svgCtm = svg.getCTM();
        if (wctm && svgCtm) {
          const p0 = svg.createSVGPoint();
          p0.x = b.x; p0.y = b.y;
          const q0 = p0.matrixTransform(wctm).matrixTransform(svgCtm.inverse());
          const p1 = svg.createSVGPoint();
          p1.x = b.x; p1.y = b.y + b.height;
          const q1 = p1.matrixTransform(wctm).matrixTransform(svgCtm.inverse());
          y0 = q0.y; y1 = q1.y;
        } else {
          y0 = b.y; y1 = b.y + b.height;
        }
      } catch (err) {}
    }
    if (x === null && band) {
      // rests have no note element: fall back to the band's left edge
      x = parseFloat(band.getAttribute("x")) + 8;
    }
    if (x === null || y0 === null) return;
    const ns = "http://www.w3.org/2000/svg";
    let line = svg.querySelector(".ss-playhead");
    if (!line) {
      line = document.createElementNS(ns, "line");
      line.setAttribute("class", "ss-playhead");
      svg.appendChild(line);
    }
    line.setAttribute("x1", x);
    line.setAttribute("x2", x);
    line.setAttribute("y1", y0);
    line.setAttribute("y2", y1);
  }

  function updateHighlight(ms) {
    const e = findEventAt(ms);
    if (!e) return;
    if (e !== state.activeEvent) {
      if (state.activeEvent) {
        for (const arr of state.activeEvent.elements || []) {
          for (const node of arr) node.classList && node.classList.remove("ss-note-active");
        }
      }
      state.activeEvent = e;
      for (const arr of e.elements || []) {
        for (const node of arr) {
          if (!node.classList) continue;
          if (node.classList.contains("abcjs-rest")) continue;
          node.classList.add("ss-note-active");
        }
      }
    }
    // Band follows the sounding staff (system line + voice), so the "current line" is the
    // staff row being played. Events may include rests from other voices; prefer a real note.
    const pick = pickEventElement(e);
    if (pick) {
      const wrapper = pick.wrapper;
      const voice = pick.voice;
      const key = wrapper ? wrapper.getAttribute("class") + "|v" + voice : null;
      if (key && key !== state.activeLine) {
        state.activeLine = key;
        // clear old band
        document.querySelectorAll("#score .ss-line-band").forEach((n) => n.remove());
        document.querySelectorAll("#score .ss-line-active").forEach((n) => n.classList.remove("ss-line-active"));
        if (wrapper) {
          wrapper.classList.add("ss-line-active");
          try {
            // bbox = union of this voice's staff + notes/rests inside the system
            const staffG = voice !== null ? wrapper.querySelector("g.abcjs-staff.abcjs-v" + voice) : null;
            let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
            const add = (b) => {
              if (!b) return;
              x0 = Math.min(x0, b.x); y0 = Math.min(y0, b.y);
              x1 = Math.max(x1, b.x + b.width); y1 = Math.max(y1, b.y + b.height);
            };
            if (staffG) add(staffG.getBBox());
            if (voice !== null) {
              wrapper.querySelectorAll("g.abcjs-note.abcjs-v" + voice + ", g.abcjs-rest.abcjs-v" + voice).forEach((n) => {
                try { add(n.getBBox()); } catch (err) {}
              });
            }
            if (!isFinite(x0)) add(wrapper.getBBox());
            const svg = wrapper.ownerSVGElement;
            const svgW = svg.viewBox && svg.viewBox.baseVal && svg.viewBox.baseVal.width ? svg.viewBox.baseVal.width : svg.getBoundingClientRect().width;
            const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
            rect.setAttribute("class", "ss-line-band");
            rect.setAttribute("x", Math.max(0, x0 - 8));
            rect.setAttribute("y", y0 - 8);
            rect.setAttribute("width", Math.max(50, svgW - x0 + 4));
            rect.setAttribute("height", y1 - y0 + 16);
            wrapper.insertBefore(rect, wrapper.firstChild);
              // auto-scroll
            const scroller = document.querySelector(".score-wrap");
            if (scroller) {
              const wr = wrapper.getBoundingClientRect();
              const sr = scroller.getBoundingClientRect();
              if (wr.top < sr.top + 20 || wr.bottom > sr.bottom - 20) {
                scroller.scrollTop += wr.top - sr.top - 60;
              }
            }
          } catch (err) {}
        }
      }
    }
    // Playhead last: it reuses the band rect created above for its vertical extent.
    updatePlayhead(e);
  }

  // Find the system wrapper + voice index for the event. Prefer a note element over a rest.
  function pickEventElement(e) {
    let restFallback = null;
    for (const arr of e.elements || []) {
      for (const node of arr) {
        if (!node || !node.classList) continue;
        const isRest = node.classList.contains("abcjs-rest");
        const isNote = node.classList.contains("abcjs-note");
        if (!isRest && !isNote) continue;
        const m = /abcjs-v(\d+)/.exec(node.getAttribute("class") || "");
        const voice = m ? parseInt(m[1], 10) : null;
        const wrapper = node.closest ? node.closest("g.abcjs-staff-wrapper") : null;
        const cand = { node, wrapper, voice };
        if (isNote) return cand;
        if (!restFallback) restFallback = cand;
      }
    }
    return restFallback;
  }

  // ------------------------------------------------------------------ misc UI

  function initTransport() {
    $("playBtn").addEventListener("click", togglePlay);
    $("stopBtn").addEventListener("click", () => {
      stopPlayback();
      $("progress").value = 0;
      $("curTime").textContent = "0:00";
    });
    $("progress").addEventListener("input", () => {
      const pos = (parseInt($("progress").value, 10) / 1000) * state.totalSec;
      if (state.playing) {
        playFrom(pos);
      } else {
        state.offsetSec = pos;
        $("curTime").textContent = fmtTime(pos);
      }
    });
    $("volume").addEventListener("input", () => {
      if (state.masterGain) state.masterGain.gain.value = $("volume").value / 100;
    });
    $("downloadAbc").addEventListener("click", () => {
      if (!state.abc) return;
      const blob = new Blob([state.abc], { type: "text/plain;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = (state.title || "score").replace(/[\\/:*?"<>|]+/g, "_") + ".abc";
      document.body.appendChild(a);
      a.click();
      setTimeout(() => {
        URL.revokeObjectURL(a.href);
        a.remove();
      }, 500);
    });
    $("newBtn").addEventListener("click", () => {
      stopPlayback();
      $("resultPanel").classList.add("hidden");
      $("fileInput").value = "";
      $("fileName").textContent = "";
      $("uploadBtn").disabled = true;
      chosenFile = null;
      clearError();
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  }

  function initTranspose() {
    const val = $("transposeVal");
    const MIN = -12, MAX = 12;
    function apply(v, force) {
      v = Math.max(MIN, Math.min(MAX, Math.round(Number(v) || 0)));
      if (!force && v === state.transpose) {
        val.value = String(v);
        return;
      }
      val.value = String(v);
      state.transpose = v;
      document.querySelector(".semis").textContent = Math.abs(v) === 1 ? "semitone" : "semitones";
      rerenderKeepingPosition();
    }
    $("transposeDown").addEventListener("click", () => apply(state.transpose - 1));
    $("transposeUp").addEventListener("click", () => apply(state.transpose + 1));
    val.addEventListener("change", () => apply(val.value));
    val.addEventListener("keydown", (e) => {
      if (e.key === "Enter") val.blur();
    });
  }

  async function init() {
    // abcjs re-renders on resize; stale highlight node references must be dropped.
    window.addEventListener("resize", () => {
      state.activeEvent = null;
      state.activeLine = -1;
    });
    initTabs();
    initTranspose();
    initUpload();
    initYouTube();
    initTransport();
    checkHealth();
    try {
      const r = await fetch("/static/samples/index.json");
      const idx = await r.json();
      state.instruments = Object.keys(idx).map((k) => ({ id: k, name: idx[k] }));
    } catch (e) {
      state.instruments = [{ id: "acoustic_grand_piano", name: "Acoustic Grand Piano" }];
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
