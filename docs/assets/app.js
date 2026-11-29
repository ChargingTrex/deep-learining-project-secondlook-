/* SecondLook workstation: sends an X-ray to the SecondLook JSON API (Gradio, /analyse_json) and draws the answer.
   No build step, no dependencies. Research prototype. Not a medical device. */
'use strict';

const DEFAULT_SERVER = 'https://chargingtrex-secondlook.hf.space';
const SPACE_PAGE = 'https://huggingface.co/spaces/ChargingTREX/SecondLook';
const LOCAL_SERVER = 'http://127.0.0.1:7860';
const DEFAULTS = { look: 'pyramid', det_conf: 0.05, tile_conf: 0.5, unet_conf: 0.3, spot_unet: 0.15 };
const CLS_THR = 0.615;
const MIN_CONF = 0.2;
const MAX_SEND_BYTES = 10 * 1024 * 1024;
const MAX_SIDE = 4096;
const COLORS = { likely: '#F07167', unsure: '#D4AF5A', crop: '#8DB4E8', truth: '#7BC47F', hover: '#F1EBDD' };

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const store = {
  get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* storage unavailable */ } },
};
const fmt = (v, d = 2) => (v == null || Number.isNaN(v) ? '–' : Number(v).toFixed(d));
const pct = (v, d = 0) => (v == null ? '–' : (v * 100).toFixed(d) + '%');
const ms = v => (v == null ? '' : v >= 1000 ? (v / 1000).toFixed(1) + ' s' : Math.round(v) + ' ms');
const niceDate = d => { try { return new Date(d + 'T00:00:00').toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' }); } catch (e) { return d || 'an earlier run'; } };
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const state = {
  server: (new URLSearchParams(location.search).get('server') || store.get('secondlook.server') || DEFAULT_SERVER).replace(/\/+$/, ''),
  serverOk: null,
  study: null,          // {id, title, meta, source, truth:[], dataUrl, sample}
  img: null,            // HTMLImageElement / canvas
  natW: 0, natH: 0,
  gray: null,           // Uint8ClampedArray of the image's gray values (for the cursor read-out)
  result: null,         // JSON from the server (or saved)
  origin: null,         // 'saved' | 'live'
  heat: null,           // coloured heatmap canvas
  layers: { boxes: true, heat: true, crops: false, truth: false },
  minConf: MIN_CONF, clsThr: CLS_THR,
  server_opts: { ...DEFAULTS },
  view: { s: 1, x: 0, y: 0 },
  invert: false, contrast: 100, brightness: 0,
  hover: -1, reqId: 0, samples: [],
};

/* ============================================================ helpers */
function toast(msg, kind = '') {
  const t = document.createElement('div');
  t.className = 'toast ' + kind; t.textContent = msg;
  $('#toasts').appendChild(t);
  setTimeout(() => t.remove(), kind === 'err' ? 7000 : 4000);
}

function setServerStatus(stateName, label) {
  $('#server-dot').dataset.state = stateName;
  $('#server-label').textContent = label;
}

function serverName(url) {
  if (url === DEFAULT_SERVER) return 'Hugging Face Space';
  if (/^https?:\/\/(127\.0\.0\.1|localhost)/.test(url)) return 'This computer';
  try { return new URL(url).host; } catch (e) { return url; }
}

/* ============================================================ Gradio API */
class ApiError extends Error {}

async function checkServer() {
  setServerStatus('checking', 'Checking ' + serverName(state.server) + '…');
  try {
    const r = await fetch(state.server + '/gradio_api/info', { cache: 'no-store' });
    if (!r.ok) throw new ApiError('status ' + r.status);
    const info = await r.json();
    const eps = info.named_endpoints || {};
    if (!eps['/analyse_json']) {
      state.serverOk = false;
      setServerStatus('down', serverName(state.server) + ': no JSON API');
      return false;
    }
    state.serverOk = true;
    setServerStatus('ready', serverName(state.server) + ': ready');
    return true;
  } catch (e) {
    state.serverOk = false;
    setServerStatus('down', serverName(state.server) + ': not reachable');
    return false;
  }
}

function parseSSE(text) {
  // Gradio /call stream: blocks of "event: X\ndata: Y" separated by blank lines.
  let out = null;
  for (const block of text.split(/\r?\n\r?\n/)) {
    const ev = (block.match(/^event:\s*(.*)$/m) || [])[1];
    const data = (block.match(/^data:\s*(.*)$/m) || [])[1];
    if (ev === 'complete') out = { ok: true, data };
    else if (ev === 'error') out = { ok: false, data };
  }
  return out;
}

async function analyse(dataUrl, opts, onPhase) {
  const base = state.server;
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 240000);
  try {
    onPhase && onPhase('send');
    let post;
    try {
      post = await fetch(base + '/gradio_api/call/analyse_json', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ data: [dataUrl, JSON.stringify(opts)] }), signal: ctrl.signal,
      });
    } catch (e) {
      throw new ApiError('The model server could not be reached. It may be asleep: open the Hugging Face Space page to wake it, wait a minute and try again.');
    }
    if (!post.ok) {
      if (post.status === 404) throw new ApiError('This server has no JSON API (/analyse_json). Check the server address.');
      if (post.status === 503 || post.status === 502) throw new ApiError('The model server is starting up. Try again in a minute.');
      throw new ApiError('The model server answered with an error (' + post.status + ').');
    }
    const { event_id } = await post.json();
    onPhase && onPhase('wait');
    const res = await fetch(base + '/gradio_api/call/analyse_json/' + event_id, { signal: ctrl.signal });
    if (!res.ok) throw new ApiError('The model server answered with an error (' + res.status + ').');
    const parsed = parseSSE(await res.text());
    if (!parsed) throw new ApiError('The model server closed the connection without a result.');
    let payload = null;
    try { payload = JSON.parse(parsed.data); } catch (e) { payload = parsed.data; }
    if (!parsed.ok) {
      const msg = typeof payload === 'string' ? payload : (payload && (payload.message || payload.error)) || null;
      throw new ApiError(msg ? msg : 'The model server could not analyse this image.');
    }
    const result = Array.isArray(payload) ? payload[0] : payload;
    if (!result || !result.api) throw new ApiError('Unexpected answer from the model server.');
    return result;
  } catch (e) {
    if (e.name === 'AbortError') throw new ApiError('The analysis took longer than 4 minutes and was stopped.');
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

/* ============================================================ images */
function loadImage(src) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error('Could not open this image. Use a PNG or JPG file.'));
    im.src = src;
  });
}

function fileToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(new Error('Could not read the file.'));
    r.readAsDataURL(file);
  });
}

async function blobUrlToDataUrl(url) {
  const r = await fetch(url);
  const b = await r.blob();
  return fileToDataUrl(b);
}

// Send the original file when it is small enough (same result as the Gradio app); otherwise shrink it first.
function shrinkIfNeeded(img, dataUrl, bytes) {
  const w = img.naturalWidth, h = img.naturalHeight;
  if (bytes <= MAX_SEND_BYTES && Math.max(w, h) <= MAX_SIDE) return dataUrl;
  const s = Math.min(1, 3072 / Math.max(w, h));
  const c = document.createElement('canvas');
  c.width = Math.round(w * s); c.height = Math.round(h * s);
  c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.95);
}

function readGray(img) {
  const c = document.createElement('canvas');
  c.width = img.naturalWidth; c.height = img.naturalHeight;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(img, 0, 0);
  const d = g.getImageData(0, 0, c.width, c.height).data;
  const out = new Uint8ClampedArray(c.width * c.height);
  for (let i = 0, j = 0; j < out.length; i += 4, j++) out[j] = (d[i] * 299 + d[i + 1] * 587 + d[i + 2] * 114) / 1000;
  return out;
}

// Heatmap PNG (gray 0..255 = fracture probability) -> transparent where 0, blue -> gold -> coral as it rises.
async function colourHeat(dataUrl) {
  const im = await loadImage(dataUrl);
  const c = document.createElement('canvas');
  c.width = im.naturalWidth; c.height = im.naturalHeight;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(im, 0, 0);
  const id = g.getImageData(0, 0, c.width, c.height);
  const d = id.data;
  const stops = [[0.0, [78, 111, 156]], [0.5, [212, 175, 90]], [1.0, [240, 113, 103]]];
  for (let i = 0; i < d.length; i += 4) {
    const v = d[i] / 255;
    let col = stops[2][1];
    for (let k = 0; k < stops.length - 1; k++) {
      const [a, ca] = stops[k], [b, cb] = stops[k + 1];
      if (v <= b) { const t = (v - a) / (b - a); col = ca.map((x, n) => x + (cb[n] - x) * t); break; }
    }
    const alpha = Math.max(0, Math.min(1, (v - 0.08) / 0.55));
    d[i] = col[0]; d[i + 1] = col[1]; d[i + 2] = col[2]; d[i + 3] = Math.round(alpha * 0.45 * 255);
  }
  g.putImageData(id, 0, 0);
  return c;
}

/* ============================================================ viewer */
const viewer = $('#viewer'), stage = $('#stage'), baseC = $('#base'), overC = $('#overlay');

function applyView() {
  const { s, x, y } = state.view;
  stage.style.transform = `translate(${x}px, ${y}px) scale(${s})`;
  $('#hud-zoom').textContent = Math.round(s * 100) + '%';
  drawOverlay();
}

function fit() {
  if (!state.natW) return;
  const r = viewer.getBoundingClientRect();
  const s = Math.min(r.width / state.natW, r.height / state.natH) * 0.94;
  state.view = { s, x: (r.width - state.natW * s) / 2, y: (r.height - state.natH * s) / 2 };
  applyView();
}

function zoomAt(f, cx, cy) {
  const r = viewer.getBoundingClientRect();
  if (cx == null) { cx = r.width / 2; cy = r.height / 2; }
  const v = state.view;
  const s = Math.max(0.05, Math.min(20, v.s * f));
  v.x = cx - (cx - v.x) * (s / v.s); v.y = cy - (cy - v.y) * (s / v.s); v.s = s;
  applyView();
}

function applyFilter() {
  baseC.style.filter = `contrast(${state.contrast}%) brightness(${100 + state.brightness}%)` + (state.invert ? ' invert(1)' : '');
}

function drawBase() {
  baseC.width = overC.width = state.natW;
  baseC.height = overC.height = state.natH;
  baseC.getContext('2d').drawImage(state.img, 0, 0);
  applyFilter();
}

function shownBoxes() {
  const r = state.result;
  if (!r) return [];
  return r.boxes.map((b, i) => ({ ...b, i })).filter(b => b.conf >= state.minConf - 1e-9);
}

function drawOverlay() {
  const g = overC.getContext('2d');
  g.clearRect(0, 0, overC.width, overC.height);
  if (!state.natW) return;
  const s = state.view.s, lw = 2 / s;
  const r = state.result;
  const k = r ? state.natW / r.image.width : 1;   // the server may have shrunk a very large image
  if (r && state.layers.heat && state.heat) {
    g.imageSmoothingEnabled = true;
    g.drawImage(state.heat, 0, 0, state.natW, state.natH);
  }
  if (r && state.layers.crops) {
    g.save(); g.strokeStyle = COLORS.crop; g.globalAlpha = 0.7; g.lineWidth = 1.2 / s; g.setLineDash([6 / s, 4 / s]);
    for (const [x1, y1, x2, y2] of r.zoom_crops) g.strokeRect(x1 * k, y1 * k, (x2 - x1) * k, (y2 - y1) * k);
    g.restore();
  }
  if (state.layers.truth && state.study && state.study.truth) {
    g.save(); g.strokeStyle = COLORS.truth; g.lineWidth = lw;
    for (const [x1, y1, x2, y2] of state.study.truth) g.strokeRect(x1, y1, x2 - x1, y2 - y1);
    g.restore();
  }
  if (r && state.layers.boxes) {
    const fs = 12 / s;
    g.font = `600 ${fs}px Inter, system-ui, sans-serif`;
    g.textBaseline = 'bottom';
    for (const b of shownBoxes()) {
      const col = b.i === state.hover ? COLORS.hover : b.conf >= 0.5 ? COLORS.likely : COLORS.unsure;
      const x = b.x1 * k, y = b.y1 * k, w = (b.x2 - b.x1) * k, h = (b.y2 - b.y1) * k;
      g.strokeStyle = col; g.lineWidth = (b.i === state.hover ? 3 : 2) / s;
      g.strokeRect(x, y, w, h);
      const label = b.conf.toFixed(2);
      const tw = g.measureText(label).width + 8 / s, th = fs + 4 / s;
      const ly = y - th < 0 ? y + h + th : y;
      g.fillStyle = 'rgba(6,11,19,0.85)'; g.fillRect(x, ly - th, tw, th);
      g.fillStyle = col; g.fillText(label, x + 4 / s, ly - 2 / s);
    }
  }
}

function setupViewer() {
  let drag = null;
  viewer.addEventListener('pointerdown', e => {
    if (!state.natW) return;
    drag = { x: e.clientX, y: e.clientY, vx: state.view.x, vy: state.view.y };
    viewer.setPointerCapture(e.pointerId); viewer.classList.add('dragging');
  });
  viewer.addEventListener('pointermove', e => {
    const r = viewer.getBoundingClientRect();
    if (drag) {
      state.view.x = drag.vx + e.clientX - drag.x; state.view.y = drag.vy + e.clientY - drag.y;
      stage.style.transform = `translate(${state.view.x}px, ${state.view.y}px) scale(${state.view.s})`;
    }
    if (!state.natW) return;
    const ix = Math.floor((e.clientX - r.left - state.view.x) / state.view.s);
    const iy = Math.floor((e.clientY - r.top - state.view.y) / state.view.s);
    if (ix >= 0 && iy >= 0 && ix < state.natW && iy < state.natH) {
      $('#hud-xy').textContent = `x ${ix}, y ${iy}`;
      $('#hud-gray').textContent = 'gray ' + (state.gray ? state.gray[iy * state.natW + ix] : '–');
    }
  });
  const end = e => { if (drag) { drag = null; viewer.classList.remove('dragging'); } };
  viewer.addEventListener('pointerup', end);
  viewer.addEventListener('pointercancel', end);
  viewer.addEventListener('wheel', e => {
    if (!state.natW) return;
    e.preventDefault();
    const r = viewer.getBoundingClientRect();
    zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top);
  }, { passive: false });
  viewer.addEventListener('dblclick', fit);
  $('#btn-zoom-in').onclick = () => zoomAt(1.25);
  $('#btn-zoom-out').onclick = () => zoomAt(0.8);
  $('#btn-fit').onclick = fit;
  $('#btn-invert').onclick = () => {
    state.invert = !state.invert; $('#btn-invert').setAttribute('aria-pressed', state.invert); applyFilter();
  };
  const wl = () => {
    state.contrast = +$('#in-contrast').value; state.brightness = +$('#in-brightness').value;
    $('#out-contrast').textContent = state.contrast + '%';
    $('#out-brightness').textContent = (state.brightness > 0 ? '+' : '') + state.brightness + '%';
    applyFilter();
  };
  $('#in-contrast').oninput = wl; $('#in-brightness').oninput = wl;
  $('#btn-wl-reset').onclick = () => { $('#in-contrast').value = 100; $('#in-brightness').value = 0; wl(); };
  for (const b of $$('[data-layer]')) {
    b.onclick = () => {
      const k = b.dataset.layer; state.layers[k] = !state.layers[k];
      b.setAttribute('aria-pressed', state.layers[k]); drawOverlay();
    };
  }
  new ResizeObserver(() => { if (state.natW) fit(); }).observe(viewer);
}

/* ============================================================ studies */
async function openStudy(study, img) {
  state.study = study; state.img = img;
  state.natW = img.naturalWidth; state.natH = img.naturalHeight;
  state.result = null; state.heat = null; state.hover = -1;
  try { state.gray = readGray(img); } catch (e) { state.gray = null; }
  $('#empty').hidden = true;
  $('#hud-study').textContent = study.title;
  $('#hud-meta').textContent = `${state.natW} × ${state.natH} px · ${study.meta}`;
  const hasTruth = !!(study.truth && study.truth.length);
  const tb = $('[data-layer="truth"]');
  tb.disabled = !hasTruth;
  if (!hasTruth) { state.layers.truth = false; tb.setAttribute('aria-pressed', 'false'); }
  drawBase(); fit(); renderResult();
  for (const li of $$('.sample')) li.setAttribute('aria-current', li.dataset.id === study.id ? 'true' : 'false');
}

async function showResult(result, origin) {
  state.result = result; state.origin = origin;
  state.heat = result.unet && result.unet.heatmap ? await colourHeat(result.unet.heatmap) : null;
  renderResult(); drawOverlay();
}

function verdictOf() {
  const r = state.result;
  const shown = shownBoxes();
  const top = shown.length ? Math.max(...shown.map(b => b.conf)) : 0;
  const prob = r.classifier.probability;
  if (shown.length && top >= 0.5) {
    return { text: shown.length < 2 ? 'Fracture likely' : `${shown.length} possible fractures, at least one likely`, cls: 'v-likely' };
  }
  if (shown.length || prob >= state.clsThr) return { text: 'Possible subtle fracture: needs review', cls: 'v-review' };
  return { text: 'No fracture found', cls: 'v-none' };
}

function renderResult() {
  const r = state.result;
  $('#result-error').hidden = true;
  $('#btn-live').hidden = !(state.study && state.study.sample && state.origin === 'saved');
  if (!r) {
    $('#result-body').hidden = true; $('#result-empty').hidden = false;
    $('#result-empty').textContent = state.study ? 'Not analysed yet.' : 'No result yet.';
    $('#hud-verdict').hidden = true; $('#hud-counts').textContent = '';
    $('#result-origin').hidden = true;
    for (const id of ['t-router', 't-cls', 't-unet', 't-det']) $('#' + id).textContent = '–';
    for (const id of ['ms-router', 'ms-cls', 'ms-unet', 'ms-det', 'trace-total', 'trace-device']) $('#' + id).textContent = '';
    return;
  }
  $('#result-empty').hidden = true; $('#result-body').hidden = false;
  const tag = $('#result-origin');
  tag.hidden = false;
  tag.className = 'tag' + (state.origin === 'live' ? ' live' : '');
  tag.textContent = state.origin === 'live' ? 'Live result' : 'Saved result';

  const v = verdictOf();
  const shown = shownBoxes();
  const hidden = r.boxes.length - shown.length;
  const prob = r.classifier.probability;
  $('#verdict').textContent = v.text; $('#verdict').className = 'verdict ' + v.cls;
  $('#verdict-sub').textContent = (state.origin === 'saved'
    ? `Computed with the same models on ${niceDate(state.study.savedAt)}. `
    : '') + 'A second reader for the doctor, who makes the decision.';
  $('#hud-verdict').hidden = false;
  $('#hud-verdict-text').textContent = v.text; $('#hud-verdict-text').className = 'hud-verdict ' + v.cls;
  $('#hud-verdict-sub').textContent = `score ${fmt(prob, 3)} · threshold ${fmt(state.clsThr, 3)}`;

  $('#prob-num').textContent = fmt(prob, 3);
  $('#prob-fill').style.width = (prob * 100).toFixed(1) + '%';
  $('#prob-fill').classList.toggle('over', prob >= state.clsThr);
  $('#prob-mark').style.left = `calc(${(state.clsThr * 100).toFixed(1)}% - 1px)`;
  $('#prob-thr-label').textContent = 'review threshold ' + fmt(state.clsThr, 3);

  $('#fact-region').textContent = `${r.region.label} (${pct(r.region.confidence, 1)})`;
  $('#fact-shown').textContent = `${shown.length}` + (hidden ? ` (${hidden} weaker hidden)` : '');
  const sp = r.unet && r.unet.available ? r.unet.spots.length : 0;
  $('#fact-spots').textContent = r.unet && r.unet.available ? `${sp} · peak ${fmt(r.unet.peak, 2)}` : 'not available';
  $('#hud-counts').textContent = `Boxes ${shown.length} · U-Net area ${r.unet && r.unet.available ? pct(r.unet.area, 2) : '–'}`;

  const tb = $('#box-table tbody');
  tb.innerHTML = '';
  if (!r.boxes.length) {
    tb.innerHTML = '<tr><td colspan="3" class="muted">No boxes found.</td></tr>';
  }
  r.boxes.forEach((b, i) => {
    const tr = document.createElement('tr');
    const on = b.conf >= state.minConf - 1e-9;
    if (!on) tr.className = 'faded';
    const col = b.conf >= 0.5 ? COLORS.likely : COLORS.unsure;
    tr.innerHTML = `<td>${i + 1}</td><td><span class="c" style="background:${on ? col : 'transparent'};border:1px solid ${col}"></span>${b.conf.toFixed(2)}${on ? '' : ' · hidden'}</td><td>${esc(b.source)}</td>`;
    tr.onmouseenter = () => { state.hover = i; drawOverlay(); };
    tr.onmouseleave = () => { state.hover = -1; drawOverlay(); };
    tb.appendChild(tr);
  });

  const t = r.timings_ms || {};
  $('#t-router').textContent = `${r.region.label}, ${pct(r.region.confidence, 1)}`;
  $('#t-cls').textContent = `score ${fmt(prob, 3)} ${prob >= state.clsThr ? '≥' : '<'} ${fmt(state.clsThr, 3)}`;
  $('#t-unet').textContent = r.unet && r.unet.available ? `${sp} hot spot${sp === 1 ? '' : 's'}, ${pct(r.unet.area, 2)} of pixels ≥ ${fmt(r.thresholds.unet_conf, 2)}` : 'not used';
  $('#t-det').textContent = `${r.boxes.length} box${r.boxes.length === 1 ? '' : 'es'} ≥ ${fmt(r.thresholds.det_conf, 2)}, second look "${r.second_look}", ${r.detector_runs} detector runs`;
  $('#ms-router').textContent = ms(t.router); $('#ms-cls').textContent = ms(t.classifier);
  $('#ms-unet').textContent = ms(t.unet); $('#ms-det').textContent = ms(t.detector);
  $('#trace-total').textContent = t.total ? 'total ' + ms(t.total) : '';
  $('#trace-device').textContent = `Server time, on ${r.device === 'cuda' ? 'a GPU' : 'the CPU'}${state.origin === 'saved' ? ' (saved run)' : ''}.`;
}

async function runLive(reason) {
  const study = state.study;
  if (!study) return;
  const id = ++state.reqId;
  $('#busy').hidden = false;
  $('#busy-text').textContent = 'Analysing on the model server…';
  $('#busy-sub').textContent = 'Usually a few seconds. If the server was asleep, the first X-ray can take a minute.';
  setServerStatus('busy', serverName(state.server) + ': analysing');
  $('#btn-rerun').disabled = true;
  try {
    if (!study.dataUrl) study.dataUrl = await blobUrlToDataUrl(study.src);
    const result = await analyse(study.dataUrl, state.server_opts, phase => {
      if (phase === 'wait' && id === state.reqId) $('#busy-text').textContent = 'Running the four models…';
    });
    if (id !== state.reqId || state.study !== study) return;
    state.serverOk = true;
    setServerStatus('ready', serverName(state.server) + ': ready');
    await showResult(result, 'live');
    toast(reason === 'rerun' ? 'Re-analysed with the new server settings.' : 'Analysis finished.');
  } catch (e) {
    if (id !== state.reqId) return;
    setServerStatus('down', serverName(state.server) + ': error');
    $('#result-error').hidden = false;
    $('#result-error').innerHTML = esc(e.message || String(e)) +
      (state.server === DEFAULT_SERVER ? ` <a href="${SPACE_PAGE}" target="_blank" rel="noopener">Open the Space</a>` : '');
    toast(e.message || 'Analysis failed.', 'err');
    checkServer();
  } finally {
    if (id === state.reqId) { $('#busy').hidden = true; updateRerunButton(); }
  }
}

/* ============================================================ samples and uploads */
async function loadSamples() {
  const list = $('#sample-list');
  try {
    const r = await fetch('data/samples.json');
    const data = await r.json();
    state.samples = data.samples;
  } catch (e) {
    list.innerHTML = '<li class="muted small">Sample list could not be loaded.</li>';
    return;
  }
  list.innerHTML = '';
  for (const s of state.samples) {
    const nTruth = s.doctor_boxes.length;
    const li = document.createElement('li');
    const fx = s.label === 1;
    li.innerHTML = `<button class="sample" data-id="${esc(s.id)}" aria-current="false">
        <img src="${esc(s.file)}" alt="" loading="lazy" width="52" height="52">
        <span><span class="sample-id">${esc(s.id)}</span>
        <span class="sample-note">${esc(s.note)}</span>
        <span class="sample-badges"><span class="badge ${fx ? 'fx' : 'ok'}">${fx ? (nTruth ? `Doctors: ${nTruth} fracture${nTruth > 1 ? 's' : ''}` : 'Doctors: fracture') : 'Doctors: normal'}</span>
        <span class="badge">${s.split === 'external' ? 'unseen hospital' : 'test set'}</span></span></span></button>`;
    li.firstElementChild.onclick = () => openSample(s);
    list.appendChild(li);
  }
  const want = new URLSearchParams(location.search).get('sample');
  openSample(state.samples.find(s => s.id === want) || state.samples[0]);
}

async function openSample(s) {
  state.reqId++;
  $('#busy').hidden = true;
  const img = await loadImage(s.file);
  const study = {
    id: s.id, title: s.id, sample: true, src: s.file, truth: s.doctor_boxes, savedAt: s.saved_at,
    meta: `FracAtlas · ${s.split === 'external' ? 'unseen hospital' : 'test set'} · ${s.label ? 'fracture' : 'normal'}`,
  };
  await openStudy(study, img);
  if (s.saved_result) await showResult(s.saved_result, 'saved');
  updateRerunButton();
  if (s.doctor_boxes.length && !state.layers.truth) {
    // show the doctors' boxes once per session so the comparison is visible
    if (!state.truthShown) { state.truthShown = true; state.layers.truth = true; $('[data-layer="truth"]').setAttribute('aria-pressed', 'true'); drawOverlay(); }
  }
}

async function openFile(file) {
  if (!file) return;
  if (!/^image\/(png|jpeg)$/.test(file.type)) { toast('Please choose a PNG or JPG image.', 'err'); return; }
  try {
    const dataUrl = await fileToDataUrl(file);
    const img = await loadImage(dataUrl);
    const send = shrinkIfNeeded(img, dataUrl, file.size);
    const study = { id: 'upload:' + file.name, title: file.name, sample: false, dataUrl: send, truth: [], meta: 'your upload' };
    await openStudy(study, img);
    await runLive('upload');
  } catch (e) {
    toast(e.message || 'Could not open the file.', 'err');
  }
}

function setupUpload() {
  const drop = $('#drop');
  $('#file-input').onchange = e => { openFile(e.target.files[0]); e.target.value = ''; };
  ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', e => openFile(e.dataTransfer.files[0]));
  viewer.addEventListener('dragover', e => e.preventDefault());
  viewer.addEventListener('drop', e => { e.preventDefault(); openFile(e.dataTransfer.files[0]); });
  $('#btn-live').onclick = () => runLive('sample');
}

/* ============================================================ settings */
function sameAsDefaults() {
  return Object.keys(DEFAULTS).every(k => String(state.server_opts[k]) === String(DEFAULTS[k]));
}
function resultOpts() {
  const r = state.result;
  if (!r) return null;
  return { look: r.thresholds.look, det_conf: r.thresholds.det_conf, tile_conf: r.thresholds.tile_conf, unet_conf: r.thresholds.unet_conf, spot_unet: r.thresholds.spot_unet };
}
function updateRerunButton() {
  const ro = resultOpts();
  const changed = !ro || Object.keys(DEFAULTS).some(k => String(ro[k]) !== String(state.server_opts[k]));
  $('#btn-rerun').disabled = !state.study || !changed;
}

function setupSettings() {
  const minc = $('#in-minconf'), clst = $('#in-clsthr');
  minc.oninput = () => { state.minConf = +minc.value; $('#out-minconf').textContent = fmt(state.minConf, 2); renderResult(); drawOverlay(); };
  clst.oninput = () => { state.clsThr = +clst.value; $('#out-clsthr').textContent = fmt(state.clsThr, 3); renderResult(); };
  const map = [['in-det', 'out-det', 'det_conf'], ['in-tile', 'out-tile', 'tile_conf'], ['in-unet', 'out-unet', 'unet_conf'], ['in-spot', 'out-spot', 'spot_unet']];
  for (const [i, o, k] of map) {
    $('#' + i).oninput = e => { state.server_opts[k] = +e.target.value; $('#' + o).textContent = fmt(+e.target.value, 2); updateRerunButton(); };
  }
  $('#in-look').onchange = e => { state.server_opts.look = e.target.value; updateRerunButton(); };
  $('#btn-rerun').onclick = () => runLive('rerun');
  $('#btn-reset').onclick = () => {
    state.server_opts = { ...DEFAULTS };
    $('#in-look').value = DEFAULTS.look;
    for (const [i, o, k] of map) { $('#' + i).value = DEFAULTS[k]; $('#' + o).textContent = fmt(DEFAULTS[k], 2); }
    minc.value = MIN_CONF; minc.oninput(); clst.value = CLS_THR; clst.oninput();
    updateRerunButton();
  };
  $('#btn-report').onclick = downloadReport;
}

function downloadReport() {
  const r = state.result;
  if (!r) return;
  const v = verdictOf();
  const report = {
    app: 'SecondLook web workstation', generated_at: new Date().toISOString(),
    disclaimer: 'Research prototype. Not a medical device. Not for diagnosis.',
    study: { id: state.study.id, source: state.study.meta }, server: state.server, result_origin: state.origin,
    display_settings: { min_conf: state.minConf, cls_thr: state.clsThr },
    verdict: v.text, boxes_shown: shownBoxes().map(({ i, ...b }) => b),
    doctors_boxes: state.study.truth || [],
    result: { ...r, unet: r.unet ? { ...r.unet, heatmap: r.unet.heatmap ? '(PNG omitted)' : undefined } : r.unet },
  };
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `secondlook_${state.study.id.replace(/[^a-z0-9._-]+/gi, '_')}.json`;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

/* ============================================================ server dialog */
function setupServerDialog() {
  const dlg = $('#server-dialog'), input = $('#in-server');
  $('#server-pill').onclick = () => { input.value = state.server; $('#server-test-result').textContent = ''; dlg.showModal(); };
  $('#btn-use-space').onclick = () => { input.value = DEFAULT_SERVER; };
  $('#btn-use-local').onclick = () => { input.value = LOCAL_SERVER; };
  $('#btn-test-server').onclick = async () => {
    const prev = state.server;
    state.server = input.value.trim().replace(/\/+$/, '');
    $('#server-test-result').textContent = 'Testing…';
    const ok = await checkServer();
    $('#server-test-result').textContent = ok ? 'The server answered and has the JSON API.' : 'No answer with the JSON API at this address.';
    state.server = prev; checkServer();
  };
  dlg.addEventListener('close', () => {
    if (dlg.returnValue !== 'save') return;
    const v = input.value.trim().replace(/\/+$/, '');
    if (!/^https?:\/\//.test(v)) { toast('The address must start with http:// or https://', 'err'); return; }
    state.server = v; store.set('secondlook.server', v); checkServer();
  });
}

/* ============================================================ tabs */
function setupTabs() {
  for (const b of $$('[role="tab"]')) {
    b.onclick = () => showView(b.dataset.view);
  }
  const want = (location.hash || '').replace('#', '');
  if (['training', 'dataset'].includes(want)) showView(want);
}
function showView(name) {
  for (const b of $$('[role="tab"]')) {
    const on = b.dataset.view === name;
    b.setAttribute('aria-selected', on);
    $('#view-' + b.dataset.view).hidden = !on;
  }
  history.replaceState(null, '', name === 'workstation' ? location.pathname + location.search : '#' + name);
  if (name === 'workstation' && state.natW) fit();
  if (name === 'training') renderTraining();
  if (name === 'dataset') renderDataset();
}

/* ============================================================ training charts */
let training = null;
async function renderTraining() {
  if (!training) {
    try { training = await (await fetch('data/training.json')).json(); } catch (e) { return; }
  }
  lineChart($('#chart-loss'), training.round, [
    { name: 'box, training', v: training.train_box, c: '#8DB4E8' },
    { name: 'box, validation', v: training.val_box, c: '#8DB4E8', dash: true },
    { name: 'class, training', v: training.train_cls, c: '#D4AF5A' },
    { name: 'class, validation', v: training.val_cls, c: '#D4AF5A', dash: true },
    { name: 'DFL, training', v: training.train_dfl, c: '#97A3B6' },
    { name: 'DFL, validation', v: training.val_dfl, c: '#97A3B6', dash: true },
  ], 'loss');
  lineChart($('#chart-metrics'), training.round, [
    { name: 'precision', v: training.precision, c: '#8DB4E8' },
    { name: 'recall', v: training.recall, c: '#7BC47F' },
    { name: 'mAP50', v: training.map50, c: '#D4AF5A' },
    { name: 'mAP50-95', v: training.map5095, c: '#F07167' },
  ], 'score');
}

function lineChart(el, xs, series, yName) {
  const W = Math.max(280, el.clientWidth), H = el.clientHeight || 300;
  const pad = { l: 46, r: 14, t: 10, b: 34 };
  const all = series.flatMap(s => s.v);
  const raw = (Math.max(...all) - Math.min(...all)) / 5 || 0.1;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(f => f * mag).find(v => v >= raw);
  const lo = Math.max(0, Math.floor(Math.min(...all) / step) * step), hi = Math.ceil(Math.max(...all) / step) * step;
  const dec = Math.max(0, -Math.floor(Math.log10(step) + 1e-9) + (step / mag === 2.5 ? 1 : 0));
  const X = i => pad.l + (W - pad.l - pad.r) * (i / (xs.length - 1));
  const Y = v => pad.t + (H - pad.t - pad.b) * (1 - (v - lo) / (hi - lo));
  let svg = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true">`;
  for (let v = lo; v <= hi + step / 2; v += step) {
    const y = Y(v);
    svg += `<line x1="${pad.l}" x2="${W - pad.r}" y1="${y}" y2="${y}" stroke="#213149"/>`;
    svg += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" fill="#97A3B6" font-size="11">${v.toFixed(dec)}</text>`;
  }
  xs.forEach((x, i) => {
    if (i % 5 === 0 || i === xs.length - 1) svg += `<text x="${X(i)}" y="${H - pad.b + 18}" text-anchor="middle" fill="#97A3B6" font-size="11">${x}</text>`;
  });
  svg += `<text x="${(pad.l + W - pad.r) / 2}" y="${H - 2}" text-anchor="middle" fill="#97A3B6" font-size="11">training round</text>`;
  for (const s of series) {
    const d = s.v.map((v, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join('');
    svg += `<path d="${d}" fill="none" stroke="${s.c}" stroke-width="1.8" ${s.dash ? 'stroke-dasharray="5 4"' : ''}/>`;
  }
  svg += `<line class="cursor" x1="0" x2="0" y1="${pad.t}" y2="${H - pad.b}" stroke="#F1EBDD" stroke-opacity="0.5" visibility="hidden"/>`;
  svg += `<rect x="${pad.l}" y="${pad.t}" width="${W - pad.l - pad.r}" height="${H - pad.t - pad.b}" fill="transparent"/></svg>`;
  const legend = '<div class="legend">' + series.map(s => `<span><i class="${s.dash ? 'dash' : ''}" style="border-color:${s.c}"></i>${esc(s.name)}</span>`).join('') + '</div>';
  el.innerHTML = svg + '<div class="chart-tip" hidden></div>';
  const lg = el.nextElementSibling;
  if (!lg || !lg.classList.contains('legend')) el.insertAdjacentHTML('afterend', legend);
  const svgEl = el.querySelector('svg'), cur = el.querySelector('.cursor'), tip = el.querySelector('.chart-tip');
  svgEl.addEventListener('pointermove', e => {
    const r = svgEl.getBoundingClientRect();
    const fx = (e.clientX - r.left) / r.width * W;
    const i = Math.round((fx - pad.l) / (W - pad.l - pad.r) * (xs.length - 1));
    if (i < 0 || i >= xs.length) return;
    cur.setAttribute('x1', X(i)); cur.setAttribute('x2', X(i)); cur.setAttribute('visibility', 'visible');
    tip.hidden = false;
    tip.innerHTML = `<b>Round ${xs[i]}</b><br>` + series.map(s => `<span style="color:${s.c}">${esc(s.name)}</span> ${s.v[i].toFixed(3)}`).join('<br>');
    const px = X(i) / W * r.width;
    tip.style.left = (px > r.width / 2 ? px - tip.offsetWidth - 10 : px + 10) + 'px';
  });
  svgEl.addEventListener('pointerleave', () => { cur.setAttribute('visibility', 'hidden'); tip.hidden = true; });
}

/* ============================================================ dataset */
let manifest = null, mfRows = null, mfPage = 0;
const MF_PAGE = 50;
async function renderDataset() {
  if (manifest) return;
  try { manifest = await (await fetch('data/manifest.json')).json(); } catch (e) {
    $('#mf-table tbody').innerHTML = '<tr><td colspan="6" class="muted">Could not load manifest.json.</td></tr>';
    return;
  }
  const m = manifest, n = m.path.length;
  const count = (col, names) => names.map((name, k) => [name, m[col].filter(v => v === k).length]);
  const labels = { bonefract: 'BoneFract', mura: 'MURA', fracatlas: 'FracAtlas', hbfmid: 'HBFMID', kaggle_det: 'Kaggle boxes' };
  const card = (title, rows, gold) => `<section class="panel"><h2 class="h3">${title}</h2><div class="bar-list">` +
    rows.sort((a, b) => b[1] - a[1]).map(([k, v]) => `<div class="bar-row"><div class="bar-k"><span>${esc(k)}</span><span>${v.toLocaleString('en-IN')} · ${(v / n * 100).toFixed(1)}%</span></div><div class="bar-track"><div class="bar-fill ${gold ? 'gold' : ''}" style="width:${(v / n * 100).toFixed(1)}%"></div></div></div>`).join('') + '</div></section>';
  const lab = [['abnormal (1)', m.label.filter(v => v === 1).length], ['normal (0)', m.label.filter(v => v === 0).length]];
  $('#dataset-cards').innerHTML =
    card('Sources', count('source', m.codes.source).map(([k, v]) => [labels[k] || k, v])) +
    card('Body regions', count('region', m.codes.region).map(([k, v]) => [k === 'unknown' ? 'unknown (HBFMID)' : k, v])) +
    card('Labels', lab, true) +
    card('Splits', count('split', m.codes.split).map(([k, v]) => [k === 'external' ? 'unseen hospital' : k === 'val' ? 'validation' : k, v]), true);
  for (const [col, sel] of [['source', '#mf-source'], ['region', '#mf-region'], ['split', '#mf-split']]) {
    $(sel).insertAdjacentHTML('beforeend', m.codes[col].map((v, k) => `<option value="${k}">${esc(v)}</option>`).join(''));
  }
  const refilter = () => { mfPage = 0; filterManifest(); };
  $('#mf-search').oninput = refilter;
  for (const s of ['#mf-source', '#mf-region', '#mf-split', '#mf-label']) $(s).onchange = refilter;
  $('#mf-prev').onclick = () => { if (mfPage > 0) { mfPage--; drawManifest(); } };
  $('#mf-next').onclick = () => { if ((mfPage + 1) * MF_PAGE < mfRows.length) { mfPage++; drawManifest(); } };
  filterManifest();
}
function filterManifest() {
  const m = manifest, q = $('#mf-search').value.trim().toLowerCase();
  const f = { source: $('#mf-source').value, region: $('#mf-region').value, split: $('#mf-split').value, label: $('#mf-label').value };
  mfRows = [];
  for (let i = 0; i < m.path.length; i++) {
    if (f.source !== '' && m.source[i] !== +f.source) continue;
    if (f.region !== '' && m.region[i] !== +f.region) continue;
    if (f.split !== '' && m.split[i] !== +f.split) continue;
    if (f.label !== '' && m.label[i] !== +f.label) continue;
    if (q && !m.path[i].toLowerCase().includes(q)) continue;
    mfRows.push(i);
  }
  drawManifest();
}
function drawManifest() {
  const m = manifest, rows = mfRows.slice(mfPage * MF_PAGE, (mfPage + 1) * MF_PAGE);
  $('#mf-table tbody').innerHTML = rows.length ? rows.map(i => `<tr><td title="${esc(m.path[i])}">${esc(m.path[i])}</td><td>${esc(m.codes.source[m.source[i]])}</td><td>${esc(m.codes.region[m.region[i]])}</td><td>${m.label[i]}</td><td>${esc(m.codes.split[m.split[i]])}</td><td>${m.doctor_boxes[i] ? 'yes' : ''}</td></tr>`).join('')
    : '<tr><td colspan="6" class="muted">No rows match.</td></tr>';
  const pages = Math.max(1, Math.ceil(mfRows.length / MF_PAGE));
  $('#mf-page').textContent = `${mfRows.length.toLocaleString('en-IN')} rows · page ${mfPage + 1} of ${pages}`;
}

/* ============================================================ start */
setupViewer(); setupUpload(); setupSettings(); setupServerDialog(); setupTabs();
let resizeT;
window.addEventListener('resize', () => {
  clearTimeout(resizeT);
  resizeT = setTimeout(() => { if (!$('#view-training').hidden) renderTraining(); }, 200);
});
checkServer();
loadSamples();
