import {
  CONDITION_COLOR, DAMAGE_COLOR, DAMAGE_LABEL, DECISION_LABEL, INPUT_SIZE, PROTO_STRIDE, VIEWS,
  inspectPrepared, prepareFromPixels, summarize, viewLabel,
} from './pipeline.js';

const ort = window.ort;
const $ = (id) => document.getElementById(id);
const DISPLAY_SIZE = 1280;

// ---------------------------------------------------------------------------
// Offline support
// ---------------------------------------------------------------------------
if ('serviceWorker' in navigator) {
  navigator.serviceWorker.register('sw.js').catch(() => {});
}

// ---------------------------------------------------------------------------
// Model loading
// ---------------------------------------------------------------------------
let models = null;

function setStatus(text, state, progress) {
  $('statusText').textContent = text;
  $('dot').className = 'dot' + (state ? ' ' + state : '');
  if (progress == null) $('barWrap').classList.add('hidden');
  else {
    $('barWrap').classList.remove('hidden');
    $('bar').style.width = Math.round(progress * 100) + '%';
  }
}

const MODEL_CACHE = 'cdi-models-v1';

/** Models are kept in the Cache API so later visits (and offline use) skip the download. */
async function fetchWithProgress(url, onProgress) {
  let cache = null;
  try {
    cache = await caches.open(MODEL_CACHE);
    const hit = await cache.match(url);
    if (hit) {
      const buf = new Uint8Array(await hit.arrayBuffer());
      onProgress(buf.length);
      return buf;
    }
  } catch {
    cache = null;
  }
  const bytes = await download(url, onProgress);
  if (cache) cache.put(url, new Response(bytes, { headers: { 'Content-Type': 'application/octet-stream' } })).catch(() => {});
  return bytes;
}

async function download(url, onProgress) {
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  if (!res.body) {
    const buf = new Uint8Array(await res.arrayBuffer());
    onProgress(buf.length);
    return buf;
  }
  // Content-Length can be the compressed size (GitHub Pages gzips), so collect chunks instead of pre-sizing.
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress(got);
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) {
    out.set(c, o);
    o += c.length;
  }
  return out;
}

async function loadModels() {
  ort.env.wasm.wasmPaths = new URL('ort/', location.href).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  const files = [['damage', 'models/damage.onnx', 47383119], ['parts', 'models/parts.onnx', 41824621]];
  const totalBytes = files.reduce((s, f) => s + f[2], 0);
  const MB = 1e6;
  let doneBytes = 0;
  const loaded = {};
  for (const [key, url, size] of files) {
    const bytes = await fetchWithProgress(url, (got) => {
      const p = Math.min(1, (doneBytes + Math.min(got, size)) / totalBytes);
      setStatus(`Downloading AI models… ${Math.round((p * totalBytes) / MB)} / ${Math.round(totalBytes / MB)} MB`, '', p);
    });
    doneBytes += size;
    setStatus(`Preparing ${key} model…`, '', doneBytes / totalBytes);
    loaded[key] = await ort.InferenceSession.create(bytes, opts);
  }
  return loaded;
}

loadModels()
  .then((m) => {
    models = m;
    setStatus('AI models ready · works offline from now on', 'ready');
    updateAnalyzeBtn();
  })
  .catch((e) => {
    console.error(e);
    setStatus('Could not load AI models: ' + (e.message || e) + ' · check internet and reload', 'err');
  });

// ---------------------------------------------------------------------------
// Photos
// ---------------------------------------------------------------------------
/** slots: fixed views + close-ups. Each { view, file, url } */
const slots = VIEWS.map((v) => ({ view: v.key, label: v.label, file: null, url: null }));
let closeups = [];
let pickTarget = null;

function renderTiles() {
  const tiles = $('tiles');
  tiles.innerHTML = '';
  const all = [...slots, ...closeups];
  for (const s of all) tiles.appendChild(tile(s));
  const add = document.createElement('div');
  add.className = 'tile';
  add.innerHTML = '<div class="plus">+</div><div>Add close-up</div>';
  add.onclick = () => pick({ view: `closeup_${closeups.length + 1}`, label: `Close-up ${closeups.length + 1}`, file: null, url: null, isNew: true });
  tiles.appendChild(add);
  updateAnalyzeBtn();
}

function tile(s) {
  const el = document.createElement('div');
  el.className = 'tile' + (s.file ? ' has' : '');
  if (s.file) {
    el.innerHTML = `<img alt=""><span class="tag"></span><button class="x" aria-label="Remove">×</button>`;
    el.querySelector('img').src = s.url;
    el.querySelector('.tag').textContent = s.label;
    el.querySelector('.x').onclick = (ev) => {
      ev.stopPropagation();
      URL.revokeObjectURL(s.url);
      if (closeups.includes(s)) closeups = closeups.filter((c) => c !== s);
      else { s.file = null; s.url = null; }
      renderTiles();
    };
  } else {
    el.innerHTML = `<div class="plus">📷</div><div></div>`;
    el.lastChild.textContent = s.label;
  }
  el.onclick = () => pick(s);
  return el;
}

function pick(slot) {
  pickTarget = slot;
  $('fileInput').value = '';
  $('fileInput').click();
}

$('fileInput').addEventListener('change', () => {
  const f = $('fileInput').files?.[0];
  if (!f || !pickTarget) return;
  const s = pickTarget;
  if (s.url) URL.revokeObjectURL(s.url);
  s.file = f;
  s.url = URL.createObjectURL(f);
  if (s.isNew) {
    delete s.isNew;
    closeups.push(s);
  }
  pickTarget = null;
  renderTiles();
});

function updateAnalyzeBtn() {
  const n = [...slots, ...closeups].filter((s) => s.file).length;
  $('analyzeBtn').disabled = !models || n === 0;
  $('analyzeBtn').textContent = n ? `Analyze ${n} photo${n > 1 ? 's' : ''}` : 'Analyze photos';
}

renderTiles();

// ---------------------------------------------------------------------------
// Analysis
// ---------------------------------------------------------------------------
async function decodeImage(file) {
  try {
    return await createImageBitmap(file, { imageOrientation: 'from-image' });
  } catch {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.src = url;
    await img.decode();
    URL.revokeObjectURL(url);
    return img;
  }
}

function scaledCanvas(src, longSide) {
  const sw = src.width, sh = src.height;
  const scale = Math.min(1, longSide / Math.max(sw, sh));
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(sw * scale));
  c.height = Math.max(1, Math.round(sh * scale));
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, 0, 0, c.width, c.height);
  return c;
}

const nextFrame = () => new Promise((r) => setTimeout(r, 60));

function busy(text) {
  if (text == null) $('busy').classList.add('hidden');
  else {
    $('busyText').textContent = text;
    $('busy').classList.remove('hidden');
  }
}

$('analyzeBtn').addEventListener('click', async () => {
  const chosen = [...slots, ...closeups].filter((s) => s.file);
  if (!chosen.length || !models) return;
  const views = [];
  try {
    for (let i = 0; i < chosen.length; i++) {
      const s = chosen[i];
      busy(`Analyzing ${s.label} (${i + 1}/${chosen.length})…`);
      await nextFrame();
      const bmp = await decodeImage(s.file);
      const sourceWidth = bmp.width, sourceHeight = bmp.height;
      const model = scaledCanvas(bmp, INPUT_SIZE);
      const display = scaledCanvas(bmp, DISPLAY_SIZE);
      bmp.close?.();
      const px = model.getContext('2d').getImageData(0, 0, model.width, model.height).data;
      const img = prepareFromPixels(px, model.width, model.height, sourceWidth, sourceHeight);
      await nextFrame();
      const result = await inspectPrepared(ort, models, img, s.view);
      result.label = s.label;
      result.photo = display.toDataURL('image/jpeg', 0.85);
      result.photoW = display.width;
      result.photoH = display.height;
      views.push(result);
    }
  } catch (e) {
    console.error(e);
    busy(null);
    alert('Analysis failed: ' + (e.message || e));
    return;
  }
  busy(null);
  const report = {
    id: Date.now().toString(36).toUpperCase(),
    createdAt: new Date().toISOString(),
    vehicleId: $('vehicleId').value.trim(),
    views,
    summary: summarize(views),
  };
  showReport(report);
});

// ---------------------------------------------------------------------------
// Annotated image (same geometry as report.ts overlayShapes)
// ---------------------------------------------------------------------------
function loadImg(src) {
  return new Promise((res, rej) => {
    const im = new Image();
    im.onload = () => res(im);
    im.onerror = rej;
    im.src = src;
  });
}

async function annotatedCanvas(v) {
  const im = await loadImg(v.photo);
  const c = document.createElement('canvas');
  c.width = v.photoW;
  c.height = v.photoH;
  c.className = 'photo';
  const ctx = c.getContext('2d');
  ctx.drawImage(im, 0, 0, c.width, c.height);
  const k = c.width / v.width; // model px -> display px
  const st = PROTO_STRIDE;
  const runs = (r, fill, alpha) => {
    if (!r) return;
    ctx.globalAlpha = alpha;
    ctx.fillStyle = fill;
    for (let i = 0; i < r.length; i += 3) ctx.fillRect(r[i + 1] * st * k, r[i] * st * k, r[i + 2] * st * k, st * k + 0.5);
    ctx.globalAlpha = 1;
  };
  for (const p of v.parts) runs(p.runs, '#3E63DD', 0.18);
  const fs = Math.max(14, Math.round(c.width / 45));
  ctx.font = `bold ${fs}px system-ui, Arial, sans-serif`;
  ctx.textBaseline = 'top';
  v.findings.forEach((f, i) => {
    const color = DAMAGE_COLOR[f.damageClass];
    runs(f.runs, color, 0.45);
    const x = f.box.x1 * k, y = f.box.y1 * k, w = (f.box.x2 - f.box.x1) * k, h = (f.box.y2 - f.box.y1) * k;
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(3, c.width / 300);
    ctx.setLineDash(f.decision !== 'confirmed_damage' ? [12, 8] : []);
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
    const label = `${i + 1}. ${DAMAGE_LABEL[f.damageClass]} ${Math.round(f.confidence * 100)}%`;
    const tw = ctx.measureText(label).width + 10;
    const ly = Math.max(0, y - fs - 8);
    ctx.fillStyle = color;
    ctx.fillRect(x, ly, tw, fs + 8);
    ctx.fillStyle = '#fff';
    ctx.fillText(label, x + 5, ly + 4);
  });
  return c;
}

// ---------------------------------------------------------------------------
// Report screen
// ---------------------------------------------------------------------------
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

async function showReport(r) {
  const s = r.summary;
  const el = $('reportView');
  el.innerHTML = `
  <div class="card">
    <h3>${esc(r.vehicleId || 'Vehicle')}</h3>
    <div class="muted" style="font-size:13px">${new Date(r.createdAt).toLocaleString()} · analysed on this phone in ${(s.totalMs / 1000).toFixed(1)} s</div>
    <p style="margin:10px 0 0"><span class="badge" style="background:${CONDITION_COLOR[s.condition]}">${s.condition}</span></p>
    <div class="stats">
      <div class="stat"><b>${s.confirmedCount}</b>Confirmed</div>
      <div class="stat"><b>${s.reviewCount}</b>To review</div>
      <div class="stat"><b>${s.damagedPanels}</b>Panels hit</div>
      <div class="stat"><b>${r.views.length}</b>Photos</div>
    </div>
    ${s.qualityWarnings.map((w) => `<p class="warn">⚠ ${esc(viewLabelOf(r, w.view))}: ${esc(w.issues.join(', '))}</p>`).join('')}
    <div class="row">
      <button id="pdfBtn" class="main">Download PDF</button>
    </div>
    <div class="row">
      <button id="shareBtn" class="sec hidden">Share PDF</button>
      <button id="newBtn" class="sec">New inspection</button>
    </div>
  </div>

  <h2>Panel estimate</h2>
  <div class="card wrap">
    ${s.estimate.length ? `<table class="tbl"><tr><th>Panel</th><th>Damage</th><th>Status</th><th>Severity</th></tr>
      ${s.estimate.map((e) => `<tr><td>${esc(e.panelCode)}</td><td>${esc(e.damageCode)}</td><td>${DECISION_LABEL[e.decision]}</td><td>${e.severity ?? '-'}</td></tr>`).join('')}
    </table>` : '<p class="muted" style="margin:0">No car parts recognised.</p>'}
  </div>

  <h2>Photos</h2>
  <div id="photoCards"></div>
  <p class="hint">AI findings are indicative; dashed boxes need manual review. No detection does not guarantee the vehicle is damage-free.</p>`;

  const cards = $('photoCards');
  for (const v of r.views) {
    const card = document.createElement('div');
    card.className = 'card';
    card.innerHTML = `<h3>${esc(v.label)}</h3>`;
    card.appendChild(await annotatedCanvas(v));
    const body = document.createElement('div');
    body.innerHTML = v.findings.length
      ? `<div class="wrap" style="margin-top:8px"><table class="tbl"><tr><th>#</th><th>Damage</th><th>Panel</th><th>Conf.</th><th>Severity</th><th>Status</th></tr>
        ${v.findings.map((f, j) => `<tr><td>${j + 1}</td><td><span class="swatch" style="background:${DAMAGE_COLOR[f.damageClass]}"></span>${DAMAGE_LABEL[f.damageClass]}</td>
          <td>${esc(f.panel)}</td><td>${Math.round(f.confidence * 100)}%</td><td>${f.severity}</td><td>${DECISION_LABEL[f.decision]}${f.note ? `<div class="note">${esc(f.note)}</div>` : ''}</td></tr>`).join('')}
        </table></div>`
      : '<p class="muted" style="margin:8px 0 0">No damage detected by the model in this photo.</p>';
    card.appendChild(body);
    cards.appendChild(card);
  }

  $('inspectView').classList.add('hidden');
  el.classList.remove('hidden');
  window.scrollTo(0, 0);

  const fileName = `inspection-${(r.vehicleId || 'vehicle').replace(/[^A-Za-z0-9_-]+/g, '_')}-${r.id}.pdf`;
  $('pdfBtn').onclick = async () => {
    busy('Making PDF…');
    await nextFrame();
    try {
      const blob = await buildPdf(r);
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = fileName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 60000);
    } catch (e) {
      alert('PDF failed: ' + (e.message || e));
    }
    busy(null);
  };
  if (navigator.canShare && navigator.canShare({ files: [new File([new Blob()], 'x.pdf', { type: 'application/pdf' })] })) {
    $('shareBtn').classList.remove('hidden');
    $('shareBtn').onclick = async () => {
      busy('Making PDF…');
      await nextFrame();
      try {
        const blob = await buildPdf(r);
        busy(null);
        await navigator.share({ files: [new File([blob], fileName, { type: 'application/pdf' })], title: 'Inspection report' });
      } catch (e) {
        busy(null);
        if (e.name !== 'AbortError') alert('Share failed: ' + (e.message || e));
      }
    };
  }
  $('newBtn').onclick = () => {
    for (const s of slots) { if (s.url) URL.revokeObjectURL(s.url); s.file = null; s.url = null; }
    for (const c of closeups) URL.revokeObjectURL(c.url);
    closeups = [];
    $('vehicleId').value = '';
    renderTiles();
    el.classList.add('hidden');
    el.innerHTML = '';
    $('inspectView').classList.remove('hidden');
    window.scrollTo(0, 0);
  };
}

function viewLabelOf(r, view) {
  return r.views.find((v) => v.view === view)?.label ?? viewLabel(view);
}

// ---------------------------------------------------------------------------
// PDF (jsPDF, A4 portrait, mm)
// ---------------------------------------------------------------------------
async function buildPdf(r) {
  const { jsPDF } = window.jspdf;
  const doc = new jsPDF({ unit: 'mm', format: 'a4', compress: true });
  const M = 12, W = 210 - 2 * M, PAGE_H = 297;
  let y = M;
  const s = r.summary;

  const ensure = (h) => {
    if (y + h > PAGE_H - M) {
      doc.addPage();
      y = M;
    }
  };
  const text = (str, size, opts = {}) => {
    doc.setFontSize(size);
    doc.setFont('helvetica', opts.bold ? 'bold' : 'normal');
    doc.setTextColor(opts.color || '#1C2024');
    const lines = doc.splitTextToSize(String(str), opts.width || W);
    const lh = size * 0.42;
    ensure(lines.length * lh);
    doc.text(lines, opts.x ?? M, y + lh * 0.8);
    y += lines.length * lh + (opts.after ?? 1.5);
  };
  const table = (cols, rows) => {
    const lh = 4.2;
    const drawRow = (cells, header) => {
      doc.setFontSize(9);
      doc.setFont('helvetica', header ? 'bold' : 'normal');
      const wrapped = cells.map((c, i) => doc.splitTextToSize(String(c), cols[i].w - 2));
      const h = Math.max(...wrapped.map((w) => w.length)) * lh + 2;
      ensure(h);
      if (header) {
        doc.setFillColor('#F0F0F3');
        doc.rect(M, y, W, h, 'F');
      }
      let x = M;
      wrapped.forEach((w, i) => {
        doc.setTextColor(cols[i].color?.(i, cells) || '#1C2024');
        doc.text(w, x + 1, y + lh);
        x += cols[i].w;
      });
      doc.setDrawColor('#E0E1E6');
      doc.line(M, y + h, M + W, y + h);
      y += h;
    };
    drawRow(cols.map((c) => c.title), true);
    rows.forEach((row) => drawRow(row, false));
    y += 3;
  };

  text('Vehicle Damage Inspection Report', 18, { bold: true, after: 1 });
  text(`${r.vehicleId || 'Vehicle'} · ${new Date(r.createdAt).toLocaleString()} · Report ${r.id}`, 9, { color: '#60646C', after: 4 });

  doc.setFontSize(11);
  doc.setFont('helvetica', 'bold');
  doc.setFillColor(CONDITION_COLOR[s.condition]);
  doc.roundedRect(M, y, doc.getTextWidth(s.condition) + 10, 8, 3, 3, 'F');
  doc.setTextColor('#FFFFFF');
  doc.text(s.condition, M + 5, y + 5.5);
  y += 12;

  const stats = [[s.confirmedCount, 'Confirmed damage'], [s.reviewCount, 'Needs review'], [s.damagedPanels, 'Affected panels'], [r.views.length, 'Photos']];
  const sw = (W - 9) / 4;
  stats.forEach(([n, l], i) => {
    const x = M + i * (sw + 3);
    doc.setDrawColor('#E0E1E6');
    doc.roundedRect(x, y, sw, 15, 2, 2, 'S');
    doc.setFontSize(15);
    doc.setFont('helvetica', 'bold');
    doc.setTextColor('#1C2024');
    doc.text(String(n), x + 3, y + 7);
    doc.setFontSize(8);
    doc.setFont('helvetica', 'normal');
    doc.setTextColor('#60646C');
    doc.text(l, x + 3, y + 12);
  });
  y += 20;

  if (s.qualityWarnings.length) {
    text('Photo quality warnings: ' + s.qualityWarnings.map((w) => `${viewLabelOf(r, w.view)} (${w.issues.join(', ')})`).join('; '), 9, { color: '#AD5700', after: 3 });
  }

  text('Panel estimate', 13, { bold: true, after: 2 });
  table(
    [{ title: 'Panel', w: 52 }, { title: 'Damage', w: 34 }, { title: 'Status', w: 28 }, { title: 'Severity', w: 22 }, { title: 'Seen in', w: W - 136 }],
    s.estimate.map((e) => [e.panelCode, e.damageCode, DECISION_LABEL[e.decision], e.severity ?? '-', e.views.map((v) => viewLabelOf(r, v)).join(', ')]),
  );

  text('Photos', 13, { bold: true, after: 2 });
  for (const v of r.views) {
    const c = await annotatedCanvas(v);
    const data = c.toDataURL('image/jpeg', 0.82);
    let iw = W, ih = (W * c.height) / c.width;
    const maxH = 150;
    if (ih > maxH) { ih = maxH; iw = (maxH * c.width) / c.height; }
    ensure(ih + 10);
    text(v.label, 11, { bold: true, after: 1 });
    doc.addImage(data, 'JPEG', M, y, iw, ih);
    y += ih + 3;
    if (v.quality.issues.length) text('Photo quality: ' + v.quality.issues.join(', '), 9, { color: '#AD5700' });
    if (v.findings.length) {
      table(
        [{ title: '#', w: 8 }, { title: 'Damage', w: 30 }, { title: 'Panel', w: 44 }, { title: 'Conf.', w: 16 }, { title: 'Severity', w: 20 }, { title: 'Status', w: W - 118 }],
        v.findings.map((f, j) => [j + 1, DAMAGE_LABEL[f.damageClass], f.panel, `${Math.round(f.confidence * 100)}%`, f.severity, DECISION_LABEL[f.decision] + (f.note ? ` - ${f.note}` : '')]),
      );
    } else {
      text('No damage detected by the model in this photo.', 9, { color: '#60646C', after: 4 });
    }
  }

  y += 2;
  text('Generated on the phone by Car Damage Inspector (models: cardd-yolov8s v2, car-parts-segmentation s). AI findings are indicative; dashed boxes need manual review. No detection does not guarantee the vehicle is damage-free.', 8, { color: '#60646C' });

  return doc.output('blob');
}
