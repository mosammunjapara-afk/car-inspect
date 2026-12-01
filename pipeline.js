// Car damage pipeline, ported from car-damage-mobile/src/ai (constants.ts, yolo.ts, pipeline.ts, report.ts).
// Pure JavaScript: no DOM here, so it also runs in Node for testing.

export const INPUT_SIZE = 640;
export const PROTO_SIZE = 160;
export const PROTO_STRIDE = INPUT_SIZE / PROTO_SIZE;
export const MASK_COEFFS = 32;

export const DAMAGE_CLASSES = ['dent', 'scratch', 'crack', 'glass_shatter', 'lamp_broken', 'tire_flat'];

export const PART_CLASSES = [
  'back_bumper', 'back_windshield', 'front_bumper', 'grille', 'hood',
  'left_back_door', 'left_back_wheel', 'left_back_window', 'left_fender', 'left_front_door',
  'left_front_wheel', 'left_front_window', 'left_headlight', 'left_mirror', 'left_quarter_panel',
  'left_rocker_panel', 'left_tail_light', 'license_plate', 'right_back_door', 'right_back_wheel',
  'right_back_window', 'right_fender', 'right_front_door', 'right_front_wheel', 'right_front_window',
  'right_headlight', 'right_mirror', 'right_quarter_panel', 'right_rocker_panel', 'right_tail_light',
  'roof', 'trunk', 'windshield',
];

export const PART_TO_PANEL = {
  back_bumper: 'Rear Bumper', back_windshield: 'Rear Windshield', front_bumper: 'Front Bumper',
  grille: 'Grille', hood: 'Hood', left_back_door: 'Left Rear Door', left_back_wheel: 'Left Rear Wheel',
  left_back_window: 'Left Rear Window', left_fender: 'Left Fender', left_front_door: 'Left Front Door',
  left_front_wheel: 'Left Front Wheel', left_front_window: 'Left Front Window', left_headlight: 'Left Headlight',
  left_mirror: 'Left Rearview Mirror', left_quarter_panel: 'Left Quarter Panel', left_rocker_panel: 'Left Rocker Panel',
  left_tail_light: 'Left Tail Lamp', license_plate: 'License Plate', right_back_door: 'Right Rear Door',
  right_back_wheel: 'Right Rear Wheel', right_back_window: 'Right Rear Window', right_fender: 'Right Fender',
  right_front_door: 'Right Front Door', right_front_wheel: 'Right Front Wheel', right_front_window: 'Right Front Window',
  right_headlight: 'Right Headlight', right_mirror: 'Right Rearview Mirror', right_quarter_panel: 'Right Quarter Panel',
  right_rocker_panel: 'Right Rocker Panel', right_tail_light: 'Right Tail Lamp', roof: 'Roof', trunk: 'Tailgate',
  windshield: 'Front Windshield', unknown: 'Unknown panel',
};

export const DAMAGE_TO_CODE = {
  dent: 'dent', scratch: 'scratch', crack: 'crack', glass_shatter: 'glass_shatter',
  lamp_broken: 'broken_lamp', tire_flat: 'flat_tire',
};

export const DAMAGE_LABEL = {
  dent: 'Dent', scratch: 'Scratch', crack: 'Crack', glass_shatter: 'Glass shatter',
  lamp_broken: 'Broken lamp', tire_flat: 'Flat tyre',
};

export const DAMAGE_COLOR = {
  dent: '#E5484D', scratch: '#F76B15', crack: '#8E4EC6', glass_shatter: '#0090FF',
  lamp_broken: '#FFC53D', tire_flat: '#12A594',
};

export const DAMAGE_DETECT_CONF = 0.25;
export const PART_DETECT_CONF = 0.25;
export const NMS_IOU = 0.5;
export const MAX_DETECTIONS = 50;

export const CONFIRM_THRESHOLD = {
  dent: 0.7, scratch: 0.7, crack: 0.5, glass_shatter: 0.85, lamp_broken: 0.8, tire_flat: 0.6,
};
export const POSSIBLE_FLOOR = 0.45;
const REFLECTION_PRONE = new Set(['glass_shatter', 'crack', 'scratch', 'lamp_broken']);
const DISABLED_DAMAGE = new Set(['tire_flat']);
const HIGH_RISK = new Set(['crack', 'glass_shatter', 'lamp_broken']);
const LOW_CONFIDENCE_THRESHOLD = 0.4;

const PART_MATCH_MIN_OVERLAP = 0.05;
const MIN_PARTS_FOR_OUTSIDE_GATE = 3;

const QUALITY_MIN_LAPLACIAN = 40;
const QUALITY_MIN_BRIGHTNESS = 35;
const QUALITY_MAX_BRIGHTNESS = 230;
const GLARE_BRIGHT_V = 220;
const GLARE_MAX_S = 45;
const GLARE_FRAC_REVIEW = 0.4;
const GLASS_GLARE_FRAC_REVIEW = 0.28;

export const VIEWS = [
  { key: 'front', label: 'Front' },
  { key: 'rear', label: 'Rear' },
  { key: 'left_side', label: 'Left side' },
  { key: 'right_side', label: 'Right side' },
];

export const DECISION_RANK = { confirmed_damage: 5, possible_damage: 4, needs_review: 2, clean: 1 };
export const DECISION_LABEL = {
  confirmed_damage: 'Confirmed', possible_damage: 'Possible', needs_review: 'Needs review', clean: 'No damage',
};
const SEVERITY_RANK = { Low: 1, Medium: 2, High: 3 };

// ---------------------------------------------------------------------------
// Image preparation (input: RGBA pixels of the photo resized to long side 640)
// ---------------------------------------------------------------------------

/** rgba: Uint8ClampedArray width*height*4 (width, height <= 640). */
export function prepareFromPixels(rgba, width, height, sourceWidth, sourceHeight) {
  const plane = INPUT_SIZE * INPUT_SIZE;
  const tensor = new Float32Array(3 * plane).fill(114 / 255);
  for (let y = 0; y < height; y++) {
    let src = y * width * 4;
    let dst = y * INPUT_SIZE;
    for (let x = 0; x < width; x++, src += 4, dst++) {
      tensor[dst] = rgba[src] / 255;
      tensor[plane + dst] = rgba[src + 1] / 255;
      tensor[2 * plane + dst] = rgba[src + 2] / 255;
    }
  }
  const { quality, glareIntegral } = measureQuality(rgba, width, height, sourceWidth, sourceHeight);
  return { tensor, width, height, quality, glareIntegral };
}

function measureQuality(rgba, width, height, sourceWidth, sourceHeight) {
  const gray = new Float32Array(width * height);
  const W = width + 1;
  const glareIntegral = new Uint32Array(W * (height + 1));
  let sum = 0;
  let glare = 0;
  for (let y = 0; y < height; y++) {
    let rowGlare = 0;
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const r = rgba[i], g = rgba[i + 1], b = rgba[i + 2];
      const v = 0.299 * r + 0.587 * g + 0.114 * b;
      gray[y * width + x] = v;
      sum += v;
      const max = Math.max(r, g, b);
      const min = Math.min(r, g, b);
      const sat = max === 0 ? 0 : ((max - min) / max) * 255;
      if (max > GLARE_BRIGHT_V && sat < GLARE_MAX_S) {
        glare++;
        rowGlare++;
      }
      glareIntegral[(y + 1) * W + x + 1] = glareIntegral[y * W + x + 1] + rowGlare;
    }
  }
  const n = width * height;
  const brightness = sum / n;
  let lapSum = 0, lapSq = 0, count = 0;
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      const l = gray[i - width] + gray[i + width] + gray[i - 1] + gray[i + 1] - 4 * gray[i];
      lapSum += l;
      lapSq += l * l;
      count++;
    }
  }
  const mean = count ? lapSum / count : 0;
  const sharpness = count ? lapSq / count - mean * mean : 0;
  const issues = [];
  if (Math.max(sourceWidth, sourceHeight) < 640 || Math.min(sourceWidth, sourceHeight) < 480) issues.push('Low resolution');
  if (sharpness < QUALITY_MIN_LAPLACIAN) issues.push('Blurry');
  if (brightness < QUALITY_MIN_BRIGHTNESS) issues.push('Too dark');
  if (brightness > QUALITY_MAX_BRIGHTNESS) issues.push('Overexposed');
  return {
    quality: {
      brightness: round(brightness, 1), sharpness: round(sharpness, 1), glareFraction: round(glare / n, 3),
      sourceWidth, sourceHeight, issues, poor: issues.length > 0,
    },
    glareIntegral,
  };
}

function glareFractionIn(img, x1, y1, x2, y2) {
  const W = img.width + 1;
  const a = Math.max(0, Math.floor(x1)), b = Math.max(0, Math.floor(y1));
  const c = Math.min(img.width, Math.ceil(x2)), d = Math.min(img.height, Math.ceil(y2));
  const area = (c - a) * (d - b);
  if (area <= 0) return 0;
  const S = img.glareIntegral;
  return (S[d * W + c] - S[b * W + c] - S[d * W + a] + S[b * W + a]) / area;
}

// ---------------------------------------------------------------------------
// YOLOv8-seg decoding
// ---------------------------------------------------------------------------

export async function runSegmentation(ort, session, tensor, numClasses, confThreshold, validWidth, validHeight) {
  const input = new ort.Tensor('float32', tensor, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  const outputs = await session.run({ [session.inputNames[0]]: input });
  const preds = outputs[session.outputNames[0]].data;
  const protos = outputs[session.outputNames[1]].data;
  const numAnchors = preds.length / (4 + numClasses + MASK_COEFFS);

  const candidates = [];
  for (let i = 0; i < numAnchors; i++) {
    let best = -1;
    let bestScore = confThreshold;
    for (let c = 0; c < numClasses; c++) {
      const s = preds[(4 + c) * numAnchors + i];
      if (s > bestScore) {
        bestScore = s;
        best = c;
      }
    }
    if (best < 0) continue;
    const cx = preds[i], cy = preds[numAnchors + i], w = preds[2 * numAnchors + i], h = preds[3 * numAnchors + i];
    const box = {
      x1: clamp(cx - w / 2, 0, validWidth), y1: clamp(cy - h / 2, 0, validHeight),
      x2: clamp(cx + w / 2, 0, validWidth), y2: clamp(cy + h / 2, 0, validHeight),
    };
    if (box.x2 - box.x1 < 2 || box.y2 - box.y1 < 2) continue;
    candidates.push({ cls: best, score: bestScore, box, anchor: i });
  }

  const kept = nms(candidates);
  const coeffBase = (4 + numClasses) * numAnchors;
  const result = kept.map((d) => {
    const coeffs = new Float32Array(MASK_COEFFS);
    for (let k = 0; k < MASK_COEFFS; k++) coeffs[k] = preds[coeffBase + k * numAnchors + d.anchor];
    return { cls: d.cls, score: d.score, box: d.box, mask: buildMask(coeffs, protos, d.box) };
  });
  for (const t of Object.values(outputs)) t.dispose?.();
  input.dispose?.();
  return result;
}

function nms(dets) {
  dets.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const d of dets) {
    if (kept.length >= MAX_DETECTIONS) break;
    if (kept.every((k) => k.cls !== d.cls || iou(k.box, d.box) < NMS_IOU)) kept.push(d);
  }
  return kept;
}

function buildMask(coeffs, protos, box) {
  const plane = PROTO_SIZE * PROTO_SIZE;
  const x0 = Math.max(0, Math.floor(box.x1 / PROTO_STRIDE));
  const y0 = Math.max(0, Math.floor(box.y1 / PROTO_STRIDE));
  const x1 = Math.min(PROTO_SIZE, Math.ceil(box.x2 / PROTO_STRIDE));
  const y1 = Math.min(PROTO_SIZE, Math.ceil(box.y2 / PROTO_STRIDE));
  const w = Math.max(0, x1 - x0);
  const h = Math.max(0, y1 - y0);
  const data = new Uint8Array(w * h);
  let area = 0;
  for (let y = 0; y < h; y++) {
    const row = (y0 + y) * PROTO_SIZE;
    for (let x = 0; x < w; x++) {
      const p = row + x0 + x;
      let s = 0;
      for (let k = 0; k < MASK_COEFFS; k++) s += coeffs[k] * protos[k * plane + p];
      if (s > 0) {
        data[y * w + x] = 1;
        area++;
      }
    }
  }
  return { x0, y0, w, h, data, area };
}

function maskIntersection(a, b) {
  const xs = Math.max(a.x0, b.x0), ys = Math.max(a.y0, b.y0);
  const xe = Math.min(a.x0 + a.w, b.x0 + b.w), ye = Math.min(a.y0 + a.h, b.y0 + b.h);
  let n = 0;
  for (let y = ys; y < ye; y++) {
    for (let x = xs; x < xe; x++) {
      if (a.data[(y - a.y0) * a.w + (x - a.x0)] && b.data[(y - b.y0) * b.w + (x - b.x0)]) n++;
    }
  }
  return n;
}

function maskToRuns(m) {
  const runs = [];
  for (let y = 0; y < m.h; y++) {
    let start = -1;
    for (let x = 0; x <= m.w; x++) {
      const on = x < m.w && m.data[y * m.w + x] === 1;
      if (on && start < 0) start = x;
      if (!on && start >= 0) {
        runs.push(m.y0 + y, m.x0 + start, x - start);
        start = -1;
      }
    }
  }
  return runs;
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  const union = boxArea(a) + boxArea(b) - inter;
  return union > 0 ? inter / union : 0;
}

function boxArea(b) {
  return Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
}

// ---------------------------------------------------------------------------
// Inspection of one photo
// ---------------------------------------------------------------------------

/** img: result of prepareFromPixels. models: { damage, parts } InferenceSessions. */
export async function inspectPrepared(ort, models, img, view) {
  const t0 = Date.now();
  const damageDets = await runSegmentation(ort, models.damage, img.tensor, DAMAGE_CLASSES.length, DAMAGE_DETECT_CONF, img.width, img.height);
  const t1 = Date.now();
  const partDets = await runSegmentation(ort, models.parts, img.tensor, PART_CLASSES.length, PART_DETECT_CONF, img.width, img.height);
  const t2 = Date.now();

  const parts = dedupeParts(partDets);
  const findings = [];
  let droppedOutsideVehicle = 0;
  let ignoredLowConfidence = 0;

  for (const det of damageDets) {
    const damageClass = DAMAGE_CLASSES[det.cls];
    let decision = classifyDecision(damageClass, det.score);
    if (!decision) {
      ignoredLowConfidence++;
      continue;
    }
    const match = matchPart(det, parts);
    if (!match && parts.length >= MIN_PARTS_FOR_OUTSIDE_GATE) {
      droppedOutsideVehicle++;
      continue;
    }
    let note;
    const glare = glareFractionIn(img, det.box.x1, det.box.y1, det.box.x2, det.box.y2);
    const glareLimit = damageClass === 'glass_shatter' || damageClass === 'lamp_broken' ? GLASS_GLARE_FRAC_REVIEW : GLARE_FRAC_REVIEW;
    if (decision === 'confirmed_damage' && REFLECTION_PRONE.has(damageClass) && glare > glareLimit) {
      decision = 'needs_review';
      note = `Possible reflection (${Math.round(glare * 100)}% glare in region)`;
    } else if (img.quality.poor && decision === 'confirmed_damage') {
      decision = 'needs_review';
      note = `Photo quality: ${img.quality.issues.join(', ')}`;
    }
    const part = match ? PART_CLASSES[match.det.cls] : 'unknown';
    findings.push({
      damageClass,
      confidence: round(det.score, 3),
      decision,
      severity: calculateSeverity(damageClass, det.score),
      part,
      panel: PART_TO_PANEL[part] ?? part,
      partOverlap: match ? round(match.overlap, 3) : 0,
      areaPctOfPart: match && match.det.mask.area > 0 ? round((det.mask.area / match.det.mask.area) * 100, 1) : null,
      box: roundBox(det.box),
      runs: maskToRuns(det.mask),
      note,
    });
  }
  findings.sort((a, b) => DECISION_RANK[b.decision] - DECISION_RANK[a.decision] || b.confidence - a.confidence);

  const partResults = parts.map((p) => {
    const slug = PART_CLASSES[p.cls];
    const own = findings.filter((f) => f.part === slug);
    const decision = own.reduce((worst, f) => (DECISION_RANK[f.decision] > DECISION_RANK[worst] ? f.decision : worst), 'clean');
    return {
      part: slug, panel: PART_TO_PANEL[slug] ?? slug, confidence: round(p.score, 3), box: roundBox(p.box), decision,
      runs: decision === 'clean' ? undefined : maskToRuns(p.mask),
    };
  });

  return {
    view, width: img.width, height: img.height, quality: img.quality, findings, parts: partResults,
    droppedOutsideVehicle, ignoredLowConfidence,
    timingsMs: { damage: t1 - t0, parts: t2 - t1, total: Date.now() - t0 },
  };
}

function classifyDecision(cls, conf) {
  if (DISABLED_DAMAGE.has(cls)) return null;
  if (conf >= CONFIRM_THRESHOLD[cls]) return 'confirmed_damage';
  if (conf < POSSIBLE_FLOOR) return null;
  return REFLECTION_PRONE.has(cls) ? 'needs_review' : 'possible_damage';
}

function calculateSeverity(cls, conf) {
  if (conf < LOW_CONFIDENCE_THRESHOLD) return 'Low';
  if (HIGH_RISK.has(cls) && conf >= 0.7) return 'High';
  if (HIGH_RISK.has(cls) || conf >= 0.85) return 'Medium';
  return 'Low';
}

function dedupeParts(dets) {
  const best = new Map();
  for (const d of dets) {
    const cur = best.get(d.cls);
    if (!cur || d.score > cur.score) best.set(d.cls, d);
  }
  return [...best.values()];
}

function matchPart(damage, parts) {
  let best = null;
  if (damage.mask.area > 0) {
    for (const p of parts) {
      const overlap = maskIntersection(damage.mask, p.mask) / damage.mask.area;
      if (overlap >= PART_MATCH_MIN_OVERLAP && (!best || overlap > best.overlap)) best = { det: p, overlap };
    }
  }
  if (best) return best;
  const cx = (damage.box.x1 + damage.box.x2) / 2;
  const cy = (damage.box.y1 + damage.box.y2) / 2;
  let container = null;
  for (const p of parts) {
    const inside = cx >= p.box.x1 && cx <= p.box.x2 && cy >= p.box.y1 && cy <= p.box.y2;
    if (inside && (!container || boxArea(p.box) < boxArea(container.box))) container = p;
  }
  return container ? { det: container, overlap: 0 } : null;
}

// ---------------------------------------------------------------------------
// Vehicle summary (report.ts)
// ---------------------------------------------------------------------------

export function viewLabel(view) {
  return VIEWS.find((v) => v.key === view)?.label ?? view.replace(/_/g, ' ').replace(/^\w/, (c) => c.toUpperCase());
}

export function summarize(views) {
  const panels = new Map();
  const bump = (panelCode, decision, view, f) => {
    const cur = panels.get(panelCode);
    const damageCode = f ? (f.decision === 'needs_review' ? 'needs_review' : DAMAGE_TO_CODE[f.damageClass]) : 'clean';
    if (!cur) {
      panels.set(panelCode, { panelCode, damageCode, decision, severity: f?.severity ?? null, confidence: f?.confidence ?? null, views: [view] });
      return;
    }
    if (!cur.views.includes(view)) cur.views.push(view);
    const worse = DECISION_RANK[decision] > DECISION_RANK[cur.decision] ||
      (decision === cur.decision && f && (f.confidence ?? 0) > (cur.confidence ?? 0));
    if (worse) Object.assign(cur, { damageCode, decision, confidence: f?.confidence ?? null });
    if (f && (!cur.severity || SEVERITY_RANK[f.severity] > SEVERITY_RANK[cur.severity])) cur.severity = f.severity;
  };
  for (const v of views) {
    for (const p of v.parts) bump(p.panel, 'clean', v.view);
    for (const f of v.findings) bump(f.panel, f.decision, v.view, f);
  }
  const estimate = [...panels.values()].sort(
    (a, b) => DECISION_RANK[b.decision] - DECISION_RANK[a.decision] || a.panelCode.localeCompare(b.panelCode),
  );
  const all = views.flatMap((v) => v.findings);
  const confirmed = all.filter((f) => f.decision === 'confirmed_damage');
  const review = all.filter((f) => f.decision !== 'confirmed_damage');
  let condition = 'No damage detected';
  if (confirmed.some((f) => f.severity === 'High')) condition = 'Needs repair';
  else if (confirmed.length) condition = 'Minor damage';
  else if (review.length) condition = 'Needs review';
  return {
    condition,
    confirmedCount: confirmed.length,
    reviewCount: review.length,
    damagedPanels: estimate.filter((e) => e.decision !== 'clean').length,
    partsSeen: estimate.length,
    qualityWarnings: views.filter((v) => v.quality.issues.length).map((v) => ({ view: v.view, issues: v.quality.issues })),
    estimate,
    totalMs: views.reduce((s, v) => s + v.timingsMs.total, 0),
  };
}

export const CONDITION_COLOR = {
  'No damage detected': '#18794E', 'Needs review': '#AD5700', 'Minor damage': '#CC4E00', 'Needs repair': '#CE2C31',
};

function roundBox(b) {
  return { x1: round(b.x1, 1), y1: round(b.y1, 1), x2: round(b.x2, 1), y2: round(b.y2, 1) };
}
function round(v, digits) {
  const f = 10 ** digits;
  return Math.round(v * f) / f;
}
function clamp(v, lo, hi) {
  return Math.min(hi, Math.max(lo, v));
}
