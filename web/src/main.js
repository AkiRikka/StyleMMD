import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { MMDLoader } from 'three/examples/jsm/loaders/MMDLoader.js';
import { MMDAnimationHelper } from 'three/examples/jsm/animation/MMDAnimationHelper.js';
import { TGALoader } from 'three/examples/jsm/loaders/TGALoader.js';
import { DDSLoader } from 'three/examples/jsm/loaders/DDSLoader.js';

const BASE = import.meta.env.BASE_URL || './';
const assetUrl = (p) => BASE + String(p).replace(/^\/+/, '');

const MODELS = {
  sakuraba_ema: {
    name: 'Sakuraba Ema',
    url: assetUrl('/models/sakuraba_ema/SakurabaEma_ByPOWER.pmx'),
    scale: 1.0,
  },
  tda_miku: {
    name: 'Tda Miku V4X',
    url: assetUrl('/models/tda_miku/Tda式初音ミクV4X_Ver1.00.pmx'),
    scale: 0.96,
  },
  tda_teto: {
    name: 'Tda Kasane Teto',
    url: assetUrl('/models/tda_teto/Tda式重音テトTypeS.pmx'),
    scale: 0.96,
  },
  usada_pekora: {
    name: 'Usada Pekora',
    url: assetUrl('/models/usada_pekora/PMX/UsadaPekora.pmx'),
    scale: 0.98,
  },
  miku_q: {
    name: 'MikuQ (Chibi)',
    url: assetUrl('/models/miku_q/野餐式MikuQ-1.1.pmx'),
    scale: 1.05,
  },
};

const CONDITION_ORDER = ['fixed', 'beat_only', 'audio_style'];
const STAGE_X = { fixed: -17.5, beat_only: 0, audio_style: 17.5 };
const RING_COLORS = { fixed: 0x94a3b8, beat_only: 0x38bdf8, audio_style: 0x39d5c9 };

// DOM refs
const canvas = document.getElementById('stage-canvas');
const modelSelect = document.getElementById('model-select');
const caseSelect = document.getElementById('case-select');
const promptText = document.getElementById('prompt-text');
const trackMeta = document.getElementById('track-meta');
const specPills = document.getElementById('spec-pills');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingText = document.getElementById('loading-text');
const audioPlayer = document.getElementById('audio-player');
const btnPlay = document.getElementById('btn-play');
const btnRestart = document.getElementById('btn-restart');
const scrubber = document.getElementById('scrubber');
const timeDisplay = document.getElementById('time-display');
const beatMarkers = document.getElementById('beat-markers');

const tabCompare = document.getElementById('tab-compare');
const tabBlind = document.getElementById('tab-blind');
const compareOverlays = document.getElementById('compare-overlays');
const blindOverlays = document.getElementById('blind-overlays');
const blindProgress = document.getElementById('blind-progress');
const raterIdInput = document.getElementById('rater-id');
const doneModal = document.getElementById('blind-done-modal');
const doneJsonBox = document.getElementById('done-json');
const doneSummary = document.getElementById('done-summary');

const urlParams = new URLSearchParams(window.location.search);
const isStrictBlindUrl = urlParams.get('mode') === 'blind';

let manifest = null;
let currentCase = null;
let currentModelKey = 'sakuraba_ema';
let currentMode = isStrictBlindUrl ? 'blind' : 'compare'; // 'compare' | 'blind'
let blindPair = { left: 'beat_only', right: 'audio_style' };
let blindVotes = [];
let blindIdx = 0;

// Three.js scene — crisp, bright MMD studio aesthetic (NoToneMapping preserves anime toon colors!)
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x13192b);
scene.fog = new THREE.FogExp2(0x13192b, 0.0065);

const camera = new THREE.PerspectiveCamera(34, 16 / 9, 2.0, 260);
camera.position.set(0, 13.5, 56);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 10.8, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.maxPolarAngle = Math.PI * 0.49;
controls.minDistance = 16;
controls.maxDistance = 110;
controls.update();

// Bright, even MMD anime lighting so faces & clothes look vibrant and clean
const ambient = new THREE.AmbientLight(0xf1f5ff, 1.35);
scene.add(ambient);

const hemi = new THREE.HemisphereLight(0xffffff, 0x475569, 0.95);
scene.add(hemi);

const keyLight = new THREE.DirectionalLight(0xfffaf2, 1.15);
keyLight.position.set(12, 30, 32);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.left = -36;
keyLight.shadow.camera.right = 36;
keyLight.shadow.camera.top = 30;
keyLight.shadow.camera.bottom = -10;
keyLight.shadow.bias = -0.0005;
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.65);
fillLight.position.set(-18, 18, 24);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight(0x7dd3fc, 0.55);
rimLight.position.set(0, 22, -26);
scene.add(rimLight);

// Sleek MMD Stage Floor + Pedestal Beat Rings
const floorGeo = new THREE.CircleGeometry(72, 64);
const floorMat = new THREE.MeshStandardMaterial({
  color: 0x1b233b,
  roughness: 0.55,
  metalness: 0.25,
});
const floor = new THREE.Mesh(floorGeo, floorMat);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

const grid = new THREE.GridHelper(110, 44, 0x334e7b, 0x22304d);
grid.position.y = 0.08;
scene.add(grid);

const beatRings = {};
const stageGroups = {};
for (const cond of CONDITION_ORDER) {
  const grp = new THREE.Group();
  grp.position.set(STAGE_X[cond], 0, 0);
  scene.add(grp);
  stageGroups[cond] = grp;

  const ringGeo = new THREE.RingGeometry(4.0, 4.65, 48);
  const ringMat = new THREE.MeshBasicMaterial({
    color: RING_COLORS[cond],
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.6,
    depthWrite: false,
  });
  const ring = new THREE.Mesh(ringGeo, ringMat);
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = 0.14;
  grp.add(ring);
  beatRings[cond] = ring;
}

// LoadingManager with TGALoader & DDSLoader registered for all MMD textures
const manager = new THREE.LoadingManager();
manager.addHandler(/\.tga$/i, new TGALoader(manager));
manager.addHandler(/\.dds$/i, new DDSLoader(manager));
const mmdLoader = new MMDLoader(manager);
const helperFactory = new MMDAnimationHelper();

const avatars = {}; // cond -> { mesh, mixer, grantSolver, action }

function loadMeshPromise(url) {
  return new Promise((resolve, reject) => {
    mmdLoader.load(url, resolve, undefined, reject);
  });
}

function loadVmdPromise(url, mesh) {
  return new Promise((resolve, reject) => {
    mmdLoader.loadAnimation(url, mesh, resolve, undefined, reject);
  });
}

function enhanceMmdMaterials(mesh) {
  // Avatars cast shadows onto the floor, but NEVER self-receive shadow maps (eliminates anime face/cloth shadow-acne flicker!)
  mesh.castShadow = true;
  mesh.receiveShadow = false;
  mesh.frustumCulled = false;
  const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
  for (const m of mats) {
    if (!m) continue;
    // IMPORTANT: Do NOT override m.side to DoubleSide! PMX authors carefully set FrontSide vs DoubleSide
    // per layer (face, eyelids, hair, stencil overlays); forcing DoubleSide causes severe Z-fighting flicker.
    if (m.opacity !== undefined && m.opacity <= 0.01) {
      // Hide unused alpha=0 expression overlay meshes (Aozame/Tere/Kurozame) so they never Z-fight
      m.visible = false;
    }
    if (m.shininess !== undefined) {
      m.shininess = Math.min(m.shininess, 18);
    }
    if (m.specular) {
      m.specular.multiplyScalar(0.35);
    }
    if (m.emissive) {
      m.emissiveIntensity = Math.min(m.emissiveIntensity ?? 1, 0.25);
    }
    m.needsUpdate = true;
  }
}

function clearAvatars() {
  for (const cond of CONDITION_ORDER) {
    const av = avatars[cond];
    if (!av) continue;
    av.mixer.stopAllAction();
    stageGroups[cond].remove(av.mesh);
    delete avatars[cond];
  }
}

async function initAvatars(modelKey) {
  currentModelKey = modelKey;
  const spec = MODELS[modelKey];
  clearAvatars();
  loadingOverlay.classList.remove('hidden');

  for (let i = 0; i < CONDITION_ORDER.length; i++) {
    const cond = CONDITION_ORDER[i];
    loadingText.textContent = `Loading ${spec.name} (${i + 1}/3)...`;
    const mesh = await loadMeshPromise(spec.url);
    mesh.scale.setScalar(spec.scale);
    enhanceMmdMaterials(mesh);
    stageGroups[cond].add(mesh);

    const mixer = new THREE.AnimationMixer(mesh);
    // CRITICAL FOR MMD PMX: GrantSolver drives 左足D/右足D/ひじ補助/肩C/腰キャンセル deform bones!
    const grantSolver = helperFactory.createGrantSolver(mesh);
    // Snapshot ONLY the bind pose of grant-target bones so we reset them cleanly before each solve
    // without wiping the entire skeleton (zero flicker, zero accumulation!)
    const bones = mesh.skeleton.bones;
    const grantSnapshots = (grantSolver?.grants || []).map((g) => {
      const b = bones[g.index];
      return {
        bone: b,
        pos: b.position.clone(),
        quat: b.quaternion.clone(),
      };
    });

    // Build lightweight procedural skirt-leg collision solver (zero-wasm skirt flare!)
    const skirtSolver = buildSkirtFlareSolver(mesh);
    avatars[cond] = { mesh, mixer, grantSolver, grantSnapshots, skirtSolver, action: null, lastTime: -1 };
  }
}

function buildSkirtFlareSolver(mesh) {
  const bones = mesh.skeleton.bones;
  const byName = new Map(bones.map((b) => [b.name, b]));
  const pelvis = byName.get('下半身') || byName.get('腰') || byName.get('センター');
  const lThigh = byName.get('左足D') || byName.get('左足');
  const lKnee = byName.get('左ひざD') || byName.get('左ひざ');
  const rThigh = byName.get('右足D') || byName.get('右足');
  const rKnee = byName.get('右ひざD') || byName.get('右ひざ');
  if (!pelvis || !lThigh || !lKnee || !rThigh || !rKnee) return null;

  mesh.updateMatrixWorld(true);
  const pelvisWorld = new THREE.Vector3();
  pelvis.getWorldPosition(pelvisWorld);

  // Detect top-ring skirt bones (works across SakurabaEma, Tda Miku, Tda Teto, Pekora, etc.)
  const topSkirtRe = /^(Skt|Skirt|スカート|裙)_?0_/i;
  const panels = [];
  for (const b of bones) {
    if (!topSkirtRe.test(b.name)) continue;
    const wp = new THREE.Vector3();
    b.getWorldPosition(wp);
    const rx = wp.x - pelvisWorld.x;
    const rz = wp.z - pelvisWorld.z;
    const len = Math.hypot(rx, rz);
    if (len < 1e-4) continue;
    const nx = rx / len;
    const nz = rz / len;
    // Outward flare axis: cross((-nz, 0, nx), (0, -1, 0)) = (+nx, 0, +nz) -> swings downward skirt OUTWARD!
    const axis = new THREE.Vector3(-nz, 0, nx).normalize();
    const child = b.children.find((c) => c.isBone) || null;
    panels.push({
      bone: b,
      child,
      bindQuat: b.quaternion.clone(),
      childBindQuat: child ? child.quaternion.clone() : null,
      nx,
      nz,
      axis,
    });
  }
  if (panels.length === 0) return null;
  return { pelvis, lThigh, lKnee, rThigh, rKnee, panels };
}

const _tmpV1 = new THREE.Vector3();
const _tmpV2 = new THREE.Vector3();
const _tmpInvQ = new THREE.Quaternion();
const _tmpFlareQ = new THREE.Quaternion();

function updateSkirtFlare(solver) {
  if (!solver) return;
  const { pelvis, lThigh, lKnee, rThigh, rKnee, panels } = solver;
  pelvis.getWorldQuaternion(_tmpInvQ).invert();

  // Compute pelvis-local unit thigh directions for left and right legs
  lThigh.getWorldPosition(_tmpV1);
  lKnee.getWorldPosition(_tmpV2);
  const lDir = _tmpV2.sub(_tmpV1).normalize().applyQuaternion(_tmpInvQ);

  rThigh.getWorldPosition(_tmpV1);
  rKnee.getWorldPosition(_tmpV2);
  const rDir = _tmpV2.sub(_tmpV1).normalize().applyQuaternion(_tmpInvQ);

  for (let i = 0; i < panels.length; i++) {
    const p = panels[i];
    // How strongly either leg pushes outward along this skirt panel's radial vector (nx, nz)
    const lProj = lDir.x * p.nx + lDir.z * p.nz;
    const rProj = rDir.x * p.nx + rDir.z * p.nz;
    // Only panels on the same side (or front/back) react strongly to each leg
    const lWeight = p.nx >= -0.35 ? Math.max(0, lProj) : Math.max(0, lProj) * 0.35;
    const rWeight = p.nx <= 0.35 ? Math.max(0, rProj) : Math.max(0, rProj) * 0.35;
    const push = Math.max(lWeight, rWeight);

    // Subtle baseline clearance (0.09 rad) + dynamic collision flare up to 1.05 rad (~60 deg)
    const angle = 0.09 + Math.min(1.02, Math.max(0, push - 0.05) * 1.25);
    _tmpFlareQ.setFromAxisAngle(p.axis, angle);
    p.bone.quaternion.copy(p.bindQuat).premultiply(_tmpFlareQ);

    if (p.child && p.childBindQuat) {
      _tmpFlareQ.setFromAxisAngle(p.axis, angle * 0.32);
      p.child.quaternion.copy(p.childBindQuat).premultiply(_tmpFlareQ);
    }
  }
}

function applyPoseAtTime(av, t, force = false) {
  if (!av || !av.action) return;
  if (!force && Math.abs(t - av.lastTime) < 1e-4) return;
  av.lastTime = t;

  // 1. Reset ONLY grant-driven deform bones back to bind pose (animated bones are overwritten directly by mixer)
  for (let i = 0; i < av.grantSnapshots.length; i++) {
    const s = av.grantSnapshots[i];
    s.bone.position.copy(s.pos);
    s.bone.quaternion.copy(s.quat);
  }

  // 2. Evaluate VMD tracks cleanly at exact timestamp t
  av.mixer.setTime(t);
  av.mesh.updateMatrixWorld(true);

  // 3. Apply MMD GrantSolver once for this frame
  if (av.grantSolver) {
    av.grantSolver.update();
    av.mesh.updateMatrixWorld(true);
  }

  // 4. Apply lightweight procedural skirt-leg collision flare (reduces cloth clipping cleanly!)
  if (av.skirtSolver) {
    updateSkirtFlare(av.skirtSolver);
    av.mesh.updateMatrixWorld(true);
  }
}

function applyStageLayout() {
  if (currentMode === 'compare') {
    compareOverlays.classList.remove('hidden');
    blindOverlays.classList.add('hidden');
    for (const cond of CONDITION_ORDER) {
      stageGroups[cond].visible = true;
      stageGroups[cond].position.set(STAGE_X[cond], 0, 0);
    }
    setCameraPreset('front');
  } else {
    compareOverlays.classList.add('hidden');
    blindOverlays.classList.remove('hidden');
    stageGroups.fixed.visible = false;
    const swap = Math.random() < 0.5;
    blindPair = swap
      ? { left: 'audio_style', right: 'beat_only' }
      : { left: 'beat_only', right: 'audio_style' };
    stageGroups[blindPair.left].visible = true;
    stageGroups[blindPair.right].visible = true;
    stageGroups[blindPair.left].position.set(-11.5, 0, 0);
    stageGroups[blindPair.right].position.set(11.5, 0, 0);
    blindProgress.textContent = `Trial ${blindIdx + 1} / ${manifest.cases.length}`;
    camera.position.set(0, 13.0, 44);
    controls.target.set(0, 10.6, 0);
    controls.update();
  }
}

function renderSpecPills(spec) {
  if (!spec) {
    specPills.innerHTML = '';
    return;
  }
  const pills = [
    `model: ${spec.model_id || spec.compiler_backend}`,
    `phase: ${spec.beat_phase_offset_ms >= 0 ? '+' : ''}${spec.beat_phase_offset_ms}ms`,
    `warp: ${spec.accent_warp_strength.toFixed(2)}`,
    `blend: ${spec.transition_frames}f (${spec.transition_easing})`,
    `sharpGain: ${spec.sharpness_gain.toFixed(2)}`,
  ];
  specPills.innerHTML = pills.map((p) => `<span class="spec-pill">${p}</span>`).join('');
}

function renderMetricsHud(caseData) {
  for (const cond of CONDITION_ORDER) {
    const el = document.getElementById(`metrics-${cond}`);
    const cdata = caseData.conditions[cond];
    if (!el || !cdata) continue;
    const m = cdata.metrics;
    el.innerHTML = `
      <span>BAS: <strong>${m.bas.toFixed(3)}</strong></span>
      <span>Hit@100: <strong>${(m.beat_hit_rate_100ms * 100).toFixed(0)}%</strong></span>
      <span>TrJerk: <strong>${m.transition_jerk_mean.toFixed(0)}</strong></span>
      <span>Slide: <strong>${m.foot_sliding_cm_s.toFixed(1)}</strong>cm/s</span>
      <span>Style: <strong>${(m.genre_affinity_mean * 100).toFixed(0)}%</strong></span>
      <span>Sharp: <strong>${m.realized_sharpness.toFixed(1)}</strong></span>
    `;
  }
}

function renderBeatTicks(caseData) {
  beatMarkers.innerHTML = '';
  const dur = caseData.duration_sec || 16;
  for (const bt of caseData.beat_times || []) {
    const pct = Math.max(0, Math.min(100, (bt / dur) * 100));
    const tick = document.createElement('div');
    tick.className = 'beat-tick';
    tick.style.left = `${pct}%`;
    beatMarkers.appendChild(tick);
  }
}

async function loadCase(caseData) {
  currentCase = caseData;
  audioPlayer.pause();
  btnPlay.textContent = '▶ Play';
  loadingOverlay.classList.remove('hidden');
  loadingText.textContent = `Loading VMD motions for "${caseData.instruction}"...`;

  promptText.textContent = `"${caseData.instruction}"`;
  trackMeta.textContent = `${caseData.music_id} · ${caseData.genre_name} · ${caseData.bpm.toFixed(1)} BPM · ${caseData.duration_sec.toFixed(1)}s`;
  renderSpecPills(caseData.spec);
  renderMetricsHud(caseData);
  renderBeatTicks(caseData);

  scrubber.max = String(caseData.duration_sec);
  scrubber.value = '0';
  audioPlayer.src = assetUrl(caseData.audio_url);
  audioPlayer.currentTime = 0;

  for (const cond of CONDITION_ORDER) {
    const cdata = caseData.conditions[cond];
    const av = avatars[cond];
    av.mixer.stopAllAction();
    if (av.action) {
      av.mixer.uncacheClip(av.action.getClip());
      av.action = null;
    }
    const clip = await loadVmdPromise(assetUrl(cdata.vmd_url), av.mesh);
    const action = av.mixer.clipAction(clip);
    action.setLoop(THREE.LoopRepeat, Infinity);
    action.play();
    av.action = action;
    av.lastTime = -1;
    applyPoseAtTime(av, 0, true);
  }

  applyStageLayout();
  updateTimelineLabels(0);
  loadingOverlay.classList.add('hidden');
}

function updateTimelineLabels(t) {
  if (!currentCase) return;
  for (const cond of CONDITION_ORDER) {
    const tl = currentCase.conditions[cond]?.timeline || [];
    const active = tl.find((seg) => t >= seg.start_sec && t <= seg.end_sec) || tl[tl.length - 1];
    const el = document.getElementById(`clip-${cond}`);
    if (el && active) {
      el.textContent = `Phrase #${active.phrase_index + 1}: ${active.genre_name} (${active.clip_id})`;
    }
  }
}

function updateBeatPulse(t) {
  if (!currentCase || !currentCase.beat_times) return;
  let minDist = 999;
  for (const bt of currentCase.beat_times) {
    const d = Math.abs(t - bt);
    if (d < minDist) minDist = d;
  }
  const pulse = Math.exp(-(minDist * minDist) / (2 * 0.065 * 0.065));
  for (const cond of CONDITION_ORDER) {
    const ring = beatRings[cond];
    const s = 1.0 + 0.14 * pulse;
    ring.scale.set(s, s, 1);
    ring.material.opacity = 0.35 + 0.65 * pulse;
  }
}

function setCameraPreset(preset) {
  document.querySelectorAll('.cam-btn').forEach((b) => b.classList.remove('active'));
  if (preset === 'front') {
    document.getElementById('btn-cam-front').classList.add('active');
    camera.position.set(0, 13.5, 56);
    controls.target.set(0, 11.2, 0);
  } else if (preset === 'angle') {
    document.getElementById('btn-cam-angle').classList.add('active');
    camera.position.set(28, 18.5, 46);
    controls.target.set(0, 10.6, 0);
  } else if (preset === 'close') {
    document.getElementById('btn-cam-close').classList.add('active');
    camera.position.set(STAGE_X.audio_style, 12.2, 34);
    controls.target.set(STAGE_X.audio_style, 11.0, 0);
  }
  controls.update();
}

// Event listeners
btnPlay.addEventListener('click', async () => {
  if (audioPlayer.paused) {
    await audioPlayer.play();
    btnPlay.textContent = '⏸ Pause';
  } else {
    audioPlayer.pause();
    btnPlay.textContent = '▶ Play';
  }
});

btnRestart.addEventListener('click', () => {
  audioPlayer.currentTime = 0;
  scrubber.value = '0';
  for (const cond of CONDITION_ORDER) applyPoseAtTime(avatars[cond], 0);
});

scrubber.addEventListener('input', () => {
  const t = parseFloat(scrubber.value);
  audioPlayer.currentTime = t;
  for (const cond of CONDITION_ORDER) applyPoseAtTime(avatars[cond], t);
  updateTimelineLabels(t);
});

audioPlayer.addEventListener('ended', () => {
  audioPlayer.currentTime = 0;
  audioPlayer.play();
});

modelSelect.addEventListener('change', async () => {
  const mk = modelSelect.value;
  await initAvatars(mk);
  if (currentCase) await loadCase(currentCase);
});

caseSelect.addEventListener('change', () => {
  const idx = parseInt(caseSelect.value, 10);
  blindIdx = idx;
  loadCase(manifest.cases[idx]);
});

document.getElementById('btn-cam-front').addEventListener('click', () => setCameraPreset('front'));
document.getElementById('btn-cam-angle').addEventListener('click', () => setCameraPreset('angle'));
document.getElementById('btn-cam-close').addEventListener('click', () => setCameraPreset('close'));

tabCompare.addEventListener('click', () => {
  currentMode = 'compare';
  tabCompare.classList.add('active');
  tabBlind.classList.remove('active');
  applyStageLayout();
});

tabBlind.addEventListener('click', () => {
  currentMode = 'blind';
  tabBlind.classList.add('active');
  tabCompare.classList.remove('active');
  applyStageLayout();
});

function buildBlindPayload() {
  const raterId = (raterIdInput?.value || 'Rater-1').trim() || 'Rater-1';
  const wins = blindVotes.reduce((acc, v) => {
    acc[v.winner_condition] = (acc[v.winner_condition] || 0) + 1;
    return acc;
  }, {});
  return {
    rater_id: raterId,
    submitted_at: new Date().toISOString(),
    total_votes: blindVotes.length,
    summary_wins: wins,
    votes: blindVotes,
  };
}

function showBlindResultsModal() {
  const payload = buildBlindPayload();
  const txt = JSON.stringify(payload, null, 2);
  doneJsonBox.value = txt;
  doneSummary.textContent = `Recorded ${payload.total_votes} / ${manifest.cases.length} blinded trials for "${payload.rater_id}". Click "Copy Results to Clipboard" and paste it back on WeChat, or download the JSON file!`;
  doneModal.classList.remove('hidden');
}

function recordBlindVote(choice) {
  const winner =
    choice === 'tie' ? 'tie' : choice === 'A' ? blindPair.left : blindPair.right;
  // Replace if rater re-votes same case, otherwise append
  const existingIdx = blindVotes.findIndex((v) => v.case_id === currentCase.case_id);
  const rec = {
    case_id: currentCase.case_id,
    music_id: currentCase.music_id,
    instruction: currentCase.instruction,
    left_condition: blindPair.left,
    right_condition: blindPair.right,
    choice,
    winner_condition: winner,
    timestamp: new Date().toISOString(),
  };
  if (existingIdx >= 0) blindVotes[existingIdx] = rec;
  else blindVotes.push(rec);

  if (blindVotes.length >= manifest.cases.length) {
    audioPlayer.pause();
    btnPlay.textContent = '▶ Play';
    showBlindResultsModal();
    return;
  }
  blindIdx = (blindIdx + 1) % manifest.cases.length;
  caseSelect.value = String(blindIdx);
  loadCase(manifest.cases[blindIdx]).then(() => {
    audioPlayer.play().then(() => { btnPlay.textContent = '⏸ Pause'; }).catch(() => {});
  });
}

document.getElementById('vote-a').addEventListener('click', () => recordBlindVote('A'));
document.getElementById('vote-b').addEventListener('click', () => recordBlindVote('B'));
document.getElementById('vote-tie').addEventListener('click', () => recordBlindVote('tie'));
document.getElementById('export-votes').addEventListener('click', showBlindResultsModal);
document.getElementById('btn-close-modal').addEventListener('click', () => doneModal.classList.add('hidden'));
document.getElementById('btn-copy-json').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(doneJsonBox.value);
    document.getElementById('btn-copy-json').textContent = 'Copied! Paste on WeChat';
    setTimeout(() => { document.getElementById('btn-copy-json').textContent = 'Copy Results to Clipboard'; }, 2500);
  } catch {
    doneJsonBox.select();
    document.execCommand('copy');
  }
});
document.getElementById('btn-dl-json').addEventListener('click', () => {
  const payload = buildBlindPayload();
  const safeName = payload.rater_id.replace(/[^a-zA-Z0-9_-]/g, '_');
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `blind_votes_${safeName}_${Date.now()}.json`;
  a.click();
});

function resize() {
  const rect = canvas.parentElement.getBoundingClientRect();
  camera.aspect = rect.width / Math.max(1, rect.height);
  camera.updateProjectionMatrix();
  renderer.setSize(rect.width, rect.height, false);
}
window.addEventListener('resize', resize);

let smoothTime = 0;
let lastRafMs = performance.now();

function animate(nowMs = performance.now()) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, Math.max(0, (nowMs - lastRafMs) / 1000));
  lastRafMs = nowMs;

  if (currentCase) {
    const dur = currentCase.duration_sec || 16;
    if (!audioPlayer.paused) {
      // Smooth high-refresh clock phase-locked gently to audioPlayer.currentTime (eliminates audio timer stutter!)
      smoothTime += dt;
      const audioT = audioPlayer.currentTime || 0;
      if (Math.abs(smoothTime - audioT) > 0.08) {
        smoothTime = audioT;
      } else {
        smoothTime += (audioT - smoothTime) * 0.15;
      }
      smoothTime = Math.max(0, Math.min(dur, smoothTime));
      scrubber.value = String(smoothTime);
    } else {
      smoothTime = audioPlayer.currentTime || 0;
    }

    timeDisplay.textContent = `${smoothTime.toFixed(2)}s / ${dur.toFixed(2)}s`;
    for (const cond of CONDITION_ORDER) {
      if (avatars[cond]?.action) {
        applyPoseAtTime(avatars[cond], smoothTime);
      }
    }
    updateBeatPulse(smoothTime);
    updateTimelineLabels(smoothTime);
  }
  controls.update();
  renderer.render(scene, camera);
}

async function boot() {
  if (isStrictBlindUrl) {
    document.body.classList.add('strict-blind');
    tabBlind.classList.add('active');
    tabCompare.classList.remove('active');
  }
  resize();
  animate();
  const resp = await fetch(assetUrl('/demo_manifest.json'));
  manifest = await resp.json();

  manifest.cases.forEach((c, idx) => {
    const opt = document.createElement('option');
    opt.value = String(idx);
    opt.textContent = `#${idx + 1} [${c.music_id}] "${c.instruction}" (${c.bpm.toFixed(0)} BPM)`;
    caseSelect.appendChild(opt);
  });

  await initAvatars(currentModelKey);
  await loadCase(manifest.cases[0]);
}

boot().catch((err) => {
  console.error(err);
  loadingText.textContent = `Error: ${err.message}`;
});
