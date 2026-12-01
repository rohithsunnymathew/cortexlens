import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { Brain, loopHue, LOOP_HUES } from './brain.js';
import { Stream } from './stream.js';

const $ = (id) => document.getElementById(id);
const canvas = $('scene');

// ---------------------------------------------------------------- renderer
const pr = Math.min(window.devicePixelRatio, 2);
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(pr);
renderer.setSize(innerWidth, innerHeight);
renderer.setClearColor(0x03040a, 1);

const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x03040a, 0.006);
const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.1, 500);
camera.position.set(26, 9, 30);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.autoRotate = true;
controls.autoRotateSpeed = 0.45;
controls.minDistance = 6;
controls.maxDistance = 120;

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 1.15, 0.65, 0.02);
composer.addPass(bloom);
composer.addPass(new OutputPass());

const brain = new Brain(scene, pr);

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
  composer.setSize(innerWidth, innerHeight);
  bloom.setSize(innerWidth, innerHeight);
});

// ---------------------------------------------------------------- state & UI
let info = null;
let generating = false;
const steps = [];
let speed = 1;
const toast = (msg, ms = 2600) => {
  const t = $('toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(toast.h);
  toast.h = setTimeout(() => t.classList.remove('show'), ms);
};

function setModel(m) {
  const changed = !info || ['n_layers', 'n_experts', 'neuron_dim'].some((k) => info[k] !== m[k]);
  info = m;
  $('model-name').textContent = m.name;
  const src = { mlp: 'MLP neurons', expert_mlp: 'expert neurons', residual: 'residual dims' }[m.neuron_source] || 'dims';
  const bits = [`${m.n_layers} layers`, `${m.neuron_dim.toLocaleString()} ${src}`];
  if (m.n_experts) bits.push(`${m.n_experts} experts · top-${m.experts_per_token}`);
  if (m.max_loops > 1) bits.push(`${m.max_loops} loop passes`);
  $('model-stats').textContent = bits.join('  ·  ');
  legend();
  if (changed) {
    const { height } = brain.build(m);
    controls.target.set(0, 0, 0);
    const d = Math.max(32, height * 1.1 + 14) * (innerWidth < innerHeight ? 1.5 : 1);
    camera.position.set(1, 0.85, 1.1).setLength(d);
    heat.reset();
  }
}

function legend() {
  const rows = [];
  const loops = Math.max(1, info?.max_loops || 1);
  for (let l = 0; l < Math.min(loops, LOOP_HUES.length); l++) {
    rows.push(`<div><i style="color:hsl(${loopHue(l) * 360},80%,62%)"></i>${loops > 1 ? `loop pass ${l + 1}` : 'neuron firing'}</div>`);
  }
  if (info?.n_experts) rows.push(`<div><i style="color:#fff;background:conic-gradient(red,yellow,lime,cyan,blue,magenta,red)"></i>experts (colour = expert id)</div>`);
  const what = { residual: 'residual stream dim', expert_mlp: 'expert neuron (grouped by expert)' }[info?.neuron_source] || 'MLP neuron';
  rows.push(`<div><i style="color:#7aa2ff;opacity:.5"></i>${what} (resting)</div>`);
  $('legend').innerHTML = rows.join('');
}

function setMode(mode) {
  const el = $('conn');
  el.className = 'pill ' + (mode === 'live' ? 'live' : mode === 'demo' ? 'demo' : '');
  el.textContent = mode === 'live' ? '● live' : mode === 'demo' ? 'demo' : mode;
  if (mode === 'demo') {
    toast('Demo mode: synthetic looped MoE. Run cortexlens for a real model.', 4200);
    setTimeout(() => !generating && !steps.length && start(), 900);
  }
}

function addToken(step) {
  const tokens = $('tokens');
  tokens.querySelector('.hint')?.remove();
  const el = document.createElement('span');
  el.className = 'tok';
  el.textContent = step.text || '∅';
  el.title = `token ${step.token_index} · id ${step.token_id}`;
  el.onclick = () => {
    brain.clearQueue();
    brain.play(step, speed * 0.6, { full: true });
    markActive(el);
  };
  tokens.appendChild(el);
  tokens.scrollTop = tokens.scrollHeight;
  step.el = el;
  return el;
}
function markActive(el) {
  document.querySelectorAll('.tok.active').forEach((x) => x.classList.remove('active'));
  el?.classList.add('active');
}

const stream = new Stream({
  onModel: setModel,
  onMode: setMode,
  onStep: (s) => {
    steps.push(s);
    const el = addToken(s);
    brain.play(s, speed);
    markActive(el);
  },
  onDone: () => setGenerating(false),
  onError: (m) => { toast('⚠ ' + m, 5000); setGenerating(false); },
});

function setGenerating(on) {
  generating = on;
  $('go').textContent = on ? 'Stop' : 'Generate';
  $('go').classList.toggle('stop', on);
}

let run = null; // what was asked, kept for export
function start() {
  const prompt = $('prompt').value.trim();
  if (!prompt) return;
  steps.length = 0;
  $('tokens').innerHTML = '';
  heat.reset();
  setGenerating(true);
  const maxNew = Number($('max-tokens').value) || 64;
  const t = $('temp').value === '' ? 0.7 : Math.max(0, Number($('temp').value));
  run = { prompt, temperature: t, max_new_tokens: maxNew, started: new Date().toISOString() };
  stream.generate(prompt, maxNew, t);
}

// ---------------------------------------------------------------- export
$('export').onclick = () => {
  if (!steps.length || !info) return toast('Generate something first, then export it.');
  const data = {
    format: 'cortexlens-run/1',
    model: info,
    ...run,
    text: steps.map((s) => s.text).join(''),
    steps: steps.map(({ token_index, token_id, text, records }) => ({ token_index, token_id, text, records })),
  };
  const slug = (info.name || 'model').replace(/[^\w.-]+/g, '_').slice(0, 40);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: 'application/json' }));
  a.download = `run-${slug}-${Date.now()}.json`;
  a.click();
  toast(`Exported ${steps.length} tokens. Compare two runs with: cortexlens compare a.json b.json`, 4500);
};

$('prompt-form').addEventListener('submit', (e) => {
  e.preventDefault();
  generating ? stream.stop() : start();
});

document.querySelectorAll('#layout button').forEach((b) => (b.onclick = () => {
  document.querySelectorAll('#layout button').forEach((x) => x.classList.toggle('on', x === b));
  brain.setLayout(b.dataset.layout);
}));
$('speed').oninput = (e) => (speed = Number(e.target.value));
$('glow').oninput = (e) => (bloom.strength = Number(e.target.value));
$('syn').oninput = (e) => (brain.synapseLevel = Number(e.target.value));
$('rotate').onclick = (e) => {
  controls.autoRotate = !controls.autoRotate;
  e.currentTarget.classList.toggle('on', controls.autoRotate);
};

// keyboard: space = replay last token, o = toggle orb, r = rotate
addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT') return;
  if (e.key === 'o') document.querySelector(`#layout button[data-layout="${brain.morphTo ? 'tower' : 'orb'}"]`).click();
  if (e.key === 'r') $('rotate').click();
  if (e.key === ' ' && steps.length) { e.preventDefault(); steps[steps.length - 1].el?.click(); }
});

// ---------------------------------------------------------------- recording
let recorder = null;
$('record').onclick = (e) => {
  const btn = e.currentTarget;
  if (recorder) return recorder.stop();
  const type = ['video/webm;codecs=vp9', 'video/webm', 'video/mp4'].find((t) => window.MediaRecorder?.isTypeSupported(t));
  if (!type) return toast('Recording is not supported in this browser');
  const chunks = [];
  recorder = new MediaRecorder(canvas.captureStream(60), { mimeType: type, videoBitsPerSecond: 12e6 });
  recorder.ondataavailable = (ev) => ev.data.size && chunks.push(ev.data);
  recorder.onstop = () => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob(chunks, { type }));
    a.download = `cortexlens-${Date.now()}.${type.includes('mp4') ? 'mp4' : 'webm'}`;
    a.click();
    recorder = null;
    btn.classList.remove('rec');
    btn.textContent = '● Rec';
  };
  recorder.start(250);
  btn.classList.add('rec');
  btn.textContent = '■ Stop';
};

// ---------------------------------------------------------------- heatmap
const heat = {
  ctx: $('heat').getContext('2d'),
  reset() {
    this.rows = info?.n_layers || 1;
    this.cols = info?.n_experts || 48;
    this.v = new Float32Array(this.rows * this.cols);
    this.h = new Float32Array(this.rows * this.cols);
    $('heat-title').textContent = info?.n_experts ? 'Routing · layer × expert' : 'Activity · layer × neuron band';
    $('heat-axis-r').textContent = info?.n_experts ? `${this.cols} experts →` : 'neuron bands →';
  },
  fire(r) {
    if (!this.v || r.layer >= this.rows) return;
    const row = r.layer * this.cols;
    const hue = loopHue(r.loop);
    if (info.n_experts && r.experts) {
      for (const [e, w] of r.experts) if (e < this.cols) { this.v[row + e] = Math.max(this.v[row + e], 0.35 + 0.65 * w); this.h[row + e] = hue; }
    } else {
      for (const [idx, val] of r.neurons) {
        const c = Math.min(this.cols - 1, Math.floor((idx * this.cols) / info.neuron_dim));
        this.v[row + c] = Math.max(this.v[row + c], val * (0.4 + 0.6 * r.strength));
        this.h[row + c] = hue;
      }
    }
  },
  draw(dt) {
    if (!this.v) return;
    const { ctx } = this, W = 232, H = 150;
    ctx.fillStyle = 'rgba(3,4,10,0.55)';
    ctx.fillRect(0, 0, W, H);
    const cw = W / this.cols, ch = H / this.rows, k = Math.exp(-dt * 2.2);
    for (let r = 0; r < this.rows; r++) for (let c = 0; c < this.cols; c++) {
      const i = r * this.cols + c, v = this.v[i];
      if (v < 0.01) continue;
      ctx.fillStyle = `hsla(${this.h[i] * 360},85%,${45 + 25 * v}%,${Math.min(1, v * 1.2)})`;
      ctx.fillRect(c * cw, H - (r + 1) * ch, Math.max(1, cw - 0.5), Math.max(1, ch - 0.5));
      this.v[i] = v * k;
    }
  },
};

// readout of what is firing right now
let lastFire = null;
brain.onFire = (r) => {
  heat.fire(r);
  lastFire = r;
};
function readout() {
  const el = $('readout');
  if (!lastFire || !info) return (el.innerHTML = '');
  const r = lastFire;
  const parts = [`layer <b>${String(r.layer).padStart(2, ' ')}</b>/${info.n_layers - 1}`];
  if (info.max_loops > 1) parts.push(`loop <b>${r.loop + 1}</b>`);
  if (r.experts) parts.push(`experts <b>${r.experts.map((e) => e[0]).join(', ')}</b>`);
  parts.push(`activity <b>${(r.strength ?? 0).toFixed(2)}</b>`);
  el.innerHTML = parts.join('   ');
}

// gentle idle shimmer so the brain never looks dead
let idle = 0;
function ambient(dt) {
  if (!brain.info || brain.queue.length) return (idle = 0);
  idle += dt;
  if (idle < 1.5) return;
  const n = brain.nAct.length;
  for (let k = 0; k < 6; k++) {
    const g = Math.floor(Math.random() * n);
    brain.nAct[g] = Math.max(brain.nAct[g], 0.25 + Math.random() * 0.3);
    brain.nHue[g] = LOOP_HUES[0];
  }
}

// ---------------------------------------------------------------- loop
const clock = new THREE.Timer();
let hAcc = 0;
renderer.setAnimationLoop(() => {
  clock.update();
  const dt = Math.min(clock.getDelta(), 0.1);
  ambient(dt);
  brain.update(dt);
  controls.update();
  composer.render();
  hAcc += dt;
  if (hAcc > 1 / 30) { heat.draw(hAcc); readout(); hAcc = 0; }
});

stream.connect();
window.cortexlens = { brain, stream, camera, controls, bloom }; // handy for debugging & screenshots
