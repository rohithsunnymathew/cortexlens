// Connects to the cortexlens server over a websocket. If there is no server
// (opened as a static page), falls back to a built-in synthetic model so the
// viewer always has something to show.

const REPLIES = [
  'Neurons in a language model are not like biological neurons, but watching them fire still tells a story: early layers react to surface features, middle layers build meaning, and late layers decide what comes next.',
  'Each token travels up through the layers. In a mixture of experts model a small router picks a few specialists per layer, and a looped model sends the signal back through the same stack again to refine its answer.',
  'Prompt injection works because instructions and data share one channel. Defences layer input filtering, privilege separation and output monitoring rather than trusting any single control.',
];

function hash(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class DemoModel {
  // shaped like Inkling-2-Mini: 24 layers, layers 6-17 looped 3x, 128 experts (top-8)
  constructor() {
    this.loop = { start: 6, end: 18, passes: 3 };
    this.info = {
      type: 'model', name: 'demo · synthetic Inkling-shaped looped MoE', backend: 'demo', n_layers: 24,
      neuron_dim: 128 * 1152, neuron_source: 'expert_mlp', n_experts: 128, experts_per_token: 8, max_loops: 3,
      notes: 'Synthetic activations. Run `cortexlens run --model <model>` to watch a real model.',
    };
  }
  schedule() {
    const { start, end, passes } = this.loop, L = this.info.n_layers, seq = [];
    for (let l = 0; l < start; l++) seq.push([l, 0]);
    for (let p = 0; p < passes; p++) for (let l = start; l < end; l++) seq.push([l, p]);
    for (let l = end; l < L; l++) seq.push([l, 0]);
    return seq;
  }
  records(tok) {
    const { n_layers: L, n_experts: E, experts_per_token: K } = this.info;
    const FF = 1152;
    const word = tok.trim().toLowerCase() || '·';
    const concept = hash('c' + word) % 64;
    return this.schedule().map(([layer, loop], order) => {
      const r = rng(hash(`${word}|${layer}|${loop}`));
      const depth = layer / (L - 1);
      const experts = new Map();
      const pref = (concept * 7 + layer * 3 + loop * 17) % E;
      experts.set(pref, 1 + r());
      while (experts.size < K) experts.set((pref + 1 + Math.floor(r() * 24) * (r() < 0.5 ? 1 : 5)) % E, r() ** 2);
      const total = [...experts.values()].reduce((a, b) => a + b, 0);
      const ex = [...experts].map(([e, w]) => [e, w / total]);
      const neurons = [];
      for (const [e, w] of ex) {
        const n = Math.max(2, Math.round(48 * w));
        for (let i = 0; i < n; i++) neurons.push([e * FF + Math.floor(r() * FF), (0.3 + 0.7 * r()) * (0.5 + w)]);
      }
      const peak = Math.max(...neurons.map((n) => n[1])) || 1;
      neurons.forEach((n) => (n[1] /= peak));
      const strength = Math.max(0.05, Math.min(1, 0.35 + 0.5 * (1 - Math.abs(depth - 0.55) * 1.6) * (0.8 + 0.4 * r()) + 0.08 * loop));
      return { layer, loop, order, neurons, experts: ex, strength };
    });
  }
}

export class Stream {
  constructor({ onModel, onStep, onDone, onError, onMode }) {
    Object.assign(this, { onModel, onStep, onDone, onError, onMode });
    this.mode = 'connecting';
    this.timer = null;
  }

  connect() {
    const params = new URLSearchParams(location.search);
    const url = params.get('ws') || (location.protocol.startsWith('http') ? `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws` : null);
    if (!url || params.has('demo')) return this._demo();
    let opened = false;
    try {
      this.ws = new WebSocket(url);
    } catch {
      return this._demo();
    }
    const fallback = setTimeout(() => !opened && (this.ws.close(), this._demo()), 2500);
    this.ws.onopen = () => { opened = true; clearTimeout(fallback); this._setMode('live'); };
    this.ws.onerror = () => { if (!opened) { clearTimeout(fallback); this._demo(); } };
    this.ws.onclose = () => { if (opened) { this._setMode('offline'); this.onError?.('Connection to the model server closed.'); } };
    this.ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'model') this.onModel?.(msg);
      else if (msg.type === 'step') this.onStep?.(msg);
      else if (msg.type === 'done') this.onDone?.();
      else if (msg.type === 'error') this.onError?.(msg.message);
    };
  }

  _setMode(m) { this.mode = m; this.onMode?.(m); }

  _demo() {
    if (this.mode === 'demo') return;
    this.demo = new DemoModel();
    this._setMode('demo');
    this.onModel?.(this.demo.info);
  }

  generate(prompt, maxNew = 64, temperature = 0.7) {
    if (this.mode === 'live') return this.ws.send(JSON.stringify({ type: 'generate', prompt, max_new_tokens: maxNew, temperature }));
    if (this.mode !== 'demo') return;
    this.stop();
    const reply = REPLIES[hash(prompt) % REPLIES.length];
    const toks = (reply.match(/\s*[\w']+|\s*[^\w\s]/g) || []).slice(0, maxNew);
    let i = 0;
    const tick = () => {
      if (i >= toks.length) { this.timer = null; return this.onDone?.(); }
      const t = toks[i];
      this.onStep?.({ type: 'step', token_index: i, token_id: hash(t) % 50000, text: t, records: this.demo.records(t) });
      i++;
      this.timer = setTimeout(tick, 230);
    };
    this.timer = setTimeout(tick, 150);
  }

  stop() {
    if (this.mode === 'live') return this.ws.send(JSON.stringify({ type: 'stop' }));
    if (this.timer) { clearTimeout(this.timer); this.timer = null; this.onDone?.(); }
  }
}
