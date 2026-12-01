// The 3D "brain": layers of glowing neurons, expert constellations, synapses,
// a travelling signal comet and loop ripples. Knows nothing about models;
// it just renders ModelInfo + Step events from the wire format.
import * as THREE from 'three';

export const LOOP_HUES = [0.52, 0.78, 0.09, 0.32, 0.94, 0.62];
export const loopHue = (l) => LOOP_HUES[l % LOOP_HUES.length];
const GOLDEN = Math.PI * (3 - Math.sqrt(5));
const TAU = Math.PI * 2;

const POINT_VERT = /* glsl */ `
  attribute vec3 posA; attribute vec3 posB;
  attribute float act; attribute float hue; attribute float seed; attribute float tint;
  uniform float uMorph, uTime, uSize, uPR, uBase;
  varying float vAct; varying float vHue; varying float vTint; varying float vTw; varying float vRest;
  void main() {
    vRest = mix(1.0, 0.45, uMorph);
    vec3 p = mix(posA, posB, uMorph);
    p += normalize(p + 1e-4) * 0.05 * sin(uTime * 0.8 + seed * 6.283);
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    vTw = 0.7 + 0.3 * sin(uTime * 1.7 + seed * 40.0);
    vAct = act; vHue = hue; vTint = tint;
    gl_PointSize = uSize * (uBase * vTw * mix(1.0, 0.75, uMorph) + act * 4.0) * uPR * (160.0 / max(1.0, -mv.z));
    gl_Position = projectionMatrix * mv;
  }`;

const POINT_FRAG = /* glsl */ `
  varying float vAct; varying float vHue; varying float vTint; varying float vTw; varying float vRest;
  uniform float uDim, uExpert;
  vec3 hsv(float h, float s, float v) {
    vec3 k = clamp(abs(mod(h * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);
    return v * mix(vec3(1.0), k, s);
  }
  void main() {
    float d = length(gl_PointCoord - 0.5);
    if (d > 0.5) discard;
    float core = smoothstep(0.5, 0.0, d);
    float glow = pow(core, 1.7);
    float a = clamp(vAct, 0.0, 1.0);
    vec3 base = mix(vec3(0.09, 0.2, 0.42), vec3(0.32, 0.12, 0.5), vTint);
    base = mix(base, hsv(vHue, 0.65, 0.55), uExpert) * uDim * vTw;
    vec3 hot = hsv(vHue, 0.7, 1.0) * 1.7;
    vec3 col = mix(base, hot, a) + vec3(1.0) * pow(a, 3.0) * pow(core, 4.0) * 1.2;
    float alpha = glow * (0.32 * vRest + (1.0 - 0.32 * vRest) * clamp(a * 1.6, 0.0, 1.0));
    gl_FragColor = vec4(col * alpha, alpha);
  }`;

const LINE_VERT = /* glsl */ `
  attribute vec3 posA; attribute vec3 posB; attribute vec3 color;
  uniform float uMorph; varying vec3 vColor;
  void main() { vColor = color; gl_Position = projectionMatrix * modelViewMatrix * vec4(mix(posA, posB, uMorph), 1.0); }`;
const LINE_FRAG = /* glsl */ `
  uniform float uOpacity; varying vec3 vColor;
  void main() { gl_FragColor = vec4(vColor * uOpacity, 1.0); }`;

const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

function additive(extra = {}) {
  return { transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, ...extra };
}

export class Brain {
  constructor(scene, pixelRatio) {
    this.scene = scene;
    this.pr = pixelRatio;
    this.time = 0;
    this.clock = 0; // seconds, drives the schedule
    this.morph = 0;
    this.morphFrom = 0;
    this.morphTo = 0;
    this.morphT = 1;
    this.synapseLevel = 0.7;
    this.queue = [];
    this.waypoints = [];
    this.playEnd = 0;
    this.onFire = null; // (record, info) => void
    this.root = new THREE.Group();
    scene.add(this.root);
    this._stars();
    this._fx();
  }

  // ------------------------------------------------------------------ build

  build(info) {
    if (this.model) this.root.remove(this.model), this._dispose(this.model);
    this.info = info;
    const L = Math.max(1, info.n_layers);
    const D = (this.D = Math.max(220, Math.min(900, Math.floor(42000 / L))));
    const E = (this.E = info.n_experts || 0);
    this.L = L;
    this.model = new THREE.Group();
    this.root.add(this.model);

    const sp = (this.spacing = Math.min(1.15, 32 / Math.max(1, L - 1)));
    this.R = 6.2;
    this.yOf = (l) => (l - (L - 1) / 2) * sp;
    this.rhoOf = (l) => 3.6 + (10.5 * l) / Math.max(1, L - 1);

    // neurons
    const N = L * D;
    const posA = new Float32Array(N * 3), posB = new Float32Array(N * 3);
    const act = new Float32Array(N), hue = new Float32Array(N), seed = new Float32Array(N), tint = new Float32Array(N);
    for (let l = 0; l < L; l++) {
      const y = this.yOf(l), rho = this.rhoOf(l), t = l / Math.max(1, L - 1);
      for (let j = 0; j < D; j++) {
        const g = l * D + j;
        const r = this.R * Math.sqrt((j + 0.5) / D);
        const th = j * GOLDEN + l * 0.37;
        posA[g * 3] = r * Math.cos(th);
        posA[g * 3 + 1] = y - 0.22 * (r / this.R) ** 2 + (Math.random() - 0.5) * 0.05;
        posA[g * 3 + 2] = r * Math.sin(th);
        const yy = 1 - (2 * (j + 0.5)) / D, rr = Math.sqrt(1 - yy * yy), ph = j * GOLDEN + l * 0.71;
        posB[g * 3] = rho * rr * Math.cos(ph);
        posB[g * 3 + 1] = rho * yy;
        posB[g * 3 + 2] = rho * rr * Math.sin(ph);
        seed[g] = Math.random();
        tint[g] = t;
        hue[g] = LOOP_HUES[0];
      }
    }
    this.neurons = this._points({ posA, posB, act, hue, seed, tint }, { uSize: 1.0, uBase: 0.85, uDim: 0.9, uExpert: 0 });
    this.model.add(this.neurons);
    this.nAct = act; this.nHue = hue; this.nPosA = posA; this.nPosB = posB;

    // experts
    this.experts = null;
    if (E) {
      const M = L * E;
      const eA = new Float32Array(M * 3), eB = new Float32Array(M * 3);
      const eAct = new Float32Array(M), eHue = new Float32Array(M), eSeed = new Float32Array(M), eTint = new Float32Array(M);
      const dirs = [];
      for (let e = 0; e < E; e++) {
        const yy = 1 - (2 * (e + 0.5)) / E, rr = Math.sqrt(1 - yy * yy), ph = e * GOLDEN;
        dirs.push([rr * Math.cos(ph), yy, rr * Math.sin(ph)]);
      }
      for (let l = 0; l < L; l++) {
        for (let e = 0; e < E; e++) {
          const g = l * E + e, ang = (e / E) * TAU, rad = this.R + 1.7;
          eA[g * 3] = rad * Math.cos(ang); eA[g * 3 + 1] = this.yOf(l); eA[g * 3 + 2] = rad * Math.sin(ang);
          const rho = this.rhoOf(l) + 0.9;
          eB[g * 3] = dirs[e][0] * rho; eB[g * 3 + 1] = dirs[e][1] * rho; eB[g * 3 + 2] = dirs[e][2] * rho;
          eHue[g] = e / E; eSeed[g] = Math.random(); eTint[g] = 0;
        }
      }
      this.experts = this._points({ posA: eA, posB: eB, act: eAct, hue: eHue, seed: eSeed, tint: eTint },
        { uSize: 1.0, uBase: 2.8 * Math.min(1, Math.sqrt(16 / E)) + 0.4, uDim: 0.75, uExpert: 1 });
      this.model.add(this.experts);
      this.eAct = eAct; this.ePosA = eA; this.ePosB = eB;

      // pillars: same expert across layers
      const segs = (L - 1) * E;
      const pA = new Float32Array(segs * 6), pB = new Float32Array(segs * 6), pc = new Float32Array(segs * 6);
      const c = new THREE.Color();
      let s = 0;
      for (let l = 0; l < L - 1; l++) for (let e = 0; e < E; e++, s++) {
        const g0 = l * E + e, g1 = (l + 1) * E + e;
        pA.set(eA.subarray(g0 * 3, g0 * 3 + 3), s * 6); pA.set(eA.subarray(g1 * 3, g1 * 3 + 3), s * 6 + 3);
        pB.set(eB.subarray(g0 * 3, g0 * 3 + 3), s * 6); pB.set(eB.subarray(g1 * 3, g1 * 3 + 3), s * 6 + 3);
        c.setHSL(e / E, 0.7, 0.5);
        for (let k = 0; k < 2; k++) pc.set([c.r, c.g, c.b], s * 6 + k * 3);
      }
      this.pillars = this._lines(pA, pB, pc, 0.09 * Math.min(1, Math.sqrt(16 / E)));
      this.model.add(this.pillars);
    }

    // layer rings (tower: disc rims, orb: shell equators)
    const RS = 96, rs = L * RS;
    const rA = new Float32Array(rs * 6), rB = new Float32Array(rs * 6), rc = new Float32Array(rs * 6);
    for (let l = 0; l < L; l++) {
      const y = this.yOf(l), rho = this.rhoOf(l), t = l / Math.max(1, L - 1);
      const col = new THREE.Color().setHSL(0.58 + 0.17 * t, 0.7, 0.55);
      for (let k = 0; k < RS; k++) {
        const s = l * RS + k, a0 = (k / RS) * TAU, a1 = ((k + 1) / RS) * TAU;
        rA.set([this.R * Math.cos(a0), y - 0.22, this.R * Math.sin(a0), this.R * Math.cos(a1), y - 0.22, this.R * Math.sin(a1)], s * 6);
        rB.set([rho * Math.cos(a0), 0, rho * Math.sin(a0), rho * Math.cos(a1), 0, rho * Math.sin(a1)], s * 6);
        rc.set([col.r, col.g, col.b, col.r, col.g, col.b], s * 6);
      }
    }
    this.rings = this._lines(rA, rB, rc, 0.12);
    this.model.add(this.rings);

    this.prevTop = null;
    this.queue.length = 0;
    this.waypoints.length = 0;
    this.playEnd = this.clock;
    this._applyMorph();
    return { height: (L - 1) * sp, radius: this.R + 2 };
  }

  _points(attrs, uniforms) {
    const geo = new THREE.BufferGeometry();
    const n = attrs.act.length;
    geo.setAttribute('position', new THREE.BufferAttribute(attrs.posA, 3)); // for bounds only
    for (const [k, v] of Object.entries(attrs)) {
      const a = new THREE.BufferAttribute(v, v.length === n ? 1 : 3);
      if (k === 'act' || k === 'hue') a.setUsage(THREE.DynamicDrawUsage);
      geo.setAttribute(k, a);
    }
    geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e4);
    const mat = new THREE.ShaderMaterial(additive({
      vertexShader: POINT_VERT, fragmentShader: POINT_FRAG,
      uniforms: {
        uMorph: { value: 0 }, uTime: { value: 0 }, uPR: { value: this.pr },
        uSize: { value: uniforms.uSize }, uBase: { value: uniforms.uBase },
        uDim: { value: uniforms.uDim }, uExpert: { value: uniforms.uExpert },
      },
    }));
    const pts = new THREE.Points(geo, mat);
    pts.frustumCulled = false;
    return pts;
  }

  _lines(posA, posB, color, opacity) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(posA, 3));
    geo.setAttribute('posA', new THREE.BufferAttribute(posA, 3));
    geo.setAttribute('posB', new THREE.BufferAttribute(posB, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(color, 3));
    const mat = new THREE.ShaderMaterial(additive({
      vertexShader: LINE_VERT, fragmentShader: LINE_FRAG,
      uniforms: { uMorph: { value: 0 }, uOpacity: { value: opacity } },
    }));
    const lines = new THREE.LineSegments(geo, mat);
    lines.frustumCulled = false;
    lines.userData.opacity = opacity;
    return lines;
  }

  _dispose(obj) {
    obj.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
  }

  // ------------------------------------------------------------------ fx pools

  _stars() {
    const n = 2200, p = new Float32Array(n * 3), c = new Float32Array(n * 3);
    const col = new THREE.Color();
    for (let i = 0; i < n; i++) {
      const r = 70 + Math.random() * 90, u = Math.random() * 2 - 1, th = Math.random() * TAU, s = Math.sqrt(1 - u * u);
      p.set([r * s * Math.cos(th), r * u, r * s * Math.sin(th)], i * 3);
      col.setHSL(0.55 + Math.random() * 0.25, 0.5, 0.25 + Math.random() * 0.35);
      c.set([col.r, col.g, col.b], i * 3);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(p, 3));
    g.setAttribute('color', new THREE.BufferAttribute(c, 3));
    this.stars = new THREE.Points(g, new THREE.PointsMaterial(additive({ size: 0.35, vertexColors: true, sizeAttenuation: true })));
    this.scene.add(this.stars);
  }

  _fx() {
    // synapses
    const S = (this.synMax = 5000);
    this.synPos = new Float32Array(S * 6);
    this.synCol = new Float32Array(S * 6);
    this.synBase = new Float32Array(S * 3);
    this.synLife = new Float32Array(S);
    this.synNext = 0;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(this.synPos, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('color', new THREE.BufferAttribute(this.synCol, 3).setUsage(THREE.DynamicDrawUsage));
    this.synapses = new THREE.LineSegments(g, new THREE.LineBasicMaterial(additive({ vertexColors: true })));
    this.synapses.frustumCulled = false;
    this.scene.add(this.synapses);

    // sparks (comet trail)
    const K = (this.sparkMax = 900);
    this.sparkPos = new Float32Array(K * 3);
    this.sparkCol = new Float32Array(K * 3);
    this.sparkLife = new Float32Array(K);
    this.sparkVel = new Float32Array(K * 3);
    this.sparkBase = new Float32Array(K * 3);
    this.sparkNext = 0;
    const sg = new THREE.BufferGeometry();
    sg.setAttribute('position', new THREE.BufferAttribute(this.sparkPos, 3).setUsage(THREE.DynamicDrawUsage));
    sg.setAttribute('color', new THREE.BufferAttribute(this.sparkCol, 3).setUsage(THREE.DynamicDrawUsage));
    const tex = this._dotTexture();
    this.sparks = new THREE.Points(sg, new THREE.PointsMaterial(additive({ size: 0.55, vertexColors: true, map: tex })));
    this.sparks.frustumCulled = false;
    this.scene.add(this.sparks);

    // ripples
    this.ripples = [];
    const rg = new THREE.RingGeometry(0.94, 1, 160);
    for (let i = 0; i < 14; i++) {
      const m = new THREE.Mesh(rg, new THREE.MeshBasicMaterial(additive({ color: 0xffffff, opacity: 0, side: THREE.DoubleSide })));
      m.rotation.x = -Math.PI / 2;
      m.visible = false;
      m.userData = { life: 0, from: 1, to: 8 };
      this.scene.add(m);
      this.ripples.push(m);
    }
    this.rippleNext = 0;
    this.comet = new THREE.Vector3();
    this.cometHue = LOOP_HUES[0];
    this.cometOn = false;
  }

  _dotTexture() {
    const c = document.createElement('canvas');
    c.width = c.height = 64;
    const x = c.getContext('2d');
    const gr = x.createRadialGradient(32, 32, 0, 32, 32, 32);
    gr.addColorStop(0, 'rgba(255,255,255,1)');
    gr.addColorStop(0.25, 'rgba(255,255,255,0.6)');
    gr.addColorStop(1, 'rgba(255,255,255,0)');
    x.fillStyle = gr;
    x.fillRect(0, 0, 64, 64);
    return new THREE.CanvasTexture(c);
  }

  // ------------------------------------------------------------------ geometry helpers

  _pos(arrA, arrB, g, out = new THREE.Vector3()) {
    const m = this.morph;
    return out.set(
      arrA[g * 3] + (arrB[g * 3] - arrA[g * 3]) * m,
      arrA[g * 3 + 1] + (arrB[g * 3 + 1] - arrA[g * 3 + 1]) * m,
      arrA[g * 3 + 2] + (arrB[g * 3 + 2] - arrA[g * 3 + 2]) * m,
    );
  }

  _layerAnchor(l, topIdx) {
    const tower = new THREE.Vector3(0, this.yOf(l), 0);
    if (!topIdx.length) return tower;
    const orb = new THREE.Vector3();
    for (const g of topIdx) orb.add(new THREE.Vector3(this.nPosB[g * 3], this.nPosB[g * 3 + 1], this.nPosB[g * 3 + 2]));
    orb.multiplyScalar(1 / topIdx.length).setLength(this.rhoOf(l));
    return tower.lerp(orb, this.morph);
  }

  // ------------------------------------------------------------------ playback

  /** Queue a token's records for playback. Returns seconds until it finishes. */
  play(step, speed = 1, opts = {}) {
    if (!this.info || !step.records?.length) return 0;
    // busier models (many layer passes / experts) get proportionally fainter lines
    this.density = Math.min(1, 30 / step.records.length) * Math.min(1, Math.sqrt(4 / Math.max(1, step.records[0]?.experts?.length || 2)));
    const hasOrder = step.records.every((r) => r.order != null);
    const recs = [...step.records].sort(hasOrder ? (a, b) => a.order - b.order : (a, b) => a.loop - b.loop || a.layer - b.layer);
    // Fit each token's sweep into the time between tokens so live playback keeps up
    // with fast models; replays (opts.full) always play at natural speed.
    const now = this.clock;
    if (!opts.full) {
      if (this.lastArrival != null) {
        const gapT = Math.min(3, now - this.lastArrival);
        this.interval = this.interval == null ? gapT : 0.7 * this.interval + 0.3 * gapT;
      }
      this.lastArrival = now;
    }
    const loops = new Set(recs.map((r) => r.loop)).size;
    let dt = Math.min(0.024, 0.85 / this.L) / speed;
    let gap = 0.3 / speed;
    const natural = recs.length * dt + (loops - 1) * gap;
    if (!opts.full && this.interval) {
      const rush = Math.max(1, natural / Math.max(0.25, this.interval * 0.95));
      dt /= rush; gap /= rush;
    }
    if (!opts.full && this.playEnd - now > 0.8) this.clearQueue(); // still behind: jump to the newest token
    let t = Math.max(now + 0.02, this.playEnd);
    let prev = null;
    for (const r of recs) {
      let loopStart = false;
      // a jump back down the stack = the signal re-entering the loop
      if (prev && r.loop > prev.loop && r.layer <= prev.layer) {
        const from = prev.layer, to = r.layer, loop = r.loop;
        this.queue.push({ t, fn: () => this._loopArc(from, to, loop, gap) });
        t += gap;
        loopStart = true;
      }
      prev = r;
      const ls = loopStart;
      this.queue.push({ t, fn: () => this._fire(r, ls) });
      t += dt;
    }
    this.queue.sort((a, b) => a.t - b.t);
    this.playEnd = t + 0.05;
    return this.playEnd - this.clock;
  }

  clearQueue() {
    this.queue.length = 0;
    this.waypoints.length = 0;
    this.playEnd = this.clock;
    this.prevTop = null;
  }

  _fire(r, loopStart = false) {
    const { L, D, E, info } = this;
    if (r.layer >= L) return;
    const nd = Math.max(1, info.neuron_dim);
    const h = loopHue(r.loop);
    const gain = 0.4 + 0.85 * (r.strength ?? 0.5);
    const top = [];
    for (const [idx, v] of r.neurons) {
      const j = Math.min(D - 1, Math.floor((idx * D) / nd));
      const g = r.layer * D + j;
      const a = Math.min(1.2, v * gain);
      if (a > this.nAct[g]) { this.nAct[g] = a; this.nHue[g] = h; }
      top.push([g, v]);
    }
    top.sort((a, b) => b[1] - a[1]);
    const strongest = top.slice(0, 6);
    const anchor = this._layerAnchor(r.layer, strongest.slice(0, 3).map((x) => x[0]));
    this.waypoints.push({ t: this.clock, p: anchor, h });

    // synapses from previous layer's strongest neurons
    const level = this.synapseLevel * (this.density ?? 1);
    if (level > 0 && this.prevTop && (this.prevTop.layer === r.layer - 1 || r.loop !== this.prevTop.loop)) {
      const c = new THREE.Color().setHSL(h, 0.75, 0.55);
      const a = new THREE.Vector3(), b = new THREE.Vector3();
      for (const [g0, v0] of this.prevTop.top.slice(0, 4)) {
        for (const [g1, v1] of strongest.slice(0, 4)) {
          if (Math.random() > 0.15 + 0.35 * level) continue;
          this._pos(this.nPosA, this.nPosB, g0, a);
          this._pos(this.nPosA, this.nPosB, g1, b);
          this._synapse(a, b, c, (0.12 + 0.4 * v0 * v1) * level);
        }
      }
    }

    // experts + routing beams
    if (E && r.experts) {
      const a = new THREE.Vector3(), b = new THREE.Vector3();
      const beams = new Set([...r.experts].sort((x, y) => y[1] - x[1]).slice(0, 2).map((x) => x[0]));
      for (const [e, w] of r.experts) {
        if (e >= E) continue;
        const g = r.layer * E + e;
        this.eAct[g] = Math.max(this.eAct[g], 0.45 + 0.75 * w);
        if (level > 0 && strongest.length && beams.has(e)) {
          this._pos(this.nPosA, this.nPosB, strongest[0][0], a);
          this._pos(this.ePosA, this.ePosB, g, b);
          this._synapse(a, b, new THREE.Color().setHSL(e / E, 0.8, 0.6), (0.2 + 0.4 * w) * Math.max(0.4, level));
        }
      }
    }
    this.prevTop = { layer: r.layer, loop: r.loop, top: strongest };
    if (loopStart) this._ripple(r.layer, h);
    if (r.layer === L - 1) this._ripple(L - 1, h, 0.6);
    this.onFire?.(r, info);
  }

  _loopArc(fromLayer, toLayer, loop, duration) {
    // signal travels back down to the start of the loop (tower: outside arc; orb: through the core)
    const h = loopHue(loop);
    const top = this._layerAnchor(fromLayer, []), bot = this._layerAnchor(toLayer, []);
    const side = this.R + 4;
    const ang = this.time * 0.5;
    const out = new THREE.Vector3(Math.cos(ang) * side, 0, Math.sin(ang) * side);
    const pts = [
      top,
      new THREE.Vector3(out.x, top.y + 1.5, out.z).lerp(new THREE.Vector3(0, 0, 0).add(out.clone().multiplyScalar(0.3)), this.morph),
      new THREE.Vector3(out.x * 1.15, 0, out.z * 1.15).lerp(out.clone().multiplyScalar(0.15), this.morph),
      new THREE.Vector3(out.x, bot.y - 1.5, out.z).lerp(new THREE.Vector3(), this.morph),
      bot,
    ];
    const curve = new THREE.CatmullRomCurve3(pts);
    const n = 14;
    for (let i = 0; i <= n; i++) {
      this.queue.push({ t: this.clock + (duration * i) / n, fn: () => this.waypoints.push({ t: this.clock, p: curve.getPoint(i / n), h }) });
    }
    this.queue.sort((a, b) => a.t - b.t);
  }

  _synapse(a, b, color, strength) {
    const i = this.synNext;
    this.synNext = (i + 1) % this.synMax;
    this.synPos.set([a.x, a.y, a.z, b.x, b.y, b.z], i * 6);
    this.synBase.set([color.r * strength, color.g * strength, color.b * strength], i * 3);
    this.synLife[i] = 1;
  }

  _ripple(l, h, scale = 1) {
    const m = this.ripples[this.rippleNext];
    this.rippleNext = (this.rippleNext + 1) % this.ripples.length;
    const y = this.yOf(l) * (1 - this.morph);
    m.position.set(0, y, 0);
    m.material.color.setHSL(h, 0.8, 0.6);
    const target = this.morph > 0.5 ? this.rhoOf(l) + 1.5 : this.R + 3;
    m.userData = { life: 1, from: 0.6, to: target * scale + 1 };
    m.visible = true;
  }

  _spark(p, h, n = 3) {
    const c = new THREE.Color().setHSL(h, 0.8, 0.65);
    for (let k = 0; k < n; k++) {
      const i = this.sparkNext;
      this.sparkNext = (i + 1) % this.sparkMax;
      this.sparkPos.set([p.x, p.y, p.z], i * 3);
      this.sparkVel.set([(Math.random() - 0.5) * 0.8, (Math.random() - 0.5) * 0.8, (Math.random() - 0.5) * 0.8], i * 3);
      this.sparkBase.set([c.r, c.g, c.b], i * 3);
      this.sparkLife[i] = 1;
    }
  }

  // ------------------------------------------------------------------ layout morph

  setLayout(name) {
    this.morphFrom = this.morph;
    this.morphTo = name === 'orb' ? 1 : 0;
    this.morphT = 0;
  }

  _applyMorph() {
    const m = this.morph;
    for (const o of [this.neurons, this.experts, this.pillars, this.rings]) if (o) o.material.uniforms.uMorph.value = m;
  }

  // ------------------------------------------------------------------ frame

  update(dt) {
    this.time += dt;
    this.clock += dt;
    if (!this.info) return;

    if (this.morphT < 1) {
      this.morphT = Math.min(1, this.morphT + dt / 1.6);
      this.morph = this.morphFrom + (this.morphTo - this.morphFrom) * easeInOut(this.morphT);
      this._applyMorph();
    }

    // run due events
    let n = 0;
    while (this.queue.length && this.queue[0].t <= this.clock && n++ < 4000) this.queue.shift().fn();

    // decay
    const kN = Math.exp(-dt * 2.4), kE = Math.exp(-dt * 1.7);
    const a = this.nAct;
    for (let i = 0; i < a.length; i++) if (a[i] > 0.002) a[i] *= kN; else a[i] = 0;
    this.neurons.geometry.attributes.act.needsUpdate = true;
    this.neurons.geometry.attributes.hue.needsUpdate = true;
    if (this.experts) {
      const e = this.eAct;
      for (let i = 0; i < e.length; i++) e[i] = e[i] > 0.002 ? e[i] * kE : 0;
      this.experts.geometry.attributes.act.needsUpdate = true;
    }
    for (const o of [this.neurons, this.experts]) if (o) o.material.uniforms.uTime.value = this.time;

    // synapses
    const kS = Math.exp(-dt * 4.5);
    for (let i = 0; i < this.synMax; i++) {
      const l = this.synLife[i];
      if (l <= 0) continue;
      const nl = l * kS < 0.01 ? 0 : l * kS;
      this.synLife[i] = nl;
      const r = this.synBase[i * 3] * nl, g = this.synBase[i * 3 + 1] * nl, b = this.synBase[i * 3 + 2] * nl;
      this.synCol.set([r, g, b, r * 0.6, g * 0.6, b * 0.6], i * 6);
    }
    this.synapses.geometry.attributes.position.needsUpdate = true;
    this.synapses.geometry.attributes.color.needsUpdate = true;

    // comet follows waypoints
    while (this.waypoints.length > 2) this.waypoints.shift();
    const w = this.waypoints;
    if (w.length) {
      const last = w[w.length - 1];
      const target = last.p;
      this.cometOn = this.clock - last.t < 0.25;
      const prev = this.comet.clone();
      this.comet.lerp(target, 1 - Math.exp(-dt * 28));
      this.cometHue = last.h;
      if (this.cometOn) {
        const steps = Math.min(6, 1 + Math.floor(prev.distanceTo(this.comet) / 0.25));
        for (let s = 0; s < steps; s++) this._spark(prev.clone().lerp(this.comet, (s + 1) / steps), this.cometHue, 2);
      }
    }

    // sparks
    const kK = Math.exp(-dt * 2.6);
    for (let i = 0; i < this.sparkMax; i++) {
      const l = this.sparkLife[i];
      if (l <= 0) { this.sparkCol[i * 3] = this.sparkCol[i * 3 + 1] = this.sparkCol[i * 3 + 2] = 0; continue; }
      const nl = l * kK < 0.02 ? 0 : l * kK;
      this.sparkLife[i] = nl;
      for (let k = 0; k < 3; k++) {
        this.sparkPos[i * 3 + k] += this.sparkVel[i * 3 + k] * dt;
        this.sparkCol[i * 3 + k] = this.sparkBase[i * 3 + k] * nl * 1.4;
      }
    }
    this.sparks.geometry.attributes.position.needsUpdate = true;
    this.sparks.geometry.attributes.color.needsUpdate = true;

    // ripples
    for (const m of this.ripples) {
      const u = m.userData;
      if (u.life <= 0) { m.visible = false; continue; }
      u.life = Math.max(0, u.life - dt * 1.1);
      const p = 1 - u.life;
      const s = u.from + (u.to - u.from) * (1 - Math.pow(1 - p, 3));
      m.scale.setScalar(s);
      m.material.opacity = u.life * 0.55 * (1 - 0.8 * this.morph);
    }

    // ring/pillar visibility through the morph
    if (this.rings) this.rings.material.uniforms.uOpacity.value = this.rings.userData.opacity * (1 - 0.95 * this.morph);
    this.stars.rotation.y += dt * 0.006;
  }
}
