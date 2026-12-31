// judge/flock.ts
import { createHash, createHmac } from "crypto";
import { availableParallelism } from "os";
import { existsSync, lstatSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "fs";
import { join } from "path";
import { fileURLToPath } from "url";
import { Worker, isMainThread, parentPort, workerData } from "worker_threads";

// engine/engine.ts
var VERSION = "0.2";
var DT = 1 / 60;
var SUBSTEPS = 3;
var NEAR = 6;
var PREY_OBS = 10 + 4 * NEAR;
var WATCHED = 24;
var WAYS = 16;
var FACTS = 12;
var OWN = 8 + 2 * WAYS;
var PREDATOR_OBS = OWN + WATCHED * FACTS;
var OFFICIAL = {
  birds: 240,
  // how many
  width: 2.4,
  height: 1.5,
  // half the size of the sky
  sight: 0.5,
  alarm: 1,
  // how far a bird sees other birds, and the falcon
  preySpeed: 0.78,
  agility: 7,
  // top speed, and turning in radians a second
  predatorSpeed: 1.12,
  diveSpeed: 1.9,
  diveWait: 1.8,
  // seconds between dives
  reach: 0.065,
  shelter: 0.35
  // catching distance, and how much each close neighbour shrinks it
};
var WORLDS = {
  Official: { about: "The leaderboard's world", rules: OFFICIAL },
  Fog: { about: "Birds see half as far", rules: { ...OFFICIAL, sight: 0.25, alarm: 0.5 } },
  "No shelter": { about: "A group gives no protection", rules: { ...OFFICIAL, shelter: 0 } }
};
var PACE = 0.4;
var SLOWEST = 0.28;
var THRUST = 2;
var WALL = 0.35;
var CLOSE = 0.13;
var PULL = 5.5;
var DIVE_PULL = 14;
var DIVE_TIME = 0.28;
var clamp = (v, a, b) => v < a ? a : v > b ? b : v;
function random(seed) {
  let a = seed >>> 0;
  return () => {
    a = a + 1831565813 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
var Arena = class {
  constructor(rules, seed = 1) {
    this.rules = rules;
    this.seed = seed;
    const n = this.n = Math.round(rules.birds);
    this.place = random(seed * 2 + 1);
    this.luck = random(seed * 2 + 2);
    this.pos = new Float64Array(n * 2);
    this.vel = new Float64Array(n * 2);
    this.near = new Int32Array(n * NEAR);
    this.crowd = new Float32Array(n);
    this.born = new Float64Array(n);
    this.preyObs = new Float32Array(n * PREY_OBS);
    let x = 0, y = 0, a = 0;
    for (let i = 0; i < n; i++) {
      if (i % 20 === 0) {
        x = (this.place() * 1.8 - 0.9) * rules.width;
        y = (this.place() * 1.8 - 0.9) * rules.height;
        a = this.place() * 2 * Math.PI;
      }
      this.put(i, x, y, a + this.place() * 0.8 - 0.4);
    }
    this.falcon.x = (this.place() * 2 - 1) * rules.width;
    this.falcon.y = (this.place() * 2 - 1) * rules.height;
    this.look();
  }
  n;
  pos;
  vel;
  near;
  // the six nearest birds of each bird, -1 where there is none in sight
  crowd;
  // how many of them are close enough to give shelter
  born;
  // when each bird last came into the sky
  falcon = { x: 0, y: 0, vx: 0, vy: 0, dive: 0, wait: 0 };
  preyObs;
  predatorObs = new Float32Array(PREDATOR_OBS);
  watched = new Int32Array(WATCHED).fill(-1);
  time = 0;
  catches = 0;
  dives = 0;
  hits = 0;
  // dives that caught something
  struck = false;
  place;
  luck;
  // Another world in the middle of a game, for training. The number of birds stays
  change(rules) {
    this.rules = { ...this.rules, ...rules, birds: this.n };
    this.look();
  }
  // Everybody somewhere else, for a world whose physics is played outside. birds: x, y and speed for each. falcon: the same, then dive and wait
  move(birds, [x, y, vx, vy, dive, wait]) {
    for (let i = 0; i < this.n; i++) for (let k = 0; k < 2; k++) {
      this.pos[i * 2 + k] = birds[i * 4 + k];
      this.vel[i * 2 + k] = birds[i * 4 + 2 + k];
    }
    this.falcon = { x, y, vx, vy, dive, wait };
    this.look();
  }
  put(i, x, y, a) {
    const { width: W, height: H } = this.rules, loose = () => (this.place() + this.place() - 1) * 0.5;
    this.pos[i * 2] = clamp(x + loose(), -W, W);
    this.pos[i * 2 + 1] = clamp(y + loose(), -H, H);
    this.vel[i * 2] = Math.cos(a) * PACE;
    this.vel[i * 2 + 1] = Math.sin(a) * PACE;
    this.born[i] = this.time;
  }
  // What everybody sees. A bird sees the world turned so that it always flies towards +x
  look() {
    const { rules: r, n, pos, vel, near, crowd, preyObs: o, falcon: f } = this, { width: W, height: H, sight } = r;
    const cell = Math.max(0.1, sight / 2), cols = Math.floor(2 * W / cell) + 1, rows = Math.floor(2 * H / cell) + 1;
    const col = (x) => clamp(Math.floor((x + W) / cell), 0, cols - 1), row = (y) => clamp(Math.floor((y + H) / cell), 0, rows - 1);
    const start = new Int32Array(cols * rows + 1), order = new Int32Array(n), home = new Int32Array(n), far = new Float64Array(NEAR);
    for (let i = 0; i < n; i++) start[home[i] = row(pos[i * 2 + 1]) * cols + col(pos[i * 2])]++;
    for (let c = 1; c < start.length; c++) start[c] += start[c - 1];
    for (let i = n - 1; i >= 0; i--) order[--start[home[i]]] = i;
    for (let i = 0; i < n; i++) {
      const x = pos[i * 2], y = pos[i * 2 + 1], vx = vel[i * 2], vy = vel[i * 2 + 1], who = i * NEAR;
      far.fill(sight * sight);
      near.fill(-1, who, who + NEAR);
      const left = col(x - sight), right = col(x + sight), top = row(y + sight);
      for (let c2 = row(y - sight); c2 <= top; c2++) for (let q = start[c2 * cols + left], end = start[c2 * cols + right + 1]; q < end; q++) {
        const j = order[q];
        if (j === i) continue;
        const d2 = (pos[j * 2] - x) ** 2 + (pos[j * 2 + 1] - y) ** 2;
        if (d2 >= far[NEAR - 1]) continue;
        let k = NEAR - 1;
        for (; k > 0 && far[k - 1] > d2; k--) {
          far[k] = far[k - 1];
          near[who + k] = near[who + k - 1];
        }
        far[k] = d2;
        near[who + k] = j;
      }
      const speed = Math.max(1e-6, Math.hypot(vx, vy)), c = vx / speed, s = vy / speed, push = (d2) => clamp(1 - d2 / WALL, 0, 1);
      let at = i * PREY_OBS;
      const turned = (a, b) => {
        o[at++] = a * c + b * s;
        o[at++] = -a * s + b * c;
      };
      o[at++] = (speed - PACE) / 0.3;
      turned(push(x + W) - push(W - x), push(y + H) - push(H - y));
      const fx = f.x - x, fy = f.y - y, d = Math.max(1e-6, Math.hypot(fx, fy)), seen = Math.max(0, 1 - d / r.alarm), on = seen > 0 ? 1 : 0;
      turned(fx / d * on, fy / d * on);
      o[at++] = seen;
      o[at++] = Math.exp(-d / 0.15) * on;
      turned((f.vx - vx) * on, (f.vy - vy) * on);
      o[at++] = f.dive > 0 ? on : 0;
      let close = 0;
      for (let k = 0; k < NEAR; k++) {
        const j = near[who + k];
        if (j < 0) {
          turned(0, 0);
          turned(0, 0);
          continue;
        }
        if (far[k] < CLOSE * CLOSE) close++;
        turned((pos[j * 2] - x) / sight * 2, (pos[j * 2 + 1] - y) / sight * 2);
        turned(vel[j * 2] - vx, vel[j * 2 + 1] - vy);
      }
      crowd[i] = close;
    }
    this.watch();
  }
  // The falcon sees the 24 easiest birds, and how many there are near and far in 16 directions
  watch() {
    const { rules: r, n, pos, vel, crowd, falcon: f, predatorObs: o, watched } = this, { width: W, height: H } = r, best = new Float64Array(WATCHED).fill(1e9);
    o.fill(0);
    watched.fill(-1);
    for (let i = 0; i < n; i++) {
      const dx = pos[i * 2] - f.x, dy = pos[i * 2 + 1] - f.y, away = Math.hypot(dx, dy), d = away + 0.03 * crowd[i];
      const way = (Math.floor(Math.atan2(dy, dx) / (2 * Math.PI) * WAYS) + WAYS) % WAYS;
      o[8 + way] += Math.exp(-away / 0.35);
      o[8 + WAYS + way] += Math.exp(-away / 1.2);
      if (d >= best[WATCHED - 1]) continue;
      let k = WATCHED - 1;
      for (; k > 0 && best[k - 1] > d; k--) {
        best[k] = best[k - 1];
        watched[k] = watched[k - 1];
      }
      best[k] = d;
      watched[k] = i;
    }
    for (let k = 8; k < OWN; k++) o[k] = Math.log1p(o[k]) / 3;
    const wall = (d) => Math.exp(-d / 0.4), wait = clamp(f.wait / r.diveWait, 0, 1);
    o.set([f.vx, f.vy, wall(f.x + W), wall(W - f.x), wall(f.y + H), wall(H - f.y), clamp(f.dive / DIVE_TIME, 0, 1), wait]);
    for (let k = 0; k < WATCHED && watched[k] >= 0; k++) {
      const i = watched[k], dx = pos[i * 2] - f.x, dy = pos[i * 2 + 1] - f.y, away = Math.hypot(dx, dy), pull = Math.exp(-away / 0.3) / Math.max(away, 1e-6), vx = vel[i * 2], vy = vel[i * 2 + 1];
      o.set([clamp(dx, -2, 2), clamp(dy, -2, 2), dx * pull, dy * pull, Math.exp(-away / 0.1), vx * 2, vy * 2, vx - f.vx, vy - f.vy, crowd[i] / NEAR, wait, 1], OWN + k * FACTS);
    }
  }
  // One decision of everybody, a twentieth of a second. prey: [turn, thrust] for each bird, from -1 to 1 (left is
  // positive). predator: [x, y, how likely it dives, before the sigmoid]. Returns the birds that were caught.
  step(prey, predator) {
    const { rules: r, n, pos, vel, crowd, falcon: f } = this, { width: W, height: H } = r, caught = [], gone = new Uint8Array(n);
    const px = clamp(predator[0] || 0, -1, 1), py = clamp(predator[1] || 0, -1, 1), dares = this.luck() < 1 / (1 + Math.exp(-(predator[2] || 0)));
    if (dares && f.wait <= 0) {
      f.dive = DIVE_TIME;
      f.wait = r.diveWait;
      this.dives++;
      this.struck = false;
    }
    for (let t = 0; t < SUBSTEPS; t++) {
      const diving = f.dive > 0, top = diving ? r.diveSpeed : r.predatorSpeed, acc = diving ? DIVE_PULL : PULL;
      let wx = px * 2.1, wy = py * 2.1;
      const wish = Math.min(1, top / Math.max(1e-6, Math.hypot(wx, wy)));
      wx = wx * wish - f.vx;
      wy = wy * wish - f.vy;
      const gain = Math.min(1, acc * DT / Math.max(1e-6, Math.hypot(wx, wy)));
      f.vx += wx * gain;
      f.vy += wy * gain;
      f.x = clamp(f.x + f.vx * DT, -W, W);
      f.y = clamp(f.y + f.vy * DT, -H, H);
      f.dive -= DT;
      f.wait -= DT;
      for (let i = 0; i < n; i++) {
        const a = i * 2, b = a + 1, turn = clamp(prey[a] || 0, -1, 1), thrust = clamp(prey[b] || 0, -1, 1);
        let speed = Math.max(1e-6, Math.hypot(vel[a], vel[b]));
        const dx = vel[a] / speed, dy = vel[b] / speed;
        let vx = vel[a] + (dx * thrust * THRUST - dy * turn * r.agility * speed) * DT, vy = vel[b] + (dy * thrust * THRUST + dx * turn * r.agility * speed) * DT;
        speed = Math.max(1e-6, Math.hypot(vx, vy));
        const keep = clamp(speed, Math.min(SLOWEST, r.preySpeed), r.preySpeed) / speed;
        vx *= keep;
        vy *= keep;
        let x = pos[a] + vx * DT, y = pos[b] + vy * DT;
        if (Math.abs(x) > W) {
          vx = -Math.sign(x) * Math.abs(vx) * 0.6;
          x = Math.sign(x) * W;
        }
        if (Math.abs(y) > H) {
          vy = -Math.sign(y) * Math.abs(vy) * 0.6;
          y = Math.sign(y) * H;
        }
        vel[a] = vx;
        vel[b] = vy;
        pos[a] = x;
        pos[b] = y;
        if (!gone[i] && Math.hypot(x - f.x, y - f.y) < r.reach / (1 + r.shelter * crowd[i])) {
          gone[i] = 1;
          caught.push(i);
        }
      }
      this.time += DT;
    }
    if (caught.length && !this.struck && f.wait > r.diveWait - DIVE_TIME - 0.15) {
      this.struck = true;
      this.hits++;
    }
    this.catches += caught.length;
    this.lost = caught.map((i) => ({ x: pos[i * 2], y: pos[i * 2 + 1], age: this.time - this.born[i] }));
    for (const i of caught) {
      const side = f.x > 0 ? -1 : 1;
      this.put(i, side * W * 0.98, (this.place() * 1.6 - 0.8) * H, side > 0 ? Math.PI : 0);
    }
    this.look();
    return caught;
  }
  lost = [];
  // where the last ones were caught, and how long they had lived
};
function shape(a) {
  const { n, pos, vel, near, crowd } = a, group = new Int32Array(n).map((_, i) => i);
  const root2 = (i) => {
    while (group[i] !== i) i = group[i] = group[group[i]];
    return i;
  };
  let alike = 0, pairs = 0, gap = 0, tight = 0, sx = 0, sy = 0;
  for (let i = 0; i < n; i++) {
    const vx = vel[i * 2], vy = vel[i * 2 + 1], v = Math.hypot(vx, vy) || 1;
    sx += vx / v;
    sy += vy / v;
    if (crowd[i] >= 3) tight++;
    for (let k = 0; k < NEAR; k++) {
      const j = near[i * NEAR + k];
      if (j < 0) break;
      const d = Math.hypot(pos[j * 2] - pos[i * 2], pos[j * 2 + 1] - pos[i * 2 + 1]);
      if (k === 0) gap += d;
      alike += (vx * vel[j * 2] + vy * vel[j * 2 + 1]) / v / (Math.hypot(vel[j * 2], vel[j * 2 + 1]) || 1);
      pairs++;
      if (d < 0.2) group[root2(i)] = root2(j);
    }
  }
  const sizes = /* @__PURE__ */ new Map();
  for (let i = 0; i < n; i++) sizes.set(root2(i), (sizes.get(root2(i)) ?? 0) + 1);
  return { alignment: pairs ? alike / pairs : 0, order: Math.hypot(sx, sy) / n, tight: tight / n, gap: gap / n, groups: [...sizes.values()].sort((x, y) => y - x) };
}

// engine/onnx.ts
var LIMITS = { bytes: 4e6, numbers: 1e6 };
var text = new TextDecoder();
var Reader = class {
  constructor(b) {
    this.b = b;
  }
  // protocol buffers, the format ONNX files are written in
  at = 0;
  int() {
    const from = this.at;
    let low = 0, scale = 1;
    for (let k = 0; k < 10; k++) {
      if (this.at >= this.b.length) throw new Error("The file ends too early");
      const v = this.b[this.at++];
      low += (v & 127) * scale;
      if (v < 128) {
        if (k < 9) return low;
        return Number(BigInt.asIntN(64, this.b.subarray(from, this.at).reduceRight((sum, w) => sum << 7n | BigInt(w & 127), 0n)));
      }
      scale *= 128;
    }
    throw new Error("This is not an ONNX file");
  }
  // Calls back for every field: a number, or the bytes of anything longer
  each(take) {
    const none = new Uint8Array(0);
    while (this.at < this.b.length) {
      const tag = this.int(), kind = tag & 7, field = Math.floor(tag / 8);
      if (kind === 0) take(field, this.int(), none);
      else {
        const size2 = kind === 2 ? this.int() : kind === 5 ? 4 : kind === 1 ? 8 : -1;
        if (size2 < 0 || this.at + size2 > this.b.length) throw new Error("This is not an ONNX file");
        const bytes = this.b.subarray(this.at, this.at += size2);
        take(field, kind === 5 ? new DataView(bytes.buffer, bytes.byteOffset, 4).getFloat32(0, true) : 0, bytes);
      }
    }
  }
};
var packed = (value, bytes) => {
  if (!bytes.length) return [value];
  const r = new Reader(bytes), out = [];
  while (r.at < bytes.length) out.push(r.int());
  return out;
};
var floats = (bytes) => {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  return Array.from({ length: bytes.length >> 2 }, (_, i) => v.getFloat32(i * 4, true));
};
function readTensor(b) {
  let name = "", type = 1, raw;
  const s = [], values = [];
  new Reader(b).each((f, v2, bytes) => {
    if (f === 1) for (const x of packed(v2, bytes)) s.push(x);
    else if (f === 2) type = v2;
    else if (f === 4) for (const x of bytes.length === 4 && v2 ? [v2] : floats(bytes)) values.push(x);
    else if (f === 5 || f === 7) for (const x of packed(v2, bytes)) values.push(x);
    else if (f === 8) name = text.decode(bytes);
    else if (f === 9) raw = bytes;
    else if (f === 13 || f === 14) throw new Error("The weights must be inside the file, not in a second one");
  });
  const n = size(s);
  if (!raw && values.length !== n) throw new Error("Some weights are missing");
  if (!raw) return [name, { s, d: type === 7 ? Float64Array.from(values) : Float32Array.from(values) }];
  const v = new DataView(raw.buffer, raw.byteOffset, raw.length), read = {
    1: [4, (i) => v.getFloat32(i * 4, true)],
    6: [4, (i) => v.getInt32(i * 4, true)],
    7: [8, (i) => Number(v.getBigInt64(i * 8, true))],
    9: [1, (i) => v.getUint8(i)],
    11: [8, (i) => v.getFloat64(i * 8, true)]
  };
  if (!read[type]) throw new Error("Weights must be 32-bit numbers");
  if (raw.length < n * read[type][0]) throw new Error("Some weights are missing");
  const d = type === 7 ? new Float64Array(n) : new Float32Array(n);
  for (let i = 0; i < n; i++) d[i] = read[type][1](i);
  return [name, { s, d }];
}
function readNode(b) {
  const node = { op: "", in: [], out: [], attr: {} };
  new Reader(b).each((f, _, bytes) => {
    if (f === 1) node.in.push(text.decode(bytes));
    else if (f === 2) node.out.push(text.decode(bytes));
    else if (f === 4) node.op = text.decode(bytes);
    else if (f === 5) {
      let name = "";
      const a = {};
      new Reader(bytes).each((g, v, inner) => {
        if (g === 1) name = text.decode(inner);
        else if (g === 2) a.f = v;
        else if (g === 3) a.i = v;
        else if (g === 4) a.s = text.decode(inner);
        else if (g === 5) a.t = readTensor(inner)[1];
        else if (g === 7) for (const x of inner.length === 4 ? [v] : floats(inner)) (a.floats ??= []).push(x);
        else if (g === 8) for (const x of packed(v, inner)) (a.ints ??= []).push(x);
      });
      node.attr[name] = a;
    }
  });
  return node;
}
var MOST = { table: 5e7, made: 5e8, work: 2e10, layers: 5e3 };
var made = 0;
var worked = 0;
var working = (n) => {
  if ((worked += n) > MOST.work) throw new Error("The model takes too many calculations");
};
var making = (n) => {
  if ((made += n) > MOST.made) throw new Error("The model needs too much memory");
};
var size = (s) => {
  const n = s.reduce((a, b) => a * b, 1);
  if (s.length > 12 || !(n >= 0 && n <= MOST.table) || !Number.isInteger(n)) throw new Error("A layer is too large");
  return n;
};
var steps = (s) => {
  const out = new Array(s.length);
  let k = 1;
  for (let i = s.length - 1; i >= 0; i--) {
    out[i] = k;
    k *= s[i];
  }
  return out;
};
var axisOf = (a, n) => a < 0 ? a + n : a;
var shelf;
var taken = 0;
function floats32(n) {
  if (!shelf) return new Float32Array(n);
  const old = shelf[taken];
  if (old?.length === n) {
    taken++;
    return old.fill(0);
  }
  return shelf[taken++] = new Float32Array(n);
}
var make = (s) => ({ s, d: floats32(size(s)) });
function walk(s, from, visit) {
  const strides = from.map((f) => {
    const st = steps(f), pad = s.length - f.length;
    return s.map((_, k) => k < pad || f[k - pad] === 1 ? 0 : st[k - pad]);
  });
  const at = from.map(() => 0), count = s.map(() => 0), n = size(s);
  for (let i = 0; i < n; i++) {
    visit(i, at);
    for (let k = s.length - 1; k >= 0; k--) {
      count[k]++;
      for (let t = 0; t < at.length; t++) at[t] += strides[t][k];
      if (count[k] < s[k]) break;
      for (let t = 0; t < at.length; t++) at[t] -= strides[t][k] * s[k];
      count[k] = 0;
    }
  }
}
function shared(...all) {
  const n = Math.max(...all.map((s) => s.length));
  return Array.from({ length: n }, (_, k) => {
    const sides = all.map((s) => s[k - n + s.length] ?? 1), d = sides.find((v) => v !== 1) ?? 1;
    if (sides.some((v) => v !== 1 && v !== d)) throw new Error(`Shapes do not fit together: ${all.map((s) => `[${s}]`).join(" and ")}`);
    return d;
  });
}
var addRow = (o, at, n, a, i, u, b, j, v) => {
  if (u && v) for (let k = 0; k < n; k++) o[at + k] = a[i + k] + b[j + k];
  else if (v) {
    const w = a[i];
    for (let k = 0; k < n; k++) o[at + k] = w + b[j + k];
  } else {
    const w = b[j];
    for (let k = 0; k < n; k++) o[at + k] = a[i + k] + w;
  }
};
var mulRow = (o, at, n, a, i, u, b, j, v) => {
  if (u && v) for (let k = 0; k < n; k++) o[at + k] = a[i + k] * b[j + k];
  else if (v) {
    const w = a[i];
    for (let k = 0; k < n; k++) o[at + k] = w * b[j + k];
  } else {
    const w = b[j];
    for (let k = 0; k < n; k++) o[at + k] = a[i + k] * w;
  }
};
function pair(a, b, f, row) {
  const same = a.s.length === b.s.length && a.s.every((v2, i) => v2 === b.s[i]), s = same ? a.s : shared(a.s, b.s), whole2 = a.d instanceof Float64Array && b.d instanceof Float64Array, out = whole2 ? { s, d: new Float64Array(size(s)) } : make(s);
  const go = row ?? ((o, at, n2, x2, i, u2, y2, j, v2) => {
    for (let k = 0; k < n2; k++, i += u2, j += v2) o[at + k] = f(x2[i], y2[j]);
  });
  if (same || !s.length) {
    go(out.d, 0, out.d.length, a.d, 0, 1, b.d, 0, 1);
    return out;
  }
  const n = s.at(-1), x = a.s.length ? a.s : [1], y = b.s.length ? b.s : [1], u = x.at(-1) === 1 ? 0 : 1, v = y.at(-1) === 1 ? 0 : 1;
  if (!n) return out;
  const rows = out.d.length / n, long = (t) => size(t.slice(0, -1)), p = long(x), q = long(y);
  if ((p === rows || p === 1) && (q === rows || q === 1)) {
    for (let i = 0; i < rows; i++) go(out.d, i * n, n, a.d, p === 1 ? 0 : u ? i * n : i, u, b.d, q === 1 ? 0 : v ? i * n : i, v);
    return out;
  }
  walk(s.slice(0, -1), [x.slice(0, -1), y.slice(0, -1)], (i, at) => go(out.d, i * n, n, a.d, u ? at[0] * n : at[0], u, b.d, v ? at[1] * n : at[1], v));
  return out;
}
var each = (a, f) => {
  const out = a.d instanceof Float64Array ? { s: a.s, d: new Float64Array(a.d.length) } : make(a.s);
  for (let i = 0; i < a.d.length; i++) out.d[i] = f(a.d[i]);
  return out;
};
function moved(a, order) {
  const st = steps(a.s), s = order.map((k) => a.s[k]), by = order.map((k) => st[k]), out = { s, d: a.d instanceof Float64Array ? new Float64Array(a.d.length) : floats32(a.d.length) }, count = s.map(() => 0);
  for (let i = 0, at = 0; i < out.d.length; i++) {
    out.d[i] = a.d[at];
    for (let k = s.length - 1; k >= 0; k--) {
      at += by[k];
      if (++count[k] < s[k]) break;
      at -= by[k] * s[k];
      count[k] = 0;
    }
  }
  return out;
}
var quick = {};
function table(o, at, p, pa, q, qa, m, k, n) {
  if (m * k * n > 400 && quick.table?.(o, at, p, pa, q, qa, m, k, n)) return;
  const four = k - k % 4;
  for (let r = 0; r < m; r++) {
    const to = at + r * n, w = pa + r * k;
    for (let j = 0; j < four; j += 4) {
      const w0 = p[w + j], w1 = p[w + j + 1], w2 = p[w + j + 2], w3 = p[w + j + 3], f0 = qa + j * n, f1 = f0 + n, f2 = f1 + n, f3 = f2 + n;
      for (let c = 0; c < n; c++) o[to + c] += w0 * q[f0 + c] + w1 * q[f1 + c] + w2 * q[f2 + c] + w3 * q[f3 + c];
    }
    for (let j = four; j < k; j++) {
      const w0 = p[w + j], f0 = qa + j * n;
      for (let c = 0; c < n; c++) o[to + c] += w0 * q[f0 + c];
    }
  }
}
function times(a, b) {
  if (a.s.length > 2 && b.s.length === 2) {
    const k2 = a.s.at(-1), out2 = times({ s: [a.d.length / k2, k2], d: a.d }, b);
    return { s: [...a.s.slice(0, -1), b.s[1]], d: out2.d };
  }
  const x = a.s.length === 1 ? [1, ...a.s] : a.s, y = b.s.length === 1 ? [...b.s, 1] : b.s, m = x.at(-2), k = x.at(-1), n = y.at(-1);
  if (y.at(-2) !== k) throw new Error(`Shapes do not fit together: [${a.s}] times [${b.s}]`);
  const rest = shared(x.slice(0, -2), y.slice(0, -2)), out = make([...rest, m, n]);
  working(out.d.length * k);
  const o = out.d, p = a.d, q = b.d;
  walk(rest, [x.slice(0, -2), y.slice(0, -2)], (i, [u, v]) => {
    table(o, i * m * n, p, u * m * k, q, v * k * n, m, k, n);
  });
  if (a.s.length === 1) out.s.splice(-2, 1);
  if (b.s.length === 1) out.s.pop();
  return out;
}
function reduce(a, axes, keep, start, f, end = (x, _n) => x) {
  const all = (axes?.length ? axes : a.s.map((_, k) => k)).map((k) => axisOf(k, a.s.length)), kept = a.s.map((v, k) => all.includes(k) ? 1 : v), out = make(kept);
  out.d.fill(start);
  const long = a.s.at(-1) ?? 1, still = !a.s.length || kept.at(-1) === 1;
  if (long) walk(a.s.slice(0, -1), [kept.slice(0, -1)], (i, at) => {
    if (still) {
      let sum = out.d[at[0]];
      for (let k = i * long; k < (i + 1) * long; k++) sum = f(sum, a.d[k]);
      out.d[at[0]] = sum;
    } else for (let k = 0, from = i * long, to = at[0] * long; k < long; k++) out.d[to + k] = f(out.d[to + k], a.d[from + k]);
  });
  const n = a.d.length / out.d.length;
  for (let i = 0; i < out.d.length; i++) out.d[i] = end(out.d[i], n);
  return keep ? out : { s: a.s.filter((_, k) => !all.includes(k)), d: out.d };
}
function total(a, axes, keep) {
  const n = a.s.length, k = axes?.length === 1 ? axisOf(axes[0], n) : -1;
  if (k < 0 || !a.d.length) return reduce(a, axes, keep, 0, (x, y) => x + y);
  const long = a.s[k], after = size(a.s.slice(k + 1)), before = size(a.s.slice(0, k)), out = make(keep ? a.s.map((v, i) => i === k ? 1 : v) : a.s.filter((_, i) => i !== k)), d = a.d, o = out.d;
  if (after === 1) for (let i = 0; i < before; i++) {
    let sum = 0;
    for (let j = i * long; j < (i + 1) * long; j++) sum += d[j];
    o[i] = sum;
  }
  else for (let i = 0; i < before; i++) for (let j = 0; j < long; j++) for (let c = 0, to = i * after, from = (i * long + j) * after; c < after; c++) o[to + c] += d[from + c];
  return out;
}
function softmax(a, axis, log) {
  const k = axisOf(axis, a.s.length), n = a.s[k], st = steps(a.s)[k], out = make(a.s);
  for (let i = 0; i < a.d.length; i += i % st === st - 1 ? 1 + st * (n - 1) : 1) {
    let top = -Infinity, sum = 0;
    for (let j = 0; j < n; j++) top = Math.max(top, a.d[i + j * st]);
    for (let j = 0; j < n; j++) sum += Math.exp(a.d[i + j * st] - top);
    for (let j = 0; j < n; j++) out.d[i + j * st] = log ? a.d[i + j * st] - top - Math.log(sum) : Math.exp(a.d[i + j * st] - top) / sum;
  }
  return out;
}
function pick(a, by, axis) {
  const k = axisOf(axis, a.s.length), before = size(a.s.slice(0, k)), after = size(a.s.slice(k + 1)), n = by.d.length, d = a.d instanceof Float64Array ? new Float64Array(before * n * after) : floats32(before * n * after);
  let run2 = n > 0;
  for (let j = 1; j < n && run2; j++) run2 = by.d[j] === by.d[0] + j;
  if (run2 && by.d[0] >= 0) {
    for (let i = 0; i < before; i++) {
      const from = (i * a.s[k] + by.d[0]) * after;
      for (let q = 0, to = i * n * after; q < n * after; q++) d[to + q] = a.d[from + q];
    }
  } else for (let i = 0; i < before; i++) for (let j = 0; j < n; j++) for (let q = 0, from = (i * a.s[k] + axisOf(by.d[j], a.s[k])) * after, to = (i * n + j) * after; q < after; q++) d[to + q] = a.d[from + q];
  return { s: [...a.s.slice(0, k), ...by.s, ...a.s.slice(k + 1)], d };
}
var tanh = (x) => Math.abs(x) < 1e-3 ? x - x * x * x / 3 : 1 - 2 / (Math.exp(2 * x) + 1);
var erf = (x) => {
  const t = 1 / (1 + 0.3275911 * Math.abs(x)), y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return x < 0 ? -y : y;
};
var whole = (v) => ({ s: [v.length], d: Float64Array.from(v) });
var one = (f) => ([x], a) => each(x, (v) => f(v, a));
var two = (f) => ([x, y]) => pair(x, y, f);
var many = (f) => (x) => x.reduce((a, b) => pair(a, b, f));
var list = (t, a) => t ? [...t.d] : a?.ints;
var over = (start, f, end) => ([x, axes], a) => reduce(x, list(axes, a.axes), a.keepdims?.i !== 0, start, f, end);
var shaped = (x, s) => {
  if (size(s) !== x.d.length) throw new Error(`Cannot reshape [${x.s}] to [${s}]`);
  return { s, d: x.d };
};
var OPS = {
  Add: ([x, y]) => pair(x, y, null, addRow),
  Sub: two((x, y) => x - y),
  Mul: ([x, y]) => pair(x, y, null, mulRow),
  Div: ([x, y]) => pair(x, y, x.d instanceof Float64Array ? (a, b) => Math.trunc(a / b) : (a, b) => a / b),
  Pow: two((x, y) => x ** y),
  Mod: two((x, y) => x - y * Math.floor(x / y)),
  Max: many(Math.max),
  Min: many(Math.min),
  Greater: two((x, y) => +(x > y)),
  GreaterOrEqual: two((x, y) => +(x >= y)),
  Less: two((x, y) => +(x < y)),
  LessOrEqual: two((x, y) => +(x <= y)),
  Equal: two((x, y) => +(x === y)),
  And: two((x, y) => +(!!x && !!y)),
  Or: two((x, y) => +(!!x || !!y)),
  Not: one((x) => +!x),
  Tanh: ([x]) => {
    const out = make(x.s), a = x.d, o = out.d;
    if (!quick.tanh?.(o, a)) for (let i = 0; i < a.length; i++) o[i] = tanh(a[i]);
    return out;
  },
  Relu: one((x) => x > 0 ? x : 0),
  Sigmoid: one((x) => 1 / (1 + Math.exp(-x))),
  Exp: one(Math.exp),
  Log: one(Math.log),
  Sqrt: one(Math.sqrt),
  Abs: one(Math.abs),
  Neg: one((x) => -x),
  Reciprocal: one((x) => 1 / x),
  Sin: one(Math.sin),
  Cos: one(Math.cos),
  Floor: one(Math.floor),
  Ceil: one(Math.ceil),
  Sign: one(Math.sign),
  Erf: one(erf),
  Atan: one(Math.atan),
  Softplus: one((x) => Math.log1p(Math.exp(x))),
  LeakyRelu: one((x, a) => x < 0 ? x * (a.alpha?.f ?? 0.01) : x),
  Elu: one((x, a) => x < 0 ? (a.alpha?.f ?? 1) * Math.expm1(x) : x),
  HardSwish: one((x) => x * Math.min(1, Math.max(0, x / 6 + 0.5))),
  Gelu: one((x, a) => a.approximate?.s === "tanh" ? 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3))) : 0.5 * x * (1 + erf(x / Math.SQRT2))),
  Identity: ([x]) => x,
  Dropout: ([x]) => x,
  Cast: ([x], a) => ({ s: x.s, d: a.to?.i === 7 || a.to?.i === 6 ? Float64Array.from(x.d, Math.trunc) : a.to?.i === 9 ? Float32Array.from(x.d, (v) => +!!v) : Float32Array.from(x.d) }),
  Clip: ([x, low, high], a) => {
    const l = low?.d[0] ?? a.min?.f ?? -Infinity, h = high?.d[0] ?? a.max?.f ?? Infinity;
    return each(x, (v) => Math.min(h, Math.max(l, v)));
  },
  MatMul: ([x, y]) => times(x, y),
  Gemm: ([x, side, c], a) => {
    const y = a.transB?.i ? moved(side, [1, 0]) : side;
    let out = times(a.transA?.i ? moved(x, [1, 0]) : x, y);
    const alpha = a.alpha?.f ?? 1, beta = a.beta?.f ?? 1;
    if (alpha !== 1) out = each(out, (v) => v * alpha);
    return c ? pair(out, beta === 1 ? c : each(c, (v) => v * beta), null, addRow) : out;
  },
  Softmax: ([x], a) => softmax(x, a.axis?.i ?? -1, false),
  LogSoftmax: ([x], a) => softmax(x, a.axis?.i ?? -1, true),
  LayerNormalization: ([x, scale, bias], a) => {
    const k = axisOf(a.axis?.i ?? -1, x.s.length), n = size(x.s.slice(k)), out = make(x.s), e = a.epsilon?.f ?? 1e-5;
    for (let i = 0; i < x.d.length; i += n) {
      let mean2 = 0, spread = 0;
      for (let j = 0; j < n; j++) mean2 += x.d[i + j] / n;
      for (let j = 0; j < n; j++) spread += (x.d[i + j] - mean2) ** 2 / n;
      for (let j = 0; j < n; j++) out.d[i + j] = (x.d[i + j] - mean2) / Math.sqrt(spread + e) * (scale?.d[j] ?? 1) + (bias?.d[j] ?? 0);
    }
    return out;
  },
  ReduceSum: ([x, axes], a) => total(x, list(axes, a.axes), a.keepdims?.i !== 0),
  ReduceMean: over(0, (x, y) => x + y, (x, n) => x / n),
  ReduceMax: over(-Infinity, Math.max),
  ReduceMin: over(Infinity, Math.min),
  ReduceL2: over(0, (x, y) => x + y * y, Math.sqrt),
  ReduceProd: over(1, (x, y) => x * y),
  ArgMax: ([x], a) => {
    const k = axisOf(a.axis?.i ?? 0, x.s.length), st = steps(x.s)[k], s = x.s.map((v, i) => i === k ? 1 : v), out = { s, d: new Float64Array(size(s)) }, top = make(s);
    top.d.fill(-Infinity);
    walk(x.s, [s], (i, [t]) => {
      if (x.d[i] > top.d[t]) {
        top.d[t] = x.d[i];
        out.d[t] = Math.floor(i / st) % x.s[k];
      }
    });
    return a.keepdims?.i === 0 ? { s: s.filter((_, i) => i !== k), d: out.d } : out;
  },
  Concat: (all, a) => {
    const x = all, k = axisOf(a.axis?.i ?? 0, x[0].s.length), s = x[0].s.map((v, i) => i === k ? x.reduce((sum, t) => sum + t.s[k], 0) : v), d = x.every((t) => t.d instanceof Float64Array) ? new Float64Array(size(s)) : make(s).d, before = size(s.slice(0, k));
    const long = x.map((t) => t.d.length / before);
    for (let i = 0, at = 0; i < before; i++) for (let j = 0; j < x.length; j++) {
      const n = long[j], from = i * n, t = x[j].d;
      if (n > 32) d.set(t.subarray(from, from + n), at);
      else for (let q = 0; q < n; q++) d[at + q] = t[from + q];
      at += n;
    }
    return { s, d };
  },
  Split: ([x, sizes], a, node) => {
    const k = axisOf(a.axis?.i ?? 0, x.s.length), n = node.out.length, fits = (v) => {
      if (v.some((q) => !(q >= 0)) || v.reduce((p, q) => p + q, 0) !== x.s[k]) throw new Error("A split does not fit");
      return v;
    }, by = fits(list(sizes, a.split) ?? Array.from({ length: n }, (_, i) => Math.min(Math.ceil(x.s[k] / n), x.s[k] - i * Math.ceil(x.s[k] / n))));
    let at = 0;
    return by.map((v) => pick(x, whole(Array.from({ length: v }, () => at++)), k));
  },
  Slice: ([x, from, to, axes, by], a) => {
    let out = x;
    const f = list(from, a.starts), t = list(to, a.ends), ax = list(axes, a.axes) ?? f.map((_, i) => i), st = list(by) ?? f.map(() => 1);
    if (st.some((v) => !v)) throw new Error("A slice cannot stand still");
    ax.forEach((v, i) => {
      const k = axisOf(v, x.s.length), n = x.s[k], fix = (p, low, high) => Math.min(high, Math.max(low, p < 0 ? p + n : p)), go = [];
      if (st[i] > 0) for (let p = fix(f[i], 0, n), e = fix(t[i], 0, n); p < e; p += st[i]) go.push(p);
      else for (let p = fix(f[i], 0, n - 1), e = fix(t[i], -1, n - 1); p > e; p += st[i]) go.push(p);
      out = pick(out, whole(go), k);
    });
    return out;
  },
  Gather: ([x, by], a) => pick(x, by, a.axis?.i ?? 0),
  Reshape: ([x, to]) => {
    const s = [...to.d].map((v, i) => v === 0 ? x.s[i] : v), hole = s.indexOf(-1);
    if (hole >= 0) {
      s[hole] = 1;
      s[hole] = x.d.length / size(s);
    }
    return shaped(x, s);
  },
  Flatten: ([x], a) => {
    const k = axisOf(a.axis?.i ?? 1, x.s.length);
    return shaped(x, [size(x.s.slice(0, k)), size(x.s.slice(k))]);
  },
  Transpose: ([x], a) => moved(x, a.perm?.ints ?? x.s.map((_, i) => x.s.length - 1 - i)),
  Unsqueeze: ([x, axes], a) => {
    const ax = list(axes, a.axes), n = x.s.length + ax.length, at = ax.map((k) => axisOf(k, n)), rest = [...x.s];
    return shaped(x, Array.from({ length: n }, (_, k) => at.includes(k) ? 1 : rest.shift()));
  },
  Squeeze: ([x, axes], a) => {
    const ax = list(axes, a.axes)?.map((k) => axisOf(k, x.s.length));
    return shaped(x, x.s.filter((v, k) => ax ? !ax.includes(k) : v !== 1));
  },
  Expand: ([x, to]) => {
    const s = shared(x.s, [...to.d]), out = make(s);
    walk(s, [x.s], (i, [t]) => out.d[i] = x.d[t]);
    return out;
  },
  Where: ([c, x, y]) => {
    const s = shared(c.s, x.s, y.s), out = x.d instanceof Float64Array ? { s, d: new Float64Array(size(s)) } : make(s), n = out.d.length, by = [c, x, y].map((t) => t.d.length === n ? 1 : t.d.length === 1 ? 0 : -1);
    if (!by.includes(-1)) {
      const [t, u, v] = by;
      for (let i = 0; i < n; i++) out.d[i] = c.d[i * t] ? x.d[i * u] : y.d[i * v];
      return out;
    }
    walk(s, [c.s, x.s, y.s], (i, [t, u, v]) => out.d[i] = c.d[t] ? x.d[u] : y.d[v]);
    return out;
  },
  Shape: ([x]) => whole(x.s),
  Constant: (_, a) => a.value?.t ?? (a.value_ints ? whole(a.value_ints.ints) : a.value_int ? { s: [], d: Float64Array.of(a.value_int.i) } : a.value_floats ? { s: [a.value_floats.floats.length], d: Float32Array.from(a.value_floats.floats) } : { s: [], d: Float32Array.of(a.value_float?.f ?? 0) }),
  ConstantOfShape: ([to], a) => {
    const s = [...to.d], v = a.value?.t;
    return { s, d: (v?.d instanceof Float64Array ? new Float64Array(size(s)) : make(s).d).fill(v?.d[0] ?? 0) };
  },
  Range: ([a, b, c]) => {
    const n = Math.max(0, Math.ceil((b.d[0] - a.d[0]) / c.d[0]));
    size([n]);
    return { s: [n], d: Float64Array.from({ length: n }, (_, i) => a.d[0] + i * c.d[0]) };
  }
};
var PLAIN = /* @__PURE__ */ new Set(["Tanh", "Relu", "Sigmoid", "Gelu", "Elu", "LeakyRelu", "HardSwish", "Softplus"]);
var Model = class {
  nodes = [];
  fixed = /* @__PURE__ */ new Map();
  inputs = [];
  outputs = [];
  numbers = 0;
  // how many weights
  layers = [];
  // what comes out of its activation functions, from first to last
  constructor(file, limits = LIMITS) {
    const b = file instanceof Uint8Array ? file : new Uint8Array(file);
    made = worked = 0;
    if (b.length > limits.bytes) throw new Error(`The file is larger than ${limits.bytes / 1e6} MB`);
    let graph;
    new Reader(b).each((f, _, bytes) => {
      if (f === 7) graph = bytes;
    });
    if (!graph) throw new Error("This is not an ONNX file");
    const inputs = [];
    new Reader(graph).each((f, _, bytes) => {
      if (f === 1) this.nodes.push(readNode(bytes));
      else if (f === 5) {
        const [name, t] = readTensor(bytes);
        this.fixed.set(name, t);
        if (t.d instanceof Float32Array) this.numbers += t.d.length;
      } else if (f === 11 || f === 12) {
        let name = "";
        const s = [];
        new Reader(bytes).each((g, __, i) => {
          if (g === 1) name = text.decode(i);
          else if (g === 2) new Reader(i).each((h, _t, j) => {
            if (h === 1) new Reader(j).each((k, _u, l) => {
              if (k === 2) new Reader(l).each((_m, _v, dim) => {
                let v = -1;
                new Reader(dim).each((n, w) => {
                  if (n === 1) v = w;
                });
                s.push(v);
              });
            });
          });
        });
        if (f === 11) inputs.push({ name, s });
        else this.outputs.push(name);
      }
    });
    if (this.nodes.length > MOST.layers) throw new Error("The model has too many layers");
    this.inputs = inputs.filter((i) => !this.fixed.has(i.name));
    if (this.numbers > limits.numbers) throw new Error(`The model has ${this.numbers.toLocaleString("en")} weights; the limit is ${limits.numbers.toLocaleString("en")}`);
    const missing = [...new Set(this.nodes.map((n) => n.op))].filter((op) => !Object.hasOwn(OPS, op));
    if (missing.length) throw new Error(`Not supported yet: ${missing.join(", ")}`);
    const ready = new Set(this.fixed.keys());
    this.nodes = this.nodes.filter((n) => {
      if (n.op !== "Constant" && !(n.in.length && n.in.every((i) => !i || ready.has(i)))) return true;
      this.work(n, this.fixed);
      n.out.forEach((o) => ready.add(o));
      return false;
    });
    this.turn();
    this.fixed.forEach((t) => quick.weights?.add(t.d));
    this.layers = this.nodes.filter((n) => PLAIN.has(n.op)).map((n) => n.out[0]);
  }
  // Tables of weights that are used on their side are turned once, not at every step
  turn() {
    for (const n of this.nodes) if (n.op === "Gemm" && n.attr.transB?.i && this.fixed.has(n.in[1])) {
      const name = n.in[1] + "/turned";
      if (!this.fixed.has(name)) this.fixed.set(name, moved(this.fixed.get(n.in[1]), [1, 0]));
      n.in = [n.in[0], name, ...n.in.slice(2)];
      n.attr = { ...n.attr, transB: { i: 0 } };
    }
  }
  work(n, values) {
    const given = n.in.map((i) => i ? values.get(i) : void 0);
    working(given.reduce((sum, t) => sum + (t ? t.d.length : 0), 0) * 8);
    const got = OPS[n.op](given, n.attr, n), all = Array.isArray(got) ? got : [got];
    for (const t of all) making(t.d.length);
    n.out.forEach((name, i) => {
      if (all[i]) values.set(name, all[i]);
    });
  }
  shelves = /* @__PURE__ */ new Map();
  // Returns every value, by name: the outputs, and all that lies in between. The next run writes over them, so copy what you keep
  run(inputs) {
    const values = new Map(this.fixed);
    this.inputs.forEach((i, k) => values.set(i.name, inputs[k]));
    const rows = inputs[0].s[0];
    if (!this.shelves.has(rows)) {
      if (this.shelves.size > 8) this.shelves.clear();
      this.shelves.set(rows, []);
    }
    shelf = this.shelves.get(rows);
    taken = made = worked = 0;
    try {
      for (const n of this.nodes) this.work(n, values);
    } finally {
      shelf = void 0;
    }
    return values;
  }
};

// engine/play.ts
function network(model, side) {
  const width = side === "prey" ? PREY_OBS : PREDATOR_OBS, answers = side === "prey" ? 2 : 3;
  if (model.inputs.length !== 1) throw new Error("The model must have exactly one input, the observation");
  const last = model.inputs[0].s.at(-1);
  if (last !== void 0 && last > 0 && last !== width) throw new Error(`A ${side} sees ${width} numbers, but this model expects ${last}`);
  const portion = model.inputs[0].s.length > 1 && model.inputs[0].s[0] > 0 ? model.inputs[0].s[0] : 0;
  const act = (obs, rows) => {
    if (portion && rows !== portion) {
      const all = new Float32Array(rows * answers), some = new Float32Array(portion * width);
      for (let i = 0; i < rows; i += portion) {
        some.fill(0);
        some.set(obs.subarray(i * width, Math.min(rows, i + portion) * width));
        all.set(Array.from(act(some, portion)).slice(0, (Math.min(rows, i + portion) - i) * answers), i * answers);
      }
      return all;
    }
    const out = model.run([{ s: [rows, width], d: obs }]).get(model.outputs[0]);
    if (!out || out.d.length !== rows * answers) throw new Error(`A ${side} must answer with ${answers} numbers for each row, but this one gave [${out?.s}] for ${rows} rows`);
    return out.d.slice();
  };
  for (const rows of side === "prey" ? [1, 3] : [1]) {
    let out;
    try {
      out = act(new Float32Array(rows * width), rows);
    } catch (e) {
      throw rows === 1 && side === "predator" ? e : new Error(`The model does not work for ${rows} bird${rows > 1 ? "s" : ""} at once. Export it with a free number of rows. (${e.message})`);
    }
    if (!Array.from(out).every(Number.isFinite)) throw new Error("The model answers with something that is not a number");
  }
  return { act };
}
var each2 = (rows, f) => {
  const out = new Float32Array(rows * 2);
  for (let i = 0; i < rows; i++) out.set(f(i * PREY_OBS), i * 2);
  return out;
};
var nearest = (o, dive) => {
  const x = o[40], y = o[41], d = Math.hypot(x, y) || 1;
  return [x / d, y / d, d < dive ? 9 : -9];
};
var RULES = {
  prey: {
    Straight: { about: "Flies straight on and only avoids the edges", pilot: { act: (o, n) => each2(n, (i) => [o[i + 2] * 3, 0]) } },
    Runaway: { about: "Turns away from the falcon, ignores the others", pilot: { act: (o, n) => each2(n, (i) => [o[i + 2] * 3 - Math.sign(o[i + 4] || 0.1) * o[i + 5] * 3, o[i + 5] * 4]) } },
    Boids: { about: "The classic three rules of flocking, and fleeing", pilot: { act: (o, n) => each2(n, (i) => {
      let x = 0, y = 0;
      for (let k = 0; k < NEAR; k++) {
        const at = i + 10 + k * 4, dx = o[at] / 2, dy = o[at + 1] / 2, d = Math.hypot(dx, dy);
        if (!d) continue;
        x += dx * 0.5 + o[at + 2] - (d < 0.2 ? dx / d * 0.6 : 0);
        y += dy * 0.5 + o[at + 3] - (d < 0.2 ? dy / d * 0.6 : 0);
      }
      return [o[i + 2] * 3 + y - o[i + 4] * o[i + 5] * 4, x - o[i + 3] * o[i + 5] * 4];
    }) } }
  },
  predator: {
    Chaser: { about: "Flies at the easiest bird and dives when close", pilot: { act: (o) => nearest(o, 0.25) } },
    Ambusher: { about: "Aims ahead of the easiest bird", pilot: { act: (o) => {
      const x = o[40], y = o[41], t = Math.min(0.6, Math.hypot(x, y) / 1.4), ax = x + o[45] / 2 * t, ay = y + o[46] / 2 * t, d = Math.hypot(ax, ay) || 1;
      return [ax / d, ay / d, Math.hypot(x, y) < 0.3 ? 9 : -9];
    } } }
  }
};
var FIXED = { prey: ["Chaser", "Ambusher"], predator: ["Runaway", "Boids"] };
function places(all) {
  let last = 1;
  return all.map((m, k) => last = Math.max(last, 1 + all.slice(0, k).filter((o) => Math.abs(o.score - m.score) > Math.hypot(o.error, m.error)).length));
}
var step = (a, prey, predator) => a.step(prey.act(a.preyObs, a.n), predator.act(a.predatorObs, 1));
function match(rules, seed, seconds, prey, predator) {
  const a = new Arena(rules, seed), steps2 = Math.round(seconds / (DT * SUBSTEPS)), sum = { tight: 0, alignment: 0, order: 0, gap: 0 };
  let looks = 0, lived = 0;
  for (let k = 0; k < steps2; k++) {
    step(a, prey, predator);
    for (const l of a.lost) lived += l.age;
    if (k % 20 === 10) {
      const s = shape(a);
      looks++;
      sum.tight += s.tight;
      sum.alignment += s.alignment;
      sum.order += s.order;
      sum.gap += s.gap;
    }
  }
  return { catches: a.catches / seconds * 60, dives: a.dives, hits: a.hits, life: a.catches ? lived / a.catches : seconds, tight: sum.tight / looks, alignment: sum.alignment / looks, order: sum.order / looks, gap: sum.gap / looks };
}

// judge/flock.ts
var SIDES = ["prey", "predator"];
var SECONDS = 60;
var SEEDS = 8;
var KINDS = ["learned", "heuristic"];
var ORGANISER = "jlamprou";
var MOST2 = 3;
var FRONT = 10;
var other = (s) => s === "prey" ? "predator" : "prey";
var root = process.cwd();
var folder = (side, id) => join(root, "models", side, id);
var fileOf = (side, id) => join(folder(side, id), "model.onnx");
var entries = (side) => readdirSync(join(root, "models", side), { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => d.name).sort();
function alone(pilot) {
  const FEW = 4, some = new Float32Array(FEW * PREY_OBS), who = new Int32Array(FEW), fair = (v) => Math.min(1, Math.max(-1, v || 0));
  return { act(obs, rows) {
    const all = pilot.act(obs, rows);
    for (let k = 0; k < FEW; k++) {
      who[k] = Math.floor(Math.random() * rows);
      some.set(obs.subarray(who[k] * PREY_OBS, (who[k] + 1) * PREY_OBS), k * PREY_OBS);
    }
    const again = pilot.act(some, FEW);
    for (let k = 0; k < FEW * 2; k++) if (Math.abs(fair(again[k]) - fair(all[who[k >> 1] * 2 + (k & 1)])) > 1e-3) throw new Error("A bird decides differently when the others are not there. Every row must be answered on its own: birds may not know what others see, or which number they have");
    return all;
  } };
}
function load(side, name) {
  if (Object.hasOwn(RULES[side], name)) return RULES[side][name].pilot;
  const pilot = network(new Model(readFileSync(name.endsWith(".onnx") ? name : fileOf(side, name))), side);
  return side === "prey" ? alone(pilot) : pilot;
}
var clean = (v, most) => typeof v === "string" ? v.replace(/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u2028-\u202e\u2066-\u2069<>`]/g, "").replace(/::+/g, ":").trim().slice(0, most) : "";
var TEXT = /^[\w][\w.-]{0,60}\.(md|py|json|txt|toml|ya?ml)$/i;
var LEFT = /^(\w[\w-]*\.pt|__pycache__)$/;
function tidy(at, dir) {
  const all = readdirSync(dir).filter((f) => process.env.CI || !LEFT.test(f));
  let bytes = 0;
  if (all.length > 20) throw new Error(`${at} has more than 20 files. Please link to your code instead`);
  for (const f of all) {
    const s = lstatSync(join(dir, f));
    if (!s.isFile()) throw new Error(`${at}/${f} is not an ordinary file. No folders and no links to other files, please`);
    if (f === "model.onnx") {
      if (s.size > LIMITS.bytes) throw new Error(`${at}/${f} is larger than ${LIMITS.bytes / 1e6} MB`);
      continue;
    }
    if (!TEXT.test(f)) throw new Error(`${at}/${f} is not allowed. Only model.onnx, and text: .md .py .json .txt .toml .yml`);
    if (readFileSync(join(dir, f)).includes(0)) throw new Error(`${at}/${f} is not a text file`);
    bytes += s.size;
  }
  if (bytes > 3e5) throw new Error(`The texts in ${at} are larger than 300 kB together. Please link to your code instead`);
}
var PINNED = /^https:\/\/(github\.com|gitlab\.com|codeberg\.org|huggingface\.co)\/[^\s"'<>?#]{3,120}\/[0-9a-f]{40}(\/[^\s"'<>?#]{0,120})?$/;
function readCard(side, id) {
  const at = `models/${side}/${id}`, dir = folder(side, id);
  tidy(at, dir);
  for (const [f, why] of [["model.onnx", "the trained model"], ["card.json", "who made it"], ["method.md", "how it was made"]]) if (!existsSync(join(dir, f))) throw new Error(`${at}/${f} is missing: ${why}`);
  const c = JSON.parse(readFileSync(join(dir, "card.json"), "utf8")), card = { name: clean(c.name, 30), author: clean(c.author, 40), method: clean(c.method, 60), kind: c.kind, about: clean(c.about, 160) };
  if (!card.name || !card.author || !card.method) throw new Error(`${at}/card.json needs a "name", an "author" and a "method"`);
  if (card.author === "Your name") throw new Error(`${at}/card.json still says "Your name". Who made it?`);
  if (!KINDS.includes(c.kind)) throw new Error(`${at}/card.json needs "kind": "learned", or "heuristic" if its behaviour was written by hand or imitates something that was`);
  if (!/^[a-z\d](?:[a-z\d-]{0,38})$/i.test(c.github ?? "")) throw new Error(`${at}/card.json needs "github": your name on GitHub`);
  card.github = c.github;
  if (c.github.toLowerCase() === ORGANISER) card.organiser = true;
  if (/^https:\/\/[^\s"'<>]{4,190}$/.test(c.link ?? "")) card.link = c.link;
  if (c.code !== void 0 && !PINNED.test(c.code)) throw new Error(`"code" in ${at}/card.json must be a link to one commit, with all its 40 letters and digits: https://github.com/you/project/tree/<commit>`);
  if (c.code) card.code = c.code;
  else for (const [f, why, least] of [["model.py", "your network", 100], ["train.py", "running it makes model.onnx", 300]]) if (!existsSync(join(dir, f)) || readFileSync(join(dir, f), "utf8").trim().length < least) throw new Error(`${at}/${f} is missing or empty: ${why}. Start from the folder template/, or if your code is larger, put a link to it in card.json: "code": "https://github.com/you/project/tree/<commit>"`);
  const parts = new Map(readFileSync(join(dir, "method.md"), "utf8").replace(/<!--[\s\S]*?-->/g, "").split(/^## +/m).slice(1).map((p) => [p.split("\n")[0].trim().toLowerCase(), p.split("\n").slice(1).join(" ").trim()]));
  for (const [part, least] of [["method", 100], ["training", card.kind === "learned" ? 60 : 0], ["code", 10]]) if ((parts.get(part)?.length ?? 0) < least) throw new Error(`${at}/method.md needs a longer "## ${part[0].toUpperCase() + part.slice(1)}" part. See template/${side}${card.kind === "heuristic" ? "-heuristic" : ""}/method.md`);
  return card;
}
function check(path, side) {
  const model = new Model(readFileSync(path)), plain = network(model, side), pilot = side === "prey" ? alone(plain) : plain, t = performance.now(), looks = 40;
  const rules = WORLDS.Official.rules, sky = new Arena(rules, 1), still = RULES[other(side)][FIXED[side][0]].pilot;
  for (let k = 0; k < looks; k++) {
    if (performance.now() - t > 60 * looks + 1e3) throw new Error("Too slow: the limit is 60 ms for one decision of everybody");
    const mine = pilot.act(side === "prey" ? sky.preyObs : sky.predatorObs, side === "prey" ? sky.n : 1), theirs = still.act(side === "prey" ? sky.predatorObs : sky.preyObs, side === "prey" ? 1 : sky.n);
    if (!Array.from(mine).every(Number.isFinite)) throw new Error("The model answers with something that is not a number");
    side === "prey" ? sky.step(mine, theirs) : sky.step(theirs, mine);
  }
  const ms = (performance.now() - t) / looks;
  if (ms > 60) throw new Error(`Too slow: ${ms.toFixed(0)} ms for one decision of everybody. The limit is 60`);
  return { weights: model.numbers, ms };
}
function copies(side) {
  const sky = new Arena(WORLDS.Official.rules, 7), views = [], still = RULES[other(side)][FIXED[side][0]].pilot, guide = RULES[side][FIXED[other(side)][0]].pilot, rows = side === "prey" ? 24 : 1, long = side === "prey" ? PREY_OBS : PREDATOR_OBS;
  for (let k = 0; k < 400; k++) {
    if (k % 10 === 9) views.push(Float32Array.from((side === "prey" ? sky.preyObs : sky.predatorObs).subarray(0, rows * long)));
    const mine = guide.act(side === "prey" ? sky.preyObs : sky.predatorObs, side === "prey" ? sky.n : 1), theirs = still.act(side === "prey" ? sky.predatorObs : sky.preyObs, side === "prey" ? 1 : sky.n);
    if (side === "prey") sky.step(mine, theirs);
    else sky.step(theirs, mine);
  }
  const cut = (v) => Math.min(1, Math.max(-1, v)), told = [...Object.keys(RULES[side]), ...entries(side)].map((id) => {
    const p = load(side, id);
    return { id, says: views.map((v) => Array.from(p.act(v, rows), cut)) };
  });
  for (const [k, a] of told.entries()) for (const b of told.slice(0, k)) if (a.says.every((v, i) => v.every((x, n) => Math.abs(x - b.says[i][n]) < 1e-3))) throw new Error(`${side}/${a.id} decides exactly like ${b.id}. Only the first one of them has a place`);
}
if (!isMainThread) {
  const pilots = /* @__PURE__ */ new Map(), get = (s, n) => {
    const k = s + n;
    if (!pilots.has(k)) pilots.set(k, load(s, n));
    return pilots.get(k);
  };
  parentPort.on("message", (j) => {
    parentPort.postMessage({ ...j, result: match(WORLDS[j.world].rules, j.seed, workerData.seconds, get("prey", j.prey), get("predator", j.predator)) });
  });
}
function run(jobs, seconds = SECONDS) {
  return new Promise((yes, no) => {
    const done = [], n = Math.min(jobs.length, Math.max(1, availableParallelism() - 1)), left = [...jobs];
    if (!jobs.length) return yes(done);
    const crew = Array.from({ length: n }, () => new Worker(fileURLToPath(import.meta.url), { workerData: { seconds } }));
    for (const w of crew) {
      const next = () => {
        const j = left.shift();
        if (j) w.postMessage(j);
      };
      w.on("error", (e) => {
        crew.forEach((c) => c.terminate());
        no(e);
      });
      w.on("message", (d) => {
        done.push(d);
        if (done.length === jobs.length) {
          crew.forEach((c) => c.terminate());
          yes(done);
        } else next();
      });
      next();
    }
  });
}
var mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
var round = (v, by = 10) => Math.round(v * by) / by;
var KEY = process.env.FLOCK_STARTS ?? "";
var practice = (n) => Array.from({ length: n }, (_, i) => 1e3 + i);
var secret = (n) => Array.from({ length: n }, (_, i) => createHmac("sha256", KEY).update(`start ${i}`).digest().readUInt32BE() >>> 1);
var mark = () => createHmac("sha256", KEY).update("which key").digest("hex").slice(0, 12);
async function judge(preview) {
  if (!preview && KEY.length < 32) throw new Error("The real judge needs its key, FLOCK_STARTS. For the same with the practice starts: node flock.mjs judge preview");
  const seeds = preview ? practice : secret, starts = preview ? void 0 : mark(), at = (f) => join(root, "results", f), read = (f) => existsSync(at(f)) ? JSON.parse(readFileSync(at(f), "utf8")) : void 0;
  let old = read("leaderboard.json"), was = read("matches.json")?.played ?? {};
  const today = (/* @__PURE__ */ new Date()).toISOString().slice(0, 10), dates = new Map(SIDES.flatMap((s) => (old?.[s] ?? []).flatMap((e) => e.date ? [[`${s}/${e.id}/${e.hash}`, e.date]] : [])));
  if (old?.version !== VERSION || old.seeds !== SEEDS || old.seconds !== SECONDS || !preview && old.starts !== starts) {
    old = void 0;
    was = {};
  }
  const known = (side, m) => old?.[side].find((e) => e.id === m.id && e.hash === m.hash);
  const all = Object.fromEntries(SIDES.map((side) => [side, [
    ...Object.entries(RULES[side]).map(([id, r]) => ({ id, hash: "rule", rule: true, weights: 0, name: id, author: "Built in", method: "Hand-written rule", kind: "heuristic", about: r.about })),
    ...entries(side).map((id) => {
      const card = readCard(side, id), file = readFileSync(fileOf(side, id)), hash = createHash("sha256").update(file).digest("hex").slice(0, 16);
      return { id, hash, weights: new Model(file).numbers, date: dates.get(`${side}/${id}/${hash}`) ?? today, ...card };
    })
  ]]));
  const pair2 = (side, me, foe) => side === "prey" ? `${me}|${foe}` : `${foe}|${me}`;
  const lead = (rank) => Object.fromEntries(SIDES.map((s) => [s, Object.fromEntries(KINDS.flatMap((k) => {
    const best = rank[s].find((m) => !m.rule && m.kind === k && all[s].some((o) => o.id === m.id && o.hash === m.hash && o.kind === k));
    return best ? [[k, best.id]] : [];
  }))]));
  const opponents = (side, of) => [...FIXED[side], ...KINDS.flatMap((k) => of[other(side)][k] ?? [])];
  const before = old ? lead(old) : { prey: {}, predator: {} }, quick2 = preview && !!old;
  const jobs = /* @__PURE__ */ new Map(), add = (side, me, foe, world, n) => {
    const [prey, predator] = pair2(side, me, foe).split("|");
    for (const seed of seeds(n)) jobs.set([prey, predator, world, seed].join("|"), { prey, predator, world, seed });
  };
  for (const side of SIDES) for (const m of all[side]) {
    const mine = known(side, m);
    if (!mine) for (const foe of FIXED[side]) for (const world of Object.keys(WORLDS)) add(side, m.id, foe, world, world === "Official" ? SEEDS : SEEDS / 2);
    if (quick2 && mine) continue;
    for (const foe of quick2 ? opponents(side, before) : all[other(side)].map((o) => o.id)) if (!mine || !known(other(side), all[other(side)].find((o) => o.id === foe)) || !was[pair2(side, m.id, foe)]) add(side, m.id, foe, "Official", SEEDS);
  }
  const size2 = (j) => all.prey.find((m) => m.id === j.prey).weights * 240 + all.predator.find((m) => m.id === j.predator).weights;
  const t = Date.now(), done = await run([...jobs.values()].sort((a, b) => size2(b) - size2(a)));
  const played = {}, order = new Map(seeds(SEEDS).map((s, k) => [s, k]));
  for (const p of all.prey) for (const q of all.predator) {
    const key = `${p.id}|${q.id}`;
    if (was[key] && known("prey", p) && known("predator", q)) played[key] = was[key];
  }
  for (const d of done) if (d.world === "Official") (played[`${d.prey}|${d.predator}`] ??= [])[order.get(d.seed)] = round(d.result.catches);
  for (const side of SIDES) all[side] = all[side].map((m) => {
    const mine = known(side, m);
    if (mine) return { ...m, fixed: mine.fixed, fixedError: mine.fixedError, worlds: mine.worlds, habits: mine.habits };
    const plain = done.filter((d) => d[side] === m.id && FIXED[side].includes(d[other(side)])), official = plain.filter((d) => d.world === "Official");
    const [fixed, fixedError] = score(side, m.id, FIXED[side]);
    return { ...m, fixed, fixedError, worlds: Object.fromEntries(Object.keys(WORLDS).map((w) => [w, round(mean(plain.filter((d) => d.world === w).map((d) => d.result.catches)))])), habits: Object.fromEntries(["dives", "hits", "life", "tight", "alignment", "order", "gap"].map((k) => [k, round(mean(official.map((d) => d.result[k])), 1e3)])) };
  });
  function score(side, id, foes) {
    const per = Array.from({ length: SEEDS }, (_, s) => mean(foes.map((f) => played[pair2(side, id, f)][s]))), m = mean(per);
    return [round(m), round(Math.sqrt(per.reduce((a, v) => a + (v - m) ** 2, 0) / (SEEDS - 1) / SEEDS))];
  }
  function ranked(side, of) {
    const foes = opponents(side, of), first = Object.values(of[side]);
    const list2 = all[side].map((m) => {
      if (quick2 && known(side, m)) return { ...known(side, m), place: void 0 };
      const [now2, error] = score(side, m.id, foes), against = Object.fromEntries(foes.map((f) => [f, round(mean(played[pair2(side, m.id, f)]))]));
      const worst = Object.entries(against).sort((a, b) => side === "prey" ? b[1] - a[1] : a[1] - b[1])[0][0];
      return { ...m, score: now2, error, worst, against, everyone: Object.fromEntries(all[other(side)].flatMap((o) => {
        const r = played[pair2(side, m.id, o.id)];
        return r ? [[o.id, round(mean(r))]] : [];
      })) };
    }).sort((a, b) => (side === "prey" ? a.score - b.score : b.score - a.score) || +first.includes(b.id) - +first.includes(a.id) || (a.id < b.id ? -1 : 1));
    const sent = list2.filter((m) => !m.rule), place = places(sent);
    return list2.map((m) => m.rule ? m : { ...m, place: place[sent.indexOf(m)] });
  }
  let now = before, board = { prey: ranked("prey", now), predator: ranked("predator", now) };
  for (const seen = /* @__PURE__ */ new Set([JSON.stringify(now)]); !quick2; ) {
    const next = lead(board), key = JSON.stringify(next);
    if (seen.has(key)) break;
    seen.add(key);
    now = next;
    board = { prey: ranked("prey", now), predator: ranked("predator", now) };
  }
  for (const side of SIDES) {
    const foes = board[other(side)], front = /* @__PURE__ */ new Set([...opponents(side, now), ...foes.filter((o) => o.rule).map((o) => o.id), ...foes.filter((o) => !o.rule).slice(0, FRONT).map((o) => o.id)]);
    for (const m of board[side]) m.everyone = Object.fromEntries(Object.entries(m.everyone).filter(([id]) => front.has(id)));
  }
  if (!preview) {
    mkdirSync(join(root, "results"), { recursive: true });
    writeFileSync(at("leaderboard.json"), JSON.stringify({ version: VERSION, starts, seeds: SEEDS, seconds: SECONDS, leaders: now, panel: { prey: opponents("prey", now), predator: opponents("predator", now) }, ...board }, null, 1) + "\n");
    writeFileSync(at("matches.json"), `{"version":"${VERSION}","starts":"${starts}","played":{
${Object.entries(played).map(([k, v]) => `${JSON.stringify(k)}:${JSON.stringify(v)}`).join(",\n")}
}}
`);
  }
  if (preview) console.log("A preview, from the practice starts. The real score comes from other starts, so it will be a little different.\nIf it becomes the best of its kind, it becomes an opponent itself, and all scores of the other side change with it\n");
  console.log(`${jobs.size} matches in ${((Date.now() - t) / 1e3).toFixed(0)} s`);
  for (const side of SIDES) {
    console.log(`
${side} (catches a minute, ${side === "prey" ? "fewer" : "more"} is better), against ${opponents(side, now).join(", ")}`);
    for (const e of board[side]) console.log(`  ${(e.place ? String(e.place) : "").padStart(3)}  ${e.name.padEnd(12)} ${e.score.toFixed(1).padStart(6)} \xB1 ${e.error.toFixed(1)}   ${e.rule ? "built in" : e.kind}   against the fixed ones ${e.fixed.toFixed(1)} \xB1 ${e.fixedError.toFixed(1)}   ${Object.entries(e.worlds).filter(([w]) => w !== "Official").map(([w, v]) => `${w} ${v}`).join("  ")}`);
  }
}
if (isMainThread) {
  const [what, ...rest] = process.argv.slice(2), sideOf = (p) => {
    const s = rest[1] ?? SIDES.find((s2) => p.replaceAll("\\", "/").split("/").includes(s2));
    if (!SIDES.includes(s)) throw new Error("Say which side it is: node flock.mjs check my.onnx prey");
    return s;
  };
  try {
    if (what === "check") {
      const files = rest[0] ? [[sideOf(rest[0]), rest[0]]] : SIDES.flatMap((s) => entries(s).map((id) => {
        if (!/^[a-z0-9][a-z0-9-]{0,29}$/.test(id) || Object.hasOwn(RULES[s], id) || id in {}) throw new Error(`${id}: use only small letters, digits and - in the folder name`);
        readCard(s, id);
        return [s, fileOf(s, id)];
      }));
      for (const [s, f] of files) {
        const r = check(f, s);
        console.log(`ok  ${f.replaceAll("\\", "/").split("/").slice(-3).join("/")}  ${r.weights.toLocaleString("en")} weights, ${r.ms.toFixed(1)} ms a decision`);
      }
      if (!rest[0]) for (const s of SIDES) {
        copies(s);
        const many2 = /* @__PURE__ */ new Map();
        for (const id of entries(s)) {
          const c = readCard(s, id), who = c.github.toLowerCase(), n = (many2.get(who) ?? 0) + 1;
          many2.set(who, n);
          if (n > MOST2 && !c.organiser) throw new Error(`${c.github} has more than ${MOST2} models in models/${s}. Please take one away first`);
        }
      }
    } else if (what === "play") {
      const world = rest[2] ?? "Official";
      if (!Object.hasOwn(WORLDS, world)) throw new Error(`There is no world called ${world}. Choose from: ${Object.keys(WORLDS).join(", ")}`);
      const r = await run(practice(SEEDS).map((seed) => ({ prey: rest[0], predator: rest[1], world, seed })));
      console.log(`${rest[0]} v ${rest[1]}: ${mean(r.map((d) => d.result.catches)).toFixed(1)} catches a minute (${r.map((d) => d.result.catches).sort((a, b) => a - b).join(" ")})`);
    } else if (what === "trace") {
      const out = Object.keys(WORLDS).map((world, k) => {
        const a = new Arena(WORLDS[world].rules, k + 1), prey = RULES.prey.Boids.pilot, falcon = RULES.predator.Ambusher.pilot, steps2 = [];
        for (let i = 0; i < 150; i++) {
          const p = [...Array.from(prey.act(a.preyObs, a.n))], q = [...Array.from(falcon.act(a.predatorObs, 1))];
          q[2] = q[2] > 0 ? 99 : -99;
          const before = { pos: [...a.pos], vel: [...a.vel], falcon: { ...a.falcon }, preyObs: [...a.preyObs], predatorObs: [...a.predatorObs], prey: p, predator: q }, caught = a.step(p, q);
          const answers = i % 50 ? void 0 : Object.fromEntries(SIDES.map((s) => [s, Object.fromEntries([...Object.keys(RULES[s]), ...entries(s)].map((id) => [id, [...Array.from(load(s, id).act(Float32Array.from(s === "prey" ? before.preyObs : before.predatorObs), s === "prey" ? a.n : 1))]]))]));
          if (i % 3 === 0 || caught.length) steps2.push({ ...before, answers, caught, after: [...a.pos] });
        }
        return { world, steps: steps2 };
      });
      process.stdout.write(JSON.stringify(out));
    } else if (what === "judge") await judge(rest[0] === "preview");
    else console.log("node flock.mjs check [FILE.onnx prey|predator]\nnode flock.mjs play PREY PREDATOR [WORLD]    names from the leaderboard, or .onnx files\nnode flock.mjs judge preview    every new model against everybody");
  } catch (e) {
    console.error("Not ok: " + e.message);
    process.exit(1);
  }
}
