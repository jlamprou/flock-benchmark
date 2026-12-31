// The judge. check: is this model allowed? play: one pairing. judge: score every model and write the leaderboard.
import { createHash, createHmac } from "node:crypto"
import { availableParallelism } from "node:os"
import { existsSync, lstatSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads"
import { Arena, PREDATOR_OBS, PREY_OBS, VERSION, WORLDS } from "../engine/engine"
import { LIMITS, Model } from "../engine/onnx"
import { FIXED, RULES, match, network, places, type Pilot, type Result, type Side } from "../engine/play"

const SIDES: Side[] = ["prey", "predator"], SECONDS = 60, SEEDS = 8
type Kind = "learned" | "heuristic"
const KINDS: Kind[] = ["learned", "heuristic"], ORGANISER = "jlamprou", MOST = 3, FRONT = 10 // models of one person on one side, and how many of the best everybody is shown against
const other = (s: Side): Side => (s === "prey" ? "predator" : "prey")
const root = process.cwd(), folder = (side: Side, id: string) => join(root, "models", side, id), fileOf = (side: Side, id: string) => join(folder(side, id), "model.onnx")
const entries = (side: Side) => readdirSync(join(root, "models", side), { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => d.name).sort()
type Card = { name: string; author: string; method: string; kind: Kind; github?: string; organiser?: boolean; about?: string; link?: string; code?: string }
// score: against the opponents of today. fixed: only against the two rules that never change, so this number stays
// date: since when exactly this model is here. everyone: also against the best of the other side, whether they count or not
type Entry = Card & { id: string; hash: string; rule?: boolean; place?: number; date?: string; weights: number; score: number; error: number; fixed: number; fixedError: number; worst: string; against: Record<string, number>; worlds: Record<string, number>; habits: Omit<Result, "catches">; everyone: Record<string, number> }
type Leaders = Record<Side, Partial<Record<Kind, string>>>

// Every bird decides alone. But a model gets the whole flock at once, so it could pass on what others see, or give each
// row a job of its own. So at every step a few birds, picked at random, are asked again without the rest of the flock
function alone(pilot: Pilot): Pilot {
  const FEW = 4, some = new Float32Array(FEW * PREY_OBS), who = new Int32Array(FEW), fair = (v: number) => Math.min(1, Math.max(-1, v || 0))
  return { act(obs, rows) {
    const all = pilot.act(obs, rows)
    for (let k = 0; k < FEW; k++) { who[k] = Math.floor(Math.random() * rows); some.set(obs.subarray(who[k] * PREY_OBS, (who[k] + 1) * PREY_OBS), k * PREY_OBS) }
    const again = pilot.act(some, FEW)
    for (let k = 0; k < FEW * 2; k++) if (Math.abs(fair(again[k]) - fair(all[who[k >> 1] * 2 + (k & 1)])) > 1e-3) throw new Error("A bird decides differently when the others are not there. Every row must be answered on its own: birds may not know what others see, or which number they have")
    return all
  } }
}
function load(side: Side, name: string): Pilot {
  if (Object.hasOwn(RULES[side], name)) return RULES[side][name].pilot
  const pilot = network(new Model(readFileSync(name.endsWith(".onnx") ? name : fileOf(side, name))), side)
  return side === "prey" ? alone(pilot) : pilot
}
const clean = (v: unknown, most: number) => (typeof v === "string" ? v.replace(/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u2028-\u202e\u2066-\u2069<>`]/g, "").replace(/::+/g, ":").trim().slice(0, most) : "")
// Next to the three files there may be training code to read. Nothing that runs by itself, hides something or points elsewhere
const TEXT = /^[\w][\w.-]{0,60}\.(md|py|json|txt|toml|ya?ml)$/i
// What a training leaves in the folder on your own computer. Git never sends it, so where submissions arrive nothing is left out
const LEFT = /^(\w[\w-]*\.pt|__pycache__)$/
function tidy(at: string, dir: string) {
  const all = readdirSync(dir).filter((f) => process.env.CI || !LEFT.test(f))
  let bytes = 0
  if (all.length > 20) throw new Error(`${at} has more than 20 files. Please link to your code instead`)
  for (const f of all) {
    const s = lstatSync(join(dir, f))
    if (!s.isFile()) throw new Error(`${at}/${f} is not an ordinary file. No folders and no links to other files, please`)
    if (f === "model.onnx") { if (s.size > LIMITS.bytes) throw new Error(`${at}/${f} is larger than ${LIMITS.bytes / 1e6} MB`); continue }
    if (!TEXT.test(f)) throw new Error(`${at}/${f} is not allowed. Only model.onnx, and text: .md .py .json .txt .toml .yml`)
    if (readFileSync(join(dir, f)).includes(0)) throw new Error(`${at}/${f} is not a text file`)
    bytes += s.size
  }
  if (bytes > 3e5) throw new Error(`The texts in ${at} are larger than 300 kB together. Please link to your code instead`)
}
// Code that lives somewhere else must be one version of it, which nobody can change afterwards
const PINNED = /^https:\/\/(github\.com|gitlab\.com|codeberg\.org|huggingface\.co)\/[^\s"'<>?#]{3,120}\/[0-9a-f]{40}(\/[^\s"'<>?#]{0,120})?$/
// A place on the leaderboard takes the trained model, a card, the method behind it, and the code that made it. Nothing here
// ever runs that code: people read it, and run it themselves
function readCard(side: Side, id: string): Card {
  const at = `models/${side}/${id}`, dir = folder(side, id)
  tidy(at, dir)
  for (const [f, why] of [["model.onnx", "the trained model"], ["card.json", "who made it"], ["method.md", "how it was made"]]) if (!existsSync(join(dir, f))) throw new Error(`${at}/${f} is missing: ${why}`)
  const c = JSON.parse(readFileSync(join(dir, "card.json"), "utf8")), card: Card = { name: clean(c.name, 30), author: clean(c.author, 40), method: clean(c.method, 60), kind: c.kind, about: clean(c.about, 160) }
  if (!card.name || !card.author || !card.method) throw new Error(`${at}/card.json needs a "name", an "author" and a "method"`)
  if (card.author === "Your name") throw new Error(`${at}/card.json still says "Your name". Who made it?`)
  if (!KINDS.includes(c.kind)) throw new Error(`${at}/card.json needs "kind": "learned", or "heuristic" if its behaviour was written by hand or imitates something that was`)
  if (!/^[a-z\d](?:[a-z\d-]{0,38})$/i.test(c.github ?? "")) throw new Error(`${at}/card.json needs "github": your name on GitHub`)
  card.github = c.github
  if (c.github.toLowerCase() === ORGANISER) card.organiser = true
  if (/^https:\/\/[^\s"'<>]{4,190}$/.test(c.link ?? "")) card.link = c.link
  if (c.code !== undefined && !PINNED.test(c.code)) throw new Error(`"code" in ${at}/card.json must be a link to one commit, with all its 40 letters and digits: https://github.com/you/project/tree/<commit>`)
  if (c.code) card.code = c.code
  else for (const [f, why, least] of [["model.py", "your network", 100], ["train.py", "running it makes model.onnx", 300]] as const) if (!existsSync(join(dir, f)) || readFileSync(join(dir, f), "utf8").trim().length < least) throw new Error(`${at}/${f} is missing or empty: ${why}. Start from the folder template/, or if your code is larger, put a link to it in card.json: "code": "https://github.com/you/project/tree/<commit>"`)
  const parts = new Map(readFileSync(join(dir, "method.md"), "utf8").replace(/<!--[\s\S]*?-->/g, "").split(/^## +/m).slice(1).map((p) => [p.split("\n")[0].trim().toLowerCase(), p.split("\n").slice(1).join(" ").trim()]))
  for (const [part, least] of [["method", 100], ["training", card.kind === "learned" ? 60 : 0], ["code", 10]] as const) if ((parts.get(part)?.length ?? 0) < least) throw new Error(`${at}/method.md needs a longer "## ${part[0].toUpperCase() + part.slice(1)}" part. See template/${side}${card.kind === "heuristic" ? "-heuristic" : ""}/method.md`)
  return card
}
function check(path: string, side: Side) {
  const model = new Model(readFileSync(path)), plain = network(model, side), pilot = side === "prey" ? alone(plain) : plain, t = performance.now(), looks = 40
  // A real game, to see that it copes with real views and answers in time
  const rules = WORLDS.Official.rules, sky = new Arena(rules, 1), still = RULES[other(side)][FIXED[side][0]].pilot
  for (let k = 0; k < looks; k++) { if (performance.now() - t > 60 * looks + 1000) throw new Error("Too slow: the limit is 60 ms for one decision of everybody"); const mine = pilot.act(side === "prey" ? sky.preyObs : sky.predatorObs, side === "prey" ? sky.n : 1), theirs = still.act(side === "prey" ? sky.predatorObs : sky.preyObs, side === "prey" ? 1 : sky.n); if (!Array.from(mine).every(Number.isFinite)) throw new Error("The model answers with something that is not a number"); side === "prey" ? sky.step(mine, theirs) : sky.step(theirs, mine) }
  const ms = (performance.now() - t) / looks
  if (ms > 60) throw new Error(`Too slow: ${ms.toFixed(0)} ms for one decision of everybody. The limit is 60`)
  return { weights: model.numbers, ms }
}

// A model that decides like another one is not a new model, however different the file is. Everybody answers the same views
function copies(side: Side) {
  const sky = new Arena(WORLDS.Official.rules, 7), views: Float32Array[] = [], still = RULES[other(side)][FIXED[side][0]].pilot, guide = RULES[side][FIXED[other(side)][0]].pilot, rows = side === "prey" ? 24 : 1, long = side === "prey" ? PREY_OBS : PREDATOR_OBS
  for (let k = 0; k < 400; k++) {
    if (k % 10 === 9) views.push(Float32Array.from((side === "prey" ? sky.preyObs : sky.predatorObs).subarray(0, rows * long)))
    const mine = guide.act(side === "prey" ? sky.preyObs : sky.predatorObs, side === "prey" ? sky.n : 1), theirs = still.act(side === "prey" ? sky.predatorObs : sky.preyObs, side === "prey" ? 1 : sky.n)
    if (side === "prey") sky.step(mine, theirs); else sky.step(theirs, mine)
  }
  const cut = (v: number) => Math.min(1, Math.max(-1, v)), told = [...Object.keys(RULES[side]), ...entries(side)].map((id) => { const p = load(side, id); return { id, says: views.map((v) => Array.from(p.act(v, rows), cut)) } })
  for (const [k, a] of told.entries()) for (const b of told.slice(0, k)) if (a.says.every((v, i) => v.every((x, n) => Math.abs(x - b.says[i][n]) < 1e-3))) throw new Error(`${side}/${a.id} decides exactly like ${b.id}. Only the first one of them has a place`)
}

type Job = { prey: string; predator: string; world: string; seed: number }
type Done = Job & { result: Result }
if (!isMainThread) {
  const pilots = new Map<string, Pilot>(), get = (s: Side, n: string) => { const k = s + n; if (!pilots.has(k)) pilots.set(k, load(s, n)); return pilots.get(k)! }
  parentPort!.on("message", (j: Job) => {
    parentPort!.postMessage({ ...j, result: match(WORLDS[j.world].rules, j.seed, workerData.seconds, get("prey", j.prey), get("predator", j.predator)) })
  })
}
function run(jobs: Job[], seconds = SECONDS) {
  return new Promise<Done[]>((yes, no) => {
    const done: Done[] = [], n = Math.min(jobs.length, Math.max(1, availableParallelism() - 1)), left = [...jobs]
    if (!jobs.length) return yes(done)
    const crew = Array.from({ length: n }, () => new Worker(fileURLToPath(import.meta.url), { workerData: { seconds } }))
    for (const w of crew) {
      const next = () => { const j = left.shift(); if (j) w.postMessage(j) }
      w.on("error", (e) => { crew.forEach((c) => c.terminate()); no(e) })
      w.on("message", (d: Done) => { done.push(d); if (done.length === jobs.length) { crew.forEach((c) => c.terminate()); yes(done) } else next() })
      next()
    }
  })
}
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length, round = (v: number, by = 10) => Math.round(v * by) / by
// Where a match starts follows from its seed. Everybody may know the seeds for practice. Those of the real judge come from
// a key that only it has, so that nobody can train a model for exactly these matches. They are the same for every model
const KEY = process.env.FLOCK_STARTS ?? ""
const practice = (n: number) => Array.from({ length: n }, (_, i) => 1000 + i)
const secret = (n: number) => Array.from({ length: n }, (_, i) => createHmac("sha256", KEY).update(`start ${i}`).digest().readUInt32BE() >>> 1)
// Tells which key was used without telling the key: with a new one, everybody is scored again
const mark = () => createHmac("sha256", KEY).update("which key").digest("hex").slice(0, 12)

async function judge(preview: boolean) {
  if (!preview && KEY.length < 32) throw new Error("The real judge needs its key, FLOCK_STARTS. For the same with the practice starts: node flock.mjs judge preview")
  const seeds = preview ? practice : secret, starts = preview ? undefined : mark(), at = (f: string) => join(root, "results", f), read = (f: string) => (existsSync(at(f)) ? JSON.parse(readFileSync(at(f), "utf8")) : undefined)
  // What was played before still counts, as long as the rules, the starts and both models are the same
  let old = read("leaderboard.json"), was: Record<string, number[]> = read("matches.json")?.played ?? {}
  // Since when each of them is here. That stays, also when everybody is scored again
  const today = new Date().toISOString().slice(0, 10), dates = new Map<string, string>(SIDES.flatMap((s) => ((old?.[s] ?? []) as Entry[]).flatMap((e) => (e.date ? [[`${s}/${e.id}/${e.hash}`, e.date] as [string, string]] : []))))
  if (old?.version !== VERSION || old.seeds !== SEEDS || old.seconds !== SECONDS || (!preview && old.starts !== starts)) { old = undefined; was = {} }
  type Known = Omit<Entry, "place" | "score" | "error" | "worst" | "against" | "everyone">
  const known = (side: Side, m: { id: string; hash: string }): Entry | undefined => old?.[side].find((e: Entry) => e.id === m.id && e.hash === m.hash)
  const all = Object.fromEntries(SIDES.map((side) => [side, [
    ...Object.entries(RULES[side]).map(([id, r]) => ({ id, hash: "rule", rule: true, weights: 0, name: id, author: "Built in", method: "Hand-written rule", kind: "heuristic", about: r.about })),
    ...entries(side).map((id) => { const card = readCard(side, id), file = readFileSync(fileOf(side, id)), hash = createHash("sha256").update(file).digest("hex").slice(0, 16); return { id, hash, weights: new Model(file).numbers, date: dates.get(`${side}/${id}/${hash}`) ?? today, ...card } }),
  ]])) as Record<Side, Known[]>
  const pair = (side: Side, me: string, foe: string) => (side === "prey" ? `${me}|${foe}` : `${foe}|${me}`)

  // The best of each kind that somebody sent in. The rules that come with the benchmark never lead
  const lead = (rank: Record<Side, { id: string; kind: Kind; rule?: boolean; hash: string }[]>): Leaders => Object.fromEntries(SIDES.map((s) => [s, Object.fromEntries(KINDS.flatMap((k) => { const best = rank[s].find((m) => !m.rule && m.kind === k && all[s].some((o) => o.id === m.id && o.hash === m.hash && o.kind === k)); return best ? [[k, best.id]] : [] }))])) as Leaders
  const opponents = (side: Side, of: Leaders) => [...FIXED[side], ...KINDS.flatMap((k) => of[other(side)][k] ?? [])]
  const before: Leaders = old ? lead(old) : { prey: {}, predator: {} }, quick = preview && !!old

  // Everybody meets everybody in the official world, from the same starts. So when a leader changes, all scores follow
  // without playing again. The two other worlds and the habits are only measured against the rules that never change
  const jobs = new Map<string, Job>(), add = (side: Side, me: string, foe: string, world: string, n: number) => { const [prey, predator] = pair(side, me, foe).split("|"); for (const seed of seeds(n)) jobs.set([prey, predator, world, seed].join("|"), { prey, predator, world, seed }) }
  for (const side of SIDES) for (const m of all[side]) {
    const mine = known(side, m)
    if (!mine) for (const foe of FIXED[side]) for (const world of Object.keys(WORLDS)) add(side, m.id, foe, world, world === "Official" ? SEEDS : SEEDS / 2)
    if (quick && mine) continue
    for (const foe of quick ? opponents(side, before) : all[other(side)].map((o) => o.id)) if (!mine || !known(other(side), all[other(side)].find((o) => o.id === foe)!) || !was[pair(side, m.id, foe)]) add(side, m.id, foe, "Official", SEEDS)
  }
  // The slowest first, so that no worker is left with a long one at the end
  const size = (j: Job) => all.prey.find((m) => m.id === j.prey)!.weights * 240 + all.predator.find((m) => m.id === j.predator)!.weights
  const t = Date.now(), done = await run([...jobs.values()].sort((a, b) => size(b) - size(a)))
  const played: Record<string, number[]> = {}, order = new Map(seeds(SEEDS).map((s, k) => [s, k]))
  for (const p of all.prey) for (const q of all.predator) { const key = `${p.id}|${q.id}`; if (was[key] && known("prey", p) && known("predator", q)) played[key] = was[key] }
  for (const d of done) if (d.world === "Official") (played[`${d.prey}|${d.predator}`] ??= [])[order.get(d.seed)!] = round(d.result.catches)
  for (const side of SIDES) all[side] = all[side].map((m) => {
    const mine = known(side, m)
    if (mine) return { ...m, fixed: mine.fixed, fixedError: mine.fixedError, worlds: mine.worlds, habits: mine.habits }
    const plain = done.filter((d) => d[side] === m.id && FIXED[side].includes(d[other(side)])), official = plain.filter((d) => d.world === "Official")
    const [fixed, fixedError] = score(side, m.id, FIXED[side])
    return { ...m, fixed, fixedError, worlds: Object.fromEntries(Object.keys(WORLDS).map((w) => [w, round(mean(plain.filter((d) => d.world === w).map((d) => d.result.catches)))])), habits: Object.fromEntries((["dives", "hits", "life", "tight", "alignment", "order", "gap"] as const).map((k) => [k, round(mean(official.map((d) => d.result[k])), 1000)])) as Entry["habits"] }
  })

  // The average over the opponents, and how sure that is: from the differences between the starts
  function score(side: Side, id: string, foes: string[]): [number, number] {
    const per = Array.from({ length: SEEDS }, (_, s) => mean(foes.map((f) => played[pair(side, id, f)][s]))), m = mean(per)
    return [round(m), round(Math.sqrt(per.reduce((a, v) => a + (v - m) ** 2, 0) / (SEEDS - 1) / SEEDS))]
  }
  function ranked(side: Side, of: Leaders): Entry[] {
    const foes = opponents(side, of), first = Object.values(of[side])
    const list = all[side].map((m) => {
      if (quick && known(side, m)) return { ...known(side, m)!, place: undefined }
      const [now, error] = score(side, m.id, foes), against = Object.fromEntries(foes.map((f) => [f, round(mean(played[pair(side, m.id, f)]))]))
      const worst = Object.entries(against).sort((a, b) => (side === "prey" ? b[1] - a[1] : a[1] - b[1]))[0][0]
      return { ...m, score: now, error, worst, against, everyone: Object.fromEntries(all[other(side)].flatMap((o) => { const r = played[pair(side, m.id, o.id)]; return r ? [[o.id, round(mean(r))]] : [] })) }
    }).sort((a, b) => (side === "prey" ? a.score - b.score : b.score - a.score) || +first.includes(b.id) - +first.includes(a.id) || (a.id < b.id ? -1 : 1))
    const sent = list.filter((m) => !m.rule), place = places(sent)
    return list.map((m) => (m.rule ? m : { ...m, place: place[sent.indexOf(m)] }))
  }
  // A new leader changes the scores of the other side, which may have a new leader then. So look again until nothing changes.
  // Should it go round in circles, it stops where it was before
  let now = before, board = { prey: ranked("prey", now), predator: ranked("predator", now) }
  for (const seen = new Set([JSON.stringify(now)]); !quick;) {
    const next = lead(board), key = JSON.stringify(next)
    if (seen.has(key)) break
    seen.add(key); now = next
    board = { prey: ranked("prey", now), predator: ranked("predator", now) }
  }
  // What the leaderboard shows of everybody against everybody: the opponents, the built-in rules and the ten best. With all of
  // them, the file would grow with the square of the models. Every match that was played stays in matches.json
  for (const side of SIDES) {
    const foes = board[other(side)], front = new Set([...opponents(side, now), ...foes.filter((o) => o.rule).map((o) => o.id), ...foes.filter((o) => !o.rule).slice(0, FRONT).map((o) => o.id)])
    for (const m of board[side]) m.everyone = Object.fromEntries(Object.entries(m.everyone).filter(([id]) => front.has(id)))
  }
  if (!preview) {
    mkdirSync(join(root, "results"), { recursive: true })
    writeFileSync(at("leaderboard.json"), JSON.stringify({ version: VERSION, starts, seeds: SEEDS, seconds: SECONDS, leaders: now, panel: { prey: opponents("prey", now), predator: opponents("predator", now) }, ...board }, null, 1) + "\n")
    writeFileSync(at("matches.json"), `{"version":"${VERSION}","starts":"${starts}","played":{\n${Object.entries(played).map(([k, v]) => `${JSON.stringify(k)}:${JSON.stringify(v)}`).join(",\n")}\n}}\n`)
  }
  if (preview) console.log("A preview, from the practice starts. The real score comes from other starts, so it will be a little different.\nIf it becomes the best of its kind, it becomes an opponent itself, and all scores of the other side change with it\n")
  console.log(`${jobs.size} matches in ${((Date.now() - t) / 1000).toFixed(0)} s`)
  for (const side of SIDES) {
    console.log(`\n${side} (catches a minute, ${side === "prey" ? "fewer" : "more"} is better), against ${opponents(side, now).join(", ")}`)
    for (const e of board[side]) console.log(`  ${(e.place ? String(e.place) : "").padStart(3)}  ${e.name.padEnd(12)} ${e.score.toFixed(1).padStart(6)} ± ${e.error.toFixed(1)}   ${e.rule ? "built in" : e.kind}   against the fixed ones ${e.fixed.toFixed(1)} ± ${e.fixedError.toFixed(1)}   ${Object.entries(e.worlds).filter(([w]) => w !== "Official").map(([w, v]) => `${w} ${v}`).join("  ")}`)
  }
}

if (isMainThread) {
  const [what, ...rest] = process.argv.slice(2), sideOf = (p: string): Side => { const s = (rest[1] as Side) ?? SIDES.find((s) => p.replaceAll("\\", "/").split("/").includes(s)); if (!SIDES.includes(s)) throw new Error("Say which side it is: node flock.mjs check my.onnx prey"); return s }
  try {
    if (what === "check") {
      const files = rest[0] ? [[sideOf(rest[0]), rest[0]] as const] : SIDES.flatMap((s) => entries(s).map((id) => { if (!/^[a-z0-9][a-z0-9-]{0,29}$/.test(id) || Object.hasOwn(RULES[s], id) || id in {}) throw new Error(`${id}: use only small letters, digits and - in the folder name`); readCard(s, id); return [s, fileOf(s, id)] as const }))
      for (const [s, f] of files) { const r = check(f, s); console.log(`ok  ${f.replaceAll("\\", "/").split("/").slice(-3).join("/")}  ${r.weights.toLocaleString("en")} weights, ${r.ms.toFixed(1)} ms a decision`) }
      if (!rest[0]) for (const s of SIDES) {
        copies(s)
        const many = new Map<string, number>()
        for (const id of entries(s)) { const c = readCard(s, id), who = c.github!.toLowerCase(), n = (many.get(who) ?? 0) + 1; many.set(who, n); if (n > MOST && !c.organiser) throw new Error(`${c.github} has more than ${MOST} models in models/${s}. Please take one away first`) }
      }
    } else if (what === "play") {
      const world = rest[2] ?? "Official"
      if (!Object.hasOwn(WORLDS, world)) throw new Error(`There is no world called ${world}. Choose from: ${Object.keys(WORLDS).join(", ")}`)
      const r = await run(practice(SEEDS).map((seed) => ({ prey: rest[0], predator: rest[1], world, seed })))
      console.log(`${rest[0]} v ${rest[1]}: ${mean(r.map((d) => d.result.catches)).toFixed(1)} catches a minute (${r.map((d) => d.result.catches).sort((a, b) => a - b).join(" ")})`)
    } else if (what === "trace") {
      // What really happened, step by step, to test the Python sky against
      const out = Object.keys(WORLDS).map((world, k) => {
        const a = new Arena(WORLDS[world].rules, k + 1), prey = RULES.prey.Boids.pilot, falcon = RULES.predator.Ambusher.pilot, steps = []
        for (let i = 0; i < 150; i++) {
          const p = [...Array.from(prey.act(a.preyObs, a.n))], q = [...Array.from(falcon.act(a.predatorObs, 1))]
          q[2] = q[2] > 0 ? 99 : -99
          const before = { pos: [...a.pos], vel: [...a.vel], falcon: { ...a.falcon }, preyObs: [...a.preyObs], predatorObs: [...a.predatorObs], prey: p, predator: q }, caught = a.step(p, q)
          // What everybody on the leaderboard would do here, to test python/opponents.py
          const answers = i % 50 ? undefined : Object.fromEntries(SIDES.map((s) => [s, Object.fromEntries([...Object.keys(RULES[s]), ...entries(s)].map((id) => [id, [...Array.from(load(s, id).act(Float32Array.from(s === "prey" ? before.preyObs : before.predatorObs), s === "prey" ? a.n : 1))]]))]))
          if (i % 3 === 0 || caught.length) steps.push({ ...before, answers, caught, after: [...a.pos] })
        }
        return { world, steps }
      })
      process.stdout.write(JSON.stringify(out))
    } else if (what === "judge") await judge(rest[0] === "preview")
    else console.log("node flock.mjs check [FILE.onnx prey|predator]\nnode flock.mjs play PREY PREDATOR [WORLD]    names from the leaderboard, or .onnx files\nnode flock.mjs judge preview    every new model against everybody")
  } catch (e) { console.error("Not ok: " + (e as Error).message); process.exit(1) }
}
