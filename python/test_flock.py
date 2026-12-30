"""Does the Python sky do exactly what the judge does?  node flock.mjs trace > trace.json, then: python python/test_flock.py trace.json"""
import json, sys, torch
from flock import Flock, WORLDS
torch.set_default_dtype(torch.float64)
worst, steps, catches, wrong = {"prey view": 0., "predator view": 0., "movement": 0.}, 0, 0, 0
for t in json.load(open(sys.argv[1])):
    sky = Flock(1, WORLDS[t["world"]], seed=1); T = lambda v: torch.tensor(v)
    for a in t["steps"]:
        sky.pos, sky.vel = T(a["pos"]).view(1, -1, 2), T(a["vel"]).view(1, -1, 2); f = a["falcon"]
        sky.fpos, sky.fvel, sky.dive, sky.wait = T([[f["x"], f["y"]]]), T([[f["vx"], f["vy"]]]), T([f["dive"]]), T([f["wait"]]); sky._look()
        p, q = sky.observe(); worst["prey view"] = max(worst["prey view"], (p.flatten() - T(a["preyObs"])).abs().max().item()); worst["predator view"] = max(worst["predator view"], (q.flatten() - T(a["predatorObs"])).abs().max().item())
        got = sky.step(T(a["prey"]).view(1, -1, 2), T([a["predator"]]))[0]; true = torch.zeros(sky.birds, dtype=torch.bool); true[a["caught"]] = True
        wrong += (got != true).sum().item(); catches += len(a["caught"]); steps += 1; ok = ~true & ~got
        worst["movement"] = max(worst["movement"], (sky.pos[0] - T(a["after"]).view(-1, 2))[ok].abs().max().item())
print(f"{steps} steps, {catches} catches, {wrong} of them different. Largest differences:", {k: f"{v:.1e}" for k, v in worst.items()})
sys.exit(wrong > 0 or max(worst.values()) > 1e-4)
