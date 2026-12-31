"""Do the opponents answer like the judge's?  node flock.mjs trace > trace.json, then: python python/test_opponents.py trace.json [device]"""
import json, sys, torch
from opponents import opponent

device = sys.argv[2] if len(sys.argv) > 2 else "cpu"
moments = [a for t in json.load(open(sys.argv[1])) for a in t["steps"] if a.get("answers")]
worst = 0.0
for side, view, wide in ("prey", "preyObs", 34), ("predator", "predatorObs", 328):
    # All moments at once, as in training
    seen = torch.stack([torch.tensor(a[view]).view(-1, wide) for a in moments]).to(device)
    if side == "predator": seen = seen[:, 0]
    for name in moments[0]["answers"][side]:
        true = torch.stack([torch.tensor(a["answers"][side][name]) for a in moments])
        off = (opponent(side, name, device)(seen).cpu().flatten(1) - true).abs().max().item()
        worst = max(worst, off)
        print(f"{side:9} {name:10} largest difference {off:.1e}")
sys.exit(worst > 1e-3)
