"""A stronger falcon: it practises in the website's own sky and sees the 24 easiest birds and where the flocks are.
  hawk.py --minutes 30 --games 48 --birds 360 --out runs/H_x --flocks runs/A_attention,runs/U_new
"""
import argparse, json, math, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument("--flocks", default="runs/A_attention,runs/U_new"); ap.add_argument("--from", dest="begin", default="")
ap.add_argument("--copy", default=""); ap.add_argument("--copying", type=float, default=2)
ap.add_argument("--rate", type=float, default=6e-4); ap.add_argument("--gamma", type=float, default=0.99)
a, _ = ap.parse_known_args()
import env as world
world.HIGH = 1.5
import league
from env import DASH_WAIT, DASH_TIME, CATCH, CROWD
from league import Arena, b, dev, out, gae
PREY, SECT, BIRD, OWN = 24, 16, 12, 8 + 32


class Sky(Arena):
    """Birds come and go as on the website: in groups of 20 at first, and from the far side after a catch."""
    fresh = True
    def spawn(self):
        E, N, H = self.E, self.N, world.HIGH
        size = torch.stack([self.W, torch.full_like(self.W, H)], 1)[:, None]
        loose = (self.rand(E, N, 2) + self.rand(E, N, 2) - 1) * 0.5
        if self.fresh:
            G = N // 20 + 1; one = lambda x: x.repeat_interleave(20, 1)[:, :N]
            p = one((self.rand(E, G, 2) * 1.8 - 0.9)) * size; angle = one(self.rand(E, G) * math.tau) + self.rand(E, N) * 0.8 - 0.4
        else:
            side = torch.where(self.fpos[:, 0] > 0, -1.0, 1.0)[:, None].expand(E, N)
            p = torch.stack([side * self.W[:, None] * 0.98, (self.rand(E, N) * 1.6 - 0.8) * H], -1); angle = (side > 0) * math.pi
        return torch.maximum(torch.minimum(p + loose, size), -size), torch.stack([angle.cos(), angle.sin()], -1) * 0.4

    ago = 99
    def neighbours(self, k):
        """Much faster than looking at everybody: 16 candidates each, chosen anew 2.5 times a second."""
        if self.ago >= 8: self.ago = 0; self.maybe = super().neighbours(16)[1]
        self.ago += 1; g = self.maybe
        p = self.pos.gather(1, g.flatten(1)[..., None].expand(-1, -1, 2)).unflatten(1, (self.N, 16)) - self.pos[:, :, None]
        d2 = torch.where(self.here[:, :, None] & self.here.gather(1, g.flatten(1)).unflatten(1, (self.N, 16)), (p ** 2).sum(-1), 1e9)
        near, who = [], []
        for _ in range(k):  # on this graphics card much faster than topk
            v, i = d2.min(-1, keepdim=True); d2 = d2.scatter(-1, i, 2e9); near.append(v.clamp(max=1e9)); who.append(i)
        return torch.cat(near, -1), g.gather(2, torch.cat(who, -1))

    def reset(self, m):
        self.ago = 99; self.fresh = True; super().reset(m); self.fresh = False

    def view(self):
        d = torch.where(self.here, self.fdist, 1e3)
        near, idx = (d + 0.03 * self.crowd).topk(PREY, 1, largest=False)
        g = idx[..., None].expand(-1, -1, 2); ok = (near < 100).float()[..., None]
        p, v, c = self.pos.gather(1, g) - self.fpos[:, None], self.vel.gather(1, g), self.crowd.gather(1, idx)[..., None]
        away = p.norm(dim=-1, keepdim=True); wait = (self.wait / DASH_WAIT).clamp(0, 1)[:, None, None].expand(-1, PREY, 1)
        birds = torch.cat([p.clamp(-2, 2), p / away.clamp_min(1e-6) * torch.exp(-away / 0.3), torch.exp(-away / 0.1), v * 2, v - self.fvel[:, None], c / 6, wait, ok], -1) * ok
        x, y, H = self.fpos[:, 0], self.fpos[:, 1], world.HIGH; wall = lambda d: torch.exp(-d / 0.4)
        own = torch.stack([self.fvel[:, 0], self.fvel[:, 1], wall(x + self.W), wall(self.W - x), wall(y + H), wall(H - y), (self.dash / DASH_TIME).clamp(0, 1), (self.wait / DASH_WAIT).clamp(0, 1)], 1)
        to = self.pos - self.fpos[:, None]; k = (torch.atan2(to[..., 1], to[..., 0]) / math.tau * SECT).floor().long() % SECT
        far = [torch.zeros(self.E, SECT, device=dev).scatter_add_(1, k, torch.exp(-self.fdist / r) * self.here).log1p() / 3 for r in (0.35, 1.2)]
        return torch.cat([own, *far, birds.flatten(1)], 1), d.min(1).values.clamp(max=1)


class Hawk(nn.Module):
    """Every bird is read by the same small network; four heads choose which of them matter."""
    def __init__(self, outs, last, each=48, heads=4, wide=128):
        super().__init__()
        self.a, self.b, self.score = nn.Linear(BIRD, each), nn.Linear(each, each), nn.Linear(each, heads)
        self.c, self.d, self.out = nn.Linear(OWN + each * (heads + 1), wide), nn.Linear(wide, 64), nn.Linear(64, outs)
        for l in (self.a, self.b, self.c, self.d): nn.init.orthogonal_(l.weight, math.sqrt(2)); nn.init.zeros_(l.bias)
        for l, s in ((self.score, 0.1), (self.out, last)): nn.init.orthogonal_(l.weight, s); nn.init.zeros_(l.bias)
        self.to(dev)
    def forward(self, o):
        birds = o[..., OWN:].unflatten(-1, (PREY, BIRD)); ok = birds[..., -1:]
        e = torch.tanh(self.b(torch.tanh(self.a(birds))))
        w = torch.where(ok > 0, self.score(e), -1e9).softmax(-2)
        near = (w.transpose(-1, -2) @ e).flatten(-2)
        top = torch.where(ok > 0, e, -1.0).amax(-2)
        return self.out(torch.tanh(self.d(torch.tanh(self.c(torch.cat([o[..., :OWN], near, top], -1))))))


def birds_of(spec):
    r, _, n = spec.partition(":"); return league.load(r, n or "final")


def fly(flocks, o):
    return torch.cat([m(x) for m, x in zip(flocks, o.chunk(len(flocks)))]).clamp(-1, 1)


@torch.no_grad()
def score(h, spec, games=12, seconds=30, W=2.4, N=400, old=False):
    """Catches a minute, in a piece of the website's sky with as many birds to a square unit."""
    torch.manual_seed(5); e = Sky(games, N, {"W": (W, W), "crowded": True}); e.here[:] = True; e.kind[:] = 0; m = birds_of(spec); n = 0
    for t in range((seconds + 5) * 20):
        s = h(e.falcon_view()[0] if old else e.view()[0]); e.push, e.dive = s[:, :2].clamp(-1, 1), torch.rand(games, device=dev) < (s[:, 2] - 2).sigmoid()
        c = e.step(m(e.obs).clamp(-1, 1))[1].sum()
        if t >= 100: n += c
    return round(float(n) / games * 60 / seconds, 1)


if __name__ == "__main__":
    T, E, start = 64, b.games, time.time(); flocks = [birds_of(s) for s in a.flocks.split(",")]
    env = Sky(E, b.birds, {"W": (1.4, 2.6), "crowded": True}); env.kind[:] = 0
    hawk, judge, std = Hawk(3, 0.01), Hawk(1, 1.0), nn.Parameter(torch.full((2,), -0.5, device=dev))
    if a.begin: s = torch.load(a.begin, map_location=dev); hawk.load_state_dict(s["net"]); judge.load_state_dict(s["judge"]) if "judge" in s else None; std.data.fill_(-1.0)
    opt = torch.optim.Adam([*hawk.parameters(), *judge.parameters(), std], lr=a.rate, eps=1e-5)
    # First it copies an older falcon for a while: it flies itself, and learns what the older one would have done
    if a.copy:
        teacher, t = league.load_falcon(a.copy), 0; env.reset(torch.ones(E, dtype=torch.bool, device=dev)); O, Y = [], []
        while time.time() - start < 60 * a.copying:
            with torch.no_grad():
                o = env.view()[0]; y = teacher(env.falcon_view()[0]); s = hawk(o); O.append(o); Y.append(y); t += 1
                s = torch.where(torch.rand(E, 1, device=dev) < 0.5, y, s)
                env.push, env.dive = (s[:, :2] + 0.2 * torch.randn_like(s[:, :2])).clamp(-1, 1), torch.rand(E, device=dev) < (s[:, 2] - 2).sigmoid(); env.step(fly(flocks, env.obs))
            if t % 16 == 0:
                O, Y = O[-600:], Y[-600:]; x, y = torch.cat(O), torch.cat(Y)
                for _ in range(24):
                    i = torch.randint(len(x), (2048,), device=dev); m = hawk(x[i])
                    loss = (m[:, :2].clamp(-1.5, 1.5) - y[i, :2].clamp(-1, 1)).square().mean() + F.binary_cross_entropy_with_logits(m[:, 2] - 2, (y[i, 2] - 2).sigmoid())
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        print("copied", t, "steps, loss", round(float(loss.detach()), 3), flush=True); std.data.fill_(-1.0); start = time.time()
    it, tally, ticks, curve, said = 0, torch.zeros(len(flocks), device=dev), 0, [], 0
    while (share := (time.time() - start) / 60 / b.minutes) < 1:
        it += 1; opt.param_groups[0]["lr"] = a.rate * (1 - 0.9 * share)
        env.reset(torch.rand(E, device=dev) < (1.0 if it == 1 else 0.05)); R = {k: [] for k in "OALRV"}
        with torch.no_grad():
            o, close = env.view()
            for _ in range(T):
                m = hawk(o); fa = m[:, :2] + std.exp() * torch.randn_like(m[:, :2]); go = torch.rand(E, device=dev) < (m[:, 2] - 2).sigmoid()
                env.push, env.dive = fa.clamp(-1, 1), go
                R["O"].append(o); R["A"].append(torch.cat([fa, go[:, None].float()], 1)); R["V"].append(judge(o)[:, 0] * 5)
                R["L"].append((-0.5 * ((fa - m[:, :2]) / std.exp()) ** 2 - std).sum(-1) - F.binary_cross_entropy_with_logits(m[:, 2] - 2, go.float(), reduction="none"))
                was = close; got = env.step(fly(flocks, env.obs))[1].sum(1).float(); o, close = env.view()
                R["R"].append(got + 0.3 * (was - close) * (got == 0)); tally += torch.stack([x.sum() for x in got.chunk(len(flocks))])
            O, A, L, V = (torch.stack(R[k]) for k in "OALV"); G = gae(torch.stack(R["R"]), V, judge(o)[:, 0] * 5, gamma=a.gamma)
        ticks += T; O, A, L, V, G = (x.flatten(0, 1) for x in (O, A, L, V, G)); ret, G = (G + V) / 5, (G - G.mean()) / (G.std() + 1e-8)
        for _ in range(4):
            for i in torch.randperm(len(O), device=dev).chunk(4):
                m = hawk(O[i]); p = m[:, 2] - 2
                ratio = ((-0.5 * ((A[i, :2] - m[:, :2]) / std.exp()) ** 2 - std).sum(-1) - F.binary_cross_entropy_with_logits(p, A[i, 2], reduction="none") - L[i]).exp()
                loss = -(it > (25 if a.copy else 8)) * torch.min(ratio * G[i], ratio.clamp(0.8, 1.2) * G[i]).mean() + 0.5 * (judge(O[i])[:, 0] - ret[i]).square().mean() \
                    - 0.002 * std.sum() - 0.002 * F.binary_cross_entropy_with_logits(p, p.sigmoid()) + 0.002 * (m[:, :2].abs() - 1).clamp_min(0).square().mean()
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_([*hawk.parameters(), std], 0.5); nn.utils.clip_grad_norm_(judge.parameters(), 0.5); opt.step()
        with torch.no_grad(): std.clamp_(-2.0, 0.0)
        if (mins := (time.time() - start) / 60) >= said:
            rate = [round(x, 1) for x in (tally / (E / len(flocks)) / ticks * 1200).tolist()]; curve.append({"minutes": round(mins, 1), "games_hours": round(it * T * E / 72000, 1), "caught": rate}); print(curve[-1], round(float(std.detach().mean()), 2), flush=True)
            tally.zero_(); ticks = 0; said = mins + 1; torch.save({"net": hawk.state_dict(), "judge": judge.state_dict()}, out / "hawk.pt"); (out / "curve.json").write_text(json.dumps(curve))
    torch.save({"net": hawk.state_dict(), "judge": judge.state_dict()}, out / "hawk.pt")
    for s in a.flocks.split(","): print("final", s, score(hawk, s), flush=True)
