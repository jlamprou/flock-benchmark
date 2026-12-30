"""Birds and falcon learn against each other.

The birds share one attention network. A falcon network learns to catch them, and past versions of it are
kept, so that the birds must cope with all of them and with the scripted falcons in env.py.
  league.py --minutes 10 --out runs/x                  train both (--net mlp: the older network, --learned 0: no learning falcon)
  league.py --minutes 2 --freeze runs/x --out runs/y   train only a new falcon against finished birds: how weak are they really?
"""
import argparse, copy, json, math, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
import env as world
from env import Flock, OBS, K, DASH_WAIT, FALCON_MAX
import train
from train import GAMMA, LAM, T, evaluate, net

ap = argparse.ArgumentParser()
ap.add_argument("--net", default="attention"); ap.add_argument("--learned", type=float, default=0.6)
ap.add_argument("--freeze", default=""); ap.add_argument("--begin", default=""); ap.add_argument("--hawk", default="")  # continue from birds, from a falcon
a, _ = ap.parse_known_args()
b = train.a
dev, out, SCALE = b.device, Path(b.out), 4.0 * b.cost / 10
SEES, POOL = 8, 12
SECTORS = 8
FOBS = 2 + 2 + 2 + SEES * 5 + SECTORS


class Attention(nn.Module):
    """What a bird does with its view. Neighbours are a set: their order does not matter."""
    def __init__(self, wide=48, each=24, key=16, last=64, outs=2, extra=0):
        super().__init__()
        self.me = nn.Linear(10 + extra, wide); self.mate = nn.Linear(5, each)
        self.query = nn.Linear(wide, key); self.key = nn.Linear(each, key)
        self.mix = nn.Linear(wide + each, last); self.out = nn.Linear(last, outs)
        self.extra = extra
        for l in (self.me, self.mate, self.mix): nn.init.orthogonal_(l.weight, math.sqrt(2)); nn.init.zeros_(l.bias)
        nn.init.orthogonal_(self.out.weight, 0.01 if outs == 2 else 1.0); nn.init.zeros_(self.out.bias)

    def forward(self, o, watch=False):
        mates = o[..., 10:34].unflatten(-1, (K, 4))
        d = mates[..., :2].norm(dim=-1, keepdim=True)
        there = d[..., 0] > 0
        me = torch.tanh(self.me(torch.cat([o[..., :10], o[..., 34:]], -1)))
        mate = torch.tanh(self.mate(torch.cat([mates, 1 - d / 2], -1)))
        score = (self.key(mate) * self.query(me)[..., None, :]).sum(-1) / 4
        score = torch.where(there, score, -1e9)
        # A bird may also attend to nobody
        w = torch.cat([torch.zeros_like(score[..., :1]), score], -1).softmax(-1)[..., 1:]
        y = self.out(torch.tanh(self.mix(torch.cat([me, (w[..., None] * mate).sum(-2)], -1))))
        return (y, w) if watch else y


class Arena(Flock):
    """Some games have a scripted falcon (kind -1), the others a learned one: 0 is learning now, 1 and up are past versions."""
    def __init__(self, games, birds, fixed=None):
        self.kind = torch.full((games,), -1, device=dev); self.push = torch.zeros(games, 2, device=dev)
        self.dive = torch.zeros(games, dtype=torch.bool, device=dev)
        super().__init__(games, birds, dev, fixed)

    def hunter(self):
        return torch.where(self.kind >= 0, self.dive, super().hunter())

    def aim(self):
        return torch.where((self.kind >= 0)[:, None], self.fpos + self.push * 0.3, super().aim())

    def falcon_view(self):
        d = torch.where(self.here, self.fdist, 1e3)
        near, idx = (d + 0.03 * self.crowd).topk(SEES, 1, largest=False)
        g = idx[..., None].expand(-1, -1, 2)
        ok = (near < 100).float()[..., None]
        p, v = self.pos.gather(1, g) - self.fpos[:, None], self.vel.gather(1, g) - self.fvel[:, None]
        birds = torch.cat([p.clamp(-1.5, 1.5) * 2, v, self.crowd.gather(1, idx)[..., None] / 6], -1) * ok
        x, y = self.fpos[:, 0], self.fpos[:, 1]
        wall = lambda d: (1 - d / 0.35).clamp(0, 1)
        own = torch.stack([wall(x + self.W) - wall(self.W - x), wall(y + world.HIGH) - wall(world.HIGH - y), (self.dash > 0).float(), (self.wait / DASH_WAIT).clamp(0, 1)], 1)
        # How many birds there are in each of eight directions, however far away
        to = self.pos - self.fpos[:, None]
        sector = ((torch.atan2(to[..., 1], to[..., 0]) / math.tau * SECTORS).floor().long() % SECTORS)
        far = torch.zeros(self.E, SECTORS, device=dev).scatter_add_(1, sector, torch.exp(-self.fdist) * self.here).log1p() / 3
        return torch.cat([self.fvel, own, birds.flatten(1), far], 1), d.min(1).values.clamp(max=1)

    def secret(self):
        """Extra facts for the critic, which is only used in training: where the falcon is even when unseen, and its next dive."""
        fd = self.fpos[:, None] - self.pos
        c, s = self.vel[..., 0] / self.speed, self.vel[..., 1] / self.speed
        wide = lambda v: v[:, None].expand(-1, self.N)
        return torch.stack([fd[..., 0] * c + fd[..., 1] * s, -fd[..., 0] * s + fd[..., 1] * c, wide((self.wait / DASH_WAIT).clamp(0, 1)), self.crowd / 6, wide((self.kind >= 0).float())], -1)


def falcon_net(outs, last):
    return net([FOBS, 64, 64, outs], last)


def load_falcon(path):
    """Falcons trained before they had the eight directions simply ignore them."""
    s = torch.load(path, map_location=dev)["net"]; h = falcon_net(3, 0.01)
    s["0.weight"] = F.pad(s["0.weight"], (0, FOBS - s["0.weight"].shape[1])); h.load_state_dict(s); return h


def many(pool, which, x):
    """Runs a different network from the pool for each game."""
    x = x[:, None]
    for i, (w, bias) in enumerate(pool):
        x = torch.baddbmm(bias[which][:, None], x, w[which].transpose(1, 2))
        if i < len(pool) - 1: x = torch.tanh(x)
    return x[:, 0]


def gae(R, V, nxt, stay=None, gamma=GAMMA):
    adv, G = 0, []
    for t in reversed(range(len(R))):
        after = nxt if stay is None else torch.where(stay[t], V[t], nxt)
        delta = R[t] + gamma * after - V[t]
        adv = delta + gamma * LAM * (adv if stay is None else torch.where(stay[t], 0.0, adv)); nxt = V[t]; G.append(adv)
    return torch.stack(G[::-1])


def save(actor, name):
    if isinstance(actor, Attention):
        parts = [actor.me, actor.mate, actor.query, actor.key, actor.mix, actor.out]
    else: parts = [l for l in actor if isinstance(l, nn.Linear)]
    torch.cat([torch.cat([l.weight.flatten(), l.bias]) for l in parts]).detach().cpu().numpy().astype("<f4").tofile(out / f"{name}.bin")
    torch.save(actor.state_dict(), out / f"{name}.pt")


def make_actor(kind):
    return Attention().to(dev) if kind == "attention" else net([OBS, 64, 64, 2], 0.01)


def load(run, name="final"):
    s = torch.load(Path(run) / f"{name}.pt", map_location=dev)
    s = s.get("actor", s)
    m = make_actor("attention" if "me.weight" in s else "mlp"); m.load_state_dict(s); return m


if __name__ == "__main__":
    E, start = b.games, time.time()
    learned = 1.0 if a.freeze else a.learned
    env = Arena(E, b.birds, {"W": (1.0, 1.9), "crowded": True} if a.freeze else None)
    flocks = [load(r) for r in a.freeze.split(",")] if a.freeze else []  # a falcon can practise on several flocks
    actor = flocks[0] if a.freeze else load(a.begin) if a.begin else make_actor(a.net)
    critic = Attention(64, 32, 16, 128, 1, extra=5).to(dev)
    std_b = nn.Parameter(torch.full((2,), -0.9 if a.begin else -0.4, device=dev))
    hawk, judge, std_f = falcon_net(3, 0.01), falcon_net(1, 1.0), nn.Parameter(torch.full((2,), -0.5, device=dev))
    if a.hawk: hawk = load_falcon(a.hawk)
    opt_b = torch.optim.Adam([*actor.parameters(), *critic.parameters(), std_b], lr=b.lr, eps=1e-5)
    opt_f = torch.optim.Adam([*hawk.parameters(), *judge.parameters(), std_f], lr=1e-3, eps=1e-5)
    pool = [[l.weight.detach()[None].repeat(POOL + 1, 1, 1), l.bias.detach()[None].repeat(POOL + 1, 1)] for l in hawk if isinstance(l, nn.Linear)]
    filled, mean, curve = 0, lambda o: actor(o).clamp(-1, 1), []
    if not a.freeze: curve.append({"steps": 0, **evaluate(mean)}); save(actor, "s0"); print(curve[-1], flush=True)
    if a.hawk and not a.freeze:  # the falcon it starts from stays among the past versions, so the birds never stop meeting it
        filled = 1
        for (w, bias), l in zip(pool, [l for l in hawk if isinstance(l, nn.Linear)]): w[1], bias[1] = l.weight.detach(), l.bias.detach()
    def past():
        """An earlier falcon for each game. The one this run started from never changes and is half of them."""
        if filled < 2 or not a.hawk: return torch.randint(1, max(2, filled + 1), (E,), device=dev)
        return torch.where(torch.rand(E, device=dev) < 0.5, 1, torch.randint(2, filled + 1, (E,), device=dev))
    mark = 1
    steps, saved, due, keep_at, it, tally = 0, 1, 1.4e6, 0.08, 0, torch.zeros(3, 2, device=dev)

    while (share := max((time.time() - start) / 60 / b.minutes, it / b.iters)) < 1:
        it += 1
        for o, base in ((opt_b, b.lr), (opt_f, 1e-3)): o.param_groups[0]["lr"] = base * (1 - 0.9 * share)
        again = torch.rand(E, device=dev) < (1.0 if it == 1 else 0.15)
        r = torch.rand(E, device=dev)
        # Of the learned falcons half are the newest, half past versions
        kind = torch.where(r < learned, torch.where((r < learned / 2) | (filled == 0) | bool(a.freeze), 0, past()), -1)
        env.kind = torch.where(again, kind, env.kind); env.reset(again)
        with torch.no_grad():
            for (w, bias), l in zip(pool, [l for l in hawk if isinstance(l, nn.Linear)]): w[0], bias[0] = l.weight, l.bias
        B, H = {k: [] for k in "OALRVDM"}, {k: [] for k in "OALRV"}
        live = (env.kind == 0).nonzero()[:, 0]
        with torch.no_grad():
            fo, close = env.falcon_view()
            for _ in range(T):
                o = env.obs; full = torch.cat([o, env.secret()], -1)
                mu = actor(o) if len(flocks) < 2 else torch.cat([m(x) for m, x in zip(flocks, o.chunk(len(flocks)))]); act = mu if a.freeze else mu + std_b.exp() * torch.randn_like(mu)
                fm = many(pool, env.kind.clamp_min(0), fo)
                fa = fm[:, :2] + std_f.exp() * torch.randn_like(fm[:, :2]); go = torch.rand(E, device=dev) < fm[:, 2].sub(2).sigmoid()
                env.push, env.dive = fa.clamp(-1, 1), go
                H["O"].append(fo); H["A"].append(torch.cat([fa, go[:, None].float()], 1)); H["V"].append(judge(fo)[:, 0])
                H["L"].append((-0.5 * ((fa - fm[:, :2]) / std_f.exp()) ** 2 - std_f).sum(-1) - F.binary_cross_entropy_with_logits(fm[:, 2] - 2, go.float(), reduction="none"))
                if not a.freeze:
                    B["O"].append(full); B["A"].append(act); B["V"].append(critic(full)[..., 0] * SCALE); B["M"].append(env.here)
                    B["L"].append((-0.5 * ((act - mu) / std_b.exp()) ** 2 - std_b).sum(-1))
                was = close; rew, c = env.step(act.clamp(-1, 1)); B["R"].append(rew); B["D"].append(c)
                got = c.sum(1).float(); fo, close = env.falcon_view()
                H["R"].append(got + 0.3 * (was - close) * (got == 0))
                for i, m in enumerate((env.kind < 0, env.kind == 0, env.kind > 0)): tally[i, 0] += got[m].sum(); tally[i, 1] += m.sum()
            HO, HA, HL, HV = (torch.stack(H[k])[:, live] for k in "OALV")
            HG = gae(torch.stack(H["R"])[:, live], HV, judge(fo)[live, 0], gamma=0.99)
        if not a.freeze:
            with torch.no_grad():
                nxt = critic(torch.cat([env.obs, env.secret()], -1))[..., 0] * SCALE
                G = gae(torch.stack(B["R"]), B["V"], nxt, B["D"])
                keep = torch.stack(B["M"]).flatten().nonzero()[:, 0]
                O, A = (torch.stack(B[k]).flatten(0, 2)[keep] for k in "OA"); L, V = (torch.stack(B[k]).flatten()[keep] for k in "LV")
                G = G.flatten()[keep]; ret, G = (G + V) / SCALE, (G - G.mean()) / (G.std() + 1e-8)
            n = len(keep); steps += n
            for _ in range(4):
                for i in torch.randperm(n, device=dev).chunk(max(1, n // b.batch)):
                    mu = actor(O[i][:, :OBS])
                    lp = (-0.5 * ((A[i] - mu) / std_b.exp()) ** 2 - std_b).sum(-1); ratio = (lp - L[i]).exp()
                    loss = -torch.min(ratio * G[i], ratio.clamp(0.8, 1.2) * G[i]).mean() + 0.5 * (critic(O[i])[..., 0] - ret[i]).square().mean() \
                        - 0.003 * std_b.sum() + 0.002 * (mu.abs() - 1).clamp_min(0).square().mean()
                    opt_b.zero_grad(set_to_none=True); loss.backward()
                    nn.utils.clip_grad_norm_([*actor.parameters(), std_b], 0.5); nn.utils.clip_grad_norm_(critic.parameters(), 0.5); opt_b.step()
            with torch.no_grad(): std_b.clamp_(-2.0, 0.0)
        if len(live):
            HO, HA, HL, HV, HG = (x.flatten(0, 1) for x in (HO, HA, HL, HV, HG)); ret, HG = HG + HV, (HG - HG.mean()) / (HG.std() + 1e-8)
            for _ in range(4):
                for i in torch.randperm(len(HO), device=dev).chunk(4):
                    m = hawk(HO[i]); p = m[:, 2] - 2
                    lp = (-0.5 * ((HA[i, :2] - m[:, :2]) / std_f.exp()) ** 2 - std_f).sum(-1) - F.binary_cross_entropy_with_logits(p, HA[i, 2], reduction="none")
                    ratio = (lp - HL[i]).exp()
                    loss = -(it > 8) * torch.min(ratio * HG[i], ratio.clamp(0.8, 1.2) * HG[i]).mean() + 0.5 * (judge(HO[i])[:, 0] - ret[i]).square().mean() \
                        - 0.003 * std_f.sum() - 0.003 * F.binary_cross_entropy_with_logits(p, p.sigmoid()) + 0.002 * (m[:, :2].abs() - 1).clamp_min(0).square().mean()
                    opt_f.zero_grad(set_to_none=True); loss.backward()
                    nn.utils.clip_grad_norm_([*hawk.parameters(), std_f], 0.5); nn.utils.clip_grad_norm_(judge.parameters(), 0.5); opt_f.step()
            with torch.no_grad(): std_f.clamp_(-2.0, 0.0)
        if share > keep_at and not a.freeze and learned:  # remember this falcon
            slot = (filled - 1) % (POOL - 1) + 2 if a.hawk else filled % POOL + 1; filled = min(POOL, filled + 1); keep_at += 0.9 / POOL
            for w, bias in pool: w[slot], bias[slot] = w[0].clone(), bias[0].clone()
        if a.freeze and it >= mark:  # keep the falcon at every stage of its training
            torch.save({"net": hawk.state_dict()}, out / f"falcon{it}.pt"); mark = max(it + 1, int(it * 1.5))
        if (steps >= due) if not a.freeze else it % 25 == 0:
            rate = (tally[:, 0] / tally[:, 1].clamp_min(1) * 1200).tolist(); tally.zero_()
            row = {"steps": steps, "minutes": (time.time() - start) / 60, **({} if a.freeze else evaluate(mean)), "in_training": dict(zip(("scripted", "learner", "past"), (round(x, 1) for x in rate)))}
            curve.append(row); print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
            if not a.freeze: save(actor, f"s{saved}"); saved += 1; due *= 1.6
            (out / "curve.json").write_text(json.dumps(curve))
    if not a.freeze:
        curve.append({"steps": steps, "minutes": (time.time() - start) / 60, **evaluate(mean)}); save(actor, "final"); (out / "curve.json").write_text(json.dumps(curve)); print("final", curve[-1])
    torch.save({"net": hawk.state_dict(), "pool": pool, "filled": filled, "std": std_f}, out / "falcon.pt")
