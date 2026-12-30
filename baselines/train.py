"""Multi-agent PPO with one shared network: every bird runs the same policy on what it sees."""
import argparse, json, math, time
from pathlib import Path
import torch, torch.nn as nn
import env as world
from env import Flock, OBS

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=112); ap.add_argument("--birds", type=int, default=70)
ap.add_argument("--iters", type=int, default=300); ap.add_argument("--out", default="runs/a")
ap.add_argument("--lr", type=float, default=1.2e-3); ap.add_argument("--batch", type=int, default=12288)
ap.add_argument("--minutes", type=float, default=1e9); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--cost", type=float, default=10.0)
ap.add_argument("--nudge", type=float, default=1.0)
ap.add_argument("--crowd", type=float, default=world.CROWD)  # 0: a group gives no protection
ap.add_argument("--hands", type=float, default=0.0)  # seconds a falcon needs after each catch
ap.add_argument("--device", default="xpu" if torch.xpu.is_available() else "cpu")
a, _ = ap.parse_known_args()
torch.manual_seed(a.seed); world.COST, world.NUDGE, world.CROWD, world.HANDS = a.cost, a.nudge, a.crowd, a.hands
dev, out = a.device, Path(a.out); out.mkdir(parents=True, exist_ok=True)
T, GAMMA, LAM = 48, 0.98, 0.95
SCALE = 4.0  # typical size of the returns


def net(sizes, last):
    layers = []
    for i, (m, n) in enumerate(zip(sizes, sizes[1:])):
        l = nn.Linear(m, n); end = i == len(sizes) - 2
        nn.init.orthogonal_(l.weight, last if end else math.sqrt(2)); nn.init.zeros_(l.bias)
        layers += [l] if end else [l, nn.Tanh()]
    return nn.Sequential(*layers).to(dev)


actor, critic = net([OBS, 64, 64, 2], 0.01), net([OBS, 128, 128, 1], 1.0)
logstd = nn.Parameter(torch.full((2,), -0.4, device=dev))
opt = torch.optim.Adam([*actor.parameters(), *critic.parameters(), logstd], lr=a.lr, eps=1e-5)


@torch.no_grad()
def evaluate(policy, games=48, seconds=30):
    state = torch.get_rng_state()
    torch.manual_seed(99)
    if dev == "xpu": x = torch.xpu.get_rng_state(); torch.xpu.manual_seed(99)
    env, hit, gap, speed, same = Flock(games, 60, dev, {"W": 1.6}), 0, 0, 0, 0
    steps = seconds * 20
    for _ in range(steps):
        _, c = env.step(policy(env.obs))
        hit += c.sum(); gap += env.near.clamp(max=0.8).mean(); speed += env.speed.mean()
        d = env.vel / env.speed[..., None]; same += (d.gather(1, env.nearest[..., None].expand(-1, -1, 2)) * d).sum(-1).mean()
    torch.set_rng_state(state)
    if dev == "xpu": torch.xpu.set_rng_state(x)
    return {"caught": float(hit) / games * 60 / seconds, "gap": float(gap) / steps, "speed": float(speed) / steps, "same": float(same) / steps}


def save(name):
    flat = torch.cat([torch.cat([l.weight.flatten(), l.bias]) for l in actor if isinstance(l, nn.Linear)])
    flat.detach().cpu().numpy().astype("<f4").tofile(out / f"{name}.bin")
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "logstd": logstd}, out / f"{name}.pt")


if __name__ == "__main__":
    env, curve, t0 = Flock(a.games, a.birds, dev), [], time.time()
    mean = lambda o: actor(o).clamp(-1, 1)
    curve.append({"steps": 0, **evaluate(mean)}); save("s0"); print(curve[-1], flush=True)
    steps, saved, due = 0, 1, 1.4e6
    for it in range(1, a.iters + 1):
        done_share = max((it - 1) / a.iters, (time.time() - t0) / 60 / a.minutes)
        if done_share >= 1: break
        opt.param_groups[0]["lr"] = a.lr * (1 - 0.9 * done_share)
        env.reset(torch.rand(a.games, device=dev) < 0.15)
        O, A, L, R, V, D, M = [], [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(T):
                o = env.obs; mu = actor(o); std = logstd.exp()
                act = mu + std * torch.randn_like(mu)
                O.append(o); A.append(act); V.append(critic(o)[..., 0] * SCALE); M.append(env.here)
                L.append((-0.5 * ((act - mu) / std) ** 2 - logstd).sum(-1))
                r, c = env.step(act.clamp(-1, 1)); R.append(r)
                D.append(c.float())
            nxt, adv, G = critic(env.obs)[..., 0] * SCALE, 0, []
            for t in reversed(range(T)):
                # A caught bird reappears far away. Its future is judged as if it had stayed where it was,
                # so being caught costs exactly its penalty and is never a free ride to a safer place
                delta = R[t] + GAMMA * torch.where(D[t] > 0, V[t], nxt) - V[t]
                adv = delta + GAMMA * LAM * (1 - D[t]) * adv; nxt = V[t]; G.append(adv)
            G = torch.stack(G[::-1])
            O, A, L, V, M = (torch.stack(x) for x in (O, A, L, V, M))
            keep = M.flatten().nonzero()[:, 0]
            O, A, L, G, V = O.flatten(0, 2)[keep], A.flatten(0, 2)[keep], L.flatten()[keep], G.flatten()[keep], V.flatten()[keep]
            ret, G = G + V, (G - G.mean()) / (G.std() + 1e-8)
        n = len(keep); steps += n
        for _ in range(4):
            for b in torch.randperm(n, device=dev).chunk(max(1, n // a.batch)):
                mu, std = actor(O[b]), logstd.exp()
                lp = (-0.5 * ((A[b] - mu) / std) ** 2 - logstd).sum(-1)
                ratio = (lp - L[b]).exp()
                pi = -torch.min(ratio * G[b], ratio.clamp(0.8, 1.2) * G[b]).mean()
                vf = (critic(O[b])[..., 0] - ret[b] / SCALE).square().mean()
                loss = pi + 0.5 * vf - 0.003 * logstd.sum() + 0.002 * (mu.abs() - 1).clamp_min(0).square().mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_([*actor.parameters(), logstd], 0.5); nn.utils.clip_grad_norm_(critic.parameters(), 0.5); opt.step()
        with torch.no_grad(): logstd.clamp_(-2.0, 0.0)
        if steps >= due or it == a.iters:
            curve.append({"steps": steps, "minutes": (time.time() - t0) / 60, **evaluate(mean)})
            save(f"s{saved}"); saved += 1; due *= 1.6
            print({k: round(v, 3) for k, v in curve[-1].items()}, "std", [round(x, 2) for x in logstd.exp().tolist()], flush=True)
            (out / "curve.json").write_text(json.dumps(curve))
    curve.append({"steps": steps, "minutes": (time.time() - t0) / 60, **evaluate(mean)}); save("final")
    (out / "curve.json").write_text(json.dumps(curve))
    print("final", curve[-1], flush=True)
