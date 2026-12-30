"""The smallest falcon that learns: one network, trained with PPO to catch simple birds that flock and flee.

    python train_falcon.py --minutes 10 --out my-falcon.onnx
    node ../flock.mjs play Boids my-falcon.onnx
"""
import argparse, time
import torch, torch.nn as nn
from flock import Flock, export, PREDATOR_OBS

a = argparse.ArgumentParser(); a.add_argument("--minutes", type=float, default=10); a.add_argument("--games", type=int, default=256); a.add_argument("--birds", type=int, default=60)
a.add_argument("--out", default="my-falcon.onnx"); a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); a = a.parse_args()
net = lambda outs: nn.Sequential(nn.Linear(PREDATOR_OBS, 128), nn.Tanh(), nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, outs)).to(a.device)
actor, critic, spread = net(3), net(1), nn.Parameter(torch.full((2,), -0.5, device=a.device))
with torch.no_grad(): actor[-1].weight *= 0.01
opt = torch.optim.Adam([*actor.parameters(), *critic.parameters(), spread], 1e-3)


def boids(view):
    """Birds that follow the classic three rules of flocking, and flee. Replace them with your own birds: the judge's are harder."""
    mates = view[..., 10:].unflatten(-1, (-1, 4)); where, moves = mates[..., :2] / 2, mates[..., 2:]; d = where.norm(dim=-1, keepdim=True)
    way = (where * 0.5 + moves - torch.where(d < 0.2, where / d.clamp_min(1e-6) * 0.6, 0.0)).sum(-2)
    return torch.stack([view[..., 2] * 3 + way[..., 1] - view[..., 4] * view[..., 5] * 4, way[..., 0] - view[..., 3] * view[..., 5] * 4], -1)


def choices(seen):
    """Where to fly is a point with some noise around it; to dive or not is a coin with a learned weight."""
    out = actor(seen); return torch.distributions.Normal(out[..., :2], spread.exp()), torch.distributions.Bernoulli(logits=out[..., 2])


# Fewer birds in a smaller sky, with as much room for each: a falcon decides once for all of them, so many games matter more
size = (a.birds / 240) ** 0.5
sky = Flock(a.games, dict(birds=a.birds, width=2.4 * size, height=1.5 * size), a.device)
start, LENGTH, GAMMA, LAMBDA, step, shown = time.time(), 64, 0.97, 0.95, 0, 0
while time.time() - start < a.minutes * 60:
    O, A, L, R, V = [], [], [], [], []; caught_now = 0
    for _ in range(LENGTH):
        prey, falcon = sky.observe()
        with torch.no_grad(): fly, dive = choices(falcon); go, now = fly.sample(), dive.sample(); V.append(critic(falcon)[..., 0])
        caught = sky.step(boids(prey), torch.cat([go, now[:, None] * 40 - 20], 1)).sum(-1).float()  # 20 is a sure yes, -20 a sure no
        O.append(falcon); A.append(torch.cat([go, now[:, None]], 1)); L.append(fly.log_prob(go).sum(-1) + dive.log_prob(now))
        R.append(caught + 0.1 * torch.exp(-falcon[:, 40:42].norm(dim=1) / 0.2)); caught_now += caught.sum().item()  # a little for being close to a bird, to get it going
    with torch.no_grad():
        after, gain, G = critic(sky.observe()[1])[..., 0], 0, []
        for t in reversed(range(LENGTH)): gain = R[t] + GAMMA * after - V[t] + GAMMA * LAMBDA * gain; after = V[t]; G.insert(0, gain)
    o, act, was, gain, value = (torch.stack(x).flatten(0, 1) for x in (O, A, L, G, V)); goal = gain + value; gain = (gain - gain.mean()) / (gain.std() + 1e-8)
    for _ in range(4):
        for i in torch.randperm(len(o), device=a.device).split(4096):
            fly, dive = choices(o[i]); ratio = (fly.log_prob(act[i, :2]).sum(-1) + dive.log_prob(act[i, 2]) - was[i]).exp()
            loss = -torch.min(ratio * gain[i], ratio.clamp(0.8, 1.2) * gain[i]).mean() + 0.5 * (critic(o[i])[..., 0] - goal[i]).pow(2).mean() - 0.002 * (fly.entropy().sum(-1) + dive.entropy()).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters(), spread], 0.5); opt.step()
    step += 1
    if time.time() - start > shown * 30: shown += 1; print(f"{(time.time() - start) / 60:4.1f} min   round {step:4d}   {caught_now / a.games / (LENGTH * 0.05) * 60:5.0f} catches a minute", flush=True)
export(actor, a.out, "predator"); print("wrote", a.out)
