"""The smallest thing that learns: one network flies all birds, trained with PPO against a simple falcon.

    python train.py --minutes 5 --out my-birds.onnx
    node ../flock.mjs play my-birds.onnx Chaser
"""
import argparse, time
import torch, torch.nn as nn
from flock import Flock, export, PREY_OBS

a = argparse.ArgumentParser(); a.add_argument("--minutes", type=float, default=5); a.add_argument("--games", type=int, default=64); a.add_argument("--birds", type=int, default=120)
a.add_argument("--out", default="my-birds.onnx"); a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); a = a.parse_args()
net = lambda outs: nn.Sequential(nn.Linear(PREY_OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, outs)).to(a.device)
actor, critic, spread = net(2), net(1), nn.Parameter(torch.full((2,), -0.5, device=a.device))
with torch.no_grad(): actor[-1].weight *= 0.01
opt = torch.optim.Adam([*actor.parameters(), *critic.parameters(), spread], 1e-3)


def chaser(view):
    """Flies at the easiest bird and dives when it is close. Replace it with your own falcon."""
    to = view[:, 40:42]; d = to.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return torch.cat([to / d, torch.where(d < 0.25, 9.0, -9.0)], 1)


# Fewer birds in a smaller sky, with as much room for each: the same world, but faster
size = (a.birds / 240) ** 0.5
sky = Flock(a.games, dict(birds=a.birds, width=2.4 * size, height=1.5 * size), a.device)
start, LENGTH, GAMMA, LAMBDA, total, step = time.time(), 64, 0.98, 0.95, 0, 0
while time.time() - start < a.minutes * 60:
    O, A, L, R, D, V = [], [], [], [], [], []; caught_now = 0
    for _ in range(LENGTH):
        prey, falcon = sky.observe()
        with torch.no_grad(): dist = torch.distributions.Normal(actor(prey), spread.exp()); act = dist.sample(); V.append(critic(prey)[..., 0])
        caught = sky.step(act, chaser(falcon)); O.append(prey); A.append(act); L.append(dist.log_prob(act).sum(-1)); D.append(caught.float())
        R.append(-caught.float() - 0.02 * prey[..., 1:3].abs().sum(-1)); caught_now += caught.sum().item()  # being caught is bad, and so are the edges
    with torch.no_grad():
        after, gain, G = critic(sky.observe()[0])[..., 0], 0, []
        for t in reversed(range(LENGTH)):
            left = 1 - D[t]; gain = R[t] + GAMMA * after * left - V[t] + GAMMA * LAMBDA * left * gain; after = V[t]; G.insert(0, gain)
    o, act, was, gain, value = (torch.stack(x).flatten(0, 2) for x in (O, A, L, G, V)); goal = gain + value; gain = (gain - gain.mean()) / (gain.std() + 1e-8)
    for _ in range(3):
        for i in torch.randperm(len(o), device=a.device).split(65536):
            dist = torch.distributions.Normal(actor(o[i]), spread.exp()); ratio = (dist.log_prob(act[i]).sum(-1) - was[i]).exp()
            loss = -torch.min(ratio * gain[i], ratio.clamp(0.8, 1.2) * gain[i]).mean() + 0.5 * (critic(o[i])[..., 0] - goal[i]).pow(2).mean() - 0.002 * dist.entropy().sum(-1).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters(), spread], 0.5); opt.step()
    step += 1
    if step % 5 == 0: print(f"{(time.time() - start) / 60:4.1f} min   {caught_now / a.games / (LENGTH * 0.05) * 60 * 240 / a.birds:5.0f} catches a minute for 240 birds", flush=True)
export(nn.Sequential(actor, nn.Hardtanh()), a.out, "prey"); print("wrote", a.out)
