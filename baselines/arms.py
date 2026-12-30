"""The arms race in the website's own sky: birds against the strong falcon (hawk.py), its past versions and scripted falcons.
Survival is the birds' only reward. The falcon the run starts from never leaves, and the newest one keeps learning.
  arms.py --minutes 40 --games 48 --birds 360 --nudge 0 --cost 30 --start runs/U_new --out runs/N_more     (--start none: from scratch)
"""
import argparse, json, math, time
import torch, torch.nn as nn, torch.nn.functional as F
import hawk as h, league
from hawk import Sky, Hawk, dev, out, b
from league import Attention, gae, load, save
from env import OBS, DASH_WAIT
ap = argparse.ArgumentParser(); ap.add_argument("--start", default="none"); ap.add_argument("--falcon", default="runs/H_sky/hawk.pt")
ap.add_argument("--care", type=float, default=0.0)  # how much a bird minds when one of its six neighbours is caught (1: as much as itself)
ap.add_argument("--part", type=float, default=0.3); ap.add_argument("--warm", type=int, default=12)
a, _ = ap.parse_known_args()
SCALE, T, SLOTS = 4.0 * b.cost / 10 * (1 + 2 * a.care), 64, 6


class Herd(Sky):
    """Remembers who each bird's neighbours were."""
    def neighbours(self, k): d, i = super().neighbours(k); self.six, self.near_six = i, d < 0.25; return d, i


def breathe():
    """Lets the screen use the graphics card in between."""
    torch.xpu.synchronize(); time.sleep(0.001)


def rates(tally): return [round(float(x), 1) for x in tally]


if __name__ == "__main__":
    # Who hunts where never changes: half the newest falcon, then the first one, past ones, and scripted ones
    E = b.games; one = E // 12; new = E - (SLOTS + 1) * one - 0; env = Herd(E, b.birds, {"W": (1.4, 2.6), "crowded": True})
    spans = {"new": slice(0, new), **{f"p{k}": slice(new + (0 if k == 0 else (k + 0) * one), new + (k + 1) * one) for k in range(SLOTS)}, "script": slice(new + SLOTS * one, E)}
    env.kind[:] = 0; env.kind[spans["script"]] = -1
    state = torch.load(a.falcon, map_location=dev); hawk, judge = Hawk(3, 0.01), Hawk(1, 1.0); hawk.load_state_dict(state["net"]); judge.load_state_dict(state["judge"])
    past = [Hawk(3, 0.01) for _ in range(SLOTS)]
    for p in past: p.load_state_dict(state["net"])
    actor = Attention().to(dev) if a.start == "none" else load(a.start); critic = Attention(64, 32, 16, 128, 1, extra=5).to(dev)
    std_b, std_f = (nn.Parameter(torch.full((2,), v, device=dev)) for v in (-0.4 if a.start == "none" else -0.9, -1.0))
    lr_b, lr_f = (b.lr if a.start == "none" else b.lr * 0.6), 3e-4
    opt_b, opt_c = torch.optim.Adam([*actor.parameters(), std_b], lr=lr_b, eps=1e-5), torch.optim.Adam(critic.parameters(), lr=b.lr, eps=1e-5)
    opt_f = torch.optim.Adam([*hawk.parameters(), *judge.parameters(), std_f], lr=lr_f, eps=1e-5)
    start, it, said, keep_at, slot, curve = time.time(), 0, 0, 0.1, 1, []
    tally, ticks, form = torch.zeros(E, device=dev), 0, torch.zeros(3, device=dev)
    while (share := (time.time() - start) / 60 / b.minutes) < 1 and it < b.iters:
        it += 1
        for o, r in ((opt_b, lr_b), (opt_c, b.lr), (opt_f, lr_f)): o.param_groups[0]["lr"] = r * (1 - 0.9 * share)
        env.reset(torch.rand(E, device=dev) < (1.0 if it == 1 else 0.05)); B, H = {k: [] for k in "OALRVDM"}, {k: [] for k in "OALRV"}; N = spans["new"]
        with torch.no_grad():
            view, close = env.view()
            for _ in range(T):
                full = torch.cat([env.obs, env.secret()], -1); mu = actor(env.obs); act = mu + std_b.exp() * torch.randn_like(mu)
                m = torch.cat([hawk(view[N]), *[past[k](view[spans[f"p{k}"]]) for k in range(SLOTS)], torch.zeros(one, 3, device=dev)])
                fa = m[:, :2] + std_f.exp() * torch.randn_like(m[:, :2]); go = torch.rand(E, device=dev) < (m[:, 2] - 2).sigmoid(); env.push, env.dive = fa.clamp(-1, 1), go
                H["O"].append(view[N]); H["A"].append(torch.cat([fa, go[:, None].float()], 1)[N]); H["V"].append(judge(view[N])[:, 0] * 5)
                H["L"].append(((-0.5 * ((fa - m[:, :2]) / std_f.exp()) ** 2 - std_f).sum(-1) - F.binary_cross_entropy_with_logits(m[:, 2] - 2, go.float(), reduction="none"))[N])
                B["O"].append(full); B["A"].append(act); B["V"].append(critic(full)[..., 0] * SCALE); B["M"].append(env.here); B["L"].append((-0.5 * ((act - mu) / std_b.exp()) ** 2 - std_b).sum(-1))
                was, six, by = close, env.six, env.near_six; rew, c = env.step(act.clamp(-1, 1))
                if a.care: rew = rew - a.care * b.cost * (c.gather(1, six.flatten(1)).unflatten(1, six.shape[1:]) & by).float().sum(-1)
                B["R"].append(rew); B["D"].append(c); got = c.sum(1).float(); view, close = env.view(); breathe()
                H["R"].append((got + 0.3 * (was - close) * (got == 0))[N]); tally += got
            here = env.here; near = env.near[here]; d = env.vel / env.speed[..., None]; same = (d.gather(1, env.nearest[..., None].expand(-1, -1, 2)) * d).sum(-1)[here]
            form += torch.stack([(env.crowd[here] >= 3).float().mean(), same.mean(), near[:, 0].clamp(max=0.8).mean()]); ticks += T
            HO, HA, HL, HV = (torch.stack(H[k]) for k in "OALV"); HG = gae(torch.stack(H["R"]), HV, judge(view[N])[:, 0] * 5, gamma=0.99)
            G = gae(torch.stack(B["R"]), B["V"], critic(torch.cat([env.obs, env.secret()], -1))[..., 0] * SCALE, B["D"])
            # A bird that was in danger teaches more than one far away, but a share of everything is enough
            keep = (torch.stack(B["M"]).flatten() & (torch.rand(G.numel(), device=dev) < a.part)).nonzero()[:, 0]
            O, A = (torch.stack(B[k]).flatten(0, 2)[keep] for k in "OA"); L, V = (torch.stack(B[k]).flatten()[keep] for k in "LV"); G = G.flatten()[keep]; ret, G = (G + V) / SCALE, (G - G.mean()) / (G.std() + 1e-8)
        for _ in range(3):
            for i in torch.randperm(len(keep), device=dev).chunk(max(1, len(keep) // 24576)):
                opt_c.zero_grad(set_to_none=True); (critic(O[i])[..., 0] - ret[i]).square().mean().backward(); nn.utils.clip_grad_norm_(critic.parameters(), 0.5); opt_c.step()
                if it <= a.warm and a.start != "none": continue
                mu = actor(O[i][:, :OBS]); ratio = ((-0.5 * ((A[i] - mu) / std_b.exp()) ** 2 - std_b).sum(-1) - L[i]).exp()
                loss = -torch.min(ratio * G[i], ratio.clamp(0.8, 1.2) * G[i]).mean() - 0.003 * std_b.sum() + 0.002 * (mu.abs() - 1).clamp_min(0).square().mean()
                opt_b.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_([*actor.parameters(), std_b], 0.5); opt_b.step(); breathe()
        HO, HA, HL, HV, HG = (x.flatten(0, 1) for x in (HO, HA, HL, HV, HG)); ret, HG = (HG + HV) / 5, (HG - HG.mean()) / (HG.std() + 1e-8)
        for _ in range(4):
            for i in torch.randperm(len(HO), device=dev).chunk(3):
                m = hawk(HO[i]); p = m[:, 2] - 2; ratio = ((-0.5 * ((HA[i, :2] - m[:, :2]) / std_f.exp()) ** 2 - std_f).sum(-1) - F.binary_cross_entropy_with_logits(p, HA[i, 2], reduction="none") - HL[i]).exp()
                loss = -torch.min(ratio * HG[i], ratio.clamp(0.8, 1.2) * HG[i]).mean() + 0.5 * (judge(HO[i])[:, 0] - ret[i]).square().mean() - 0.002 * std_f.sum() - 0.002 * F.binary_cross_entropy_with_logits(p, p.sigmoid()) + 0.002 * (m[:, :2].abs() - 1).clamp_min(0).square().mean()
                opt_f.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_([*hawk.parameters(), std_f], 0.5); nn.utils.clip_grad_norm_(judge.parameters(), 0.5); opt_f.step()
        with torch.no_grad(): std_b.clamp_(-2.0, 0.0); std_f.clamp_(-2.0, 0.0)
        if share > keep_at: past[slot].load_state_dict(hawk.state_dict()); slot = slot % (SLOTS - 1) + 1; keep_at += 0.09  # remember this falcon
        if (mins := (time.time() - start) / 60) >= said:
            r = tally / ticks * 1200; row = {"minutes": round(mins, 1), "round": it, "newest": round(float(r[N].mean()), 1), "first": round(float(r[spans["p0"]].mean()), 1), "past": round(float(r[new + one:E - one].mean()), 1), "scripted": round(float(r[spans["script"]].mean()), 1),
                   "tight": round(float(form[0]) / ticks * T, 2), "same": round(float(form[1]) / ticks * T, 2), "gap": round(float(form[2]) / ticks * T, 3), "memory": round(torch.xpu.max_memory_reserved() / 2**30, 1)}
            curve.append(row); print(row, flush=True); tally.zero_(); form.zero_(); ticks = 0; said = mins + 1
            save(actor, "final"); torch.save({"net": hawk.state_dict(), "judge": judge.state_dict()}, out / "hawk.pt"); (out / "curve.json").write_text(json.dumps(curve))
    save(actor, "final"); torch.save({"net": hawk.state_dict(), "judge": judge.state_dict()}, out / "hawk.pt")
    print("done", it, "rounds in", round((time.time() - start) / 60, 1), "minutes", flush=True)
