"""The sky of the Flock benchmark for training, in PyTorch: many games at once, on a CPU or a GPU.

    sky = Flock(games=64)
    prey, predator = sky.observe()                     # [games, birds, 34] and [games, 328]
    caught = sky.step(prey_action, predator_action)    # [games, birds, 2] and [games, 3]; caught: [games, birds]

The judge runs engine/engine.ts. test_flock.py checks that both agree.
"""
import math

import torch

from physics import CLOSE, DIVE_TIME, NEAR, OFFICIAL, PACE, PREDATOR_OBS, PREY_OBS, WALL, WATCHED, WAYS, WORLDS, Physics
from physics import DT, SUBSTEPS  # noqa: F401


class Flock(Physics):
    def __init__(self, games=16, rules=None, device="cpu", seed=None):
        self.r = {**OFFICIAL, **self.numbers, **(rules or {})}
        self.games, self.birds, self.device = games, round(self.r["birds"]), torch.device(device)
        self.dice = torch.Generator(self.device)
        self.dice.seed() if seed is None else self.dice.manual_seed(seed)
        self.reset()

    def reset(self):
        """Birds start in loose groups of twenty."""
        r, G, N, self.time = self.r, self.games, self.birds, 0.0
        size, group = torch.tensor([r["width"], r["height"]], device=self.device), torch.arange(N, device=self.device) // 20
        self.pos = size
        middle, way = (self._rand(G, N // 20 + 1, 2) * 1.8 - 0.9) * size, self._rand(G, N // 20 + 1) * math.tau
        a = way[:, group] + self._rand(G, N) * 0.8 - 0.4
        self.size, zero = size, lambda *s: torch.zeros(*s, device=self.device)
        self.pos = self.inside(middle[:, group] + self._loose(G, N))
        self.vel = torch.stack([a.cos(), a.sin()], -1) * PACE
        self.fpos, self.fvel, self.dive, self.wait = (self._rand(G, 2) * 2 - 1) * size, zero(G, 2), zero(G), zero(G)
        self.caught = zero(G, N).bool()
        self._look()
        return self.observe()

    def change(self, world="Official"):
        """Another world from now on, in the middle of the games: its name, or numbers of your own, such as dict(sight=0.3).
        The number of birds stays, and so does the size of the sky, unless you name it: dict(width=1.5, height=1)."""
        stays = [k for k in ("birds", "width", "height") if k == "birds" or isinstance(world, str) or k not in world]
        world = {**WORLDS[world], **self.numbers} if isinstance(world, str) else {**OFFICIAL, **self.numbers, **world}
        rules = {**self.r, **{k: v for k, v in world.items() if k not in stays}}
        if rules != self.r:
            self.r, self.size = rules, self.size.new_tensor([rules["width"], rules["height"]])
            self._look()

    def _look(self):
        """Who is near whom."""
        d = torch.cdist(self.pos, self.pos, compute_mode="donot_use_mm_for_euclid_dist")
        d.diagonal(dim1=1, dim2=2).fill_(1e9)
        k = min(NEAR, self.birds - 1)
        self.far, self.near = d.topk(k, -1, largest=False)
        self.seen = self.far < self.r["sight"]
        self.crowd = (self.seen & (self.far < CLOSE)).sum(-1).float()

    def observe(self): return self.prey_view(), self.predator_view()

    def prey_view(self):
        """What each bird sees, turned so that it flies towards +x."""
        r, G, N = self.r, self.games, self.birds
        speed = self.vel.norm(dim=-1, keepdim=True).clamp_min(1e-6); c, s = (self.vel / speed).unbind(-1)
        def turned(v):
            a, b = (c, s) if v.dim() == 3 else (c[..., None], s[..., None])
            return torch.stack([v[..., 0] * a + v[..., 1] * b, -v[..., 0] * b + v[..., 1] * a], -1)
        push = lambda x: (1 - x / WALL).clamp(0, 1)
        to = self.fpos[:, None] - self.pos; d = to.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        seen = (1 - d / r["alarm"]).clamp_min(0); on = (seen > 0).float()
        who = self.near.flatten(1)[..., None].expand(-1, -1, 2); k = self.near.shape[-1]; there = self.seen[..., None]
        where = (self.pos.gather(1, who).view(G, N, k, 2) - self.pos[:, :, None]) / r["sight"] * 2
        moves = self.vel.gather(1, who).view(G, N, k, 2) - self.vel[:, :, None]
        mates = (torch.cat([turned(where), turned(moves)], -1) * there).flatten(2)
        return torch.cat([(speed - PACE) / 0.3, turned(push(self.pos + self.size) - push(self.size - self.pos)), turned(to / d) * on, seen, torch.exp(-d / 0.15) * on,
                          turned(self.fvel[:, None] - self.vel) * on, (self.dive > 0).float()[:, None, None] * on, mates, mates.new_zeros(G, N, 4 * (NEAR - k))], -1)

    def predator_view(self):
        """What the falcon sees: itself, the edges, where the flocks are, and the 24 easiest birds."""
        to = self.pos - self.fpos[:, None]; away = to.norm(dim=-1); wall = lambda d: torch.exp(-d / 0.4)
        way = (torch.atan2(to[..., 1], to[..., 0]) / math.tau * WAYS).floor().long() % WAYS
        far = [torch.zeros(self.games, WAYS, device=self.device).scatter_add_(1, way, torch.exp(-away / s)).log1p() / 3 for s in (0.35, 1.2)]
        k = min(WATCHED, self.birds); self.watched = (away + 0.03 * self.crowd).topk(k, 1, largest=False)[1]
        g = self.watched[..., None].expand(-1, -1, 2); p, v, d = to.gather(1, g), self.vel.gather(1, g), away.gather(1, self.watched)[..., None]
        wait = (self.wait / self.r["diveWait"]).clamp(0, 1)
        birds = torch.cat([p.clamp(-2, 2), p / d.clamp_min(1e-6) * torch.exp(-d / 0.3), torch.exp(-d / 0.1), v * 2, v - self.fvel[:, None],
                           self.crowd.gather(1, self.watched)[..., None] / NEAR, wait[:, None, None].expand(-1, k, 1), torch.ones_like(d)], -1).flatten(1)
        edge = torch.stack([wall(self.fpos[:, 0] + self.size[0]), wall(self.size[0] - self.fpos[:, 0]), wall(self.fpos[:, 1] + self.size[1]), wall(self.size[1] - self.fpos[:, 1])], 1)
        return torch.cat([self.fvel, edge, (self.dive / DIVE_TIME).clamp(0, 1)[:, None], wait[:, None], *far, birds, birds.new_zeros(self.games, 12 * (WATCHED - k))], 1)

    @torch.no_grad()
    def step(self, prey, predator):
        """A twentieth of a second. prey: turn and thrust from -1 to 1. predator: where to fly from -1 to 1, and how likely it dives, before the sigmoid."""
        self.caught = self._move(prey, predator)
        self._look()
        return self.caught

    def frame(self, game=0):
        """One game as plain numbers, to draw it: place and speed of every bird, the falcon (the same, its dive and its wait), the size of the sky, and who was just caught."""
        return torch.cat([torch.cat([self.pos[game], self.vel[game]], 1).flatten(), self.fpos[game], self.fvel[game], self.dive[game:game + 1], self.wait[game:game + 1], self.size, self.caught[game].float()]).cpu().numpy()


def export(net, path, side):
    """Writes a network as the ONNX file the leaderboard takes. net: [rows, 34] -> [rows, 2] for prey, [rows, 328] -> [rows, 3] for a predator."""
    try:  # the onnx package is only needed for custom operations; without it, skip that step
        import onnx  # noqa: F401
    except ImportError:
        from torch.onnx._internal.torchscript_exporter import onnx_proto_utils
        onnx_proto_utils._add_onnxscript_fn = lambda proto, _: proto
    net = net.cpu().eval(); x = torch.randn(5, PREY_OBS if side == "prey" else PREDATOR_OBS)
    torch.onnx.export(net, (x,), path, input_names=["obs"], output_names=["action"], dynamic_axes={"obs": {0: "rows"}, "action": {0: "rows"}}, opset_version=17, dynamo=False)
