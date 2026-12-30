"""Birds and a falcon in a flat box, many games at once.

The screen is 2 units high (y from -1 to 1) and 2W wide. Physics runs at 60 Hz and the birds
decide at 20 Hz. src/scripts/hunt-sim.ts on the website is a line-by-line copy: change both.
"""
import math
import torch

DT, SUBSTEPS = 1 / 60, 3
K, SEE, SEE_FALCON = 6, 0.5, 1.0          # neighbours a bird sees, and how far
BIRD_MIN, BIRD_CRUISE, BIRD_MAX = 0.28, 0.40, 0.78
TURN, THRUST = 7.0, 2.0                   # turning speed (radians a second) and forward acceleration
FALCON_MAX, FALCON_ACC = 1.12, 5.5
DASH_MAX, DASH_ACC, DASH_TIME, DASH_WAIT = 1.9, 14.0, 0.28, 1.8
CATCH, CROWD, CROWD_RANGE = 0.065, 0.35, 0.13  # a bird in a crowd is harder to catch
WALL = 0.35
HIGH = 1.0  # half the height of the sky; the website's is 1.5
COST = 10.0  # what being caught costs
HANDS = 0.0  # seconds a falcon needs after a catch before the next; 0: it can catch several birds at once, as on the website
NUDGE = 1.0  # small reward for staying together; 0 leaves survival as the only reason to flock
TEMPER = "style lead far patience reach eager sloppy lazy".split()
OBS = 1 + 2 + 7 + 4 * K


class Flock:
    def __init__(self, games, birds, device, fixed=None):
        self.E, self.N, self.dev, self.fixed = games, birds, device, fixed
        z = lambda *s: torch.zeros(*s, device=device)
        self.pos, self.vel = z(games, birds, 2), z(games, birds, 2)
        self.here = torch.ones(games, birds, dtype=torch.bool, device=device)
        self.W = z(games)
        self.fpos, self.fvel = z(games, 2), z(games, 2)
        self.dash, self.wait = z(games), z(games)
        self.target, self.retarget, self.rest = torch.zeros(games, dtype=torch.long, device=device), z(games), z(games)
        self.miss, self.full = z(games, 2), z(games)
        self.temper()
        self.reset(torch.ones(games, dtype=torch.bool, device=device))

    def rand(self, *s):
        return torch.rand(*s, device=self.dev)

    def reset(self, m):
        E, N = self.E, self.N
        if self.fixed and "crowded" in self.fixed:  # skies as full as the website's: 12 to 33 birds a square unit
            low, high = self.fixed["W"]; W = low + (high - low) * self.rand(E)
            n = (W * 4 * HIGH * (12 + 21 * self.rand(E))).clamp(max=N)
        elif self.fixed:
            W, n = torch.full((E,), self.fixed["W"], device=self.dev), torch.full((E,), N, device=self.dev)
        else:
            W, n = 0.6 + 1.6 * self.rand(E), 10 + (N - 9) * self.rand(E)
        self.W = torch.where(m, W, self.W)
        here = torch.arange(N, device=self.dev)[None] < n[:, None]
        self.here = torch.where(m[:, None], here, self.here)
        p, v = self.spawn()
        mm = m[:, None, None]
        self.pos = torch.where(mm, p, self.pos)
        self.vel = torch.where(mm, v, self.vel)
        self.fpos = torch.where(m[:, None], (self.rand(E, 2) * 2 - 1) * torch.stack([self.W, torch.full_like(self.W, HIGH)], 1), self.fpos)
        self.fvel = torch.where(m[:, None], torch.zeros_like(self.fvel), self.fvel)
        old = {k: getattr(self, k) for k in TEMPER}
        self.temper()
        for k in TEMPER: setattr(self, k, torch.where(m, getattr(self, k), old[k]))
        self.rest = torch.where(m, self.rand(E) * 2, self.rest)
        self.look()

    def spawn(self):
        E, N = self.E, self.N
        size = torch.stack([self.W, torch.full_like(self.W, HIGH)], 1)[:, None]
        p = (self.rand(E, N, 2) * 2 - 1) * size * 0.95
        a = self.rand(E, N) * math.tau
        return p, torch.stack([a.cos(), a.sin()], -1) * BIRD_CRUISE

    def neighbours(self, k):
        p = torch.where(self.here[..., None], self.pos, 1e3)
        d2 = ((p[:, :, None] - p[:, None]) ** 2).sum(-1)
        d2 = d2 + torch.eye(self.N, device=self.dev)[None] * 1e9
        d2 = torch.where((self.here[:, None] & self.here[:, :, None]), d2, 1e9)
        return d2.topk(k, largest=False)

    def look(self):
        """Distances and what each bird sees, turned so that it always flies along +x."""
        near2, idx = self.neighbours(K)
        self.near, self.nearest = near2.sqrt(), idx[..., 0]
        self.crowd = (self.near < CROWD_RANGE).sum(-1).float()
        speed = self.vel.norm(dim=-1).clamp_min(1e-6)
        c, s = self.vel[..., 0] / speed, self.vel[..., 1] / speed
        turn = lambda v, c, s: torch.stack([v[..., 0] * c + v[..., 1] * s, -v[..., 0] * s + v[..., 1] * c], -1)
        x, y, W = self.pos[..., 0], self.pos[..., 1], self.W[:, None]
        push = lambda d: (1 - d / WALL).clamp(0, 1)
        wall = turn(torch.stack([push(x + W) - push(W - x), push(y + HIGH) - push(HIGH - y)], -1), c, s)
        fd = self.fpos[:, None] - self.pos
        self.fdist = fd.norm(dim=-1)
        seen = (1 - self.fdist / SEE_FALCON).clamp(0, 1)
        on = (seen > 0).float()[..., None]
        falcon = torch.cat([turn(fd, c, s) / self.fdist.clamp_min(1e-6)[..., None] * on, seen[..., None], (torch.exp(-self.fdist / 0.15))[..., None] * on, turn(self.fvel[:, None] - self.vel, c, s) * on, (self.dash > 0).float()[:, None, None] * on], -1)
        g = idx[..., None].expand(-1, -1, -1, 2)
        P = self.pos[:, None].expand(-1, self.N, -1, -1).gather(2, g) - self.pos[:, :, None]
        V = self.vel[:, None].expand(-1, self.N, -1, -1).gather(2, g) - self.vel[:, :, None]
        ok = (self.near < SEE).float()[..., None]
        cc, ss = c[..., None], s[..., None]
        mates = torch.cat([turn(P, cc, ss) / SEE * 2, turn(V, cc, ss)], -1) * ok
        self.align = (turn(V, cc, ss).norm(dim=-1) * ok[..., 0]).sum(-1) / ok[..., 0].sum(-1).clamp_min(1)
        self.speed = speed
        self.obs = torch.cat([((speed - BIRD_CRUISE) / 0.3)[..., None], wall, falcon, mates.flatten(2)], -1)
        return self.obs

    def temper(self):
        """How each game's falcon hunts. Birds that meet only one kind learn its habits, not how to escape."""
        r = self.rand(self.E, 8)
        self.style = r[:, 0]                                # whom it goes for
        self.lead = r[:, 1] * 1.6 - 0.3                     # aims behind (slow reactions), at, or ahead of the bird
        self.far = 0.1 + 0.5 * r[:, 2]                      # the most it looks ahead, in seconds
        self.patience = 0.1 + 1.9 * r[:, 3] ** 2            # how long it sticks with one bird
        self.reach, self.eager = 0.15 + 0.5 * r[:, 4], 0.02 + 0.4 * r[:, 5] ** 2  # when it dives
        self.sloppy = 0.12 * r[:, 6] ** 2                   # how far off its aim is
        self.lazy = 0.08 * (r[:, 7] < 0.5)                  # how often it takes a break

    def hunter(self):
        """The computer falcon picks a bird and decides whether to dive. It stands in for the player."""
        E = self.E
        self.retarget -= DT * SUBSTEPS
        self.rest -= DT * SUBSTEPS
        away = torch.where(self.here, self.fdist, 1e9)
        lonely = torch.where(self.here, self.fdist * 0.5 + self.crowd * 0.15, 1e9)
        some = torch.where(self.here, self.rand(E, self.N), 1e9)
        pick = torch.where(self.style < 0.45, away.argmin(1), torch.where(self.style < 0.9, lonely.argmin(1), some.argmin(1)))
        new = self.retarget <= 0
        self.target = torch.where(new, pick, self.target)
        self.retarget = torch.where(new, self.patience * (0.5 + self.rand(E)), self.retarget)
        self.miss = torch.where(new[:, None], torch.randn(E, 2, device=self.dev) * self.sloppy[:, None], self.miss)
        self.rest = torch.where(new & (self.rand(E) < self.lazy), 0.5 + 1.5 * self.rand(E), self.rest)
        dist = self.fdist.gather(1, self.target[:, None])[:, 0]
        return (dist < self.reach) & (self.rest <= 0) & (self.rand(E) < self.eager)

    def aim(self):
        """Where the computer falcon steers, updated 60 times a second as a player's pointer is."""
        g = self.target[:, None, None].expand(-1, 1, 2)
        tp, tv = self.pos.gather(1, g)[:, 0], self.vel.gather(1, g)[:, 0]
        ahead = torch.minimum((tp - self.fpos).norm(dim=-1) / FALCON_MAX, self.far) * self.lead
        return torch.where((self.rest > 0)[:, None], self.fpos, tp + tv * ahead[:, None] + self.miss)

    def step(self, act, aim=None, go=None):
        """act: turn and thrust in [-1, 1]. Returns the rewards and who was caught."""
        auto = aim is None
        if auto: go = self.hunter()
        start = go & (self.wait <= 0)
        self.dash = torch.where(start, DASH_TIME, self.dash)
        self.wait = torch.where(start, DASH_WAIT, self.wait)
        caught = torch.zeros_like(self.here)
        bump = torch.zeros_like(self.speed)
        size = torch.stack([self.W, torch.full_like(self.W, HIGH)], 1)
        radius = CATCH / (1 + CROWD * self.crowd)
        for _ in range(SUBSTEPS):
            if auto: aim = self.aim()
            fast = (self.dash > 0)[:, None]
            top, acc = torch.where(fast, DASH_MAX, FALCON_MAX), torch.where(fast, DASH_ACC, FALCON_ACC)
            want = (aim - self.fpos) * 7
            want = want * (top / want.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(max=1)
            dv = want - self.fvel
            self.fvel = self.fvel + dv * (acc * DT / dv.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(max=1)
            self.fpos = torch.maximum(torch.minimum(self.fpos + self.fvel * DT, size), -size)
            self.dash, self.wait = self.dash - DT, self.wait - DT

            sp = self.vel.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            d = self.vel / sp
            side = torch.stack([-d[..., 1], d[..., 0]], -1)
            v = self.vel + (d * act[..., 1:2] * THRUST + side * act[..., :1] * TURN * sp) * DT
            sp = v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            self.vel = v * (sp.clamp(BIRD_MIN, BIRD_MAX) / sp)
            p = self.pos + self.vel * DT
            out = p.abs() > size[:, None]
            # Walls turn birds back, and touching them costs a little
            self.vel = torch.where(out, -p.sign() * self.vel.abs() * 0.6, self.vel)
            bump = bump + out.any(-1).float()
            self.pos = torch.maximum(torch.minimum(p, size[:, None]), -size[:, None])
            away = (self.pos - self.fpos[:, None]).norm(dim=-1)
            hit = (away < radius) & self.here
            if HANDS:  # only the closest one, and only with free claws
                first = torch.where(hit, away, 1e9).argmin(1, keepdim=True)
                hit = hit & torch.zeros_like(hit).scatter_(1, first, True) & (self.full <= 0)[:, None]
                self.full = torch.where(hit.any(1), HANDS, self.full - DT)
            caught = caught | hit

        speed = self.vel.norm(dim=-1)
        # Caught birds come back somewhere else, away from the falcon
        p, v = self.spawn()
        far = (p - self.fpos[:, None]).norm(dim=-1, keepdim=True) > 0.5
        p = torch.where(far, p, -p)
        fdist = (self.pos - self.fpos[:, None]).norm(dim=-1)
        # A falcon close by is less of a threat to a bird in a crowd, exactly as in the catch rule
        exposed = 1 / (1 + CROWD * self.crowd)
        self.pos = torch.where(caught[..., None], p, self.pos)
        self.vel = torch.where(caught[..., None], v, self.vel)
        self.look()
        gap = self.near.clamp(max=0.8).mean(-1)
        danger = 0.10 * (1 - fdist / 0.45).clamp_min(0) * exposed
        # Small nudges that make the flock look like one: stay near, fly the same way, cruise when safe
        flock = NUDGE * (0.15 * (gap - 0.08).clamp(0, 0.4) + 0.02 * self.align.clamp(max=1)) + 0.01 * (act ** 2).sum(-1)
        calm = 0.03 * ((speed - BIRD_CRUISE).clamp_min(0) / 0.38) ** 2 * (fdist > 0.6)
        touch = 0.03 * (1 - self.near / 0.04).clamp(0, 1).sum(-1) + 0.03 * bump
        return -COST * caught.float() - danger - flock - calm - touch, caught
