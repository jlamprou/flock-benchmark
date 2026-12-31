"""Whom to train against: a simple rule, or any model on the leaderboard, for many games at once and on any device.

    from opponents import opponent
    birds = opponent("prey", "solitary", device)        # a folder in models/prey, "Boids", or the path of an .onnx file
    action = birds(prey_view)                           # [games, birds, 34] -> [games, birds, 2]
    falcon = opponent("predator", "Ambusher", device)   # [games, 328] -> [games, 3]
    official("prey")                                    # the birds that every falcon on the leaderboard meets now

practice.py puts several of them into the games of one training.

test_opponents.py checks that they answer exactly like the judge's.
"""
import json
import struct
from pathlib import Path

import torch
import torch.nn.functional as F

MODELS = Path(__file__).resolve().parent.parent / "models"


# ---- The simple rules. The same as in engine/play.ts
def straight(o):
    return torch.stack([o[..., 2] * 3, torch.zeros_like(o[..., 2])], -1)


def runaway(o):
    side = torch.where(o[..., 4] == 0, 0.1, o[..., 4]).sign()
    return torch.stack([o[..., 2] * 3 - side * o[..., 5] * 3, o[..., 5] * 4], -1)


def boids(o):
    mates = o[..., 10:].unflatten(-1, (-1, 4))
    where, moves = mates[..., :2] / 2, mates[..., 2:]
    d = where.norm(dim=-1, keepdim=True)
    way = where * 0.5 + moves - torch.where(d < 0.2, where / d.clamp_min(1e-9) * 0.6, 0.0)
    way = torch.where(d > 0, way, 0.0).sum(-2)
    return torch.stack([o[..., 2] * 3 + way[..., 1] - o[..., 4] * o[..., 5] * 4, way[..., 0] - o[..., 3] * o[..., 5] * 4], -1)


def towards(x, y, dives):
    d = torch.hypot(x, y).clamp_min(1e-9)
    return torch.stack([x / d, y / d, torch.where(dives, 9.0, -9.0)], -1)


def chaser(o):
    x, y = o[..., 40], o[..., 41]
    return towards(x, y, torch.hypot(x, y) < 0.25)


def ambusher(o):
    x, y = o[..., 40], o[..., 41]
    d = torch.hypot(x, y)
    t = (d / 1.4).clamp(max=0.6)
    return towards(x + o[..., 45] / 2 * t, y + o[..., 46] / 2 * t, d < 0.3)


RULES = {"prey": {"Straight": straight, "Runaway": runaway, "Boids": boids}, "predator": {"Chaser": chaser, "Ambusher": ambusher}}


# ---- Reading ONNX files, so that a finished model can fly in PyTorch without any other package
def fields(b):
    """The parts of a protocol buffer: (number, value) for each field."""
    i = 0

    def varint():
        nonlocal i
        n = shift = 0
        while True:
            c = b[i]; i += 1
            n |= (c & 127) << shift; shift += 7
            if c < 128: return n - (1 << 64) if n >= 1 << 63 else n
    while i < len(b):
        key = varint(); kind = key & 7
        if kind == 0: yield key >> 3, varint()
        elif kind == 1: yield key >> 3, b[i:i + 8]; i += 8
        elif kind == 2: n = varint(); yield key >> 3, b[i:i + n]; i += n
        elif kind == 5: yield key >> 3, b[i:i + 4]; i += 4
        else: raise ValueError("This is not an ONNX file")


def numbers(value):
    """A list of whole numbers, which may be packed into one field."""
    return [value] if isinstance(value, int) else [n for _, n in fields(b"".join(b"\x08" + v for v in varints(value)))]


def varints(b):
    start = 0
    for i, c in enumerate(b):
        if c < 128: yield b[start:i + 1]; start = i + 1


KINDS = {1: torch.float32, 6: torch.int32, 7: torch.int64, 9: torch.bool, 11: torch.float64}


def read_tensor(b):
    shape, kind, name, raw, plain = [], 1, "", None, []
    for f, v in fields(b):
        if f == 1: shape += numbers(v)
        elif f == 2: kind = v
        elif f == 8: name = v.decode()
        elif f == 9: raw = v
        elif f == 4: plain += struct.unpack(f"<{len(v) // 4}f", v)
        elif f in (5, 7): plain += numbers(v)
    t = torch.frombuffer(bytearray(raw), dtype=KINDS[kind]) if raw else torch.tensor(plain, dtype=KINDS[kind])
    return name, t.reshape(shape)


def read_node(b):
    node = {"in": [], "out": [], "op": "", "a": {}}
    for f, v in fields(b):
        if f == 1: node["in"].append(v.decode())
        elif f == 2: node["out"].append(v.decode())
        elif f == 4: node["op"] = v.decode()
        elif f == 5:
            name, value, ints, floats = "", None, [], []
            for g, w in fields(v):
                if g == 1: name = w.decode()
                elif g == 2: value = struct.unpack("<f", w)[0]
                elif g == 3: value = w
                elif g == 4: value = w.decode()
                elif g == 5: value = read_tensor(w)[1]
                elif g == 7: floats += struct.unpack(f"<{len(w) // 4}f", w)
                elif g == 8: ints += numbers(w)
            node["a"][name] = ints or floats or value
    return node


def whole(t): return [int(v) for v in t.flatten().tolist()]


def reduce(f):
    """Over some axes, or over all of them. The axes come as an input or as an attribute."""
    def run(a, x, axes=None):
        dims = whole(axes) if axes is not None and axes.numel() else a.get("axes") or list(range(x.dim()))
        return f(x, dims, bool(a.get("keepdims", 1)))
    return run


def slice_(a, x, start=None, end=None, axes=None, step=None):
    start, end = (whole(start), whole(end)) if start is not None else (a["starts"], a["ends"])
    axes = whole(axes) if axes is not None else a.get("axes") or list(range(len(start)))
    for k, (s, e, d) in enumerate(zip(start, end, axes)):
        by, n = whole(step)[k] if step is not None else 1, x.shape[d]
        x = x.index_select(d, torch.tensor(range(n)[slice(s, None if by < 0 and e < -n else e, by)], device=x.device, dtype=torch.long))
    return x


def reshape(a, x, to):
    return x.reshape([x.shape[k] if n == 0 else n for k, n in enumerate(whole(to))])


def unsqueeze(a, x, axes=None):
    axes = whole(axes) if axes is not None else a["axes"]
    for d in sorted(d % (x.dim() + len(axes)) for d in axes): x = x.unsqueeze(d)
    return x


def squeeze(a, x, axes=None):
    axes = whole(axes) if axes is not None else a.get("axes")
    return x.squeeze() if not axes else x.squeeze(tuple(axes))


def clip(a, x, low=None, high=None):
    return x.clamp(a.get("min") if low is None else low.item(), a.get("max") if high is None else high.item())


def gemm(a, x, y, c=None):
    out = a.get("alpha", 1.0) * ((x.T if a.get("transA") else x) @ (y.T if a.get("transB") else y))
    return out if c is None else out + a.get("beta", 1.0) * c


def split(a, x, by=None):
    d = a.get("axis", 0); by = whole(by) if by is not None else a.get("split")
    return x.split(by or -(-x.shape[d] // a["parts"]), d)


def constant(a):
    if "value" in a: return a["value"]
    return torch.tensor(next(iter(a.values())))


def fold(f):
    def run(a, *all):
        out = all[0]
        for x in all[1:]: out = f(out, x)
        return out
    return run


OPS = {
    **{name: (lambda f: lambda a, x: f(x))(f) for name, f in dict(Tanh=torch.tanh, Relu=torch.relu, Sigmoid=torch.sigmoid, Exp=torch.exp, Log=torch.log, Sqrt=torch.sqrt, Abs=torch.abs, Neg=torch.neg, Reciprocal=torch.reciprocal,
        Sin=torch.sin, Cos=torch.cos, Floor=torch.floor, Ceil=torch.ceil, Sign=torch.sign, Erf=torch.erf, Atan=torch.atan, Softplus=F.softplus, HardSwish=F.hardswish, Not=torch.logical_not).items()},
    **{name: (lambda f: lambda a, x, y: f(x, y))(f) for name, f in dict(Add=torch.add, Sub=torch.sub, Mul=torch.mul, Pow=torch.pow, Mod=torch.remainder, MatMul=torch.matmul, Greater=torch.gt, GreaterOrEqual=torch.ge, Less=torch.lt, LessOrEqual=torch.le,
        Equal=torch.eq, And=torch.logical_and, Or=torch.logical_or).items()},
    "Div": lambda a, x, y: x / y if x.is_floating_point() else torch.div(x, y, rounding_mode="trunc"),
    "Max": fold(torch.maximum), "Min": fold(torch.minimum), "Clip": clip, "Gemm": gemm,
    "LeakyRelu": lambda a, x: F.leaky_relu(x, a.get("alpha", 0.01)), "Elu": lambda a, x: F.elu(x, a.get("alpha", 1.0)), "Gelu": lambda a, x: F.gelu(x, approximate=a.get("approximate", "none")),
    "Identity": lambda a, x: x, "Dropout": lambda a, x, *_: x, "Cast": lambda a, x: x.to(KINDS[a["to"]]),
    "Softmax": lambda a, x: x.softmax(a.get("axis", -1)), "LogSoftmax": lambda a, x: x.log_softmax(a.get("axis", -1)),
    "LayerNormalization": lambda a, x, scale, bias=None: F.layer_norm(x, x.shape[a.get("axis", -1):], scale, bias, a.get("epsilon", 1e-5)),
    "ReduceSum": reduce(lambda x, d, k: x.sum(d, k)), "ReduceMean": reduce(lambda x, d, k: x.mean(d, k)), "ReduceMax": reduce(lambda x, d, k: x.amax(d, k)), "ReduceMin": reduce(lambda x, d, k: x.amin(d, k)), "ReduceL2": reduce(lambda x, d, k: x.norm(dim=d, keepdim=k)),
    "ArgMax": lambda a, x: x.argmax(a.get("axis", 0), bool(a.get("keepdims", 1))),
    "Concat": lambda a, *all: torch.cat(all, a["axis"]), "Split": split, "Slice": slice_, "Gather": lambda a, x, i: x.index_select(a.get("axis", 0), i.flatten() % x.shape[a.get("axis", 0)]).reshape(*x.shape[:a.get("axis", 0) % x.dim()], *i.shape, *x.shape[a.get("axis", 0) % x.dim() + 1:]),
    "Reshape": reshape, "Flatten": lambda a, x: x.flatten(0, a.get("axis", 1) - 1).flatten(1) if a.get("axis", 1) else x.reshape(1, -1), "Transpose": lambda a, x: x.permute(a.get("perm") or list(range(x.dim()))[::-1]), "Unsqueeze": unsqueeze, "Squeeze": squeeze,
    "Expand": lambda a, x, to: x.expand(torch.broadcast_shapes(x.shape, whole(to))), "Where": lambda a, c, x, y: torch.where(c.bool(), x, y),
    "Shape": lambda a, x: torch.tensor(x.shape), "Constant": constant, "ConstantOfShape": lambda a, to: torch.full(whole(to), a["value"].item() if "value" in a else 0.0, dtype=a["value"].dtype if "value" in a else torch.float32),
    "Range": lambda a, x, y, by: torch.arange(x.item(), y.item(), by.item()),
}


class Finished(torch.nn.Module):
    """A finished model from an ONNX file. It flies, and gradients can flow through it, but it does not learn."""
    def __init__(self, path, device="cpu"):
        super().__init__()
        graph = next(v for f, v in fields(Path(path).read_bytes()) if f == 7)
        parts = {k: [v for f, v in fields(graph) if f == k] for k in (1, 5, 11, 12)}
        self.nodes, self.device = [read_node(b) for b in parts[1]], torch.device(device)
        self.fixed = {name: t.to(self.device) if t.is_floating_point() else t for name, t in map(read_tensor, parts[5])}
        names = lambda k: [next(v.decode() for f, v in fields(b) if f == 1) for b in parts[k]]
        self.input, self.output = next(n for n in names(11) if n not in self.fixed), names(12)[0]
        for n in self.nodes: n["a"].setdefault("parts", len(n["out"]))
        missing = sorted({n["op"] for n in self.nodes} - OPS.keys())
        if missing: raise ValueError(f"{path} uses {', '.join(missing)}, which python/opponents.py does not know yet")

    def forward(self, x):
        values = {**self.fixed, self.input: x}
        for n in self.nodes:
            given = [values[i] if i else None for i in n["in"]]
            # Shapes stay on the processor. Everything else is where the views are
            if any(t is not None and t.is_floating_point() for t in given) and n["op"] not in ("Reshape", "Slice", "Unsqueeze", "Squeeze", "Expand") or n["op"] in ("Gather", "Where"):
                home = next((t.device for t in given if t is not None and t.device.type != "cpu"), given[0].device)
                given = [t if t is None else t.to(home) for t in given]
            out = OPS[n["op"]](n["a"], *given)
            values.update(zip(n["out"], out if isinstance(out, tuple) else (out,)))
        return values[self.output]


def official(side):
    """Whom the leaderboard uses on this side right now: the two built-in rules, and its leaders."""
    try: found = json.loads((MODELS.parent / "results" / "leaderboard.json").read_text("utf8"))["panel"]["predator" if side == "prey" else "prey"]
    except (OSError, KeyError, ValueError): found = []
    here = [n for n in found if n in RULES[side] or (MODELS / side / n / "model.onnx").exists()]
    return here or {"prey": ["Runaway", "Boids"], "predator": ["Chaser", "Ambusher"]}[side]


def opponent(side, name, device="cpu"):
    """side: "prey" or "predator". name: a simple rule, a folder of the leaderboard, or the path of an .onnx file."""
    if name in RULES[side]: return RULES[side][name]
    path = Path(name) if str(name).endswith(".onnx") else MODELS / side / name / "model.onnx"
    if not path.exists(): raise ValueError(f"No {side} called {name}. There are {', '.join([*RULES[side], *sorted(p.parent.name for p in (MODELS / side).glob('*/model.onnx'))])}")
    net, outs = Finished(path, device), 2 if side == "prey" else 3

    def one_by_one(rows): return torch.cat([net(r[None]) for r in rows])
    fly = net
    if side == "predator":  # a falcon only has to answer for one row, so some cannot do more
        rows = torch.randn(3, 328, device=device)
        try: same = torch.allclose(net(rows), one_by_one(rows), atol=1e-4)
        except Exception: same = False
        fly = net if same else one_by_one

    @torch.no_grad()
    def act(view): return fly(view.flatten(0, -2)).reshape(*view.shape[:-1], outs)
    return act
