"""Shows your training in Flock Lab while it runs: your model flying, its learning curve, and where it would stand.

    import live
    live.show(net, "predator", catches_a_minute)    # as often as you like, it costs almost nothing
    live.show(net, "predator", {"Boids": 120, "champion": 45})   # or against each opponent: the lab draws a line for each
    live.log(loss=0.31, entropy=1.2)                # any numbers of your own, each with its own small chart
    live.note("Now against Champion")               # marks this moment on the chart
    live.sky(sky)                                   # films the practice: after every step
    live.average(weights)                           # lets the lab use every core of the processor: after every round

Then open https://jlamprou.github.io/play/lab/#yours and press Connect. The page asks this program for the newest model.
Nothing leaves your computer: only programs on it can ask, and of all websites only Flock Lab.

net is a PyTorch network, or for any other framework an .onnx file (its path, or its bytes).
"""
import atexit
import copy
import io
import json
import re
import os
import sys
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

PORT = 8377
PAGES = re.compile(r"https://jlamprou\.github\.io|http://(localhost|127\.0\.0\.1):\d+")
MOST = 400

run = {"id": f"{time.time():.0f}-{os.getpid()}", "models": {}}
files, began, asked, server, told = {}, time.time(), {}, None, False


class Line:
    """A curve of at most MOST points. When there are more, neighbours are joined."""
    def __init__(self): self.points, self.join, self.part = [], 1, []

    def add(self, t, v):
        self.part.append(float(v))
        if len(self.part) >= self.join:
            self.points.append([t, float(f"{sum(self.part) / len(self.part):.4g}")])
            self.part = []
        if len(self.points) > MOST:
            self.points = [[b[0], (a[1] + b[1]) / 2] for a, b in zip(self.points[::2], self.points[1::2])]
            self.join *= 2


lines, notes, shares = {}, [], {}  # lines: (side or "", name) -> Line. shares: how much each opponent plays, from practice.py


def draw(t, group, values):
    """The newest numbers, each at the end of its line. Gives all lines of this group."""
    for name, v in values.items():
        if v == v and abs(v) != float("inf"):  # a number that is none has no place on a chart
            lines.setdefault((group, str(name)[:40]), Line()).add(t, v)
    return {name: list(l.points) for (g, name), l in lines.items() if g == group and name and l.points}


def log(**numbers):
    """Any numbers of your own, each with its own small chart: live.log(loss=0.31, entropy=1.2). They go out with the next show()."""
    draw(round(time.time() - began, 1), "", numbers)


def note(text):
    """Marks this moment on the chart: live.note("Now against Champion")."""
    notes.append([round(time.time() - began, 1), str(text)[:60]])
    del notes[:-40]


rank, copies = 0, 1  # in the lab there can be several copies of one training. Here there is only this one


def minutes():
    """Since it began."""
    return (time.time() - began) / 60


def same(weights):
    """In the lab, every copy begins with the weights of the first one."""


def average(weights, numbers=None):
    """In the lab, a training that calls this runs on several cores at once. Every copy plays games of its own, and here they agree
    on the average of what they have learned. numbers: such as the rates. They are averaged too, and given back."""
    return numbers or {}


def mixed(side, wanted):
    """The buttons on the page can change the shares while it trains. Here they stay as they are."""
    return wanted


film = {"frames": [], "who": None, "next": 0, "version": 0}


def sky(flock, game=0, seconds=3, wait=True, prey=None, predator=None):
    """Shows what is going on: call it after every step. It films one game for a moment, and begins again when that was seen.
    prey, predator: who plays in it, if you want the lab to look inside its head as well."""
    if not film["frames"] and wait and time.time() < film["next"]:
        return
    now, who = flock.frame(game), (prey, predator)
    if film["frames"] and (film["who"] != who or len(film["frames"][0]) != len(now)):
        film["frames"] = []  # somebody else plays now, or another number of birds: that is another film
    film["frames"].append(now)
    film["who"] = who
    if len(film["frames"]) * 0.05 < seconds:
        return
    from flock import Flock
    data, film["frames"], film["next"], film["version"] = np.stack(film["frames"]).astype("f4"), [], time.time() + seconds * 0.7, film["version"] + 1
    about = dict(version=film["version"], frames=len(data), birds=flock.birds, prey=prey, predator=predator, rules={k: float(v) for k, v in flock.r.items()}, own=flock.own or type(flock).step is not Flock.step,
                 shapes=[[s[0], *map(float, s[1:])] for s in flock.shapes])
    files["sky"], run["sky"] = (about["version"], data.tobytes()), about
    start()


class Answer(BaseHTTPRequestHandler):
    timeout = 1  # browsers open connections that they never use

    def do_GET(self):
        page, host = self.headers.get("Origin"), self.headers.get("Host", "")
        # Another website may not read this, not even one that pretends to be this computer
        if host not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}") or (page and not PAGES.fullmatch(page)):
            return self.reply(403, b"", "text/plain")
        what = self.path.split("?")[0].strip("/")
        if what == "":
            return self.reply(200, json.dumps(run).encode(), "application/json", page)
        side = what.removesuffix(".onnx")
        if side not in files:
            return self.reply(404, b"", "text/plain", page)
        version, data = files[side]
        self.reply(200, data, "application/octet-stream", page)
        if side != "sky":
            asked[side] = (version, time.time())

    def reply(self, code, data, kind, page=None):
        self.send_response(code)
        if page:
            self.send_header("Access-Control-Allow-Origin", page)
        self.send_header("Vary", "Origin")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


class Server(HTTPServer):
    allow_reuse_address = os.name != "nt"  # on Windows this would let two trainings share one address

    def handle_error(self, *_):
        pass


def start():
    """Another training may still be on show. Then this one takes over as soon as that one ends."""
    global server, told
    if server:
        return
    try:
        server = Server(("127.0.0.1", PORT), Answer)
    except OSError:
        if not told:
            print("Another training is on show in Flock Lab. This one follows when that one ends.", flush=True)
        told = True
        return
    threading.Thread(target=server.serve_forever, daemon=True).start()
    atexit.register(end)
    print("Watch it learn: https://jlamprou.github.io/play/lab/#yours, then press Connect", flush=True)


def end():
    """The program is over. If somebody is watching, they get the last model first."""
    for m in run["models"].values():
        m["left"], m["done"] = None, True
    until = time.time() + 6
    while time.time() < until and any(time.time() - when < 20 and version < files[s][0] for s, (version, when) in asked.items()):
        time.sleep(0.1)
    if asked and time.time() - max(when for _, when in asked.values()) < 60:
        time.sleep(2.5)  # so that the page also hears that it is over


def packed(net, side):
    if isinstance(net, (bytes, bytearray)):
        return bytes(net)
    if isinstance(net, (str, Path)):
        return Path(net).read_bytes()
    from flock import export
    out = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        export(copy.deepcopy(net), out, side)  # a copy, because yours is still learning
    return out.getvalue()


def show(net, side, catches=None, left=None, name=None, every=4):
    """net: None only hands over your numbers and notes. side: "prey" or "predator". catches: a minute, in your practice, or a dict with one number for each opponent. left: seconds until the end, if you know it.
    A new model is only prepared every few seconds, so this can be called in every round. Tells whether it was this time."""
    if net is None:
        run["numbers"], run["notes"], run["seconds"] = draw(0, "", {}), list(notes), round(time.time() - began, 1)
        return start()
    now = time.time()
    m = run["models"].setdefault(side, {"version": 0, "done": False})
    m["name"] = name or Path(sys.argv[0]).resolve().parent.name
    m["seconds"], m["left"] = round(now - began, 1), left
    if isinstance(catches, dict):  # against each opponent. The thick line is their average, as on the leaderboard
        m["each"] = draw(m["seconds"], side, catches)
        catches = sum(catches.values()) / len(catches) if catches else None
    if catches is not None:
        draw(m["seconds"], side, {"": catches})
    m["points"] = list(lines[side, ""].points) if (side, "") in lines else []
    m["numbers"], m["notes"], m["shares"] = draw(0, "", {}), list(notes), shares.get(side)
    if new := side not in files or now - m.get("at", 0) > every or isinstance(net, (str, Path, bytes, bytearray)):
        files[side] = (m["version"] + 1, packed(net, side))
        m["version"], m["at"] = m["version"] + 1, time.time()
    start()
    return new
