# Flock

[![A flock of pale birds turns away from a red falcon in front of a low sun](docs/game.jpg)](https://jlamprou.github.io/play/)

An open benchmark for multi-agent reinforcement learning. 240 birds share one sky with one falcon. Train the birds to escape, or the falcon to hunt, and see how your model does against everybody else's.

**[Try it in your browser: Flock Lab](https://jlamprou.github.io/play/lab/)** · [Leaderboard](https://jlamprou.github.io/play/lab/#leaderboard) · [Play the game](https://jlamprou.github.io/play/)

It is made by [Ioannis Lamprou](https://jlamprou.github.io/).

![A match seen from above: a red falcon dives at groups of birds, which turn red when they react to it](docs/match.gif)

*Selfish birds against Champion, two of the trained models. A bird is red while it reacts to the falcon and blue while it follows its neighbours.*

## Look inside the models

Flock Lab plays every match in your browser. Pick any animal to see what it will probably do next, and what it would do if it did not see the falcon or its neighbours.

[![Flock Lab: a match on the left, and what one bird is about to do on the right](docs/lab.png)](https://jlamprou.github.io/play/lab/)

Put two models side by side to see how each one takes the same attack, and what it learned.

[![Two models side by side: their scores, and how twelve birds of each react to the same three attacks](docs/models.png)](https://jlamprou.github.io/play/lab/#models)

## Send in a model

1. Train it with any method you like. `python/flock.py` is the sky in PyTorch and runs many games at once; `python/train.py` is a small example. Both need only PyTorch.
2. Export it as ONNX: `flock.export(net, "my-birds.onnx", "prey")`. If that fails on your version of PyTorch, install the `onnx` package.
3. Try it: drop the file into [Flock Lab](https://jlamprou.github.io/play/lab/), or run `node flock.mjs check my-birds.onnx prey` and `node flock.mjs play my-birds.onnx champion`. That needs Node 20 or newer, and nothing else.
4. Open a pull request that adds one folder, `models/prey/my-birds/` or `models/predator/my-falcon/`, with three files:

| File | What it is |
|---|---|
| `model.onnx` | your trained checkpoint |
| `method.md` | your method: how it learns, how it was trained, and where the code is. Copy `models/TEMPLATE.md` |
| `card.json` | what the leaderboard shows |

```json
{ "name": "My birds", "author": "Your name", "github": "you", "method": "PPO, attention network", "about": "One sentence", "link": "https://your.paper" }
```

`github`, `about` and `link` are optional. **There is no place on the leaderboard without the method.** You can put your training code in the same folder, or link to it: up to 20 text files (`.md .py .json .txt .toml .yml`), 300 kB together, no other folders inside.

A check runs on the pull request and shows a preview of the score. It uses other starting positions than the judge, as do Flock Lab and `node flock.mjs play`, so the real score will be a little different. A person reads the method and looks at the changed files before it is merged; then the judge scores the model and the leaderboard updates.

## What a model sees and does

Everybody decides 20 times a second. A model gets one row for each animal and has no memory between decisions. Every bird decides alone: in every scored match the judge asks random birds again without the rest of the flock, and refuses a model that then answers differently.

**Birds** take `[rows, 34]` and give `[rows, 2]`: turn (left is positive) and speed up, both from -1 to 1. A bird sees the world turned so that it always flies towards +x.

| Numbers | Meaning |
|---|---|
| 0 | its own speed |
| 1–2 | push away from the edges |
| 3–9 | the falcon: direction, how close, how very close, its relative speed, whether it dives. All 0 when out of sight |
| 10–33 | the 6 nearest birds, 4 numbers each: relative place and relative speed. 0 when there is none in sight |

**Falcons** take `[1, 328]` and give `[1, 3]`: where to fly, x and y from -1 to 1, and how likely it dives, before the sigmoid.

| Numbers | Meaning |
|---|---|
| 0–7 | its speed, how close the four edges are, how much of a dive is left, how long until the next one |
| 8–39 | how many birds there are in 16 directions, near and far |
| 40–327 | the 24 easiest birds, 12 numbers each: place (4), very close, speed, relative speed, close neighbours, wait until the next dive, 1 if there is a bird |

A bird with close neighbours is harder to catch, but one dive can catch several. Caught birds are replaced at the edge that is further from the falcon.

## The official world

Every score comes from the same world. It is the default in Flock Lab, in the judge and in `python/flock.py` (`Flock()` without settings), so a model is trained for the leaderboard unless you change something.

| Setting | Official |
|---|---|
| Birds | 240 |
| Sky | 4.8 by 3 |
| How far birds see other birds, and the falcon | 0.5 and 1 |
| Bird speed, and turning | 0.28 to 0.78, up to 7 radians a second |
| Falcon speed, and in a dive | 1.12 and 1.9 |
| Wait between dives | 1.8 seconds |
| Reach of its claws | 0.065, smaller for a bird with close neighbours: divided by 1 + 0.35 for each |

You may train in any world you like; only this one counts. If it ever changes, the version goes up and every model is scored again.

## The score

Catches a minute, in 60-second matches from the same starting positions for everyone. The judge keeps those positions secret, so that nobody can train for exactly these matches. Birds want few, falcons want many.

- Every model plays the same fixed opponents: birds meet Chaser, Ambusher and Champion, falcons meet Straight, Boids, Trained and Solitary. So a new model never changes an old score.
- The score is the average over 8 matches with each of them, in the Official world. ± is the standard error over the 8 starts.
- Two more worlds show how a model copes with something new. They do not count towards the score: **Fog** (birds see half as far) and **No shelter** (a group gives no protection).

[![The leaderboard of the birds](docs/leaderboard.png)](https://jlamprou.github.io/play/lab/#leaderboard)

*The leaderboard on 30 December 2026. [See it live](https://jlamprou.github.io/play/lab/#leaderboard).*

Limits: 4 MB, 1 million weights, 60 ms for one decision of all birds. Models are data: the judge has its own small ONNX reader and never runs submitted code. The reader limits how much memory and work a file can ask for.

## For developers

`baselines/` has the code that trained the first models.

`engine/` is the sky, the ONNX reader and the simple rules. The same files run in the browser and in the judge. After a change, build the judge with `npx esbuild judge/flock.ts --bundle --platform=node --format=esm --target=es2022 --outfile=flock.mjs`, and check that Python still agrees: `node flock.mjs trace > trace.json && python python/test_flock.py trace.json`.

## License

MIT, see `LICENSE`. By sending in a model you agree that it is shared under the same license.
