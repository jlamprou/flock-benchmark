# [![Flock](docs/flock.jpg)](https://jlamprou.github.io/play/)

An open benchmark for multi-agent reinforcement learning. 240 birds share one sky with one falcon. Train the birds to escape, or the falcon to hunt, and see how your model does against everybody else's.

**[Try it in your browser: Flock Lab](https://jlamprou.github.io/play/lab/)** · [Leaderboard](https://jlamprou.github.io/play/lab/#leaderboard) · [Play the game](https://jlamprou.github.io/play/) · [Questions and ideas](https://github.com/jlamprou/flock-benchmark/discussions)

It is made by [Ioannis Lamprou](https://jlamprou.github.io/).

![A match seen from above: a red falcon dives at groups of birds, which turn red when they react to it](docs/match.gif)

*Selfish birds against Champion, two of the trained models. A bird is red while it reacts to the falcon and blue while it follows its neighbours.*

## Look inside the models

Flock Lab plays every match in your browser. Pick any animal to see what it will probably do next, and what it would do if it did not see the falcon or its neighbours.

[![Flock Lab: a match on the left, and what one bird is about to do on the right](docs/lab.png)](https://jlamprou.github.io/play/lab/)

Put two models side by side to see how each one takes the same attack, and what it learned.

[![Two models side by side: their scores, and how twelve birds of each react to the same three attacks](docs/models.png)](https://jlamprou.github.io/play/lab/#models)

## Train a model

**In your browser:** [Flock Lab](https://jlamprou.github.io/play/lab/#train) trains a small network on your own computer in a few minutes. Nothing to install. You choose the rewards, the worlds, and any mix of opponents. Your birds and your falcon can also learn against each other. While it learns, you watch it hunt and look inside its head. Whatever you train stays in your browser, and can go on learning another day.

[![A falcon learns in the browser: a match on the left, and on the right its progress and where it would stand on the leaderboard](docs/train.gif)](https://jlamprou.github.io/play/lab/#train)

*A falcon in its first three minutes, filmed at five moments. It begins by catching almost nothing, and ends with about 59 birds a minute: second place.*

**Your own code, still in your browser:** the buttons write a `train.py`, and that is what runs. Turn to [Code](https://jlamprou.github.io/play/lab/#yours) to see it. Change the recipe, the network or the whole method, press Run, and watch it fly while it learns. It runs on up to six cores of your processor or on your graphics card, with a small version of PyTorch that has its names, for as long as you like. At the end you download the finished folder.

[![The editor in Flock Lab: the recipe of a falcon in Python, and next to it live charts of its training](docs/code.png)](https://jlamprou.github.io/play/lab/#yours)

**On your own computer:** any method, any network, any framework that can write ONNX. The template needs only PyTorch:

```
git clone https://github.com/jlamprou/flock-benchmark
cd flock-benchmark
cp -r template/predator models/predator/my-falcon      # or template/prey models/prey/my-birds
python models/predator/my-falcon/train.py --minutes 10
node flock.mjs play solitary models/predator/my-falcon/model.onnx
```

- `model.py` is the network. Change it as you like.
- `train.py` is the method. It comes with a plain PPO that learns in minutes on a normal computer. Replace it with anything. `--minutes inf` goes on until you stop it, and `--resume` goes on from the last time.
- `python/flock.py` is the sky in PyTorch. It plays many games at once, on a processor or a graphics card.
- `flock.export(net, "model.onnx", "predator")` writes the file. If that fails on your version of PyTorch, install the `onnx` package.
- **No learning at all?** `template/predator-heuristic` and `template/prey-heuristic` are for rules that you write yourself. `model.py` is the rule, and `train.py` plays it and writes `model.onnx`.

### The recipe

`recipe()` at the top of `train.py` is asked before every round what to practise next. It is plain Python, so it can do anything: begin with easy opponents, follow the results, change the rewards halfway, raise a rival.

```python
def recipe(t, minute, rates):            # t goes from 0 to 1. rates: birds caught a minute against each opponent
    return dict(
        against={"Boids": 1, "solitary": 2, "rival": 1},   # shares of the games
        world="Fog" if t < 0.3 else "Official",
        reward=dict(catch=1, near=0.1 * (1 - t)),
        learning_rate=1e-3 * (1 - 0.8 * t),
    )
```

- An opponent is anybody on the leaderboard, a built-in rule, an `.onnx` file, or a function of your own. `official("prey")` are the ones that the leaderboard uses now. `"earlier/*.onnx"` is all models in a folder, another one in every round. `"rival"` is a network for the other side that learns at the same time, and `"rival, earlier"` is how it was before. `rival=dict(against=..., reward=...)` is what the rival itself practises.
- `template/recipes` has some to begin with: easy first and then harder, more games against the hardest, an arms race, changing worlds, help that fades.
- `python/practice.py` has the parts, if you write a method of your own: `Opponents` shares the games between several opponents, and `adapt` gives more games to whoever is hardest.

### A world of your own

Put a `world.py` next to `train.py`, and it practises there. It can change the numbers of the world, or replace any part of [`python/physics.py`](python/physics.py): how birds and falcons move, what happens at the edges, what counts as a catch. `template/worlds` has some to begin with: the official physics line by line, wind, trees, day and night, a sky without edges, a sky that shrinks, birds that get tired. `python world.py` shows it without training anybody. The leaderboard always plays in the official world.

### Watch it learn

Open [Train your own](https://jlamprou.github.io/play/lab/#yours) and press Connect. Nothing leaves your computer.

```python
import live
live.show(net, "predator", {"Boids": 120, "solitary": 38})   # the model, and a line for each opponent
live.log(loss=0.31, entropy=1.2)                             # any numbers, each with its own small chart
live.note("Now against Champion")                            # marks this moment on the chart
live.sky(sky)                                                # after every step: films the practice, in whatever world
live.average(net.parameters())                               # after every round: lets the lab use several cores at once
```

## Send in a model

Open a pull request that adds one folder, `models/prey/my-birds/` or `models/predator/my-falcon/`:

| File | What it is |
|---|---|
| `model.onnx` | your trained checkpoint. This is what the judge scores |
| `model.py` | your network |
| `train.py` | your method. `python train.py` makes `model.onnx` from nothing. For a heuristic it only writes the file |
| `method.md` | how it learns, how it was trained, and how to repeat it |
| `card.json` | what the leaderboard shows |

```json
{ "name": "My birds", "author": "Your name", "github": "you", "kind": "learned", "method": "PPO, attention network", "about": "One sentence", "link": "https://your.paper" }
```

`kind` is `learned` or `heuristic`, and `github` is the account that sends it in. `about` and `link` are optional. More files are fine: up to 20 text files (`.md .py .json .txt .toml .yml`), 300 kB together, no folders inside.

**Is your code larger, or not in Python?** Leave out `model.py` and `train.py`, and link to a public repository in `card.json`, at one commit, so that it cannot change afterwards: `"code": "https://github.com/you/project/tree/<commit>"`.

**There is no place on the leaderboard without the method and the code.** Nobody has to get exactly your numbers, but everybody should be able to see how you got them, and try it. The judge itself never runs your code, only the network in `model.onnx`.

Check your folder with `node flock.mjs check`. That needs Node 20 or newer, and nothing else. The same check runs on the pull request and shows a preview of the score. It uses other starting positions than the judge, as do Flock Lab and `node flock.mjs play`, so the real score will be a little different. A person reads the method and the code before it is merged; then the judge scores the model and the leaderboard updates.

## The rules

1. **Learned or heuristic.** Both are welcome, and the leaderboard marks which is which. If the behaviour was written by hand, or the network only imitates something that was, it is a heuristic. If it started like that and then got better by its own training, it is learned: say so in `method.md`.
2. **Building on others is fine.** You may start from somebody else's model if you say whose it is and what you changed. A model that decides exactly like another one has no place.
3. **Three models for each person and side**, and one new version of each a week.
4. **Places are shared** when two scores are closer than the error of both together.
5. **Others must be able to repeat it.** Anybody can [report a result](https://github.com/jlamprou/flock-benchmark/discussions) that they cannot repeat. You have 14 days to answer; after that it is marked or taken down.
6. **Your entry is yours.** Only you can change or withdraw it, with a pull request.
7. **Play to win.** You know your opponents and may train against them. A model that loses on purpose to help another one is taken down.
8. **I take part too.** I run this leaderboard, so my own models are marked. The rules that come with the benchmark are shown for comparison and have no place.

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

- Everybody on one side meets the same opponents:

  | | Birds meet | Falcons meet |
  |---|---|---|
  | Built in, always the same | Chaser, Ambusher | Runaway, Boids |
  | The best learned model on the leaderboard | whoever leads the falcons | whoever leads the birds |
  | The best heuristic that somebody sent in | whoever leads, once there is one | whoever leads, once there is one |

- Why these: the leaders keep the benchmark hard, as it gets better with every good model. The two built-in rules make sure that nobody climbs by only beating today's leaders.
- The score is the average over 8 matches with each opponent, in the Official world. ± is the standard error over the 8 starts.
- **When a leader changes, the scores of the other side change with it.** Everybody has already met everybody, from the same starts, so the new scores are exact and comparable.
- **The fixed score** only counts the two built-in rules, so it never changes. Use that one in a paper, with the version of the benchmark.
- Two more worlds show how a model copes with something new, against the two built-in rules. They do not count towards the score: **Fog** (birds see half as far) and **No shelter** (a group gives no protection).

### Reading the leaderboard

[![The leaderboard of the birds: a chart of score against network size, and a table with the score in every world](docs/leaderboard.png)](https://jlamprou.github.io/play/lab/#leaderboard)

*The leaderboard on 31 December 2026. [See it live](https://jlamprou.github.io/play/lab/#leaderboard).*

- The chart shows how good a model is for the size of its network, or for the day it came in. The line is the best so far.
- Search for a model, a person or a method, or keep only learned models, heuristics, small networks, or the best one of each person.
- Open a model to see how it does against each opponent, how it flies, and its method and code. From there you can watch it, or compare it with the best.
- "Each opponent" shows who does well against whom. Pick a number to watch that match.
- The address keeps what you are looking at, so you can share it, and "Download" saves the list as a CSV file. Everything is also in [`results/`](results): the scores in `leaderboard.json`, every single match in `matches.json`.

Limits: 4 MB, 1 million weights, 60 ms for one decision of all birds. Models are data: the judge has its own small ONNX reader and never runs submitted code. The reader limits how much memory and work a file can ask for.

## Related work

That animals which only learn to escape can end up in flocks is known. What this benchmark adds is a common yardstick: one fixed world, the same opponents for everyone, secret starting positions, and a leaderboard that anybody can join.

- Hamilton, [Geometry for the selfish herd](https://doi.org/10.1016/0022-5193%2871%2990189-5) (1971): why animals that only care about themselves gather.
- Reynolds, [Flocks, herds and schools](https://doi.org/10.1145/37401.37406) (1987): the three rules of Boids. The Boids on the leaderboard follow them, and flee.
- Hahn et al., [Emergent escape-based flocking behavior using multi-agent reinforcement learning](https://doi.org/10.1162/isal_a_00226) (2019): SELFish, agents that only learn to survive and end up flocking. The Selfish birds here are not theirs.
- Ivanov and Palamas, [Collective adaptation in multi-agent systems](https://arxiv.org/abs/2209.06338) (2022): how a predator that gets confused shapes swarms.
- Li, Li and Zhao, [Predator-prey survival pressure is sufficient to evolve swarming behaviors](https://doi.org/10.1088/1367-2630/acf33a) (2023): both sides learn, and are only rewarded for catching and for not being caught.
- Monter et al., [Dynamics and risk sharing in groups of selfish individuals](https://doi.org/10.1016/j.jtbi.2023.111433) (2023): the selfish herd, learned.
- Kölle et al., [Aquarium](https://arxiv.org/abs/2401.07056) (2024): an open environment for predators and prey that works with PettingZoo.

Is something missing? [Tell us](https://github.com/jlamprou/flock-benchmark/discussions).

## For developers

`baselines/` has the code that trained the first models.

`engine/` is the sky, the ONNX reader and the simple rules. The same files run in the browser and in the judge. After a change, build the judge with `npx esbuild judge/flock.ts --bundle --platform=node --format=esm --target=es2022 --outfile=flock.mjs`, and check that Python still agrees: `node flock.mjs trace > trace.json && python python/test_flock.py trace.json && python python/test_opponents.py trace.json`.

## License

MIT, see `LICENSE`. By sending in a model you agree that it is shared under the same license.
