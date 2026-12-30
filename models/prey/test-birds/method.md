# Test birds

## Method

This is a test of the submission process, not a serious entry. One plain network with two hidden layers of 64 flies every bird, trained with proximal policy optimization (PPO). Being caught costs 1, and flying near an edge costs a little.

## Training

About half a minute with `python/train.py` on an Intel Arc B580, in a smaller sky with 120 birds, against a falcon that flies at the easiest bird.

## Code

`python/train.py` in this repo: `python train.py --minutes 0.6 --device xpu`.
