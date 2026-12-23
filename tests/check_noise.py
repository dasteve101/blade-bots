"""The random part of training moves: plain normal draws at every step, and lasting as long as asked. Runs on the CPU."""
import math
import sys
import torch
from combat.policy import Nudges
from combat.sim import CHUNK, TICK

torch.manual_seed(0)
memory, b = 0.3, 4000
smooth = (torch.arange(b) % 2 == 0).expand(2, b)[..., None]
n = Nudges(smooth, memory, TICK, CHUNK)
x = torch.stack([n.draw() for _ in range(40)], 2)                      # (p, b, decisions, halves * joints)
x = x.view(2, b, 40 * CHUNK, -1)                                       # one entry a tick
bad = 0


def check(name, ok, what):
    global bad
    bad += not ok
    print("PASS" if ok else "FAIL", name, what)


for name, y, keep in (("drifting", x[:, ::2], math.exp(-TICK / memory)), ("jitter", x[:, 1::2], 0.0)):
    m, s = y.mean((0, 1, 3)), y.std((0, 1, 3))
    check(f"{name}: a normal draw at every step", m.abs().max() < .02 and (s - 1).abs().max() < .02, f"mean within {m.abs().max():.3f}, spread {s.min():.3f} to {s.max():.3f}")
    for lag in (1, 6, 18):
        c = (y[:, :, lag:] * y[:, :, :-lag]).mean().item()
        check(f"{name}: likeness after {lag * TICK:.2f} s", abs(c - keep ** lag) < .02, f"{c:.3f}, should be {keep ** lag:.3f}")
sys.exit(bad > 0)
