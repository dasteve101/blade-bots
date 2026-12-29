"""The round guards on the blades. A loose blade lies across a guarding robot's blade, from any side, and is driven down it
toward the hand. Run: PYTHONPATH=. python tests/check_guards.py"""
import math
import sys

import torch

import combat.sim as S
from combat.kernel import Kernel
from combat.sim import ACT, NB, Sim, qrot

n, bad = 480, []
torch.set_num_threads(2)


def check(name, ok, info=""):
    print("PASS" if ok else "FAIL", name, info)
    bad.extend([] if ok else [name])


def slide(guards, speed):
    """How deep the arm was cut in each fight, and how hard metal met metal."""
    torch.manual_seed(5)
    s = Sim(n, "cpu", compile=False)
    s.practice = s.odd_start = s.small = s.tilted = s.turned = 0.0
    if not guards:
        s.disc[:] = 0
        s.crad[S.GUARDS] = -1.0                             # nothing touches them
    s.go = Kernel(s)
    s.reset(torch.ones(n, dtype=torch.bool), 0.0)
    s.cut[:] = 0
    hand, tip = (k[:, 0, 0] for k in s.blades())
    unit = lambda k: k / k.norm(dim=-1, keepdim=True)
    da, h0, t0 = unit(tip - hand), s.ca[0, 0], s.cb[0, 0]
    e1 = unit(torch.cross(da, torch.tensor([0., 1., 0.]).expand(n, 3), dim=-1))
    e2, turn = torch.cross(da, e1, dim=-1), torch.arange(n) * 2 * math.pi / n                # which side of the blade it lies on
    out = e1 * turn.cos()[:, None] + e2 * turn.sin()[:, None]
    db, d0 = torch.cross(da, out, dim=-1), unit(t0 - h0).expand(n, 3)
    qb = unit(torch.cat((1 + (d0 * db).sum(-1, keepdim=True), torch.cross(d0, db, dim=-1)), -1))
    s.x[:, NB:] += 50
    s.x[:, NB + 3] = hand + 0.3 * da + out * 0.042 - qrot(qb, h0 + 0.5 * (t0 - h0))
    s.q[:, NB + 3], s.v[:, NB + 3], s.w[:, NB:] = qb, -da * speed, 0
    s.cut[:, 1, 3] = 1.0                                    # only blue's forearm is here, cut loose
    s.cool[:] = 0
    # a loose arm's blade cuts nothing in a fight, but here it does, to show where it gets to
    clash = torch.zeros(n)
    gone = s.gone
    s.gone = lambda: gone() * torch.tensor([1., 0.])[None, :, None]
    for i in range(12):
        clash = torch.maximum(clash, s.tick(s.adef.expand(n, 2, ACT))["clash"])
    return s.cut[:, 0, 3], clash


for speed in (4.0, 8.0, 16.0, 24.0):
    (cut, clash), (bare, _) = slide(True, speed), slide(False, speed)
    share, without = (cut > 0).float().mean(), (bare > 0).float().mean()
    check(f"at {speed:.0f} m/s the guard stops a blade sliding down to the hand", share < 0.08 and without > 0.9 and (clash > 1.5).float().mean() > 0.95, f"arm cut in {share:.0%}, {without:.0%} without a guard")
sys.exit(bool(bad))
