"""The physics as one program (tick.cpp) against sim.py's own loop, from the same states. Run: PYTHONPATH=. python tests/check_kernel.py [cuda]"""
import sys

import torch

from combat.kernel import INPUTS, OUTPUTS, Kernel
from combat.sim import ACT, NB, PRACTICE, Sim

dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
torch.manual_seed(0)
torch.set_num_threads(3)
n = 192
s = Sim(n, dev, compile=False)
k = Kernel(s)
s.tilted = s.turned = s.small = 0.5
s.reset(torch.ones(n, dtype=torch.bool, device=dev))
s.locked[::7, 0] = True
near = s.x[:, :1, :2] + 0.7 * torch.nn.functional.normalize(s.x[:, NB:NB + 1, :2] - s.x[:, :1, :2], dim=-1)      # so that they hit each other
s.x[:, NB:, :2] += near - s.x[:, NB:NB + 1, :2]
s.cut[::5, 0, 3], s.cut[1::5, 1, 7], s.cut[2::9, 0, 6] = 1, 1, 1                   # some without a forearm, a shin or a leg
s.beaten[3::11, 1] = True
worst, typical, seen = dict.fromkeys(OUTPUTS, 0.0), {k_: [] for k_ in OUTPUTS}, dict(hits=0, stabs=0, clashes=0, kicks=0, feet=0)
for i in range(60):
    if i % 6 == 0:
        go = s.action_to_target(torch.rand(n, 2, ACT, device=dev) * 2 - 1)
    if i % 20 == 19:                                    # some at the rim
        s.x[::8, :, 0] += (s.arena[::8] - s.x[::8, 0, 0])[:, None]
    fixed, (x, q, v, w, bend), hits, rest = s._start(go)
    given = (x, q, v, w, s.arena, *fixed, *hits, s.side, *rest[:2], bend, *rest[2:])
    new = dict(zip(OUTPUTS, k(*given)))
    old = dict(zip(OUTPUTS, s.loop(*given)))
    for name in OUTPUTS:
        e = (new[name].float() - old[name].float()).abs().flatten(1).amax(1)
        typical[name].append(e)
        worst[name] = max(worst[name], e.max().item())
    seen["hits"] += int((old["best"] > 0).sum()); seen["stabs"] += int((old["bests"] > 0).sum()); seen["clashes"] += int((old["clash"] > 0).sum())
    seen["kicks"] += int((old["kick"] > 0).sum()); seen["feet"] += int((old["foot"] > 0).sum())
    s.tick(go)
bad = []
for name in OUTPUTS:
    e = torch.cat(typical[name])
    share = (e > {"v": .05, "w": .2, "best": .05, "bestp": .01, "clash": .02, "clashp": .01, "kick": .02}.get(name, .001)).float().mean().item()
    ok = share < 0.005 and e.isfinite().all()               # a hit right at its limit may fall either way
    bad += [] if ok else [name]
    print("PASS" if ok else "FAIL", f"{name:7s} median {e.median():.1e}  99% {e.kthvalue(int(.99 * len(e))).values:.1e}  worst {worst[name]:.1e}  off in {share:.2%}")
print(f"{n * 60} fight-ticks, with", ", ".join(f"{v} {k_}" for k_, v in seen.items()))
raise SystemExit(bool(bad))
