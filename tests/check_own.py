"""A robot is solid to itself: its arms, blades and legs stop at its own body. Run: PYTHONPATH=. python tests/check_own.py"""
import torch

import combat.sim as S
from combat.sim import ACT, NB, Sim

n = 64
s = Sim(n, "cpu", compile=False)
s.practice = s.odd_start = 0.0
torch.manual_seed(4)
i, j = s.own_a, s.own_b


def inside():
    """How deep each robot's own shapes are in each other, the most of any two."""
    a, b = (t.view(n, 2, S.NC, 3) for t in s._caps_world(s.x, s.q, *s._caps_local(s.bend)))
    p, r = S.seg_seg(a[:, :, i], b[:, :, i], a[:, :, j], b[:, :, j])
    return (s.crad[i] + s.crad[j] - (p - r).norm(dim=-1)).amax(-1)


s.reset(torch.ones(n, dtype=torch.bool), 0.0)
stand = inside().max()
s.x[:, NB:, 0] += 30
s.arena[:] = 200
deep = []
for k in range(90):
    if k % 15 == 0:
        go = s.action_to_target(torch.rand(n, 2, ACT) * 2 - 1)
    s.tick(go)
    deep.append(inside())
deep = torch.stack(deep)
share = (deep > 0.05).float().mean()
ok = stand < 0 and share < 0.02 and s.cut.max() == 0 and s.x.isfinite().all()
print("PASS" if ok else "FAIL", f"thrashing robots do not go through themselves: over 5 cm in {share:.2%} of the time, deepest {deep.max():.3f} m; "
      f"standing {-stand:.3f} m apart; own cuts {s.cut.max():.2f}")
raise SystemExit(not ok)
