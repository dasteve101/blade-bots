"""Blades and the floor: they stay above it, and it pushes the robot back. Run: PYTHONPATH=. python tests/check_blades.py"""
import sys

import torch

import combat.sim as S
from combat.sim import ACT, GRAV, HINGES, MASS, NB, Sim, _TIPS, qconj, qrot

torch.manual_seed(0)
torch.set_num_threads(4)
bad = []


def check(name, ok, info=""):
    print("PASS" if ok else "FAIL", name, info)
    if not ok:
        bad.append(name)


n = 64
s = Sim(n, "cpu", compile=False)
m = torch.tensor(MASS).view(1, 1, NB, 1)
whole = lambda: (s.robots()[2] * m).sum(2) / m.sum()
everyone = torch.ones(n, dtype=torch.bool)
s.practice = s.odd_start = 0.0


def drop(steel, fall=2.0, along=0.0):
    """Robots with their legs tucked up come down on their blades. How their middle moves until anything else is near the floor."""
    s.reset(everyone, 0.0)
    s.cut[:] = 0
    s.steel[:] = False
    if steel:
        s.steel.view(1, 2, s.ng, 1)[:, :, _TIPS] = True
    pose = s.jdef.clone()
    pose[[2, 4]] = 0.0                                      # elbows straight
    pose[[1, 3]] = torch.tensor([0., .5, 0.])               # blades straight down
    pose[[5, 7]] = torch.tensor([0., -1.7, 0.])
    pose[[6, 8]] = torch.tensor([0., 2.1, 0.])
    x, q = s.fk(pose.unsqueeze(0), torch.zeros(1, 3), torch.tensor([[1., 0, 0, 0]]))
    s.x[:], s.q[:] = x.repeat(1, 2, 1), q.repeat(1, 2, 1)
    s.x[:, NB:, 0] += 4
    hand, tip = s.blades()
    s.x[..., 2] += 0.03 - tip[..., 2].min()
    s.v[:], s.w[:] = 0, 0
    s.v[..., 2], s.v[..., 0] = -fall, along
    t = pose.flatten()[s.act_idx]
    t = torch.cat((t, t.new_zeros(ACT - HINGES))).expand(n, 2, ACT)
    s.target[:] = t
    v0, low = whole(), 9.0
    for i in range(6):
        s.tick(t)
        low = min(low, s.blades()[1][..., 2].min().item())
    return (whole() - v0).mean((0, 1)), low, s.on_floor().max().item()


free, _, _ = drop(False)
held, low, other = drop(True)
check("landing on the blades pushes the robot up", other == 0 and held[2] > free[2] + 0.5, f"its fall changed by {held[2]:+.2f} m/s in 0.1 s, {free[2]:+.2f} without a floor for them")
check("the points stay on top of the floor", low > 0.0, f"lowest {1000 * (low - .02):+.0f} mm")
for S.BLADE_GRIP in (0.4, 0.05):
    push = drop(True, along=3.0)[0] - drop(False, along=3.0)[0]
    check(f"with a grip of {S.BLADE_GRIP} the floor holds blades sideways by no more than that", push[2] > 0.3 and push[:2].norm() < S.BLADE_GRIP * push[2] + 0.01, f"{push[:2].norm():.2f} m/s sideways, {push[2]:.2f} up")
S.BLADE_GRIP = 0.4

# a point that starts under the floor comes up without flinging its robot
s.steel.view(1, 2, s.ng, 1)[:, :, _TIPS] = True
s.reset(everyone, 0.0)
s.tilted, s.turned = 1.0, 1.0
s.steep[: n // 2] = True
s.reset(everyone)
deep = 0.02 - s.blades()[1][..., 2]
fast, inside = 0.0, torch.ones(n, dtype=torch.bool)      # away from the rim, where robots drop off
for i in range(60):
    s.tick(s.adef.expand(n, 2, ACT))
    inside &= s.x[..., :2].norm(dim=-1).amax(1) < s.arena - 1
    fast = max(fast, whole()[inside][..., 2].max().item())
check("leaning starts are not flung up", fast < 1.5, f"deepest start {deep.max():.2f} m, up at {fast:.2f} m/s at most, deepest after 1 s {(0.02 - s.blades()[1][..., 2])[inside].max():.3f} m")

s.steep[:] = False

# thrashing anywhere, on the floor or not: blades stay out of it, nothing explodes
s.tilted, s.turned = 0.0, 0.0
s.odd_start = 0.5
s.reset(everyone)
z, top = [], 0.0
for i in range(240):
    if i % 15 == 0:
        a = 2 * torch.rand(n, 2, ACT) - 1
    s.tick(s.action_to_target(a))
    if i > 60:
        hand, tip = s.blades()
        on = tip[..., :2].norm(dim=-1) < s.arena.view(-1, 1, 1) - 1
        z.append((0.02 - tip[..., 2])[on])
        far = s.x[..., :2].norm(dim=-1).amax(1) < s.arena - 1
        top = max(top, whole()[far][..., 2].max().item())
z = torch.cat(z)
check("thrashing blades stay out of the floor", (z > 0.02).float().mean() < 0.01 and top < 6 and s.x.isfinite().all(), f"over 2 cm under {(z > 0.02).float().mean():.2%} of the time, deepest {z.max():.3f} m, robots up at {top:.1f} m/s at most")
# Nothing may gain energy by itself. Limp robots fall over, on the disc or over its rim; moving, turning and height together only go down.
mass, inertia = m[0, 0, :, 0], s.I[:, :NB]


def energy():
    """Of the red robots, as the height in m that it could lift them by."""
    X, Q, V, W = (t[:, 0] for t in s.robots())
    turning = 0.5 * (inertia * qrot(qconj(Q), W).square()).sum((-1, -2))
    return ((0.5 * mass * V.square().sum(-1) + mass * GRAV * X[..., 2]).sum(-1) + turning) / (mass.sum() * GRAV)


s.odd_start, s.tilted, s.turned = 0.0, 1.0, 1.0
for where in ("on the disc", "over the rim"):
    s.reset(everyone)
    s.beaten[:], s.sealed[:] = True, True
    to = s.arena[:, None] - 0.25 * torch.rand(n, 1) if where == "over the rim" else torch.zeros(n, 1)
    s.x[:, :NB, 0] += to - s.x[:, :1, 0]
    s.x[:, :NB, 1] -= s.x[:, :1, 1].clone()
    s.x[:, NB:, 0] += 30
    least, gain = energy(), torch.zeros(n)
    for i in range(130):
        s.tick(s.adef.expand(n, 2, ACT))
        e = energy()
        least = torch.minimum(least, e)
        gain = torch.maximum(gain, e - least)
    check(f"no energy from nothing {where}", gain.max() < 0.4 and gain.median() < 0.02, f"as height: {gain.median():.3f} m in the middle, {gain.max():.2f} m at most")
print("all blade checks passed" if not bad else "FAILED: " + "; ".join(bad))
sys.exit(bool(bad))
