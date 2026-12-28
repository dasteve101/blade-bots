"""Physics sanity checks. Run: ./run.sh check   (add 'cpu' to avoid the GPU)"""
import sys
import math
import torch
from combat import env as E
from combat import sim as S
from combat.sim import Sim, crossing, qrot, ACT, ARENA_R, GRAV, H, MASS, NB, TICK

dev = "cpu" if "cpu" in sys.argv else "cuda:0"
torch.manual_seed(0)
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info, flush=True)
    if not ok:
        fails.append(name)


s = Sim(64, dev, compile=False)
all_ = torch.ones(64, dtype=torch.bool, device=dev)

# 1. holding the guard stance: solver stays finite, joints stay together
s.reset(all_, noise=0.0)
z0 = s.x[:, 0, 2].clone()
up = []
for i in range(60):
    s.tick(s.adef.expand(64, 2, ACT))
    up.append(s.x[:, 0, 2].mean().item())
check("stance holds for 0.5 s", abs(up[29] - z0.mean().item()) < 0.06, f"pelvis {z0.mean():.3f} -> {up[29]:.3f} -> {up[-1]:.3f}")
check("joints closed at rest", s.joint_error().max() < 0.01, f"max gap {s.joint_error().max():.4f} m")

# 2. free fall outside the arena
s.reset(all_, noise=0.0)
s.x[..., 0] += 30
z0 = s.x[:, 0, 2].clone()
for i in range(30):
    s.tick(s.adef.expand(64, 2, ACT))
drop = (z0 - s.x[:, 0, 2]).mean().item()
check("robots fall into the void", abs(drop - 0.5 * GRAV * 0.25) < 0.08, f"fell {drop:.3f} m in 0.5 s, expected {0.5*GRAV*.25:.3f}")

# 3. momentum: internal joint torques must not push the robot around in mid-air
s.reset(all_, noise=0.0)
s.x[..., 0] += 30
m = torch.tensor(MASS, device=dev).view(1, 1, NB, 1)
com = lambda: (s.robots()[0] * m).sum(2) / m.sum()
c0 = com()
for i in range(30):
    if i % 6 == 0:
        t = s.action_to_target(torch.rand(64, 2, ACT, device=dev) * 2 - 1)
    s.tick(t)
drift = (com() - c0)[..., :2].norm(dim=-1).max().item()
check("no self-propulsion in free fall", drift < 0.03, f"max horizontal COM drift {drift:.4f} m")

# 4. random flailing in contact: nothing explodes
s.reset(all_, noise=1.0)
worst = 0.
hits = 0.
far, lowest = torch.zeros(64, 2, device=dev), torch.full((64, 2), 9., device=dev)
for i in range(150):
    if i % 4 == 0:
        t = s.action_to_target(torch.randn(64, 2, ACT, device=dev))
    ev = s.tick(t)
    hits += ev["dmg"].sum().item()
    whole = s.joint_error()[s.cut[..., 1:] < 1]              # joints nobody has cut
    worst = max(worst, whole.quantile(0.999).item())
    X = s.robots()[0]
    far = torch.maximum(far, torch.cat((X, s.blades()[1]), 2)[..., :2].norm(dim=-1).amax(-1))      # how near the edge any part has been
    lowest = torch.minimum(lowest, X[..., 2].amin(-1))
fin = all(torch.isfinite(a).all().item() for a in (s.x, s.q, s.v, s.w))
check("finite under random actions", fin)
check("joints closed under random actions", worst < 0.05, f"p99.9 gap {worst:.4f} m")
# Within RIM of the edge a limb pushed under the floor is let go, and now and then (2% of robots flailing there) one is.
inside = far < ARENA_R - S.RIM
check("nobody sinks through the floor away from its edge", lowest[inside].min() > -0.05 and inside.float().mean() > 0.5,
      f"lowest body centre {lowest[inside].min():.3f} m, {inside.float().mean():.0%} of robots stayed clear of the edge")

# 5. overlapping robots are pushed apart and blades score
s.reset(all_, noise=0.0)
s.x[:, NB:] = s.x[:, NB:] * 1.0
mid = (s.x[:, 0] - s.x[:, NB]) * torch.tensor([1., 1., 0.], device=dev)
s.x[:, NB:] += (mid * (1 - 0.7 / mid.norm(dim=-1, keepdim=True)))[:, None]
hp = 0.
s.cut[:] = 0
for i in range(90):
    a = torch.zeros(64, 2, ACT, device=dev)
    a[..., 3:11] = 1.0 if (i // 10) % 2 else -1.0
    hp += s.tick(s.action_to_target(a))["dmg"].sum().item()
check("swinging blades at close range deal damage", hp > 0, f"{hp/64:.2f} parts' worth per env")

# 6. cutting: the limb leaves, the rest stays joined, and loose blades stay on the floor
s.reset(all_, noise=0.0)
s.cut[:, :, 2] = 1.0                                   # left arm off at the shoulder
s.cut[:, 0, 7] = 1.0                                   # red also loses a shin
for i in range(90):
    s.tick(s.adef.expand(64, 2, ACT))
gap = s.joint_error()
_, tip = s.blades()
check("a severed arm comes away", gap[:, :, 1].min() > 0.3, f"shoulder gap {gap[:, :, 1].min():.2f} m")
keep = [0, 2, 3, 4, 5, 7, 8]
check("everything else stays joined", gap[:, :, keep].max() < 0.02, f"max gap {gap[:, :, keep].max():.4f} m")
check("the loose blade lies on the floor", tip[:, :, 0, 2].abs().max() < 0.15, f"tip height {tip[:, :, 0, 2].min():.3f}..{tip[:, :, 0, 2].max():.3f} m")
g = s.gone()
check("losing the upper arm takes the forearm", bool((g[:, :, 2:4] == 1).all() and (g[:, :, 4:6] == 0).all()))

# 7. awkward starting poses are valid: joined, above the floor, and they settle
s.x, s.q = s.odd_x[:128].reshape(64, 2 * NB, 3).clone(), s.odd_q[:128].reshape(64, 2 * NB, 4).clone()
s.v, s.w, s.cut, s.target = s.v * 0, s.w * 0, s.cut * 0, s.odd_t[:128].reshape(64, 2, ACT).clone()
s.x[:, NB:, 0] += 4
e0 = s.joint_error().max().item()
under = s.blades()[1][..., 2].min().item()
for i in range(90):
    s.tick(s.target)
check("no awkward start has a blade under the floor", under > -0.02, f"lowest point {under:.3f} m")
check("awkward starts are joined and settle", e0 < 0.001 and s.x[..., 2].min() > -0.05 and s.v.norm(dim=-1).median() < 0.3,
      f"gap {e0:.4f} m, lowest {s.x[..., 2].min():.3f} m, median speed {s.v.norm(dim=-1).median():.2f} m/s")

# 8. kicks: a leg swung into the other robot counts and shoves it back
def swing(kick):
    s.reset(all_, noise=0.0)
    s.cut[..., 2:6] = 1                                     # no arms, so that only the leg can touch
    way = (s.x[:, NB] - s.x[:, 0]) * torch.tensor([1., 1., 0.], device=dev)
    u = way / way.norm(dim=-1, keepdim=True)
    s.x[:, NB:] -= (way - 0.7 * u)[:, None]
    aside = torch.stack((-u[:, 1], u[:, 0], 0 * u[:, 0]), -1)
    for r in (0, NB):
        s.x[:, r + 2:r + 6] += 5 * aside[:, None]
    p0, n = s.x[:, NB].clone(), 0
    for i in range(90):
        a = torch.zeros(64, 2, ACT, device=dev)
        if kick:                                           # left hip and knee: wind up, then swing
            a[:, 0, 12], a[:, 0, 14] = (0.5 if i < 10 else -1), (0.5 if i < 16 else -1)
        hit = (s.tick(s.action_to_target(a))["kick"] > 0).float()
        n = n + hit * (i < 50)                              # the shove takes longer to play out
    return ((s.x[:, NB] - p0) * u).sum(-1).mean().item(), n[:, 0].mean().item(), n[:, 1].mean().item()
s.locked[:] = True                                          # the swing is timed for rigid feet
(push, n, other), (still, none, _) = swing(True), swing(False)
s.locked[:] = False
check("a kick counts, once, for the kicker, and shoves", 0.9 <= n <= 1.1 and other == 0 and none == 0 and push > still + 0.05,
      f"{n:.2f} kicks, opponent moved {push:.2f} m against {still:.2f} m without")

# a robot on the floor is counted out only while it lies still
t = Sim(64, dev, compile=False)
t.reset(all_, noise=0.0)
t.x[:, NB:, :2] += (t.x[:, NB:NB + 1] - t.x[:, :1])[..., :2]       # out of each other's reach
t.beaten[:] = True                                              # limp, so both fall and lie there
most = torch.zeros(64, 2, device=dev)
for i in range(480):
    if i == 330:
        down, limp = t.touching(), (t.x.clone(), t.q.clone())
        lay, stir = t.still.clone(), (t.v * t.v).sum(-1).sqrt().amax(-1).quantile(0.9).item()
        t.beaten[:, 0] = False                                  # then red wakes up and thrashes about, on the floor or trying to rise
    if i >= 330 and (i - 330) % 12 == 0:
        a = 2 * torch.rand(64, 2, ACT, device=dev) - 1
    t.tick(t.action_to_target(a) if i >= 330 else t.adef.expand(64, 2, ACT))
    if i >= 360:
        most = torch.maximum(most, t.still)
check("lying still is counted, wriggling starts the count again", lay.median() > 1 and most[:, 0].median() < 1 and most[:, 1].median() > 2,
      f"limp for 5.5 s: {lay.median():.1f} s; then thrashing {most[:, 0].median():.1f} s at most, still limp {most[:, 1].median():.1f} s")
t.reset(all_, noise=0.0)
flat = down.quantile(0.9).item()
check("the floor costs more the more of a robot lies on it, but never as much as losing", t.touching().max() == 0 and 2 <= down.median() <= 8 and (E.FLOOR[0] + E.FLOOR[1] * flat) * 60 / E.DT < E.LOSS,
      f"standing 0 parts touch, lying limp {down.median():.0f}, nine in ten at most {flat:.0f}: {(E.FLOOR[0] + E.FLOOR[1] * flat) * 60 / E.DT:.1f} over a whole fight against {E.LOSS:.0f}")
e = E.FightEnv(64, dev, compile=False)
e.sim.practice = e.sim.odd_start = e.sim.tilted = 0.0
e.reset(all_)
up, flat_x, flat_q = (e.sim.x.clone(), e.sim.q.clone()), limp[0], limp[1]
paid = []
for x, q in (up, (flat_x, flat_q), up, (flat_x, flat_q), up):        # stand, lie, stand, lie, stand
    e.sim.x, e.sim.q, e.sim.v, e.sim.w = x.clone(), q.clone(), 0 * e.sim.v, 0 * e.sim.w
    e.t[:] = 0
    paid.append(e.step(torch.zeros(64, 2, ACT * 2, device=dev))[0])
paid = torch.stack(paid)
check("falling costs up to 3, rising pays it back, and doing it over and over earns nothing", -3.1 < paid[1].min() and paid[1].median() < -2 and (paid[1] + paid[2]).abs().max() < 0.1 and paid.sum(0).max() < 0.05,
      f"lying down {paid[1].median():.2f}, standing up {paid[2].median():+.2f}, twice over {paid.sum(0).mean():+.3f}")
e.sim.maimed[:] = True
e.reset(all_)
legless, paid = e.sim.cut[..., 6:].amax(-1) >= 1, []
for x, q in (up, (flat_x, flat_q), (flat_x, flat_q), up):            # stand, lie, stay down, stand
    e.sim.x, e.sim.q, e.sim.v, e.sim.w = x.clone(), q.clone(), 0 * e.sim.v, 0 * e.sim.w
    e.t[:] = 0
    paid.append(e.step(torch.zeros(64, 2, ACT * 2, device=dev))[0])
_, fell, _, rose = ((p[legless].median() / p[~legless].median()).item() for p in paid)
check("a robot that starts without a leg pays half as much for falling, and gets half back", 0.4 < fell < 0.6 and 0.4 < rose < 0.6 and sum(paid).max() < 0.05,
      f"{fell:.2f} and {rose:.2f} of what one without an arm does")
e.sim.maimed[:] = False
e.reset(all_)
hand, tip = e.sim.blades()
def met(coming=True, cuts=False, speed=5.0):                       # red's left blade comes in and meets a blade, or cuts
    dmg = torch.zeros(64, 2, 2, device=dev)
    dmg[:, 0, 0] = 0.1 * cuts
    way = torch.zeros(64, 2, 2, dtype=torch.bool, device=dev)
    way[:, 0, 0] = coming
    p = e.blocked(dict(clash=torch.full((64,), 0.0 if cuts else speed, device=dev), clash_pos=(hand + 0.7 * (tip - hand))[:, 0, 0], dmg=dmg), way)
    assert (p[:, 0] == 0).all() and (p == p[:1]).all()              # and nothing for red, attacking
    return p[0, 1].item()                                          # blue's, defending
def wait(k):
    return sum(met(speed=0.0) for _ in range(k))
good = met(), met(), wait(25)                                      # counted once, not again while it is held off
late = met(cuts=True)                                              # too late to spoil it
bad = met() + wait(5) + met(cuts=True) + wait(25)
slow = met(coming=False) + wait(25)
most = sum(met() + wait(25) for _ in range(9))
check("a block counts once, not if the blade cuts after all, and at most 4 times a fight", max(abs(a - b) for a, b in zip((*good, late, bad, slow, most), (1, 0, 0, 0, 0, 0, 3))) < 1e-5,
      f"block {good}, a cut later {late}, a cut soon after {bad}, a blade not coming in {slow}, then nine more {most}")
check("a dead robot slumps and then stops moving", stir < 0.6, f"5.5 s on, the fastest part of nine in ten moves at under {stir:.2f} m/s")

# 9. stabs: point first cuts far deeper than the same speed edge on, and the trunk most of all
def poke(sideways, part, speed=5.0):
    s.reset(all_, noise=0.0)
    hand, tip = (t[:, 0, 0] for t in s.blades())
    way = (tip - hand) / (tip - hand).norm(dim=-1, keepdim=True)
    side = torch.linalg.cross(way, torch.tensor([0., 0., 1.], device=dev).expand_as(way))
    side = side / side.norm(dim=-1, keepdim=True)
    go = side if sideways else way
    s.x[:, NB:] += (tip + go * 0.22 - (s.head()[:, 1] if part == "head" else s.x[:, NB + part]))[:, None]
    s.v[:, :NB] = speed * go[:, None]
    cut, stabs = 0, 0
    for _ in range(6):
        ev = s.tick(s.adef.expand(64, 2, ACT))
        cut, stabs = cut + ev["dmg"][:, 0, 0], stabs + ev["stab"][:, 0, 0]   # the poking blade only
    return cut.mean().item(), stabs.mean().item()
(deep, n), (edge, none) = poke(False, 1), poke(True, 1)
check("a stab runs deep where an edge at the same speed does not", n >= 0.9 and none == 0 and deep > 3 * edge and deep < 0.6,
      f"trunk cut {deep:.3f} by the point ({n:.2f} stabs) against {edge:.3f} edge on")

(head, n1), (trunk, n2) = poke(False, "head", 7.5), poke(False, 1, 7.5)
check("one full stab takes the head, two go through the trunk", head >= 1 and 0.5 <= trunk < 1 and n1 == n2 == 1,
      f"head cut {head:.2f}, trunk cut {trunk:.2f} by one stab each")

# the same blow cuts deeper with the body behind it: blade at one speed, with the chest standing still or going along
def blow(body, sideways):
    s.reset(all_, noise=0.0)
    hand, tip = (t[:, 0, 0] for t in s.blades())
    way = (tip - hand) / (tip - hand).norm(dim=-1, keepdim=True)
    side = torch.linalg.cross(way, torch.tensor([0., 0., 1.], device=dev).expand_as(way))
    go = side / side.norm(dim=-1, keepdim=True) if sideways else way
    s.x[:, NB:] += (tip + go * 0.2 - s.x[:, NB + 1])[:, None]
    s.v[:, :NB] = body * go[:, None]
    s.v[:, 3] = 5.0 * go
    cut = 0
    for _ in range(2):
        cut = cut + s.tick(s.adef.expand(64, 2, ACT))["cuts"][:, 1].sum(-1)      # everything it did to the other robot
    return cut.mean().item()
flick, lunge, wide, turn = blow(0., False), blow(3., False), blow(0., True), blow(3., True)
check("a blow cuts deeper with the body behind it", lunge > 1.5 * flick > 0 and turn > 1.5 * wide > 0,
      f"stab {flick:.3f} by the arm alone, {lunge:.3f} with a lunge; slash {wide:.3f} and {turn:.3f}")

# the same swing of the arm cuts deeper near the hand than with the tip, though the tip is faster
def swing(where, rate=15.0):
    s.reset(all_, noise=0.0)
    s.cut[:, 1, 2:6] = 1                                    # no arms in the way
    hand, tip = (t[:, 0, 0] for t in s.blades())
    at = hand + where * (tip - hand)
    elbow = s.x[:, 3] + qrot(s.q[:, 3], s.elbow[0].expand(64, 3))
    side = torch.linalg.cross(tip - hand, torch.tensor([0., 0., 1.], device=dev).expand_as(tip))
    side = side / side.norm(dim=-1, keepdim=True)
    r = (at - elbow).norm(dim=-1, keepdim=True)
    turn = rate * torch.linalg.cross((at - elbow) / r, side)
    s.w[:, 3], s.v[:, 3] = turn, torch.linalg.cross(turn, s.x[:, 3] - elbow)
    to = at + side * 0.21 - s.x[:, NB + 1]
    s.x[:, NB:] += (to * torch.tensor([1., 1., 0.], device=dev))[:, None]
    return max(s.tick(s.adef.expand(64, 2, ACT))["dmg"][:, 0, 0].mean().item() for _ in range(2)), r.mean().item()
(near, r1), (far, r2), (fast, _) = swing(0.3), swing(0.95), swing(0.95, 24.0)
check("a slash cuts by its energy: nearly level along the blade, and far deeper when faster", 0.75 < far / near < 1.25 and 2.2 < fast / far < 4,
      f"trunk cut {near:.3f} at {r1:.2f} m from the elbow, {far:.3f} at {r2:.2f} m; {fast / far:.1f} times as deep at 1.6 times the speed")

# a joint weakens as the part beyond it is cut
s.reset(all_, noise=0.0)
s.cut[:32, 0, 3] = 0.9
a = torch.zeros(64, 2, ACT, device=dev)
a[:, 0, :] = s.adef
bend = [i for i, (jj, kk) in enumerate((jj, kk) for jj, J in enumerate(S._J) for kk in range(3) if J[4][kk] > J[3][kk]) if jj == 2][0]
goal = s.adef.expand(64, 2, ACT).clone()
goal[:, 0, bend] = -2.0
quick = torch.zeros(64, device=dev)
for _ in range(6):
    s.tick(goal)
    quick = torch.maximum(quick, (s.w[:, 3] - s.w[:, 2]).norm(dim=-1))
check("a cut arm is weaker", 0.4 < quick[:32].mean() / quick[32:].mean() < 0.85, f"elbow reaches {quick[:32].mean():.1f} rad/s when nine tenths cut, {quick[32:].mean():.1f} whole")

# 10. a stab shoves the victim back, and the push is equal and opposite
def shove(strength):
    old, s.stab_shove = s.stab_shove, s.stab_shove * strength
    torch.manual_seed(5)                                    # same headings both times
    s.reset(all_, noise=0.0)
    hand, tip = (t[:, 0, 0] for t in s.blades())
    way = (tip - hand) / (tip - hand).norm(dim=-1, keepdim=True)
    s.x[:, NB:] += (tip + way * 0.22 - s.x[:, NB + 1])[:, None]
    s.v[:, :NB] = 5.0 * way[:, None]
    m = torch.tensor(MASS, device=dev).view(1, 1, NB, 1)
    s.tick(s.adef.expand(64, 2, ACT))
    p = (m * s.v.view(64, 2, NB, 3)).sum(2)
    s.stab_shove = old
    return (p * way[:, None]).sum(-1).mean(0), p.sum(1).mean(0)
(p1, tot1), (p0, tot0) = shove(1.0), shove(0.0)
speed = (p1 - p0)[1].item() / sum(MASS)
check("a stab shoves the victim back, equal and opposite", 0.4 < speed < 1.4 and (tot1 - tot0).abs().max() < 0.05,
      f"victim {speed:.2f} m/s faster, attacker {(p1 - p0)[0].item() / sum(MASS):.2f} m/s, momentum change {(tot1 - tot0).abs().max():.4f}")

# 11. small training discs: starts fit on them, the edge is seen, and standing past it means falling
from combat.env import FightEnv, LOSS, SPENT, UNHURT, WIN
from combat.scripted import Croucher
e = FightEnv(512, dev, compile=False)
t = e.sim
t.small, t.practice, t.odd_start = 1.0, 0.0, 0.0
e.reset(torch.ones(512, dtype=torch.bool, device=dev))
out = t.x[:, [0, NB], :2].norm(dim=-1)
room = (t.arena[:, None] - out).min().item()
eq = [k for k in range(e.obs().shape[-1]) if torch.allclose(e.obs()[..., k], (t.arena[:, None] - out).clamp(-1, 2), atol=1e-4)]
check("robots start inside small discs and see the edge", room > 0.75 and len(eq) >= 1 and t.arena.min() < 2 and t.arena.max() > 7,
      f"radius {t.arena.min():.1f}..{t.arena.max():.1f} m, least room {room:.2f} m, input {eq}")
t.arena[:256], t.arena[256:] = 2.5, ARENA_R
t.reset(torch.ones(512, dtype=torch.bool, device=dev), 0.0)
t.arena[:256], t.arena[256:] = 2.5, ARENA_R
t.x[..., :2] -= t.x[:, :1, :2].clone()
t.x[:, :NB, 0] += 3.2
t.x[:, NB:, 0] -= 3.2
t.v, t.w = t.v * 0, t.w * 0
t.cut[:] = 0                                                    # nobody falls for want of a leg
for i in range(40):
    t.tick(t.adef.expand(512, 2, ACT))
low = t.x[:, 0, 2]
check("past the edge of a small disc is thin air", low[:256].max() < 0 and low[256:].min() > 0.5, f"hips {low[:256].max():.2f} m against {low[256:].min():.2f} m on the full disc")

# 12. what winning pays, and that only feet belong on the floor
def prize(how, at=15.0, hurt=0.0, maimed=False):
    torch.manual_seed(5)
    e = FightEnv(64, dev, compile=False)
    e.sim.practice = e.sim.odd_start = 0.0
    e.sim.maimed[:] = maimed
    e.reset(torch.ones(64, dtype=torch.bool, device=dev))
    if not maimed: e.sim.cut[:] = 0
    if hurt: e.sim.cut[:, 0, 3:6] = hurt / 3                         # red's injuries, on three parts, none of them cut off
    e.t[:] = at * 30 - 1
    if how == "edge":
        e.sim.x[:, NB:, 2] -= 3
        e.sim.x[:, NB:, :2] *= 20 / e.sim.x[:, NB:NB + 1, :2].norm(dim=-1, keepdim=True)
    if how == "cut":
        e.sim.cut[:, 1, 0] = 1
    if how == "down":
        e.finish, e.sim.down[:, 1] = False, e.down_limit + 1      # the plain count, as the other starts again when it stands
    if how == "late":
        e.t[:] = 60 * 30 - 1
    r, _, info = e.step(torch.zeros(64, 2, 2 * ACT, device=dev))
    return r.mean(0), info["won"][:, 0].float().mean().item(), info["reason"].float().mean().item()
edge, cut, down, none, late = (prize(k) for k in ("edge", "cut", "down", "none", "late"))
check("standing about pays next to nothing, and a minute is the limit", none[0].abs().max() < 1e-3 and none[2] == 0 and late[2] == 6 and (late[0] + 5).abs().max() < 1e-3,
      f"idle {none[0].tolist()}, at one minute {late[0].tolist()}")
ends = {k: [round(v, 2) for v in (p[0] - none[0]).tolist()] for k, p in (("edge", edge), ("cutting", cut), ("staying down", down))}
check("every unhurt win pays the same, and every loss costs the same", edge[1:] == (1, 4) and cut[1:] == (1, 1) and down[1:] == (1, 5) and none[1] == 0
      and all(abs(w - WIN - UNHURT) < 0.1 and abs(l + LOSS) < 0.1 for w, l in ends.values()), f"winner and loser: {ends}")
less = [(prize("cut", hurt=h)[0] - prize("none", hurt=h)[0] - cut[0] + none[0]).tolist() for h in (0.5, 1.0, 1.6, 2.4)]
check("a winner gets more the less it is hurt, and the loser pays the same", max(abs(w + UNHURT * k) + abs(l) for (w, l), k in zip(less, (0.5 / SPENT, 1 / SPENT, 1.6 / SPENT, 1))) < 0.05,
      f"with injuries of 0.5, 1, 1.6 and 2.4 parts the winner gets {[round(w, 2) for w, _ in less]}")
hop = (prize("cut", maimed=True)[0] - prize("none", maimed=True)[0]).tolist()
check("a limb missing from the start is no injury", abs(hop[0] - WIN - UNHURT) < 0.3 and abs(hop[1] + LOSS) < 0.3, f"winner and loser with one limb less each: {[round(v, 2) for v in hop]}")
f = Sim(64, dev, compile=False)
f.practice = f.odd_start = 0.0
f.reset(torch.ones(64, dtype=torch.bool, device=dev), 0.0)
stand = f.on_floor().mean().item()
f.beaten[:, 0] = True                                      # red goes limp and collapses, to its knees first; blue holds its stance a moment
for i in range(150):
    f.tick(f.adef.expand(64, 2, ACT))
lying = f.on_floor()[:, 0].mean().item()
f.cut[:, :, 3], f.cut[:, :, 5] = 1, 1
f.x[:, [3, 5, NB + 3, NB + 5], 2], f.x[:, [k + r for r in (0, NB) for k in (0, 1, 2, 4, 6, 7, 8, 9)], 2] = 0.03, 2.0
check("only the floor under other parts than feet counts", stand == 0 and lying > 0.9 and f.on_floor().max() == 0,
      f"standing {stand:.0%}, collapsed {lying:.0%}, only severed arms down {f.on_floor().mean():.0%}")

# a deep crouch on the feet is allowed; lying down is counted, and bouncing there does not stop the count
c = Sim(64, dev, compile=False)
c.practice = c.odd_start = 0.0
c.reset(torch.ones(64, dtype=torch.bool, device=dev), 0.0)
bend = c.jdef.clone()
bend[[5, 7], 1], bend[[6, 8], 1] = -1.6, 2.0
x, q = c.fk(bend[None], torch.zeros(1, 3, device=dev), torch.tensor([[1., 0, 0, 0]], device=dev))
feet = x[:, c.gbody[:8]] + qrot(q[:, c.gbody[:8]], c.gloc[:, :8])
x = x - torch.tensor([0, 0, 1.], device=dev) * feet[..., 2].min()
at = c.x[:, :1] * torch.tensor([1., 1., 0.], device=dev)
c.x[:, :NB], c.q[:, :NB], c.v[:], c.down[:] = x + at, q, 0, 0
c.tick(c.adef.expand(64, 2, ACT))
hips, crouched = c.x[:, 0, 2].max().item(), c.down[:, 0].max().item()
f.cut[:] = 0
f.reset(torch.ones(64, dtype=torch.bool, device=dev), 0.0)
f.cut[:] = 0
f.beaten[:] = True                                         # both limp, and too far apart to touch
f.x[:, NB:] += (f.x[:, NB:NB + 1] - f.x[:, :1]) * torch.tensor([0.5, 0.5, 0.], device=dev)
for i in range(390):
    f.tick(f.adef.expand(64, 2, ACT))
check("crouching is allowed, lying down is counted", hips < 0.7 and crouched == 0 and (f.down > 3.9).float().mean() > 0.8,      # 94% in a large sample, but this one is small
      f"crouch with hips at {hips:.2f} m counts {crouched:.2f} s; limp for 6.5 s, {(f.down > 3.9).float().mean():.0%} counted over 3.9 s, middle {f.down.median():.1f} s, least {f.down.min():.1f} s")

# 13. blades stop each other however fast they meet: loose forearms flung at a guarding robot's blade
n = 512
torch.manual_seed(7)
s = Sim(n, dev, compile=False)
s.practice = s.odd_start = 0.0
s.reset(torch.ones(n, dtype=torch.bool, device=dev), 0.0)
s.cut[:] = 0
R = lambda *k: torch.rand(*k, device=dev)
hand, tip = (k[:, 0, 0] for k in s.blades())
h0, t0 = s.ca[0, 0], s.cb[0, 0]
unit = lambda k: k / k.norm(dim=-1, keepdim=True)
da = unit(tip - hand)
nrm = unit(torch.cross(da, torch.tensor([0, 0, 1.], device=dev).expand(n, 3), dim=-1))
db, d0 = torch.cross(da, nrm, dim=-1), unit(t0 - h0).expand(n, 3)
qb = unit(torch.cat((1 + (d0 * db).sum(-1, keepdim=True), torch.cross(d0, db, dim=-1)), -1))
speed, on_a, on_b = 5 + 40 * R(n, 1), 0.1 + 0.6 * R(n, 1), 0.2 + 0.6 * R(n, 1)
s.x[:, NB:] += 50
s.x[:, NB + 3] = hand + on_a * (tip - hand) + nrm * (0.06 + 0.1 * R(n, 1)) - qrot(qb, h0 + on_b * (t0 - h0))
s.q[:, NB + 3], s.v[:, NB + 3], s.w[:, NB:] = qb, -nrm * speed, 0
# only the blue forearm flies free, its blade still sharp
free = torch.ones(n, 18, 1, device=dev)
free[:, 9:] = 0
sub = s._sub
s._sub = lambda x, q, v, w, ar, qt, att, mot, gon, pairs, pon, *k: sub(x, q, v, w, ar, qt, att * free, mot, gon, pairs, pon & (torch.arange(pon.shape[1], device=dev) == 0), *k)
met, wrong = torch.zeros(n, dtype=torch.bool, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
for i in range(7):
    a0, a1, b0, b1 = (p[:, r, 0] for r in (0, 1) for p in s.blades())
    g, u, k, c = crossing(a0, a1, b0, b1)
    if i == 0:
        first, axis = g.sign(), c
    inside = (u > 0) & (u < 1) & (k > 0) & (k < 1)
    g = g * torch.where((c * axis).sum(-1) < 0, -1.0, 1.0)
    axis = torch.where(((c * axis).sum(-1) < 0)[:, None], -c, c)
    wrong = torch.where(inside, g * first < 0, wrong)
    met |= s.tick(s.adef.expand(n, 2, ACT))["clash"] > 0
check("blades never pass through each other", met.float().mean() > 0.98 and wrong.float().mean() < 0.02,
      f"{met.float().mean():.0%} met at 5 to 45 m/s, {wrong.float().mean():.1%} ended on the wrong side")

# 14. blade velocity: the last 12 inputs match how the tips really move when only the forearms do
e = FightEnv(256, dev, compile=False)
t = e.sim
for i in range(12):
    e.step(1.5 * torch.randn(256, 2, ACT * S.CHUNK, device=dev))
arms, eps, o0, x0, q0 = [3, 5, NB + 3, NB + 5], 1e-3, e.obs(), t.x.clone(), t.q.clone()
at = list(range(123, 129)) + list(range(195, 201))          # where the inputs hold the tips: its own, then the opponent's
seen = []
for way in (-eps, eps):
    turn = way * t.w[:, arms] / 2
    size = turn.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    t.x, t.q = x0.clone(), q0.clone()
    t.x[:, arms] += way * t.v[:, arms]
    t.q[:, arms] = S.qmul(torch.cat((size.cos(), turn / size * size.sin()), -1), q0[:, arms])
    seen.append(e.obs()[..., at])
off = (0.2 * (seen[1] - seen[0]) / (2 * eps) - o0[..., 277:289]).abs() * (o0[..., at].abs() < 5.9)
check("each robot sees how fast and which way all four blade tips move", off.max() < 0.01 and o0[..., 277:289].abs().max() > 0.5,
      f"tips at up to {5 * o0[..., 277:289].abs().max():.0f} m/s, largest error {5 * off.max():.3f} m/s")

# 15. a win after 15 s pays less, a quicker one nothing extra, and the loser's side of it never depends on the time
pay = {at: prize("cut", at)[0] - prize("none", at)[0] for at in (1.0, 15.0, 30.0, 45.0, 59.0)}
extra = [pay[at][0].item() - pay[15.0][0].item() for at in pay]
want = [-max(0, at - 15) / 9 for at in pay]
check("a win pays the same until 15 s and then steadily less, a loss always costs the same", max(abs(a - b) for a, b in zip(extra, want)) < 1e-3
      and max(abs(p[1] - pay[15.0][1]).item() for p in pay.values()) < 1e-3, f"extra {[round(v, 2) for v in extra]} at {list(pay)} s, loser {pay[1.0][1].item():.2f}")
e = FightEnv(64, dev, compile=False)
e.t[:] = torch.arange(64, device=dev) * 28.0
a = e.obs()
e.t[:] = 0
b = e.obs()
check("both robots see the time, in the last input and no other", torch.allclose(a[..., -1], (torch.arange(64, device=dev) * 28 / 450)[:, None].expand(-1, 2)) and torch.equal(a[..., :-1], b[..., :-1]) and b[..., -1].abs().max() == 0,
      f"0 to {a[..., -1].max():.2f}")

# 16. grip: planted feet stay put when pushed sideways, and never hold harder than the weight on them allows
ways = torch.arange(64, device=dev) * 2 * math.pi / 64          # pushed in every direction
flat = torch.stack((ways.cos(), ways.sin(), 0 * ways), -1).unsqueeze(1)
planted = lambda t: (t.x[:, t.gbody] + qrot(t.q[:, t.gbody], t.gloc.expand(64, -1, -1))).view(64, 2, t.ng, 3)[:, :, :8, :2]
speed = lambda t: (t.robots()[2] * m).sum(2) / m.sum()
slid, grip = {}, {}
for push, S.MU_GROUND in ((0.2, 1.0), (0.5, 0.05)):             # on the real floor, then on ice
    t = Sim(64, dev, compile=False)
    t.reset(all_, noise=0.0)
    for i in range(12):
        t.tick(t.adef.expand(64, 2, ACT))
    down = t.grav
    t.grav = down + push * GRAV * H * flat
    a, v0 = planted(t), speed(t)
    for i in range(12):
        t.tick(t.adef.expand(64, 2, ACT))
    slid[push] = (planted(t) - a).norm(dim=-1).mean().item() / (12 * TICK)
    gain = speed(t) - v0                                        # what the floor gave is what the push and the weight do not explain
    side_ = (push * GRAV * 12 * TICK * flat - gain)[..., :2].norm(dim=-1)
    grip[push] = (side_ / (gain[..., 2] + GRAV * 12 * TICK)).max().item()
check("feet hold against a push of a fifth of the weight", slid[0.2] < 0.03, f"they slid at {slid[0.2]:.3f} m/s")
S.MU_GROUND = 1.0
check("on ice they slide, held by no more than its grip", slid[0.5] > 0.1 and 0.04 < grip[0.5] < 0.055, f"slid at {slid[0.5]:.2f} m/s, grip {grip[0.5]:.3f} of the weight carried, limit 0.05")

# 17. tilted starts lean every way on the edge of a foot, joined; robots marked steady start whole and straight
t = Sim(512, dev, compile=False)
t.tilted, t.practice, t.odd_start = 1.0, 0.0, 0.0
t.steady[:, 0] = True
t.reset(torch.ones(512, dtype=torch.bool, device=dev))
lean = qrot(t.robots()[1][:, :, 0], torch.tensor([0., 0., 1.], device=dev).expand(512, 2, 3))[..., 2].clamp(-1, 1).acos()
low = (t.x[:, t.gbody] + qrot(t.q[:, t.gbody], t.gloc.expand(512, -1, -1)))[..., 2].view(512, 2, t.ng)[:, :, :8].amin(-1)
check("tilted starts lean by up to the limit and touch the floor", lean[:, 1].max() < S.TILT_MOST + 0.01 and lean[:, 1].mean() > 0.4 * S.TILT_MOST
      and low.abs().max() < 1e-3 and t.joint_error().max() < 1e-3, f"mean {lean[:, 1].mean():.2f} rad, most {lean[:, 1].max():.2f}, feet within {1000 * low.abs().max():.1f} mm of the floor")
t.steep[:256] = True
t.reset(torch.ones(512, dtype=torch.bool, device=dev))
lean2 = qrot(t.robots()[1][:, :, 0], torch.tensor([0., 0., 1.], device=dev).expand(512, 2, 3))[..., 2].clamp(-1, 1).acos()
a, b = lean2[:256, 1], lean2[256:, 1]
check("fights marked steep start leaning by up to their own limit, the others as before, and steady robots straight",
      0.9 * S.STEEP_MOST < a.max() < S.STEEP_MOST + 0.01 and a.mean() > 0.4 * S.STEEP_MOST and b.max() < S.TILT_MOST + 0.01 and lean2[:, 0].max() < 0.01 and t.joint_error().max() < 1e-3,
      f"most {a.max():.2f} rad against {b.max():.2f}, mean {a.mean():.2f} against {b.mean():.2f}")
t.steep[:] = False
# facing any way at all, evenly, except the steady ones, who look roughly at the other
t.turned, t.tilted = 1.0, 0.0
t.reset(torch.ones(512, dtype=torch.bool, device=dev))
at, look = t.robots()[0][:, :, 0], qrot(t.robots()[1][:, :, 0], torch.tensor([1., 0., 0.], device=dev).expand(512, 2, 3))
to = at.flip(1) - at
turn = torch.atan2(look[..., 0] * to[..., 1] - look[..., 1] * to[..., 0], (look[..., :2] * to[..., :2]).sum(-1)).abs()
quarters = torch.histc(turn[:, 1], 4, 0, math.pi) / 512
check("turned starts face every way equally often, steady robots face the other", quarters.min() > 0.19 and quarters.max() < 0.31 and turn[:, 0].median() < 0.6 and turn[:, 0].max() < 2.5,
      "shares by quarter turn away " + ", ".join(f"{v:.0%}" for v in quarters) + f"; steady median {turn[:, 0].median():.2f} rad")
t.turned, t.tilted = 0.0, 1.0
check("steady robots start straight, and all start whole", lean[:, 0].max() < 0.01 and t.cut.max() == 0, f"lean {lean[:, 0].max():.3f} rad")

# in fights marked for it each has lost one limb, any one, whole or from the elbow or knee
t.maimed[:256] = True
t.reset(torch.ones(512, dtype=torch.bool, device=dev))
lost, share = t.cut[:256], t.cut[:256].flatten(0, 1).mean(0)
check("in marked fights both miss one limb, any one, and the others start whole", ((lost == 1).sum(-1) == 1).all() and (lost.sum(-1) == 1).all() and share[:2].max() == 0 and share[2:].min() > .07 and share[2:].max() < .19 and t.cut[256:].max() == 0
      and (t.gone()[:256].sum(-1) == 1 + lost[..., 2::2].sum(-1)).all(), "shares " + ", ".join(f"{v:.0%}" for v in share[2:]))
t.maimed[:] = False

# 18. the scripted croucher stays low, on its feet and in place, and its blades keep moving fast enough to cut
e = FightEnv(48, dev, compile=False, noise=0.9)
t, low = e.sim, Croucher(e.sim)
t.sealed[:] = True                                              # nobody gets cut here
t.arena[:] = 50.0
way = t.robots()[0][:, 1, 0] - t.robots()[0][:, 0, 0]
t.x[:, NB:] += 2.5 * (way / way.norm(dim=-1, keepdim=True))[:, None]      # and out of reach of each other
home, fell, fast = t.robots()[0][:, :, 0, :2].clone(), torch.zeros(48, 2, dtype=torch.bool, device=dev), []
for i in range(180):
    o = e.obs()
    a = low.act(o, torch.full((48, 2), i * S.TICK * S.CHUNK, device=dev)).view(48, 2, S.CHUNK, ACT)
    for k in range(S.CHUNK):
        t.tick(t.action_to_target(a[:, :, k]))
    fell |= t.on_floor() > 0
    fast.append(5 * o[..., 277:283].view(48, 2, 2, 3).norm(dim=-1) > S.HIT_SPEED)
fast, moved = torch.stack(fast[30:]).float().mean(), (t.robots()[0][:, :, 0, :2] - home).norm(dim=-1).median()
check("the croucher stays low, up and in place, slashing", fell.float().mean() < 0.15 and t.head()[..., 2].median() < 0.9 and moved < 0.4 and fast > 0.4,
      f"{fell.float().mean():.0%} touched the floor in 6 s, head at {t.head()[..., 2].median():.2f} m, moved {moved:.2f} m, blades cutting fast {fast:.0%} of the time")

print("FAILED: " + ", ".join(fails) if fails else "all physics checks passed")
sys.exit(bool(fails))
