"""Ankles: locked they must be as if there were none; free they must hold a robot up, give way, and stay in range."""
import math
import torch
from combat.env import FightEnv, OBS_DIM, ACT_DIM
from combat.policy import TOLD, Brains, grow, has_ankles, stack_fighters
from combat.sim import ACT, ANKLE_HI, ANKLE_LO, ANKLE_TAU, CHUNK, GRAV, HINGES, MASS, NB, TICK, Sim, qexp, qmul, qrot

torch.manual_seed(0)
torch.set_num_threads(2)
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info, flush=True)
    if not ok:
        fails.append(name)


n = 32
everyone = torch.ones(n, dtype=torch.bool)
s = Sim(n, "cpu", compile=False)

# locked feet never turn, whatever they are told
s.locked[:, 0] = True
s.reset(everyone, 0.0)
most = torch.zeros(2)
for i in range(60):
    a = torch.randn(n, 2, ACT)
    s.tick(s.action_to_target(a))
    most = torch.maximum(most, s.bend.abs().amax((0, 2, 3)))
check("locked feet stay put, free ones turn", most[0] == 0 and most[1] > 0.2, f"at most {most[0]:.2f} and {most[1]:.2f} rad")
lo, hi = torch.tensor(ANKLE_LO), torch.tensor(ANKLE_HI)
check("feet stay within their range", bool(((s.bend >= lo) & (s.bend <= hi)).all()))
s.locked[:] = False

# standing with the feet free and told to stay as they are
s.reset(everyone, 0.0)
s.cut[:] = 0
for i in range(120):
    s.tick(s.adef.expand(n, 2, ACT))
check("stands on free ankles for 2 s", (s.head()[..., 2] > 1.5).float().mean() > 0.9, f"head at {s.head()[..., 2].mean():.2f} m, {s.on_floor().mean():.0%} on the floor")

# in the air, turning feet of no weight must not move the robot
s.reset(everyone, 0.0)
s.x[..., 0] += 30
m = torch.tensor(MASS).view(1, 1, NB, 1)
centre = lambda: (s.robots()[0] * m).sum(2) / m.sum()
c0, w0 = centre(), None
for i in range(30):
    t = s.adef.expand(n, 2, ACT).clone()
    t[..., HINGES:] = (hi if i // 5 % 2 else lo).repeat(2)
    s.tick(t)
check("flapping feet do not move it in the air", (centre() - c0)[..., :2].norm(dim=-1).max() < 0.01 and s.w.norm(dim=-1).max() < 3, f"drift {(centre() - c0)[..., :2].norm(dim=-1).max():.4f} m")

# tiptoe: feet pressed down lift the robot, so the push really reaches the body
s.reset(everyone, 0.0)
s.cut[:] = 0
z, top = s.x[:, 0, 2].clone(), 0
for i in range(24):
    t = s.adef.expand(n, 2, ACT).clone()
    t[..., [HINGES + 1, HINGES + 3]] = 0.5
    s.tick(t)
    top = max(top, (s.x[:, 0, 2] - z).mean().item())
check("pressing the toes down lifts the hips", 0.01 < top < 0.25, f"by {100 * top:.1f} cm")

# grip: a robot sliding along fast, on locked feet, leaning so that it stands on fewer corners. The floor may push it back
# with so much of the weight it carries.
s.locked[:] = True


def grip(roll, pitch):
    s.reset(everyone, 0.0)
    s.cut[:] = 0
    lean = qexp(torch.tensor([roll, pitch, 0.])).expand(n, 2 * NB, 4)
    s.x, s.q = qrot(lean, s.stand_x.repeat(1, 2, 1).expand(n, -1, -1)), qmul(lean, s.stand_q.repeat(1, 2, 1).expand(n, -1, -1))
    s.x[:, NB:, 0] += 3                                     # out of each other's reach
    s.x[..., 2] -= s.soles().amin(-1).repeat_interleave(NB, 1)
    s.v[:], s.w[:] = 0, 0
    s.v[..., 0] = 4.0
    mean = lambda: (s.robots()[2] * m).sum(2) / m.sum()
    v0 = mean()
    s.tick(s.adef.expand(n, 2, ACT))                        # no longer, or it trips
    d = mean() - v0
    drag = 4.0 * (1 - 0.9998 ** 8)                          # the solver's own slight damping
    return ((-d[..., 0] - drag) / (d[..., 2] + GRAV * TICK)).mean().item()


flat, side, corner = grip(0, 0), grip(0.3, 0), grip(0.3, 0.25)
check("a foot grips best when flat, 75% on its side edge, 50% on a corner", 0.8 < flat <= 1.01 and 0.7 < side < 0.78 and 0.46 < corner < 0.54, f"{flat:.2f}, {side:.2f}, {corner:.2f} of the weight carried")
s.locked[:] = False

# brains saved before there were ankles
b = Brains(2)
old = {k: v.clone() for k, v in b.state_dict().items()}
keep = torch.arange(ACT_DIM).view(CHUNK, ACT)[:, :HINGES].flatten()
for k in ("actor.w.2", "actor.b.2", "log_std"):
    old[k] = old[k][..., keep]
old["actor.w.0"], old["critic.w.0"] = old["actor.w.0"][:, :289], old["critic.w.0"][:, TOLD:TOLD + 289]
old["mean"], old["var"] = old["mean"][..., :289], old["var"][..., :289]
new = grow(old)
f = stack_fighters([(old, 0), (old, 1)], "cpu")
e = FightEnv(n, "cpu", compile=False)
o = e.obs().transpose(0, 1)
with torch.no_grad():
    out = f.act(o, sample=False).view(2, n, CHUNK, ACT)
    x = ((o[..., :289] - old["mean"]) / (old["var"] + 1e-4).sqrt()).clamp(-6, 6)
    for i in range(2):
        x = torch.nn.functional.elu(torch.baddbmm(old[f"actor.b.{i}"], x, old[f"actor.w.{i}"]))
check("older brains are recognised, and grown ones too", not has_ankles(old) and has_ankles(new) and new["mean"].shape[-1] == OBS_DIM)
check("grown brains leave their ankles in the middle", out[..., HINGES:].abs().max() == 0)
for l in range(4):
    x = x + torch.nn.functional.elu(torch.baddbmm(old[f"actor.rb.{l}"], x, old[f"actor.rw.{l}"]))
x = torch.baddbmm(old["actor.b.2"], x, old["actor.w.2"]).view(2, n, CHUNK, HINGES)
check("and move everything else exactly as before", (x - out[..., :HINGES]).abs().max() < 1e-5, f"largest difference {(x - out[..., :HINGES]).abs().max():.1e}")

# the critic is told the time and the opponent: grown critics start by ignoring both, and only the critic gets them
e.t[:] = 900                                                 # 30 s in, when being slow costs a win something
told = torch.cat((e.clock(), torch.rand(n, 2, TOLD - 2)), -1).transpose(0, 1)
g = Brains(2)
g.load_state_dict(new)
no = g.norm(o)
with torch.no_grad():
    y = x0 = ((o[..., :289] - old["mean"]) / (old["var"] + 1e-4).sqrt()).clamp(-6, 6)
    for i in range(2):
        y = torch.nn.functional.elu(torch.baddbmm(old[f"critic.b.{i}"], y, old[f"critic.w.{i}"]))
    y = torch.baddbmm(old["critic.b.2"], y, old["critic.w.2"]).squeeze(-1)
    check("a critic told more judges as before at first", torch.allclose(g.value(no, told), y, atol=1e-5) and new["critic.w.0"].shape[1] == OBS_DIM + TOLD and new["actor.w.0"].shape[1] == OBS_DIM)
    twice = grow(new)
    check("growing twice changes nothing", all(torch.equal(twice[k], new[k]) for k in new))
g.value(no, told).square().sum().backward()
check("and it can learn from them", g.critic.w[0].grad[:, :TOLD].abs().amax((0, 2)).min() > 0)
h = Brains(2)
h.load_state_dict(new)
e.t[:] = torch.arange(n) % 1800
for _ in range(3):
    h.update_norm(e.obs().transpose(0, 1))
check("the time keeps its own scale, while the other inputs' is learned", (h.mean[..., -1] == 0).all() and (h.var[..., -1] == 1).all() and (h.mean[..., :-1] != new["mean"][..., :-1]).any())
e.t[:] = 0
early = e.clock().clone()
e.t[:] = e.max_steps
check("the clock runs, and its scale is near 1", (e.clock()[..., 0] > early[..., 0]).all() and (e.clock()[..., 1] < early[..., 1]).all() and max(early.abs().max(), e.clock().abs().max()) < 4, f"{early[0, 0].tolist()} to {e.clock()[0, 0].tolist()}")

print("FAILED: " + ", ".join(fails) if fails else "all ankle checks passed")
raise SystemExit(bool(fails))
