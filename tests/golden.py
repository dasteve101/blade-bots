"""Write reference states from the Python simulator for tests/check_port.mjs."""
import json
import sys
from pathlib import Path
import torch
from combat.env import DT, FightEnv
from combat.export import RUNS, brain_bytes, model_json
from combat.policy import stack_fighters
from combat.scripted import Croucher
from combat.sim import ACT, HINGES

out = Path(sys.argv[1])
torch.manual_seed(3)
torch.set_num_threads(2)
N = 48
env = FightEnv(N, "cpu", compile=False)
s = env.sim
ck = RUNS / "main" / "latest.pt"
ck = ck if ck.exists() else next(RUNS.glob("*/latest.pt"))
weights = torch.load(ck, map_location="cpu", weights_only=True)["brains"]
brain = stack_fighters([(weights, 0), (weights, 1)], "cpu")
for r, side in enumerate(("red", "blue")):
    (out / f"{side}.bin").write_bytes(brain_bytes(ck, r))
cases = []
snap = lambda: {k: getattr(s, k).tolist() for k in ("x", "q", "v", "w", "cut", "cool", "down", "still", "going", "foot", "target", "beaten", "sealed", "side", "bend", "bendv", "locked")}
def maim(new):
    """Every fight starts whole, so take a part or two off some of the robots, for states with missing parts."""
    off = torch.nn.functional.one_hot(torch.randint(2, 10, (N, 2)), 10).float() * (torch.rand(N, 2, 1) < 0.35)
    s.cut = torch.where(new[:, None, None], off, s.cut)


maim(torch.ones(N, dtype=torch.bool))
env.t = torch.randint(0, env.max_steps, (N,)).float()        # from any time in a fight
with torch.no_grad():
    for step in range(75):
        # trained fighters plus noise, so states include real clashes and stumbles
        o = env.obs()
        mu = brain.act(o.transpose(0, 1), sample=False).transpose(0, 1)
        play = mu.unflatten(-1, (2, ACT)).clone()
        play[..., HINGES:] = 0.8 * torch.randn_like(play[..., HINGES:])      # feet turned anyhow, but a few of them locked
        s.locked[:8], s.locked[8:12, 0] = True, True
        play = play.flatten(-2)
        if step % 5 == 4 and step > 40:
            before, tgt = snap(), s.action_to_target(play.view(N, 2, 2, -1)[:, :, 0])
            keep = [getattr(s, k) for k in before]
            ev = s.tick(tgt)
            cases.append(dict(before=before, t=(env.t * DT).tolist(), obs=o.tolist(), act=mu.tolist(), play=play.tolist(), target_in=tgt.tolist(), after=snap(),
                              dmg=ev["dmg"].view(N, 4).tolist(), stab=ev["stab"].view(N, 4).tolist(), gone=s.gone().tolist(), clash=ev["clash"].tolist()))
            for k, v in zip(before, keep):
                setattr(s, k, v)
        new = env.step(play + 0.2 * torch.randn_like(mu))[1]
        env.reset(new)
        maim(new)
    # staged thrusts: a blade's point just short of some part of the opponent, driven at it
    for speed in (2.5, 4.0, 7.0):
        s.reset(torch.ones(N, dtype=torch.bool), 0.0)
        for i in range(N):
            r, b = i % 2, (i // 2) % 2
            hand, tip = (t[i, r, b] for t in s.blades())
            way = (tip - hand) / (tip - hand).norm()
            goal = s.x[i, 10 * (1 - r) + [1, 0, 6, 3][i % 4]] if i % 5 else s.head()[i, 1 - r]
            me, you = slice(10 * r, 10 * r + 10), slice(10 * (1 - r), 10 * (1 - r) + 10)
            s.x[i, you] += tip + way * 0.12 - goal
            s.v[i, me] = way * speed + 0.3 * torch.randn(3)
        before, tgt, o = snap(), s.adef.expand(N, 2, -1), env.obs()
        ev = s.tick(tgt)
        mu = brain.act(o.transpose(0, 1), sample=False).transpose(0, 1)
        cases.append(dict(before=before, t=(env.t * DT).tolist(), obs=o.tolist(), act=mu.tolist(), target_in=tgt.tolist(), after=snap(), staged=1,
                          dmg=ev["dmg"].view(N, 4).tolist(), stab=ev["stab"].view(N, 4).tolist(), gone=s.gone().tolist(), clash=ev["clash"].tolist()))
    # staged clashes: robots flung at each other, one of them spinning, blades crossing at up to 50 m/s
    for speed in (6.0, 12.0, 18.0, 24.0):
        s.reset(torch.ones(N, dtype=torch.bool), 0.0)
        for i in range(N):
            hand, tip = s.blades()
            a, b = (hand[i, 0, i % 2] + tip[i, 0, i % 2]) / 2, (hand[i, 1, i // 2 % 2] + tip[i, 1, i // 2 % 2]) / 2
            way = torch.cross(tip[i, 0, i % 2] - hand[i, 0, i % 2], tip[i, 1, i // 2 % 2] - hand[i, 1, i // 2 % 2], dim=0) + 0.05 * torch.randn(3)
            way = way / way.norm()
            s.x[i, 10:] += a - b + way * (0.08 + 0.1 * torch.rand(1)) + 0.1 * torch.randn(3)
            s.v[i, 10:], s.v[i, :10] = -way * speed, way * speed * (i % 3) / 2
            s.w[i, 13 + 2 * (i // 2 % 2)] = 10 * torch.randn(3)
        for part in range(2):                               # the second tick starts from remembered sides
            before, tgt, o = snap(), s.adef.expand(N, 2, -1), env.obs()
            ev = s.tick(tgt)
            mu = brain.act(o.transpose(0, 1), sample=False).transpose(0, 1)
            cases.append(dict(before=before, t=(env.t * DT).tolist(), obs=o.tolist(), act=mu.tolist(), target_in=tgt.tolist(), after=snap(), staged=1,
                              dmg=ev["dmg"].view(N, 4).tolist(), stab=ev["stab"].view(N, 4).tolist(), gone=s.gone().tolist(), clash=ev["clash"].tolist()))
low = Croucher(s)                                           # the scripted opponent, asked about the same moments at any time
for c in cases:
    c["time"] = (20 * torch.rand(N, 1)).expand(N, 2).tolist()
    c["low"] = low.act(torch.tensor(c["obs"]), torch.tensor(c["time"])).tolist()
(out / "golden.json").write_text(json.dumps(dict(model=json.loads(model_json()), cases=cases)))
