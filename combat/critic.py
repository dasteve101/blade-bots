"""How well the critics foresee fights, measured against what then really happens. Runs on the processor, beside training.

    python -m combat.critic                    score today's brains once
    python -m combat.critic --every 500        keep watching a run, scoring it every so many generations

Every fight is played from its start to its decision, by the rules of training. A moment's true worth is the reward that
followed it, added up as in training. Scores are given by how long before the decision the prediction was made.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from .env import DT, GAMMA, FightEnv
from .policy import KINDS, TOLD, Brains, grow, has_ankles, stack_fighters
from .sim import DOWN_TRAIN, SMALL_SHARE, TILTED, TURNED

BINS = ((0, .8), (.8, 1.6), (1.6, 3), (3, 5), (5, 8), (8, 12), (12, 20))
JOBS = (0, 2, 1, 3, 5, 7)                # a process each. Twice as many odd ones, as only one side of their fights is scored
FIGHTS, LONGEST = 64, 40.0               # fights in each, and the seconds after which a fight is left out


def play(state, run, seed, out):
    """Even jobs: red and blue against each other. Odd ones: each half the time against generations kept earlier."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    it = state["meta"]["iter"]
    state = state["brains"]
    brains = Brains(2)
    brains.load_state_dict(grow(state))
    brains.std_cap = 0.32
    env = FightEnv(FIGHTS, "cpu", compile=False, down_limit=DOWN_TRAIN)
    sim, n = env.sim, FIGHTS
    sim.practice = sim.odd_start = 0.0
    sim.small, sim.tilted, sim.turned = SMALL_SHARE, TILTED, TURNED
    sim.steep[:] = not seed % 2                             # as in training
    foe = torch.zeros(n, 2, TOLD - 2)
    learn = torch.ones(2, n, dtype=torch.bool)
    old = None
    if seed % 2:
        kept = sorted((f for f in Path(run).glob("ckpt_*.pt") if int(f.stem[5:]) >= 1000), key=lambda f: int(f.stem[5:]))
        kept = [kept[round(i * (len(kept) - 1) / 3)] for i in range(4)]
        side, group = torch.arange(n) % 2, torch.arange(n) // (n // 4)
        picks = [(torch.load(f, map_location="cpu", weights_only=True)["brains"], k) for f in kept for k in (0, 1)]
        old = stack_fighters(picks, "cpu")
        learn[side, torch.arange(n)] = False
        for g, f in enumerate(kept):
            foe[group == g, :, KINDS.index("older")] = 1
            foe[group == g, :, -1] = int(f.stem[5:]) / it
            sim.locked[(group == g).nonzero()[:, 0], side[group == g]] = not has_ankles(picks[2 * g][0])
    else:
        foe[..., 0] = 1
    env.reset(torch.ones(n, dtype=torch.bool))
    guess, reward, done = [], [], torch.zeros(n, dtype=torch.bool)
    ends, last = torch.full((n,), -1), torch.full((2, n), -1)     # when each fight was decided, and when each robot's pay stopped
    with torch.no_grad():
        for t in range(int(LONGEST / DT)):
            obs = env.obs()
            seen = brains.norm(obs.transpose(0, 1))
            guess.append(brains.value(seen, torch.cat((env.clock(), foe), -1).transpose(0, 1)))
            mean = brains.actor(seen)
            act = (mean + brains.std() * torch.randn_like(mean)).transpose(0, 1).clone()
            if old is not None:
                for k in range(8):
                    rows = ((group == k // 2) & (side == k % 2)).nonzero()[:, 0]
                    if len(rows):
                        x = obs[rows, k % 2]
                        act[rows, k % 2] = old.act(x[None].expand(8, -1, -1), sample=False)[k]
            r, end, info = env.step(act)
            reward.append(r.T.clone())
            ends[info["decided"] & (ends < 0)] = t
            last[info["over"].T & (last < 0)] = t                   # a winner is still paid to stay standing for a while
            done = (last >= 0).all(0)
            env.reset(end)
            if done.float().mean() > 0.97:
                break
    guess, reward = torch.stack(guess), torch.stack(reward)
    true, left = torch.zeros_like(guess), torch.full((len(guess), n), -1.0)
    follow = torch.zeros(2, n)
    for t in reversed(range(len(guess))):
        follow = torch.where(last == t, reward[t], reward[t] + GAMMA * follow)
        live = (ends >= t)
        true[t], left[t] = follow, torch.where(live, (ends - t) * DT, -1.0)
    fight = (torch.arange(n) + n * seed).expand(len(guess), 2, n)
    color = torch.arange(2)[:, None].expand_as(guess)
    keep = (left[:, None] >= 0) & learn & done
    torch.save(dict(guess=guess[keep], true=true[keep], left=left[:, None].expand_as(guess)[keep], fight=fight[keep], color=color[keep], done=int(done.sum())), out)


def score(parts, color=None):
    """Of both critics together, or of red's (0) or blue's (1) alone."""
    if color is not None:
        parts = [{k: v if k == "done" else v[p["color"] == color] for k, v in p.items()} for p in parts]
    x, y, left = (torch.cat([p[k] for p in parts]) for k in ("guess", "true", "left"))
    fight = torch.cat([p["fight"] for p in parts])
    out = {}
    for a, b in BINS:
        m = (left >= a) & (left < b)
        if fight[m].unique().numel() < 20:
            continue
        g, t = x[m], y[m]
        out[f"{a:g}-{b:g}"] = dict(explained=round((1 - ((t - g) ** 2).mean() / t.var()).item(), 3),
                                   follows=round(torch.corrcoef(torch.stack((g, t)))[0, 1].item(), 3),
                                   guess=round(g.mean().item(), 2), true=round(t.mean().item(), 2), fights=fight[m].unique().numel())
    return out


def check(path, run):
    """Score the brains in a file, several processes side by side."""
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "brains.pt"
        copy.write_bytes(Path(path).read_bytes())            # training may replace the file meanwhile
        it = torch.load(copy, map_location="cpu", weights_only=True)["meta"]["iter"]
        env = dict(os.environ, HIP_VISIBLE_DEVICES="-1")
        jobs = [subprocess.Popen([sys.executable, "-m", "combat.critic", "--run", run, "--job", str(k), str(copy), f"{tmp}/{k}.pt"], env=env) for k in JOBS]
        if any([j.wait() for j in jobs]):
            raise RuntimeError("a job failed")
        parts = [torch.load(f"{tmp}/{k}.pt", weights_only=True) for k in JOBS]
    versus, older = ([p for p, k in zip(parts, JOBS) if k % 2 == odd] for odd in (0, 1))
    return dict(iter=it, time=time.strftime("%Y-%m-%d %H:%M"), finished=sum(p["done"] for p in parts), played=len(JOBS) * FIGHTS, took=round(time.time() - t0),
                rival=score(versus), older=score(older),
                red=dict(rival=score(versus, 0), older=score(older, 0)), blue=dict(rival=score(versus, 1), older=score(older, 1)))


def show(rec):
    print(f"generation {rec['iter']} at {rec['time']}: {rec['finished']} of {rec['played']} fights decided, in {rec['took']} s", flush=True)
    for color in ("red", "blue"):
        for who in ("rival", "older"):
            for k, v in rec[color][who].items():
                print(f"  {color:>4} against {who}, {k:>6} s before: explains {v['explained']:6.0%}, follows {v['follows']:.2f}, predicted {v['guess']:6.2f}, real {v['true']:6.2f}  ({v['fights']} fights)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--file", help="brains to score instead of the run's latest")
    ap.add_argument("--every", type=int, default=0, help="keep going, every so many generations")
    ap.add_argument("--job", nargs=3, help=argparse.SUPPRESS)
    a = ap.parse_args()
    run = Path("runs") / a.run
    if a.job:
        return play(torch.load(a.job[1], map_location="cpu", weights_only=True), run, int(a.job[0]), a.job[2])
    if not a.every:
        return show(check(a.file or run / "latest.pt", a.run))
    log, last = run / "critic.jsonl", 0
    if log.exists():
        last = max([json.loads(l)["iter"] for l in log.open()] + [0])
    while True:
        try:
            now = json.loads((run / "metrics.jsonl").open().readlines()[-1])["iter"]
            if last == 0 or now // a.every > last // a.every:
                rec = check(run / "latest.pt", a.run)
                last = max(now, rec["iter"])
                with log.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                show(rec)
        except (OSError, RuntimeError, ValueError) as err:      # a file being replaced, say: try again shortly
            print("skipped:", err, flush=True)
        time.sleep(60)


if __name__ == "__main__":
    main()
