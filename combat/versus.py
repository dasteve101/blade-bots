"""How strong are two generations' fighters, red and blue apart? They are different brains, so one can be ahead of the other.

    python -m combat.versus NEW.pt OLD.pt

Plays each red against each blue on the processor, beside training, with the least random moves. The last match swaps
the new pair's brains over, to tell a stronger brain from a better place to start.
"""
import argparse
import os
import subprocess
import sys

import torch

from .env import DT, FightEnv
from .policy import has_ankles, stack_fighters
from .sim import TILTED

JOBS, FIGHTS, LONGEST = 6, 32, 25.0       # processes, fights of each match in each, and the seconds after which a fight is left undecided
MATCHES = ((0, 0, 0, 1), (0, 0, 1, 1), (1, 0, 0, 1), (1, 0, 1, 1), (0, 1, 0, 0))    # (file, brain) as red, (file, brain) as blue


def play(files, seed):
    """[red wins, blue wins, undecided] of each match."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    old = [torch.load(f, map_location="cpu", weights_only=True)["brains"] for f in files]
    m, n = len(MATCHES), len(MATCHES) * FIGHTS
    env = FightEnv(n, "cpu", compile=False)
    sim = env.sim
    sim.small = sim.odd_start = sim.practice = sim.one_leg = 0.0
    sim.turned, sim.tilted = 1.0, TILTED
    for k, (a, _, b, _) in enumerate(MATCHES):
        for c, f in enumerate((a, b)):
            sim.locked[k * FIGHTS:(k + 1) * FIGHTS, c] = not has_ankles(old[f])
    brains = stack_fighters([(old[match[2 * c]], match[2 * c + 1]) for match in MATCHES for c in (0, 1)], "cpu")
    env.reset(torch.ones(n, dtype=torch.bool))
    won, done = torch.zeros(n, 2), torch.zeros(n, dtype=torch.bool)
    with torch.no_grad():
        for _ in range(int(LONGEST / DT)):
            seen = env.obs().view(m, FIGHTS, 2, -1).transpose(1, 2).flatten(0, 1)           # (match and colour, fight, inputs)
            act = brains.act(seen, sample=False).view(m, 2, FIGHTS, -1).transpose(1, 2).flatten(0, 1)
            _, end, info = env.step(act)
            new = info["decided"].bool() & ~done
            won[new] = info["won"][new].float()
            done |= new
            env.reset(end)
            if done.float().mean() > 0.97:            # the last few would take as long as all the rest
                break
    won = won.view(m, FIGHTS, 2).sum(1)
    return torch.cat((won, FIGHTS - won.sum(1, keepdim=True)), 1).int().tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("old")
    ap.add_argument("--job", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.job is not None:
        return print("result", *[v for row in play((a.new, a.old), a.job) for v in row])
    env = dict(os.environ, HIP_VISIBLE_DEVICES="-1")
    jobs = [subprocess.Popen([sys.executable, "-m", "combat.versus", a.new, a.old, "--job", str(k)], env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) for k in range(JOBS)]
    said = [j.communicate()[0] for j in jobs]
    if any(j.returncode for j in jobs):
        raise SystemExit("a job failed")
    total = sum(torch.tensor([int(v) for v in s.split("result")[1].split()]).view(-1, 3) for s in said)
    it = [torch.load(f, map_location="cpu", weights_only=True)["meta"]["iter"] for f in (a.new, a.old)]
    who = lambda f, b, place: f"{it[f]} {('red', 'blue')[b]}" + ("" if b == place else f" (as {('red', 'blue')[place]})")
    for (fa, ba, fb, bb), (w, l, u) in zip(MATCHES, total.tolist()):
        print(f"{who(fa, ba, 0):>22} v {who(fb, bb, 1):<22} {w:3d}-{l:<3d} ({w / max(w + l, 1):4.0%} to {l / max(w + l, 1):4.0%}), {u} undecided", flush=True)


if __name__ == "__main__":
    main()
