"""Evolve ways of lying down gently, and keep calm poses from along the way.

Getting up is easiest to learn backwards: first from a slight crouch, then from a
deep one, from sitting, and at last from flat on the floor. An evolutionary search
(cross-entropy over joint-target keyframes) finds slow ways down to the back, front
and either side; training starts some robots in poses from those, at rest. Only the
starting poses come from here: every action the fighters take is still their own,
learned by RL.

The poses only suit the physics they were found under, so run this again after changing
that. It uses the processor, one core per search, and so can run beside training.

    ./run.sh getup [FILE]   writes runs/getup_moves.pt (about half an hour)
"""
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import torch
from .sim import Sim, ACT, qrot

N, KEYS, TICKS, ROUNDS, EVERY, KEEP = 256, 12, 270, int(os.environ.get("ROUNDS", 30)), 4, 750
SEEDS = 2                                                  # searches for each way down
FILE = Path("runs/getup_moves.pt")
WAYS = dict(back=(0, 1.), front=(0, -1.), left=(1, -1.), right=(1, 1.))   # which trunk axis ends up pointing up


@torch.no_grad()
def search(job):
    """Poses from one way down: x, q, joint targets, feet."""
    name, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(100 * seed + list(WAYS).index(name))
    s, t0 = Sim(N, "cpu", compile=False), time.time()
    rest = s.action_to_target(torch.zeros(N, 2, ACT))
    s.reset(torch.ones(N, dtype=torch.bool), 0.0)
    X0 = s.robots()[0][:, :, 0]
    # everybody starts from the same spot, well apart
    s.x = (s.x.view(N, 2, -1, 3) - X0[:, :, None] * s.x.new_tensor([1, 1, 0.])).flatten(1, 2)
    s.x[:, :10, 0] -= 3.5
    s.x[:, 10:, 0] += 3.5
    s.x[:], s.q[:] = s.x[:1].clone(), s.q[:1].clone()
    s.v, s.w, s.cut = s.v * 0, s.w * 0, s.cut * 0
    for _ in range(20):
        s.tick(rest)
    snap = {k: v.clone() for k, v in vars(s).items() if torch.is_tensor(v) and v.shape[:1] == (N,)}
    axis = torch.eye(3)[WAYS[name][0]] * WAYS[name][1]
    mu, sd = torch.zeros(KEYS, ACT), torch.full((KEYS, ACT), 0.5)
    for it in range(ROUNDS):
        g = mu + sd * torch.randn(2 * N, KEYS, ACT)
        g[:, 0] = 0
        plan = g.view(N, 2, KEYS, ACT)
        for k, v in snap.items():
            setattr(s, k, v.clone())
        score, film = torch.zeros(N, 2), []
        for i in range(TICKS):
            u = i / (TICKS - 1) * (KEYS - 1)
            k = min(int(u), KEYS - 2)
            s.tick(s.action_to_target((plan[:, :, k] * (1 - u + k) + plan[:, :, k + 1] * (u - k)).clamp(-1, 1)))
            X, Q, V, W = s.robots()
            head = s.head()[..., 2]
            want = 1.6 - 1.4 * min(1.0, i / (TICKS - 40))
            lie = qrot(Q[:, :, 1], axis.expand(N, 2, 3))[..., 2]
            speed = V.square().sum(-1).mean(-1).clamp(max=25)
            score -= (head - want).abs() + 0.5 * speed - 0.5 * (i > TICKS - 50) * lie
            if it == ROUNDS - 1 and i % EVERY == 0:
                film.append([t.clone().flatten(0, 1) for t in (X, Q, s.target, s.bend, V.norm(dim=-1).amax(-1), head, s.blades()[1][..., 2].amin(-1))])
        score = score.nan_to_num(-1e9).flatten()
        best = score.topk(2 * N // 8 if it == ROUNDS - 1 else 2 * N // 20).indices
        e = g[best[:2 * N // 20]]
        mu, sd = 0.2 * mu + 0.8 * e.mean(0), (0.2 * sd + 0.8 * e.std(0)).clamp_min(0.05)
        if it % 5 == 0:
            print(f"{name} {seed}: round {it}, average miss {-score[best].mean() / TICKS:.2f} ({time.time() - t0:.0f} s)", flush=True)
    X, Q, Tg, bend, sp, head, tip = (torch.stack([m[c][best] for m in film]).flatten(0, 1) for c in range(7))
    calm = (sp < 1.5) & ~((head > 1.35) & (X[:, 0, 2] > 0.75)) & (tip > -0.02)      # no blade under the floor
    # spread the picks evenly over height, so no stage of the way down is rare
    band = (head / 0.15).long().clamp_min(0)
    share = calm.float() / torch.bincount(band[calm], minlength=int(band.max()) + 1).clamp_min(1)[band]
    e = torch.multinomial(share, KEEP, replacement=True)
    print(f"{name} {seed}: average miss {-score[best].mean() / TICKS:.2f}, lying at the end {lie.flatten()[best].mean():.2f}, blade under the floor "
          f"{(tip <= -0.02).float().mean():.1%}, calm poses by head height (0.15 m steps) {torch.bincount(band[calm]).tolist()} ({time.time() - t0:.0f} s)", flush=True)
    X = X[e] - torch.cat((X[e, :1, :2], torch.zeros_like(X[e, :1, :1])), -1)
    return [t.numpy() for t in (X, Q[e], Tg[e], bend[e])]


def main():
    file = Path(sys.argv[1]) if len(sys.argv) > 1 else FILE
    jobs = [(name, seed) for seed in range(SEEDS) for name in WAYS]
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        found = pool.map(search, jobs, chunksize=1)
    bank = {k: torch.cat([torch.from_numpy(f[i]) for f in found]) for i, k in enumerate(("x", "q", "t", "bend"))}
    assert all(torch.isfinite(v).all() for v in bank.values())
    bank["v"] = bank["w"] = torch.zeros_like(bank["x"])
    torch.save({k: v.clone() for k, v in bank.items()}, file)
    print(f"{len(bank['x'])} poses in {file}")


if __name__ == "__main__":
    main()
