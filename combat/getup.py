"""Evolve ways of getting up, and keep snapshots from along the way.

Balancing half way up is easy to practise only if you ever get half way up. An
evolutionary search (cross-entropy over joint-target keyframes) finds get-up moves
from several lying poses; training then starts some fights at random moments of
those moves. Only the starting poses come from here: every action the fighters
take is still their own, learned by RL.

    ./run.sh getup          writes runs/getup_moves.pt (a few minutes)
"""
import math
import time
from pathlib import Path
import torch
from .sim import Sim, ACT, NB, qmul, qrot

N, KEYS, TICKS, ROUNDS, EVERY, KEEP = 2048, 11, 210, 26, 6, 1024
FILE = Path("runs/getup_moves.pt")


@torch.no_grad()
def main():
    d = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.12, 0)
    torch.manual_seed(0)
    s = Sim(N, d)
    h = math.pi / 4
    lying = dict(back=(math.cos(h), 0, -math.sin(h), 0), front=(math.cos(h), 0, math.sin(h), 0),
                 left=(math.cos(h), -math.sin(h), 0, 0), right=(math.cos(h), math.sin(h), 0, 0))
    lying = {k: (s.stand_x, s.stand_q, torch.tensor(v, device=d)) for k, v in lying.items()}
    low = (s.odd_x[:, 1, 2] < 0.45).nonzero()[:4, 0].tolist()       # and four random sprawls
    lying |= {f"sprawl {i}": (s.odd_x[j], s.odd_q[j], torch.tensor([1., 0, 0, 0], device=d)) for i, j in enumerate(low)}
    names, bank = list(lying), {k: [] for k in ("x", "q", "v", "w", "t")}
    rest = s.action_to_target(torch.zeros(N, 2, ACT, device=d))
    for a in range(0, len(names), 2):
        pair, t0 = names[a:a + 2], time.time()
        s.reset(torch.ones(N, dtype=torch.bool, device=d), 0.0)
        xs, qs = [], []
        for r, name in enumerate(pair):
            x, q, turn = lying[name]
            x = qrot(turn.expand(NB, 4), x.view(NB, 3) - x.view(NB, 3).mean(0))
            x[:, 2] += 0.9
            x[:, 0] += 7 * r - 3.5
            xs.append(x)
            qs.append(qmul(turn.expand(NB, 4), q.view(NB, 4)))
        s.x, s.q = torch.cat(xs).expand(N, -1, -1).clone(), torch.cat(qs).expand(N, -1, -1).clone()
        s.v, s.w, s.cut = s.v * 0, s.w * 0, s.cut * 0
        for _ in range(100):
            s.tick(rest)
        snap = {k: getattr(s, k).clone() for k in ("x", "q", "v", "w", "cut", "cool", "down", "foot", "target", "beaten", "sealed")}
        mu, sd = torch.zeros(2, KEYS, ACT, device=d), torch.full((2, KEYS, ACT), 0.7, device=d)
        for it in range(ROUNDS):
            g = mu + sd * torch.randn(N, 2, KEYS, ACT, device=d)
            for k, v in snap.items():
                setattr(s, k, v.clone())
            score, stood, film = torch.zeros(N, 2, device=d), torch.zeros(N, 2, device=d), []
            for i in range(TICKS):
                u = i / (TICKS - 1) * (KEYS - 1)
                k = min(int(u), KEYS - 2)
                if it == ROUNDS - 1 and i % EVERY == 0:
                    film.append((*s.robots(), s.target))
                s.tick(s.action_to_target((g[:, :, k] * (1 - u + k) + g[:, :, k + 1] * (u - k)).clamp(-1, 1)))
                X, _, V, _ = s.robots()
                head, hips = s.head()[..., 2], X[:, :, 0, 2]
                late = i / TICKS + 3 * (i > TICKS - 40)
                # up and steady: no pay for leaping
                score += late * (head.clamp(max=1.6) + hips.clamp(max=0.95) - 0.5 * (head - 1.7).clamp_min(0)
                                 - 0.05 * V[:, :, 1].square().sum(-1).clamp(max=20))
                stood += (i >= TICKS - 25) * ((head > 1.35) & (head < 1.75) & (hips > 0.75))
            best = score.nan_to_num(-1e9).topk(48, 0).indices
            for r in (0, 1):
                e = g[best[:, r], r]
                mu[r], sd[r] = 0.2 * mu[r] + 0.8 * e.mean(0), (0.2 * sd[r] + 0.8 * e.std(0)).clamp_min(0.05)
        for r, name in enumerate(pair):
            good = (stood[:, r] >= 24).nonzero()[:, 0]
            print(f"{name}: {len(good)} of {N} tries end standing ({time.time() - t0:.0f} s)", flush=True)
            if len(good) < 40:
                continue
            e, f = good[torch.randint(len(good), (KEEP,), device=d)], torch.randint(len(film), (KEEP,), device=d)
            X, Q, V, W, Tg = (torch.stack([m[c][:, r] for m in film])[f, e] for c in range(5))
            X = X - torch.cat((X[:, :1, :2], torch.zeros_like(X[:, :1, :1])), -1)
            for k, v in zip(bank, (X, Q, V, W, Tg)):
                bank[k].append(v.cpu())
    bank = {k: torch.cat(v) for k, v in bank.items()}
    assert all(torch.isfinite(v).all() for v in bank.values())
    torch.save(bank, FILE)
    print(f"{len(bank['x'])} snapshots in {FILE}")


if __name__ == "__main__":
    main()
