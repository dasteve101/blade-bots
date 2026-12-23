"""Evolve ways of lying down gently, and keep calm poses from along the way.

Getting up is easiest to learn backwards: first from a slight crouch, then from a
deep one, from sitting, and at last from flat on the floor. An evolutionary search
(cross-entropy over joint-target keyframes) finds slow ways down to the back, front
and either side; training starts some robots in poses from those, at rest. Only the
starting poses come from here: every action the fighters take is still their own,
learned by RL.

    ./run.sh getup          writes runs/getup_moves.pt (a few minutes)
"""
import time
from pathlib import Path
import torch
from .sim import Sim, ACT, qrot

N, KEYS, TICKS, ROUNDS, EVERY, KEEP = 2048, 12, 270, 30, 4, 1500
FILE = Path("runs/getup_moves.pt")
WAYS = dict(back=(0, 1.), front=(0, -1.), left=(1, -1.), right=(1, 1.))   # which trunk axis ends up pointing up


@torch.no_grad()
def main():
    d = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.12, 0)
    torch.manual_seed(0)
    s = Sim(N, d)
    names, bank = list(WAYS), {k: [] for k in ("x", "q", "t")}
    rest = s.action_to_target(torch.zeros(N, 2, ACT, device=d))
    s.reset(torch.ones(N, dtype=torch.bool, device=d), 0.0)
    X0 = s.robots()[0][:, :, 0]
    # everybody starts from the same spot, well apart
    s.x = (s.x.view(N, 2, -1, 3) - X0[:, :, None] * s.x.new_tensor([1, 1, 0.])).flatten(1, 2)
    s.x[:, :10, 0] -= 3.5
    s.x[:, 10:, 0] += 3.5
    s.x[:], s.q[:] = s.x[:1].clone(), s.q[:1].clone()
    s.v, s.w, s.cut = s.v * 0, s.w * 0, s.cut * 0
    for _ in range(20):
        s.tick(rest)
    snap = {k: getattr(s, k).clone() for k in ("x", "q", "v", "w", "cut", "cool", "down", "foot", "target", "beaten", "sealed")}
    for a in range(0, len(names), 2):
        pair, t0 = names[a:a + 2], time.time()
        axis = torch.stack([torch.eye(3, device=d)[WAYS[n][0]] * WAYS[n][1] for n in pair])
        mu, sd = torch.zeros(2, KEYS, ACT, device=d), torch.full((2, KEYS, ACT), 0.5, device=d)
        for it in range(ROUNDS):
            g = mu + sd * torch.randn(N, 2, KEYS, ACT, device=d)
            g[:, :, 0] = 0
            for k, v in snap.items():
                setattr(s, k, v.clone())
            score, film = torch.zeros(N, 2, device=d), []
            for i in range(TICKS):
                u = i / (TICKS - 1) * (KEYS - 1)
                k = min(int(u), KEYS - 2)
                s.tick(s.action_to_target((g[:, :, k] * (1 - u + k) + g[:, :, k + 1] * (u - k)).clamp(-1, 1)))
                X, Q, V, W = s.robots()
                head = s.head()[..., 2]
                want = 1.6 - 1.4 * min(1.0, i / (TICKS - 40))
                lie = qrot(Q[:, :, 1], axis.expand(N, 2, 3))[..., 2]
                speed = V.square().sum(-1).mean(-1).clamp(max=25)
                score -= (head - want).abs() + 0.5 * speed - 0.5 * (i > TICKS - 50) * lie
                if it == ROUNDS - 1 and i % EVERY == 0:
                    film.append((X, Q, s.target, V.norm(dim=-1).amax(-1), head))
            best = score.nan_to_num(-1e9).topk(256 if it == ROUNDS - 1 else 48, 0).indices
            for r in (0, 1):
                e = g[best[:48, r], r]
                mu[r], sd[r] = 0.2 * mu[r] + 0.8 * e.mean(0), (0.2 * sd[r] + 0.8 * e.std(0)).clamp_min(0.05)
        for r, name in enumerate(pair):
            X, Q, Tg, sp, head = (torch.stack([m[c][best[:, r], r] for m in film]).flatten(0, 1) for c in range(5))
            calm = (sp < 1.5) & ~((head > 1.35) & (X[:, 0, 2] > 0.75))
            # spread the picks evenly over height, so no stage of the way down is rare
            band = (head / 0.15).long()
            share = calm.float() / torch.bincount(band[calm], minlength=int(band.max()) + 1).clamp_min(1)[band]
            e = torch.multinomial(share, KEEP, replacement=True)
            print(f"{name}: average miss {-score[best[:48, r], r].mean() / TICKS:.2f}, calm poses by head height (0.15 m steps) "
                  f"{torch.bincount(band[calm]).tolist()} ({time.time() - t0:.0f} s)", flush=True)
            X = X[e] - torch.cat((X[e, :1, :2], torch.zeros_like(X[e, :1, :1])), -1)
            for k, v in zip(bank, (X, Q[e], Tg[e])):
                bank[k].append(v.cpu())
    bank = {k: torch.cat(v) for k, v in bank.items()}
    assert all(torch.isfinite(v).all() for v in bank.values())
    bank["v"] = bank["w"] = torch.zeros_like(bank["x"])
    torch.save({k: v.clone() for k, v in bank.items()}, FILE)
    print(f"{len(bank['x'])} poses in {FILE}")


if __name__ == "__main__":
    main()
