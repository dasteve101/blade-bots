"""How often does every kept fighter beat every other? For the win rate chart in the game.

    python -m combat.winrates [--jobs 8]

Plays FIGHTS fights between every two of them, red and blue of every kept generation, on the processor beside training,
by the rules of the published game: upright, whole, face to face, no random moves, a minute at most. Half are played in
each other's place. Then it waits for the next generation to be kept, and plays that against all the others.

Whole batches go into runs/main/fights.jsonl as they finish, so it can be stopped at any time. All pairs get some fights
before any gets them all. The local viewer shows how far they are. The public site shows runs/main/winrates.json, which
starts with everything up to FIRST and then gets each generation once all its fights are done.
"""
import argparse
import json
import multiprocessing as mp
import queue
import time
from collections import defaultdict
from pathlib import Path

import torch

from .env import FightEnv
from .policy import has_ankles, stack_fighters
from .train import milestone

RUN = Path(__file__).resolve().parent.parent / "runs" / "main"
FIGHTS, BATCH, LEVELS, SLOTS = 1000, 50, (100, 300, 1000), 256       # levels: all pairs reach one before any goes on to the next; slots: fights going on at once in each process
LOG, TABLE = "fights.jsonl", "winrates.json"
FIRST = 25000                                               # the site gets no chart before one that goes up to this generation


def generations(run=RUN):
    return [g for g in sorted(int(p.stem.split("_")[1]) for p in run.glob("ckpt_*.pt")) if milestone(g)]


def load(run, gen):
    return torch.load(run / f"ckpt_{gen:06d}.pt", map_location="cpu", weights_only=True)["brains"]


def place(env, new):
    """Start the masked fights over as the published game does: 3.5 to 5.5 m apart."""
    s = env.sim
    env.reset(new)
    hips = s.robots()[0][:, :, 0, :2]
    mid, apart = hips.mean(1), hips[:, 1] - hips[:, 0]
    was = apart.norm(dim=-1, keepdim=True)
    gap = 3.5 + 2 * torch.rand_like(was)
    room = lambda g: s.arena[:, None] - 0.8 - g / 2
    at = mid * room(gap) / room(was)
    to = torch.stack((at - apart / was * gap / 2, at + apart / was * gap / 2), 1)
    move = torch.cat((to - hips, torch.zeros_like(hips[..., :1])), -1)[:, :, None].expand(-1, -1, s.x.shape[1] // 2, -1).flatten(1, 2)
    s.x = torch.where(new[:, None, None], s.x + move, s.x)


def work(run, tasks, results, seed, slots, compile):
    """Play batches (a, b, k) from the queue, a and b being (generation, colour), until it hands out None."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env = FightEnv(slots, "cpu", compile=compile, noise=0.6)
    s = env.sim
    s.small = s.odd_start = s.practice = s.one_leg = s.tilted = s.turned = 0.0
    brains, left, tally = {}, [], {}                         # fights waiting to start; [a won, b won, drawn] of batches going on
    fight, who = [None] * slots, torch.full((slots, 2), -1)
    ids, more = [], True

    def brain(f):
        if f not in brains:
            state = load(run, f[0])
            brains[f] = len(ids)
            ids.append((stack_fighters([(state, f[1])], "cpu"), has_ankles(state)))
        return brains[f]

    new = torch.ones(slots, dtype=torch.bool)
    with torch.no_grad():
        while True:
            for i in new.nonzero().flatten().tolist():
                while not left and more:
                    try:
                        t = tasks.get(block=all(f is None for f in fight))      # with nothing going on, wait for work
                    except queue.Empty:
                        break
                    if t is None:
                        more = False
                    else:
                        left, tally[t] = [t] * BATCH, [0, 0, 0]
                fight[i] = left.pop() if left else None
                if fight[i]:
                    a, b, k = fight[i]
                    for seat, f in enumerate((b, a) if k % 2 else (a, b)):
                        who[i, seat] = brain(f)
                        s.locked[i, seat] = not ids[who[i, seat]][1]
                else:
                    who[i] = -1
            if not more and not tally:
                return
            place(env, new)
            seen, act = env.obs(), None
            for f in who.unique().tolist():
                if f >= 0:
                    m = who == f
                    out = ids[f][0].act(seen[m][None], sample=False)[0]
                    act = seen.new_zeros(slots, 2, out.shape[-1]) if act is None else act
                    act[m] = out
            info = env.step(act)[2]
            new = info["decided"].clone()
            for i in new.nonzero().flatten().tolist():
                t = fight[i]
                if t is None:
                    continue
                won = info["won"][i].tolist()
                if t[2] % 2:
                    won.reverse()
                tally[t][0 if won[0] else 1 if won[1] else 2] += 1
                if sum(tally[t]) == BATCH:
                    results.put((t, tally.pop(t)))
            new |= torch.tensor([f is None for f in fight])


def read(run=RUN):
    """{(a, b): {k: [a won, b won, drawn]}}"""
    done = defaultdict(dict)
    if (run / LOG).exists():
        for line in (run / LOG).read_text().splitlines():
            try:
                a, b, k, won = json.loads(line)
            except ValueError:                               # cut short when it was stopped
                continue
            done[tuple(a), tuple(b)][k] = won
    return done


def fighters(gens, run=RUN):
    """Red and blue of each generation, as (generation, colour). They were one brain at first: then both are its red."""
    apart = {g: load(run, g)["log_std"].shape[0] > 1 for g in gens}
    return {(g, c): (g, c if apart[g] else 0) for g in gens for c in (0, 1)}


def table(done, same):
    """What the chart reads. Rows and columns go red, blue of the first generation, red, blue of the next, ..."""
    who = list(same)
    won, fights = [[0] * len(who) for _ in who], [[0] * len(who) for _ in who]
    for i, f in enumerate(who):
        for j, g in enumerate(who):
            a, b = same[f], same[g]
            r = done.get((min(a, b), max(a, b)), {}).values()
            w, l, d = (sum(x[n] for x in r) for n in range(3))
            fights[i][j] = w + l + d
            # a fighter against itself has won and lost each decided fight: count it as half
            won[i][j] = (w + l) / 2 if a == b else w if a < b else l
    return dict(gens=sorted({g for g, _ in who}), won=won, fights=fights, aim=FIGHTS)


def write(path, data):
    new = path.with_suffix(".new")
    new.write_text(json.dumps(data, separators=(",", ":")))
    new.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--slots", type=int, default=SLOTS)
    ap.add_argument("--run", type=Path, default=RUN)
    ap.add_argument("--gens", type=int, nargs="*", help="only these generations, then stop")
    ap.add_argument("--fights", type=int, default=FIGHTS)
    a = ap.parse_args()
    ctx = mp.get_context("spawn")
    tasks, results = ctx.Queue(maxsize=2 * a.jobs), ctx.Queue()
    seed = int(time.time())
    crew = [ctx.Process(target=work, args=(a.run, tasks, results, seed + k, a.slots, a.compile), daemon=True) for k in range(a.jobs)]
    for p in crew:
        p.start()
    done, given, gens, plan, shown, t0 = read(a.run), set(), [], [], [], time.time()
    log = open(a.run / LOG, "a")
    if log.tell() and not (a.run / LOG).read_text().endswith("\n"):
        log.write("\n")
    while True:
        now = a.gens or generations(a.run)
        if now != gens:
            gens, same = now, fighters(now, a.run)
            f = sorted(set(same.values()))
            pairs = [(x, y) for i, x in enumerate(f) for y in f[i:]]
            todo = [(next(n for n, l in enumerate(LEVELS) if (k + 1) * BATCH <= l), pair, k) for pair in pairs for k in range(a.fights // BATCH)
                    if k not in done[pair] and (*pair, k) not in given]
            plan = [(*pair, k) for _, pair, k in sorted(todo, reverse=True) if (*pair, k) not in plan] + plan      # taken from the end
            print(f"{time.strftime('%F %T')} {len(gens)} generations, {len(f)} different brains, {len(pairs)} pairs, {len(plan) * BATCH} fights to go", flush=True)
        while plan:
            try:
                tasks.put_nowait(plan[-1])
            except queue.Full:
                break
            given.add(plan.pop())
        try:
            t, won = results.get(timeout=5)
            log.write(json.dumps([*t, won]) + "\n")
            log.flush()
            done[t[:2]][t[2]] = won
        except queue.Empty:
            pass
        if not all(p.is_alive() for p in crew):
            raise SystemExit("a process died")
        ready = gens                                         # the newest generation whose fights are done, and all before it
        while ready and min(len(done[p]) for p in pairs if max(p)[0] <= ready[-1]) * BATCH < a.fights:
            ready = ready[:-1]
        if ready != shown:
            shown = ready
            if ready and (a.gens or ready[-1] >= FIRST):
                write(a.run / TABLE, table(done, {f: b for f, b in same.items() if f[0] in ready}))
            print(f"{time.strftime('%F %T')} all fights are done up to generation {ready[-1] if ready else None} ({time.time() - t0:.0f} s)", flush=True)
        if a.gens and ready == gens:
            return


if __name__ == "__main__":
    main()
