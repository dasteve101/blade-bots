"""PPO self-play. Physics, rollouts and learning all stay on the GPU.

Stage 1 (default): one brain controls both robots and learns by fighting itself.
Stage 2 (--rivals): red and blue become separate networks that only learn from
their own side of the fight. A quarter of the fights are against old snapshots,
so neither side can win by forgetting how to beat earlier styles.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from .env import GAMMA, DT, FightEnv, OBS_DIM, ACT_DIM, REASONS
from .policy import KINDS, TOLD, Brains, Nudges, actor_params, stack_fighters, grow, grow_opt, has_ankles
from .scripted import Croucher
from .sim import CHUNK, DOWN_TRAIN, MAIMED, SMALL_SHARE, TICK, TILTED, TURNED

FIRST_FALL = 0.4     # lessons 1 and 2: this many seconds on the floor loses, so balance comes first


def save(path, brains, opt, meta):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(brains={k: v.detach().cpu() for k, v in brains.state_dict().items()},
                    opt=opt.state_dict() if opt else None, meta=meta), tmp)
    tmp.replace(path)


RECENT = 10          # newest snapshots kept to spar against, on top of the milestones


def milestone(it):
    """Generations worth keeping for good: every 100 up to 1000, every 1000 up to 10000, then every 5000."""
    return it % (100 if it <= 1000 else 1000 if it <= 10000 else 5000) == 0


def number(path):
    return int(path.stem.split("_")[1])


def tidy(out):
    """Keep the milestones in the run and the newest snapshots in sparring/; return all, oldest first."""
    spar = out / "sparring"
    spar.mkdir(exist_ok=True)
    for f in out.glob("ckpt_*.pt"):
        if not milestone(number(f)):
            f.replace(spar / f.name)
    for f in sorted(spar.glob("ckpt_*.pt"))[:-RECENT]:
        f.unlink()
    return sorted([*out.glob("ckpt_*.pt"), *spar.glob("ckpt_*.pt")], key=number)


TRUST = 0.95    # when judging moves: how far to rely on what really followed (1) rather than on the critic's guess a step later (0)
PARTS = 4       # pieces a learning step is worked through in, to save memory


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--opponents", type=int, default=8, help="how many other fighters to face at a time")
    ap.add_argument("--scripted", action="store_true", help="the scripted croucher may be one of them")
    ap.add_argument("--style", choices=("stab", "kick"), help="raise a specialist to spar against")
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--iters", type=int, default=1_000_000)
    ap.add_argument("--until", type=int, default=0, help="stop at this generation")
    ap.add_argument("--minutes", type=float, default=0, help="stop after this long (0 = until Ctrl-C)")
    ap.add_argument("--rivals", action="store_true", help="separate red and blue networks")
    ap.add_argument("--spread", type=float, default=0.3, help="size of an untrained brain's random commands")
    ap.add_argument("--practice", type=float, default=None, help="share of fights that are get-up practice")
    ap.add_argument("--bound", type=float, default=0.03, help="pull on commands beyond the joint range")
    ap.add_argument("--gamma", type=float, default=GAMMA)
    ap.add_argument("--foresight", type=float, default=TRUST, help="as TRUST, but for the critic's own lessons: nearer 1, it learns more from what really came later")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--entropy", type=float, default=0.0005)
    ap.add_argument("--kl", type=float, default=0.02, help="how far behaviour may move in one generation (KL divergence)")
    ap.add_argument("--smooth", type=float, default=0.0, help="seconds the random part of a move lasts, for half the robots (0 = fresh at every step)")
    ap.add_argument("--std-end", type=float, default=0.16, help="final exploration noise")
    ap.add_argument("--std-decay", type=float, default=300, help="million samples over which noise shrinks")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--vram", type=float, default=0.10, help="max fraction of GPU memory")
    ap.add_argument("--half", action="store_true", help="learn with half-precision matrix maths; weights, physics and fights stay in full")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoints in the run")
    a = ap.parse_args()

    if a.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("No GPU visible to PyTorch; start this through ./run.sh train")
        torch.cuda.set_per_process_memory_fraction(a.vram, a.device)
    dev = a.device
    out = Path("runs") / a.run
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pt"

    P = 2 if a.rivals else 1
    it0, steps, lr, opt_state, reach, lesson = 0, 0, a.lr, None, [0.05, 0.05], 1
    brains = Brains(P, a.spread).to(dev)
    if latest.exists() and not a.fresh:
        ck = torch.load(latest, map_location=dev, weights_only=True)
        it0, steps, lr = ck["meta"]["iter"], ck["meta"]["steps"], ck["meta"]["lr"]
        reach = ck["meta"].get("reach", reach)
        if not isinstance(reach, list):                 # one for both colours, up to about generation 32,600, when red had been left behind
            reach = [min(reach, 0.5), reach]
        lesson = ck["meta"].get("lesson", 1)
        sd = grow(ck["brains"])
        P0 = sd["log_std"].shape[0]
        if P0 == 2:
            P, brains = 2, Brains(2).to(dev)       # once forked, stay forked
        elif P == 2:
            print("forking the shared brain into red and blue")
            sd = {k: v if k == "count" else v.repeat(2, *[1] * (v.dim() - 1)) for k, v in sd.items()}
        brains.load_state_dict(sd)
        opt_state = ck["opt"] if P0 == P else None
        print(f"resumed at iteration {it0}, {steps/1e6:.0f}M steps")
    opt = torch.optim.Adam(brains.parameters(), lr=lr, eps=1e-5)
    if opt_state:
        opt.load_state_dict(grow_opt(opt_state, brains))
    # Small gradients would vanish in half precision, so they are worked out scaled up. A step that overflows is left out.
    scaler = torch.amp.GradScaler(a.device.split(":")[0], init_scale=1024.0, enabled=a.half)
    print(f"{P} brain(s), {actor_params(brains.state_dict())/1e3:.0f}k actor parameters each", flush=True)

    N, T = a.envs, a.horizon
    env = FightEnv(N, dev, down_limit=DOWN_TRAIN)
    env.style = a.style
    moves = Path("runs/getup_moves.pt")
    if moves.exists():
        env.sim.add_moves(torch.load(moves, weights_only=True))
    if a.practice is not None:
        env.sim.practice = a.practice
    full_rules = env.down_limit, env.sim.odd_start, env.sim.practice

    def set_lesson(n):
        """1: stay on your feet. 2: fight. 3: the real rules, awkward starts and getting up."""
        env.down_limit, env.sim.odd_start, env.sim.practice = full_rules if n == 3 else (FIRST_FALL, 0.0, 0.0)
        env.poise = 0.12 if n == 1 else 0.0
        env.finish = n == 3
        env.sim.small = SMALL_SHARE if n == 3 else 0.0
        env.sim.maimed[:int(MAIMED * a.envs)] = n == 3        # between the newest red and blue
        env.sim.tilted, env.sim.turned = (TILTED, TURNED) if n == 3 else (0.0, 0.0)
    set_lesson(lesson)
    env.sim.reach = torch.tensor(reach, device=dev)
    falls, cuts = 1.0, 0.0                              # running share of fights lost by falling, parts cut per fight
    env.t = torch.randint(0, env.max_steps // 2, (N,), device=dev).float()

    # The last quarter of envs face frozen snapshots: G groups, alternating side.
    G = a.opponents
    ng = N // 4 // G
    if it0 == 0:                                        # keep the untouched random brain as generation 0
        o = env.obs().transpose(0, 1)
        brains.update_norm(o if P == 2 else o.flatten(0, 1).unsqueeze(0))
        save(out / "ckpt_000000.pt", brains, None, dict(iter=0, steps=0, lr=lr, lesson=1, reach=reach, rivals=P == 2))
    pool = tidy(out)
    frozen = None
    start = N - G * ng
    env.sim.steep[:start] = True                        # older fighters cannot get up, so theirs start leaning less
    rows = torch.arange(start, N, device=dev).view(G, ng)
    side = torch.arange(G, device=dev) % 2
    learn = torch.ones(N, 2, device=dev)
    croucher, low = Croucher(env.sim), None              # low: the group that faces it, if it is drawn

    foe = torch.zeros(N, 2, TOLD - 2, device=dev)        # what each robot faces, for the critic
    foe[..., 0] = 1
    told = lambda: pack(torch.cat((env.clock(), foe), -1))

    def draw_opponents():
        # every saved generation, from the untrained first to the newest, every specialist and the croucher are equally likely
        nonlocal low
        fixed = sorted((out / "specialists").glob("*.pt"))
        every = pool + fixed + [None] * a.scripted          # None: the croucher
        who = random.sample(every, G) if len(every) >= G else random.choices(pool, k=G)      # the place decides whether it plays red or blue
        was, low = low, who.index(None) if None in who else None
        if was != low:                                      # it starts from its own stance, so those fights begin again
            again = torch.zeros(N, dtype=torch.bool, device=dev)
            env.sim.steady[:] = False
            for g in (was, low):
                if g is not None:
                    again[rows[g]] = True
            if low is not None:
                env.sim.steady[rows[low], low % 2] = True
            env.reset(again)
        # any brain will do where the croucher plays
        picks = [(torch.load(f or pool[-1], map_location=dev, weights_only=True)["brains"], g % 2) for g, f in enumerate(who)]
        for g, (saved, _) in enumerate(picks):              # fighters from before there were ankles, and the croucher, have rigid feet
            env.sim.locked[rows[g], g % 2] = g == low or not has_ankles(saved)
            kind = "croucher" if g == low else "specialist" if who[g] in fixed else "older"
            foe[rows[g]] = 0
            foe[rows[g], :, KINDS.index(kind)] = 1
            if kind == "older":
                foe[rows[g], :, -1] = number(who[g]) / it
        return stack_fighters(picks, dev)

    pack = (lambda t: t.transpose(0, 1)) if P == 2 else (lambda t: t.transpose(0, 1).flatten(0, 1).unsqueeze(0))
    unpack = (lambda t: t.transpose(0, 1)) if P == 2 else (lambda t: t.view(2, N, *t.shape[2:]).transpose(0, 1))
    B = N * 2 // P
    buf = dict(obs=torch.zeros(T, P, B, OBS_DIM, device=dev), told=torch.zeros(T, P, B, TOLD, device=dev), act=torch.zeros(T, P, B, ACT_DIM, device=dev),
               logp=torch.zeros(T, P, B, device=dev), val=torch.zeros(T + 1, P, B, device=dev),
               live=torch.zeros(T, P, B, device=dev), rew=torch.zeros(T, P, B, device=dev), done=torch.zeros(T, P, B, device=dev))

    def logp_of(mu, std, act):
        return (-0.5 * ((act - mu) / std).square() - std.log() - 0.5 * math.log(2 * math.pi)).sum(-1)

    # Half the robots, so that smooth meets smooth, jitter meets jitter and each meets the other equally often. Each move by
    # itself is still a plain normal draw, which is what the update takes it for (as in "Colored Noise in PPO", 2024).
    nudges = None
    if a.smooth > 0:
        n_ = torch.arange(N, device=dev)
        nudges = Nudges(pack(torch.stack((n_ // 2 % 2 == 0, n_ // 4 % 2 == 0), 1)[..., None]), a.smooth, TICK, CHUNK)

    fast = (lambda f: torch.compile(f, dynamic=False)) if a.device.startswith("cuda") else lambda f: f

    def tally(stat, risen, info, speed, squats):
        """Adds a decision's events to the round's. squats (G,): 1 for the group that faces the croucher, counted apart."""
        new, i = [torch.zeros((), device=dev)] * 30, {k: v[:start] for k, v in info.items()}
        d = i["decided"].float()
        new[:5] = [d.sum(), (d * i["length"]).sum(), (d * i["won"][:, 0]).sum(), (d * i["won"][:, 1]).sum(), (d * i["lost_parts"].sum(-1)).sum()]
        new[9:15] = [(i["reason"] == k).sum() for k in range(1, 7)]
        fd, fw, s_ = info["decided"][rows], info["won"][rows], side[:, None].expand(G, ng)[..., None]
        for k, won in ((6, 1 - s_), (7, s_)):
            x = (fd & fw.gather(-1, won).squeeze(-1)).float().sum(-1)
            new[k], new[k + 19] = (x * (1 - squats)).sum(), (x * squats).sum()
        new[8] = speed.norm(dim=-1).mean() / T
        new[15:17], new[21:25] = [i["stood"].sum(), i["fell"].sum()], [i["kicks"].sum(), i["arrive"].sum(), (i["arrive"] * i["pace"]).sum(), i["stabs"].sum()]
        new[27:30] = [i["joules"].sum() / 2, i["fresh"].sum() * DT, i["blocks"].sum()]
        return stat + torch.stack([x.float() for x in new]), risen + torch.stack([i[k].float().sum(0) for k in ("rose", "counted", "made", "tried")])
    tally, squatting = fast(tally), fast(croucher.act)
    squats = torch.zeros(G, device=dev)

    trend = [0.6, 0.6]                                  # running share of get-up practice that succeeds, red and blue
    log = open(out / "metrics.jsonl", "a")
    t_start = time.time()
    it = it0
    try:
        for it in range(it0 + 1, (a.until or it0 + a.iters) + 1):
            t0 = time.time()
            if pool and (frozen is None or it % 10 == 0):
                frozen = draw_opponents()
                learn[:] = 1
                for g in range(G):
                    learn[rows[g], g % 2] = 0
                    squats[g] = g == low
            # shrink exploration so the fighters learn real swings, not lucky jitter
            brains.std_cap = a.std_end + (0.5 - a.std_end) * max(0.0, 1 - steps / (a.std_decay * 1e6))
            stat, risen = torch.zeros(30, device=dev), torch.zeros(4, 2, device=dev)
            with torch.no_grad():
                for t in range(T):
                    o = env.obs()
                    po = pack(o)
                    if t % 4 == 0:
                        brains.update_norm(po)
                    no = brains.norm(po)
                    mu, std = brains.actor(no), brains.std()
                    act = mu + std * (nudges.draw() if nudges else torch.randn_like(mu))
                    buf["obs"][t], buf["act"][t] = no, act
                    buf["logp"][t] = logp_of(mu, std, act)
                    buf["told"][t] = told()
                    buf["val"][t] = brains.value(no, buf["told"][t])
                    ea = unpack(act).clone()
                    if frozen is not None:
                        fo = o[rows, side[:, None].expand(G, ng)]
                        fa = frozen.act(fo, sample=False)
                        if low is not None:
                            fa[low] = squatting(fo[low][None], env.t[rows[low]][None] * DT)[0]
                        ea[rows, side[:, None].expand(G, ng)] = fa
                    buf["live"][t] = pack((~env.sim.beaten).float())   # a beaten robot has nothing to learn
                    r, end, info = env.step(ea)
                    buf["rew"][t] = pack(r)
                    buf["done"][t] = pack(info["over"].float())
                    info.pop("events")
                    stat, risen = tally(stat, risen, info, env.sim.v[:, 0, :2], squats)
                    env.reset(end)
                buf["val"][T] = brains.value(brains.norm(pack(env.obs())), told())
                adv = torch.zeros(T, P, B, device=dev)
                ret = torch.zeros_like(adv)
                g_ = far = 0
                for t in reversed(range(T)):
                    nt = 1 - buf["done"][t]
                    delta = buf["rew"][t] + a.gamma * nt * buf["val"][t + 1] - buf["val"][t]
                    g_ = delta + a.gamma * TRUST * nt * g_
                    far = delta + a.gamma * a.foresight * nt * far
                    adv[t], ret[t] = g_, far + buf["val"][t]
                w = pack(learn)[None] * buf["live"]
            t1 = time.time()

            flat = lambda x: x.transpose(0, 1).flatten(1, 2)
            F_ = {k: flat(v) for k, v in dict(obs=buf["obs"], told=buf["told"], act=buf["act"], logp=buf["logp"], adv=adv, ret=ret, w=w).items()}
            with torch.no_grad():
                sw = F_["w"].sum(1, keepdim=True)
                m = (F_["adv"] * F_["w"]).sum(1, keepdim=True) / sw
                sd_ = (((F_["adv"] - m).square() * F_["w"]).sum(1, keepdim=True) / sw).sqrt()
                F_["adv"] = (F_["adv"] - m) / (sd_ + 1e-6)
            M = T * B
            mb = M // a.minibatches
            step = max(1, mb // 64)                          # few different sizes, so that memory can be used again
            kls, vls, brain = [], [], torch.arange(P, device=dev)[:, None]
            for _ in range(a.epochs):
                # An older fighter's moves and a beaten robot's weigh nothing, so each brain's are put last and left out. Both
                # brains must learn from equally many at a time; the few more that takes for one of them change nothing.
                perm = torch.randperm(M, device=dev)[:mb * a.minibatches].view(1, a.minibatches, mb).expand(P, -1, -1)
                matters = F_["w"].gather(1, perm.flatten(1)).view_as(perm) > 0
                most = [min(mb, -(-k // step) * step) for k in matters.sum(-1).amax(0).tolist()]
                perm = perm.gather(-1, (~matters).byte().argsort(stable=True, dim=-1))
                for i in range(a.minibatches):
                    ix = perm[:, i, :most[i]]
                    whole = F_["w"].gather(1, ix).sum(1, keepdim=True)
                    opt.zero_grad(set_to_none=True)
                    kl_, vl_ = 0, 0
                    for part in ix.chunk(PARTS, 1):            # adds up to the same step as all at once, in less memory
                        s = {k: v[brain, part] for k, v in F_.items()}
                        with torch.autocast(a.device.split(":")[0], torch.float16, enabled=a.half):
                            mu, v = brains.actor(s["obs"]).float(), brains.value(s["obs"], s["told"]).float()
                        std = brains.std()
                        lp = logp_of(mu, std, s["act"])
                        lr_ = lp - s["logp"]
                        ratio = lr_.clamp(-10, 10).exp()
                        ww = s["w"] / whole
                        pg = -(torch.minimum(ratio * s["adv"], ratio.clamp(.8, 1.2) * s["adv"]) * ww).sum()
                        vl = ((v - s["ret"]).square() * ww).sum()
                        bound = ((mu.abs() - 1.1).clamp_min(0).square().sum(-1) * ww).sum()
                        loss = pg + 0.5 * vl - a.entropy * std.log().sum() * part.shape[1] / ix.shape[1] + a.bound * bound
                        scaler.scale(loss).backward()
                        with torch.no_grad():
                            kl_ = kl_ + (((ratio - 1) - lr_) * ww).sum() / P
                            vl_ = vl_ + vl.detach() / P
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(brains.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    kls.append(kl_)
                    vls.append(vl_)
                kl = torch.stack(kls[-a.minibatches:]).mean().item()
                if kl > a.kl:
                    lr = max(lr / 1.5, 2e-5)
                elif kl < 0.3 * a.kl:
                    lr = min(lr * 1.2, 1e-3)
                for gr in opt.param_groups:
                    gr["lr"] = lr
                if kl > 2 * a.kl:
                    break
            if not math.isfinite(kl):
                raise SystemExit("training diverged (non-finite KL); latest checkpoint is intact")

            steps += N * 2 * T
            c = stat.tolist()
            rose, counted, made, tried = risen.tolist()
            e = max(c[0], 1)
            dt = time.time() - t0
            rec = dict(iter=it, steps=steps, fights=int(c[0]), seconds=c[1] / e / 30, red=c[2] / e, blue=c[3] / e,
                       cuts=c[4] / e, kicks=c[21] / e, stabs=c[24] / e, blocks=c[29] / e, watts=c[27] / max(c[28], DT), rush=c[23] / max(c[22], 1), **{REASONS[k]: c[8 + k] / e for k in range(1, 7)},
                       vs_past=c[6] / max(c[6] + c[7], 1), vs_low=c[25] / max(c[25] + c[26], 1), reward=buf["rew"].mean().item(), vloss=torch.stack(vls).mean().item(),
                       rises=[x / max(x + y, 1) for x, y in zip(rose, counted)], finish=[x / max(y, 1) for x, y in zip(made, tried)], reach=list(reach), stands=c[15] / max(c[15] + c[16], 1), speed=c[8], kl=kl, lr=lr, std=brains.std().mean().item(), sps=N * 2 * T / dt, rollout_s=t1 - t0, wall=time.time() - t_start)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if it % 10 == 0 or it <= it0 + 3:
                print(f"it {it:5d} {steps/1e6:7.1f}M  len {rec['seconds']:5.1f}s cut {rec['cuts']:4.2f} stab {rec['stabs']:.2f} block {rec['blocks']:.2f} kick {rec['kicks']:.2f} watts {rec['watts']:.0f} rush {rec['rush']:.2f}  "
                      f"head {rec['beheaded']:.2f} half {rec['halved']:.2f} arms {rec['disarmed']:.2f} ring {rec['ringout']:.2f} down {rec['knockdown']:.2f} time {rec['timeout']:.2f}  "
                      f"R/B {rec['red']:.2f}/{rec['blue']:.2f} past {rec['vs_past']:.2f}  walk {rec['speed']:.2f} {' '.join(f"{k} {rec[k][0]:.2f}/{rec[k][1]:.2f}" for k in ('rises', 'finish', 'reach'))} stands {rec['stands']:.2f}  std {rec['std']:.2f} kl {kl:.3f} lr {lr:.1e}  "
                      f"{rec['sps']/1e3:.0f}k/s", flush=True)
            if lesson < 3 and c[0] > 50:
                falls += 0.1 * (rec["knockdown"] - falls)
                cuts += 0.1 * (float(c[4] / c[0]) - cuts)
                if falls < 0.35 and (lesson == 1 or cuts > 0.8):
                    lesson += 1
                    set_lesson(lesson)
                    print(f"generation {it}: lesson {lesson}, " + ("fighting" if lesson == 2 else "getting up"), flush=True)
            elif lesson == 3:                              # each colour's practice starts lower once it mostly manages
                for i in (0, 1):
                    if tried[i] >= 15:
                        trend[i] += 0.2 * (rec["finish"][i] - trend[i])
                        reach[i] = min(1.0, max(0.05, reach[i] + 0.015 * ((trend[i] > 0.7) - (trend[i] < 0.5))))
                env.sim.reach = torch.tensor(reach, device=dev)
            meta = dict(iter=it, steps=steps, lr=lr, lesson=lesson, reach=list(reach), rivals=P == 2, seconds=rec["seconds"])
            if it % a.save_every == 0:
                f = out / f"ckpt_{it:06d}.pt"
                save(f, brains, None, meta)
                pool = tidy(out)
                save(latest, brains, opt, meta)
            if a.minutes and time.time() - t_start > a.minutes * 60:
                break
    except KeyboardInterrupt:
        print("stopping")
    if it > it0:
        save(latest, brains, opt, dict(iter=it, steps=steps, lr=lr, lesson=lesson, reach=list(reach), rivals=P == 2))
        print(f"saved {latest}")


if __name__ == "__main__":
    main()
