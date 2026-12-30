"""Turn checkpoints into files the browser can run.

  data/model.json                      robot, joints, contacts, rules
  data/state.json                      runs, checkpoints, training history
  data/winrates.json                   how often each fighter beats each other one
  data/brains/<run>/<ckpt>.<side>.bin  float32 weights of one fighter

`./run.sh watch` answers these paths live; `./run.sh export` writes them, plus
the web page, into dist/ as a static site that needs no Python.
"""
import argparse
import functools
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from . import sim as S
from .env import EVEN, OBS_DIM, ACT_DIM
from .policy import EXTRA, HIDDEN, grow, has_ankles
from .scripted import NAMES, tuned
from .train import milestone

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
BEST = 130_000      # the published site starts with these fighters: the strongest, as the next two generations got worse


@functools.cache
def model_json():
    s = S.Sim(1, "cpu", compile=False)
    joints = [dict(zip(("parent", "child", "anchor", "lo", "hi", "def", "kp", "kd", "tau"), j)) for j in S._J]
    return json.dumps(dict(
        com=S.COM, mass=S.MASS, inertia=S.INERTIA, joints=joints, colors=S.COLORS, ground=S._GROUND, capsules=S._CAPS, guards=S.GUARDS, guard=[S.GUARD_AT, S.GUARD_R, S.GUARD_THICK],
        ankle=dict(at=S.ANKLE, shins=S.SHINS, lo=S.ANKLE_LO, hi=S.ANKLE_HI, kp=S.ANKLE_KP, kd=S.ANKLE_KD, tau=S.ANKLE_TAU, most=S.TURN_MOST), head=[0, 0, 1.68], hand=S.HAND, tip=S._blade_tip(1), foot_pitch=S.FOOT_PITCH,
        stand_x=s.stand_x.tolist(), stand_q=s.stand_q.tolist(),
        arena=S.ARENA_R, even=EVEN, tick=S.TICK, substeps=S.SUBSTEPS, h=S.H, chunk=S.CHUNK, grav=S.GRAV,
        parts=S.PARTS, tough=S.TOUGH, cap_part=S.CAP_PART, loose=S._LOOSE, limp=S.LIMP, beaten=S.BEATEN, down_seconds=S.DOWN_SECONDS, wriggle=S.WRIGGLE, wriggle_time=S.WRIGGLE_TIME, dead=S.DEAD, drag=S.DRAG, rise=S.RISE, turned=S.TURNED, tilted=S.TILTED, tilt_most=S.TILT_MOST, odd_show=S.ODD_SHOW,
        mu_ground=S.MU_GROUND, edge=S.EDGE, tips=S._TIPS, blade_grip=S.BLADE_GRIP, lift=S.LIFT, rim=S.RIM, mu_body=S.MU_BODY, grips=S.GRIPS, kpairs=S.KPAIRS, own=S.OWN, own_out=S.OWN_OUT, own_pairs=S.OWN_PAIRS,
        smooth=S.SMOOTH, hit_speed=S.HIT_SPEED, behind=S.BEHIND, joule=S.JOULE, hurt=S.HURT, slash_most=S.SLASH_MOST, stab=dict(speed=S.STAB_SPEED, tip=S.STAB_TIP, line=S.STAB_LINE, limb=S.STAB_LIMB, core=S.STAB_CORE), hit_cooldown=S.HIT_COOLDOWN, weight=S.WEIGHT,
        croucher=dict(zip(NAMES, tuned())),
        layers=[OBS_DIM, *HIDDEN, *[f"+{HIDDEN[-1]}"] * EXTRA, ACT_DIM]        # "+": adds to its input
        ))


def brain_bytes(path, side):
    """mean, 1/std, then (weights, bias) per layer; weights are [input][output]. Last, 1 if it can turn its feet, else 0."""
    b = torch.load(path, map_location="cpu", weights_only=True)["brains"]
    ankles = has_ankles(b)
    b = grow(b)
    i = side % b["log_std"].shape[0]
    parts = [b["mean"][i], (b["var"][i] + 1e-4).rsqrt()]
    names = [("w", "b", l) for l in range(len(HIDDEN))] + [("rw", "rb", l) for l in range(EXTRA)] + [("w", "b", len(HIDDEN))]
    for w, bias, l in names:
        parts += [b[f"actor.{w}.{l}"][i], b[f"actor.{bias}.{l}"][i]]
    w = np.concatenate([p.numpy().astype("<f4").ravel() for p in parts] + [np.array([ankles], "<f4")])
    if not np.isfinite(w).all():
        raise ValueError(f"{path} contains broken weights")
    return w.tobytes()


def state(default):
    runs = {}
    for d in sorted(RUNS.iterdir()) if RUNS.exists() else []:
        if not (d / "latest.pt").exists():
            continue
        rows, f = [], d / "metrics.jsonl"
        if f.exists():
            lines = f.read_text().splitlines()
            for l in lines[::max(1, len(lines) // 200)] + lines[-1:]:
                r = json.loads(l)
                rows.append({k: round(r[k], 4) for k in ("iter", "steps", "seconds", "cuts", "beheaded", "halved", "disarmed", "ringout", "knockdown", "timeout", "red", "blue", "speed")})
        runs[d.name] = dict(ckpts=[p.stem for p in sorted(d.glob("ckpt_*.pt"))], metrics=rows)
    return dict(runs=runs, default=default)


def main():
    ap = argparse.ArgumentParser(description="write a static, Python-free copy of the game to dist/")
    ap.add_argument("--run", default="main")
    ap.add_argument("--keep", type=int, default=0, help="include at most this many checkpoints (0 = all that are kept)")
    ap.add_argument("--add", action="store_true", help="keep the generations already in dist/ and add only the newest")
    a = ap.parse_args()
    st = state(a.run)
    if a.run not in st["runs"]:
        raise SystemExit(f"no trained run called {a.run!r}")
    r = st["runs"] = {a.run: st["runs"][a.run]}
    c = [x for x in r[a.run]["ckpts"] if milestone(int(x.split("_")[1]))]      # not a snapshot about to be moved
    old = ROOT / "dist" / "data" / "state.json"
    if a.add and old.exists():
        have = json.loads(old.read_text())["runs"].get(a.run, {}).get("ckpts", [])
        c = [x for x in c if x in have or x == c[-1]]
    elif 1 < a.keep < len(c):
        c = [c[round(i * (len(c) - 1) / (a.keep - 1))] for i in range(a.keep)]
    if not c:
        raise SystemExit("no finished generation to export yet")
    # the fighters still in training stay home, and so does what was measured after the newest one here
    newest = int(c[-1].split("_")[1])
    r[a.run].update(ckpts=c, latest=False, metrics=[m for m in r[a.run]["metrics"] if m["iter"] <= newest])
    if f"ckpt_{BEST:06d}" in c:
        r[a.run]["best"] = f"ckpt_{BEST:06d}"
    dist = ROOT / "dist"
    shutil.copytree(ROOT / "web", dist, dirs_exist_ok=True)
    out = dist / "data" / "brains" / a.run
    shutil.rmtree(dist / "data", ignore_errors=True)
    out.mkdir(parents=True)
    # published fights start upright and roughly face to face; any angle and leaning are for training and watching at home
    (dist / "data" / "model.json").write_text(json.dumps(json.loads(model_json()) | dict(turned=0.0, tilted=0.0)))
    (dist / "data" / "state.json").write_text(json.dumps(st))
    rates = RUNS / a.run / "winrates.json"                   # how often each beats each other one; see winrates.py
    if rates.exists() and set(json.loads(rates.read_text())["gens"]) <= {int(x.split("_")[1]) for x in c}:
        shutil.copy(rates, dist / "data")
    for name in c:
        for i, side in enumerate(("red", "blue")):
            (out / f"{name}.{side}.bin").write_bytes(brain_bytes(RUNS / a.run / f"{name}.pt", i))
    size = sum(f.stat().st_size for f in dist.rglob("*") if f.is_file())
    print(f"wrote {dist} ({size/1e6:.1f} MB, {len(c)} generations). Any static file server can host it.")


if __name__ == "__main__":
    main()
