"""Hand-written opponents. Nothing here learns: each is a rule from what a robot sees and the time to joint commands.

The croucher squats as low as it can, stays put, turns to face the other robot and slashes
diagonally for ever, one arm after the other, clear of its own knees. High slashes pass over it.
"""
import math
import torch
from .sim import ACT, CHUNK, TICK

# Joint commands, in the order of an action: waist xyz, left shoulder xyz, left elbow, right shoulder xyz,
# right elbow, left hip xyz, left knee, right hip xyz, right knee, then the ankles, which it keeps locked.
# What a croucher is made of: angles in radians, times in seconds. Mirrored for the right side.
CROUCH = dict(
    knee=0.62, hip=-0.852, spread=0.36, lean=0.379,                         # the squat
    up_x=-0.721, up_y=-2.032, up_z=-0.302, up_elbow=-2.2,                         # blade drawn back, high and outside
    cut_x=-0.208, cut_y=-1.514, cut_z=-1.001, cut_elbow=-0.452,                     # and where the slash ends, low and across
    twist=-0.062, beat=0.512, duty=0.486,                                       # waist into each slash; seconds for both arms; share spent cutting
    over=0.005,                                                          # how far ahead of the shins its weight belongs
)
# Balance. Forwards: how the hips, waist and knees answer the weight being ahead, its speed, and the hips' tilt and
# rate of tilt. Sideways: the same for the legs' lean, waist lean, and one knee or hip bending more than the other.
FORE = [[-0.141, 0.056, -0.913, 0.189], [1.524, 0.236, 0.465, -0.041], [1.187, 0.5, 0.253, 0.06]]
SIDE = [[0.844, 0.183, -0.226, -0.09], [0.98, 0.128, 0.075, 0.074], [-0.543, -0.142, 0.166, 0.004], [0.83, 0.132, 0.348, 0.112]]
NAMES = list(CROUCH) + [f"fore{i}{j}" for i in range(3) for j in range(4)] + [f"side{i}{j}" for i in range(4) for j in range(4)]


def tuned():
    return list(CROUCH.values()) + sum(FORE, []) + sum(SIDE, [])


class Croucher:
    def __init__(self, sim, params=None):
        """params: (m, len(NAMES)) to try m versions at once, else the tuned one."""
        self.lo, self.hi, self.mid = (getattr(sim, k).view(-1)[-ACT:] for k in ("alo", "ahi", "adef"))
        self.p = params if params is not None else self.mid.new_tensor([tuned()])

    def act(self, obs, t):
        """obs (..., OBS_DIM), t (...,) seconds into the fight -> actions (..., CHUNK*ACT). Leading size m if there are m versions."""
        p = dict(zip(NAMES, self.p.unbind(-1)))
        if obs.dim() == 3:
            p = {k: v[:, None] for k, v in p.items()}
        at = lambda b, k: obs[..., 3 * b + k]                           # own bodies, seen from the hips
        vel = lambda b, k: 5 * obs[..., 30 + 3 * b + k]
        # weight ahead of the feet: rough centre of mass against the middle of the shins
        mass = {0: 10., 1: 20., 2: 2.5, 3: 2.5, 4: 2.5, 5: 2.5, 6: 7., 7: 4.5, 8: 7., 9: 4.5}
        com = [sum(m * at(b, k) for b, m in mass.items()) / 63 - (at(7, k) + at(9, k)) / 2 for k in (0, 1)]
        speed = [sum(m * vel(b, k) for b, m in mass.items()) / 63 for k in (0, 1)]
        tilt, rate = (obs[..., 114], obs[..., 115]), (5 * obs[..., 121], -5 * obs[..., 120])      # of the hips: forwards, to the left
        ahead = com[0] - p["over"]
        fore, side_ = ((a, speed[k], tilt[k], rate[k]) for k, a in ((0, ahead), (1, com[1])))
        fix = [sum(p[f"fore{i}{j}"] * v for j, v in enumerate(fore)) for i in range(3)]
        lean = [sum(p[f"side{i}{j}"] * v for j, v in enumerate(side_)) for i in range(4)]
        ox, oy = obs[..., 129], obs[..., 130]                           # the other robot's hips
        turn = torch.atan2(oy, ox)
        hip_yaw = (obs[..., 60 + 17] + obs[..., 60 + 23]) / 2           # how the legs are turned under the hips
        out = []
        for k in range(CHUNK):
            time = t + k * TICK
            q = [self.mid[i].expand_as(turn) for i in range(ACT)]
            sway = 0
            for side, s, h in ((1, 3, 11), (-1, 7, 15)):
                phase = torch.frac(time / p["beat"] + (0 if side > 0 else .5))
                cut = (phase < p["duty"]).float()
                mix = lambda a: p["cut_" + a] * cut + p["up_" + a] * (1 - cut)
                q[s], q[s + 1], q[s + 2], q[s + 3] = side * mix("x"), mix("y"), side * mix("z"), mix("elbow")
                sway = sway - side * p["twist"] * cut
                q[h], q[h + 1] = side * p["spread"] + lean[0], p["hip"] + fix[0] + side * lean[3]
                q[h + 2] = (hip_yaw - .5 * turn).clamp(-.5, .5)         # turn the hips over planted feet
                q[h + 3] = p["knee"] + fix[2] + side * lean[2]
            q[0], q[1], q[2] = lean[1], p["lean"] + fix[1], turn.clamp(-.7, .7) + sway
            q = torch.stack(q, -1)
            a = torch.where(q > self.mid, (q - self.mid) / (self.hi - self.mid).clamp_min(1e-6), (q - self.mid) / (self.mid - self.lo).clamp_min(1e-6))
            out.append(a.clamp(-1, 1))
        return torch.cat(out, -1)
