"""Batched two-robot sword-fight physics in plain PyTorch.

Every environment holds two robots made of 10 rigid bodies each, stored together
as 20 bodies: red is 0..9, blue is 10..19. The solver is small-substep XPBD:
joints are solved exactly per joint (3x3 systems) in three colours, contacts are
solved Jacobi style. World is z-up; a robot at rest faces +x with +y to its left.
Quaternions are (w, x, y, z).

Blades are rigidly part of the forearms, so there are no wrist joints to learn. Feet
turn on ankles, but weigh nothing: their mass is in the shins. So a robot whose ankles
are locked, as every fighter's were at first, moves exactly as if it had none.
"""
import math
import torch

BODY_NAMES = ["pelvis", "torso", "uarm_l", "farm_l", "uarm_r", "farm_r",
              "thigh_l", "shin_l", "thigh_r", "shin_r"]
NB = 10
NJ = 9
HINGES = 19         # actuated degrees of freedom of the joints between bodies, per robot
ACT = HINGES + 4    # and of the ankles: left roll, left pitch, right roll, right pitch

ARENA_R = 8.0       # the real disc, always this size in the browser
SMALL_R = 1.7       # in training some fights are on smaller discs, down to this, so that pushing pays.
                    # It is the least that fits the closest normal start, 1.6 m apart, with 0.9 m behind each
SMALL_SHARE = 0.5   # share of training fights, any get-up practice aside, on a disc of random size
TICK = 1 / 60       # joint targets change at this rate
SUBSTEPS = 8
H = TICK / SUBSTEPS
CHUNK = 2           # the policy emits this many ticks of joint targets at once
GRAV = 9.81
MU_GROUND = 1.0
# A foot grips worse on its edge: with one corner down it holds EDGE[0] of that, and EDGE[1] more for each further corner, so
# all of it from three. A corner counts in full within EDGE[2] m of the floor, and less up to twice that. Limp
# feet always grip in full, or a dead robot creeps along on them.
EDGE = (.5, .25, .01)
# Blades meet the floor too, and it pushes back through the arm. Steel grips less than a sole.
BLADE_GRIP = 0.4
# The floor stops what lands on it dead, and what is under it leaves at LIFT m/s at most (the second near the rim), whatever
# it was doing: more would be energy from nothing. Within RIM m of the edge, a limb whose middle is lower than the disc has
# gone over it, and so has all of a robot whose hips are: nothing pulls them up through it.
LIFT, RIM = (6.0, 3.0), 1.0
MU_BODY = 0.3
GRIPS = 2           # times per substep the floor grips again after the joints have moved
KPAIRS = 12          # robot-vs-robot contacts tracked per env, besides the four pairs of blades
# A robot is solid to itself too: its arms, blades and legs stop at its own body and each other, up to OWN contacts each.
# Its own blade never cuts it, or it would learn to swing timidly. Overlap from the start is undone at OWN_OUT m/s at most.
OWN, OWN_OUT = 4, 1.0
SMOOTH = 0.35        # joint targets ease toward the command, so jitter is no weapon
HIT_SPEED = 3.5     # m/s below which a blade does nothing
# A stab lands within STAB_TIP of the point, moving mostly along the blade. It cuts
# from a lower speed, and deepest in the head and trunk; slashes are best for limbs.
STAB_SPEED, STAB_TIP, STAB_LINE = 2.0, 0.15, 0.7
# Cut per m/s above STAB_SPEED, most per hit, and shove in N s per unit of cut. At full
# strength (6 m/s) one stab takes the head and two go through the trunk.
STAB_LIMB, STAB_CORE = (2., 12., 5.), (9., 36., 20 / 9)
# Weight behind a blow: how fast the attacker's chest, turning and moving, carries the blade along its path.
# A flick of the arm cuts WEIGHT[0] times as deep; each m/s from the body adds WEIGHT[1], up to WEIGHT[2] times.
WEIGHT = (.7, 1 / 3, 2.)
# A slash cuts by its energy: half the mass behind the point that hits, times speed squared. That mass falls fast with
# the distance r from the elbow (as 1 / (BEHIND[0] r^2.4), in kg, from the arm's own inertia) while the speed grows, so the
# same swing cuts nearly as deep anywhere along the blade. BEHIND[1] is 1 / the mass of what is hit. JOULE is cut per
# joule, and SLASH_MOST the most a slash counts before the body's weight.
BEHIND, JOULE, SLASH_MOST = (1 / .12, 1 / 5), 0.22, 16.
HIT_COOLDOWN = 0.5  # seconds before the same blade can cut again
KICK_SPEED = 1.5    # m/s at which a shin or foot must drive into the other robot to count as a kick
KICK_COOLDOWN = 1.0 # seconds before the next kick counts

# There is no health. Every part takes cuts until it comes off. TOUGH is the total
# (m/s above HIT_SPEED) a part survives. Part 0 is the head and part 1 the trunk;
# parts 2..9 are the limb bodies, each coming off at its upper joint.
PARTS = ["head", "trunk"] + BODY_NAMES[2:]
TOUGH = [32., 72., 30., 22., 30., 22., 36., 26., 36., 26.]
LIMP = 0.03         # motor strength left in a severed limb. Below DEAD a joint is not driven at all, it only drags:
HURT = 0.5          # share of its strength a joint has lost by the time the part beyond it is almost cut through
DEAD, DRAG = 0.05, 0.15     # like a stiff hinge, with up to DRAG of its motor's strength, so that a dead robot slumps and lies still
DOWN_SECONDS = 4.0  # a robot lying still this long, with more than its feet on the floor, loses
# With any part of it going somewhere faster than WRIGGLE (m/s, averaged over about WRIGGLE_TIME s, so that shaking
# does not count), a robot on the floor is still in the fight.
WRIGGLE, WRIGGLE_TIME = 0.7, 0.2
DOWN_TRAIN = 10.0   # and in training, where there is time to learn to get up
RISE = 4.0          # time on the floor (which decides who is up, not who loses) runs back this many times faster once only its feet touch
ODD_START = 0.15    # chance in training that a robot starts tilted, twisted or lying down
TILTED = 0.4        # chance that a robot standing up starts tilted, any way, by up to TILT_MOST
TURNED = 1.0        # chance that a fight starts with each robot facing any way at all, not roughly at the other
TILT_MOST = math.radians(45)     # by generation 41,000 the fighters save nearly all of these, and few past 60 degrees
STEEP_MOST = math.radians(90)    # the same in fights marked steep: training's between the newest red and blue, who can get up again
PRACTICE = 0.0      # share of training fights where both do, far apart, to practise getting up: 0.30 until they had learned to, by generation 40,000
# Share of the fights that run at once in training where both always start without one limb, any one each, gone at the
# shoulder, elbow, hip or knee. A fixed set, not a chance for each fight: at first those without a leg last ten times as long as
# others, and would fill up the training. 0.05 from generation 73,966 to 121,167, until they no longer gave up without it.
MAIMED = 0.0
ODD_SHOW = 0.0      # the same chance in the browser
BEATEN = 0.02       # and in a robot that has lost

# ---------------------------------------------------------------- robot model
# centre of mass of each body in the rest pose
COM = [[0, 0, .97], [0, 0, 1.30],
       [0, .24, 1.31], [.02, .24, .98], [0, -.24, 1.31], [.02, -.24, .98],
       [0, .11, .71], [.01, .11, .28], [0, -.11, .71], [.01, -.11, .28]]
MASS = [10., 20., 2.5, 2.5, 2.5, 2.5, 7., 4.5, 7., 4.5]
# diagonal body inertia, slightly inflated along thin axes for solver stability
INERTIA = [[.10, .08, .10], [.45, .40, .25],
           [.030, .030, .012], [.075, .075, .015], [.030, .030, .012], [.075, .075, .015],
           [.12, .12, .035], [.085, .09, .025], [.12, .12, .035], [.085, .09, .025]]

FOOT_PITCH = 0.2    # shin leans forward this much when the foot is flat
ANKLE = [[0, .11, .08], [0, -.11, .08]]                      # rest-pose points the feet turn about
SHINS = [7, 9]
# Roll (about the length of the foot) and pitch (toes down is positive): range, stiffness, damping and most torque.
ANKLE_LO, ANKLE_HI = [-.5, -.4], [.5, .7]
ANKLE_KP, ANKLE_KD, ANKLE_TAU = [600., 1200.], [20., 40.], [150., 300.]
TURN_MOST = 12.0    # rad/s, the fastest a foot turns by itself
HAND = [0, .24, .87]
BLADE_LEN = 0.80
BLADE_TILT = 0.6    # blade tips forward of the forearm axis
# A round guard on each blade, like a samurai sword's tsuba: how far up the blade it sits, how far out it reaches, and half its
# thickness. Real ones are mostly 7 to 8.5 cm across, the largest about 10. These are 10,
# as the blades here are thicker than real ones and would leave less of a guard sticking out.
GUARD_AT, GUARD_R, GUARD_THICK = 0.07, 0.05, 0.005

# parent, child, anchor, lo(xyz), hi(xyz), default(xyz), kp, kd, max torque
_J = [
    (0, 1, [0, 0, 1.08], [-.4, -.35, -.7], [.4, .8, .7], [0, .08, 0], 500, 30, 220),
    (1, 2, [0, .24, 1.45], [-.3, -2.1, -.8], [1.4, .8, .8], [.25, -.5, 0], 150, 8, 90),
    (2, 3, [0, .24, 1.16], [0, -2.2, 0], [0, 0, 0], [0, -1.1, 0], 110, 5, 70),
    (1, 4, [0, -.24, 1.45], [-1.4, -2.1, -.8], [.3, .8, .8], [-.25, -.5, 0], 150, 8, 90),
    (4, 5, [0, -.24, 1.16], [0, -2.2, 0], [0, 0, 0], [0, -1.1, 0], 110, 5, 70),
    (0, 6, [0, .11, .92], [-.35, -1.7, -.5], [.8, .5, .5], [.06, -.2, 0], 500, 30, 220),
    (6, 7, [0, .11, .50], [0, 0, 0], [0, 2.1, 0], [0, .4, 0], 450, 25, 220),
    (0, 8, [0, -.11, .92], [-.8, -1.7, -.5], [.35, .5, .5], [-.06, -.2, 0], 500, 30, 220),
    (8, 9, [0, -.11, .50], [0, 0, 0], [0, 2.1, 0], [0, .4, 0], 450, 25, 220),
]
COLORS = [[1, 5], [3, 7], [0, 2, 4, 6, 8]]   # no body appears twice in a colour


def _foot(x, y, side, lift=0.0):
    """Foot corner in the rest pose (foot is pitched toes-up relative to the shin)."""
    ax, az = 0.0, 0.08
    dx, dz = x, lift - 0.08
    c, s = math.cos(-FOOT_PITCH), math.sin(-FOOT_PITCH)
    return [ax + c * dx + s * dz, side * .11 + y, az - s * dx + c * dz]


def _blade_tip(side):
    return [HAND[0] + BLADE_LEN * math.sin(BLADE_TILT), side * HAND[1],
            HAND[2] - BLADE_LEN * math.cos(BLADE_TILT)]


def _guard(side):
    hand, tip = [HAND[0], side * HAND[1], HAND[2]], _blade_tip(side)
    return [h + (t - h) * GUARD_AT / BLADE_LEN for h, t in zip(hand, tip)]


# ground contact spheres: body, rest-pose point, radius
_GROUND = []
for side, b in ((1, 7), (-1, 9)):
    for fx in (-.10, .20):
        for fy in (-.065, .065):
            _GROUND.append((b, _foot(fx, fy, side), 0.0))
N_FOOT_PTS = len(_GROUND)
_GROUND += [(0, [0, 0, .95], .13), (1, [0, 0, 1.36], .16), (1, [0, 0, 1.68], .12)]
for side, bu, bf, bs in ((1, 2, 3, 7), (-1, 4, 5, 9)):
    _GROUND += [(bu, [0, side * .24, 1.16], .05), (bf, [0, side * .24, .89], .05),
                (bs, [0, side * .11, .50], .06)]

# Contacts that only matter once a part is gone: loose limb ends, knee stumps. The points of the blades (_TIPS) are among
# them but always touch, so that a blade on the floor does not count as lying there.
_LOOSE, _TIPS = [], []                             # part that must be gone, for each
for side, bu, bf, bt, bs in ((1, 2, 3, 6, 7), (-1, 4, 5, 8, 9)):
    ya, yl = side * .24, side * .11
    _TIPS.append(len(_GROUND))
    _GROUND += [(bf, _blade_tip(side), .02), (bf, [0, ya, 1.13], .05), (bu, [0, ya, 1.42], .06),
                (bt, [0, yl, .88], .08), (bt, [0, yl, .54], .07)]
    _LOOSE += [bf, bf, bu, bt, bs]

# collision capsules: body, end a, end b, radius, damage multiplier
_CAPS = [
    (3, HAND, _blade_tip(1), .02, 0.), (5, [0, -.24, .87], _blade_tip(-1), .02, 0.),
    (0, [0, -.07, .97], [0, .07, .97], .13, .8),
    (1, [0, 0, 1.18], [0, 0, 1.42], .17, 1.0),
    (1, [0, 0, 1.66], [0, 0, 1.70], .12, 1.0),
]
for side, bu, bf, bt, bs in ((1, 2, 3, 6, 7), (-1, 4, 5, 8, 9)):
    _CAPS += [(bu, [0, side * .24, 1.43], [0, side * .24, 1.18], .06, 1.0),
              (bf, [0, side * .24, 1.16], [0, side * .24, .89], .05, 1.0),
              (bt, [0, side * .11, .90], [0, side * .11, .54], .08, 1.0),
              (bs, [0, side * .11, .50], [0, side * .11, .10], .06, 1.0)]
GUARDS = [len(_CAPS), len(_CAPS) + 1]                # left and right: round plates about this point, across the blade
_CAPS += [(b, _guard(side), _guard(side), GUARD_THICK, 0.) for side, b in ((1, 3), (-1, 5))]
for side, bs in ((1, 7), (-1, 9)):                  # solid feet, heel to toe
    _CAPS.append((bs, _foot(-.05, 0, side, .05), _foot(.15, 0, side, .05), .05, 1.0))
NC = len(_CAPS)
HEAD_CAP = 4
# which of a robot's own shapes can meet: any two that no joint holds together
_JOINED = {frozenset(j[:2]) for j in _J} | {frozenset((c[0],)) for c in _CAPS}
OWN_PAIRS = [(i, j) for i in range(NC) for j in range(i + 1, NC) if frozenset((_CAPS[i][0], _CAPS[j][0])) not in _JOINED]
CAP_PART = [0 if i == HEAD_CAP else max(1, c[0]) for i, c in enumerate(_CAPS)]

# ---------------------------------------------------------------- small maths


def cross(a, b):
    ax, ay, az = a.unbind(-1)
    bx, by, bz = b.unbind(-1)
    return torch.stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), -1)


def qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw), -1)


def qconj(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack((w, -x, -y, -z), -1)


def qrot(q, v):
    w, u = q[..., :1], q[..., 1:]
    t = 2 * cross(u, v)
    return v + w * t + cross(u, t)


def qnorm(q):
    return q / q.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()


def qvec2(q):
    """Twice the vector part, on the short way round: ~rotation vector."""
    return 2 * q[..., 1:] * torch.where(q[..., :1] < 0, -1.0, 1.0)


def rotvec(q):
    s = torch.where(q[..., :1] < 0, -1.0, 1.0)
    v = q[..., 1:] * s
    n = v.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
    return v * (2 * torch.atan2(n, q[..., :1] * s) / n)


def qexp(r):
    a = r.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
    return torch.cat((torch.cos(a / 2), r * (torch.sin(a / 2) / a)), -1)


def qapply(q, d):
    """Rotate q by the small world-frame rotation d."""
    return qnorm(q + 0.5 * qmul(torch.cat((torch.zeros_like(d[..., :1]), d), -1), q))


def qmat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
                       -1).unflatten(-1, (3, 3))


# symmetric 3x3 matrices are stored as (xx, xy, xz, yy, yz, zz)
def sym_from(R, d):
    """R diag(d) R^T"""
    a, b, c = R.unbind(-2)
    ad, bd = a * d, b * d
    return torch.stack(((ad * a).sum(-1), (ad * b).sum(-1), (ad * c).sum(-1),
                        (bd * b).sum(-1), (bd * c).sum(-1), (c * d * c).sum(-1)), -1)


def sym_mul(S, v):
    xx, xy, xz, yy, yz, zz = S.unbind(-1)
    x, y, z = v.unbind(-1)
    return torch.stack((xx * x + xy * y + xz * z, xy * x + yy * y + yz * z,
                        xz * x + yz * y + zz * z), -1)


def sym_solve(S, v):
    a, b, c, d, e, f = S.unbind(-1)
    A, B, C = d * f - e * e, c * e - b * f, b * e - c * d
    det = a * A + b * B + c * C
    D, E, F = a * f - c * c, b * c - a * e, a * d - b * b
    return sym_mul(torch.stack((A, B, C, D, E, F), -1), v) / det.unsqueeze(-1)


def sym_conj(S, R):
    """R^T S R"""
    c0, c1, c2 = R.unbind(-1)
    s0, s1, s2 = sym_mul(S, c0), sym_mul(S, c1), sym_mul(S, c2)
    return torch.stack(((c0 * s0).sum(-1), (c0 * s1).sum(-1), (c0 * s2).sum(-1),
                        (c1 * s1).sum(-1), (c1 * s2).sum(-1), (c2 * s2).sum(-1)), -1)


def sym_skew(S, r):
    """[r]x S [r]x^T : how a point at offset r yields to a force."""
    x, y, z = r.unbind(-1)
    o = torch.zeros_like(x)
    k0, k1, k2 = torch.stack((o, -z, y), -1), torch.stack((z, o, -x), -1), torch.stack((-y, x, o), -1)
    s0, s1, s2 = sym_mul(S, k0), sym_mul(S, k1), sym_mul(S, k2)
    return torch.stack(((k0 * s0).sum(-1), (k0 * s1).sum(-1), (k0 * s2).sum(-1),
                        (k1 * s1).sum(-1), (k1 * s2).sum(-1), (k2 * s2).sum(-1)), -1)


def seg_seg(p1, q1, p2, q2):
    """Closest points between segments p1q1 and p2q2."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = d1.square().sum(-1).clamp_min(1e-8)
    e = d2.square().sum(-1).clamp_min(1e-8)
    f, c, b = (d2 * r).sum(-1), (d1 * r).sum(-1), (d1 * d2).sum(-1)
    s = ((b * f - c * e) / (a * e - b * b).clamp_min(1e-8)).clamp(0, 1)
    t = ((b * s + f) / e).clamp(0, 1)
    s = ((b * t - c) / a).clamp(0, 1)
    return p1 + d1 * s.unsqueeze(-1), p2 + d2 * t.unsqueeze(-1)


def dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def take(t, idx):
    return torch.gather(t, 1, idx.unsqueeze(-1).expand(-1, -1, t.shape[-1]))


def crossing(a0, a1, b0, b1):
    """Two lines: which way and how far b passes a, where along each, and their common normal."""
    a, b, r = a1 - a0, b1 - b0, b0 - a0
    c = cross(a, b)
    cc = dot(c, c).clamp_min(1e-8)
    return ((dot(r, c) / cc.sqrt()).squeeze(-1), (dot(cross(r, b), c) / cc).squeeze(-1),
            (dot(cross(r, a), c) / cc).squeeze(-1), c / cc.sqrt())


# ---------------------------------------------------------------- simulator


class Sim:
    """State tensors have shape (n, 20, ...)."""

    def __init__(self, n, device, compile=True):
        self.n, self.device = n, device
        T = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
        L = lambda a: torch.tensor(a, dtype=torch.long, device=device)
        com = T(COM)
        self.com = com
        self.im = (1 / T(MASS)).repeat(2).view(1, 20, 1)
        self.I = T(INERTIA).repeat(2, 1).unsqueeze(0)
        self.iI = 1 / self.I
        self.grav = T([0, 0, -GRAV * H])

        pa, ch = [j[0] for j in _J], [j[1] for j in _J]
        anchor = T([j[2] for j in _J])
        self.jlo, self.jhi, self.jdef = (T([j[k] for j in _J]) for k in (3, 4, 5))
        la, lb = anchor - com[pa], anchor - com[ch]
        free = self.jhi > self.jlo                       # (9,3) actuated axes
        self.drive = [T([j[k] for j in _J]).view(1, 1, NJ, 1) for k in (6, 7, 8)]        # each joint's stiffness, damping and strength
        self.act_idx = L([j * 3 + a for j in range(NJ) for a in range(3) if free[j, a]])
        assert len(self.act_idx) == HINGES
        self.alo, self.ahi, self.adef = (t.flatten()[self.act_idx] for t in (self.jlo, self.jhi, self.jdef))
        both_feet = lambda a: T(a * 2)
        self.alo, self.ahi, self.adef = torch.cat((self.alo, both_feet(ANKLE_LO))), torch.cat((self.ahi, both_feet(ANKLE_HI))), torch.cat((self.adef, both_feet([0., 0.])))
        self.ankle = T(ANKLE) - com[SHINS]
        self.ankle_kp, self.ankle_kd, self.ankle_tau = T(ANKLE_KP), T(ANKLE_KD), T(ANKLE_TAU)
        self.jpar, self.jch = L(pa), L(ch)
        self.colors = []
        for c in COLORS:
            both = lambda t: t[c].repeat(2, 1).unsqueeze(0)
            gains = T([[_J[j][6], _J[j][7], _J[j][8]] for j in c]).repeat(2, 1).unsqueeze(0)
            self.colors.append(dict(
                a=L([_J[j][0] for j in c] + [_J[j][0] + NB for j in c]),
                b=L([_J[j][1] for j in c] + [_J[j][1] + NB for j in c]),
                j=L(c + [j + NJ for j in c]),
                la=both(la), lb=both(lb), lo=both(self.jlo), hi=both(self.jhi),
                kp=gains[..., :1], kd=gains[..., 1:2], tau=gains[..., 2:]))

        gb = [g[0] for g in _GROUND]
        self.ng = len(gb)
        self.gbody = L(gb + [b + NB for b in gb])
        self.gloc = (T([g[1] for g in _GROUND]) - com[gb]).repeat(2, 1).unsqueeze(0)
        self.grad = T([g[2] for g in _GROUND]).repeat(2).view(1, -1, 1)
        cb = [c[0] for c in _CAPS]
        self.cbody = L(cb)
        self.ca = (T([c[1] for c in _CAPS]) - com[cb]).unsqueeze(0)
        self.cb = (T([c[2] for c in _CAPS]) - com[cb]).unsqueeze(0)
        self.crad = T([c[3] for c in _CAPS])
        i = torch.arange(NC, device=device) < 2
        self.both_blades = (i[:, None] & i[None]).float()
        self.own_a, self.own_b = L([p[0] for p in OWN_PAIRS]), L([p[1] for p in OWN_PAIRS])
        # which robot each side of a tracked pair belongs to: red against blue, then red's own, then blue's own
        self.rob_a, self.rob_b = L([0] * (4 + KPAIRS + OWN) + [1] * OWN), L([1] * (4 + KPAIRS) + [0] * OWN + [1] * OWN)
        self.foe = self.rob_a != self.rob_b
        self.cdmg = T([c[4] for c in _CAPS])
        self.cpart = L(CAP_PART)
        self.mass = T(MASS)
        self.cdir = self.cb - self.ca                       # capsule axes; a blade's runs from hand to point
        self.cdir = self.cdir / self.cdir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self.cdir[:, GUARDS] = self.cdir[:, :2].clone()             # a guard's is the way it faces
        self.disc = torch.zeros(NC, device=device)          # how far a plate reaches from its middle; 0 for all other shapes
        self.disc[GUARDS] = GUARD_R
        self.metal = torch.zeros(NC, dtype=torch.bool, device=device)         # blades and guards: they ring, and nothing cuts them
        self.metal[[0, 1, *GUARDS]] = True
        core = self.cpart <= 1
        self.stab_gain = torch.where(core, STAB_CORE[0], STAB_LIMB[0])
        self.stab_gain[GUARDS] = 0.0
        self.stab_most = torch.where(core, STAB_CORE[1], STAB_LIMB[1])
        self.stab_shove = torch.where(core, STAB_CORE[2], STAB_LIMB[2])
        # what can kick (shins and feet), and what can be kicked (anything but those, blades and guards)
        self.kicker = torch.tensor([b in (7, 9) for b in cb], device=device)
        self.kickable = ~self.kicker & ~self.metal
        self.loose = L(_LOOSE)
        self.steel = torch.zeros(1, 2, self.ng, 1, dtype=torch.bool, device=device)
        self.steel[:, :, _TIPS] = True
        self.steel = self.steel.view(1, 2 * self.ng, 1)
        # floor points that are neither feet nor loose ends: hips, trunk, head, elbows, hands, knees
        self.off_feet = torch.arange(N_FOOT_PTS, self.ng - len(_LOOSE), device=device)
        self.tough = T(TOUGH)
        self.tip_loc = self.cb[:, :2]
        self.hand_loc = self.ca[:, :2]
        self.head_loc = T([0, 0, 1.68]) - com[1]

        self.stand_x, self.stand_q = self._stand_pose()
        self.odd_x, self.odd_q, self.odd_t = self._odd_poses(8192)
        self.odd_v = self.odd_w = torch.zeros(8192, NB, 3, device=device)
        self.odd_bend = torch.zeros(8192, 2, 2, device=device)
        self.n_odd = 8192                                   # any poses after these come from get-up moves
        z = lambda *s: torch.zeros(n, *s, device=device)
        self.x, self.q, self.v, self.w = z(20, 3), z(20, 4), z(20, 3), z(20, 3)
        self.q[..., 0] = 1
        self.cut, self.cool, self.down, self.still = z(2, 10), z(2, 2), z(2), z(2)     # s on the floor, s lying still on it
        self.going = torch.zeros(n, 2 * NB, 3, device=device)
        self.kick_cool = z(2)
        # Which side of each other every red and blue blade are on (sign, 0 = not known yet).
        # A fast blade can jump clean over another between two steps; this tells that it did.
        self.side = z(4)
        self.elbow = T([[0, s * .24 - COM[b][1], 1.16 - COM[b][2]] if i < 2 else [0, 0, 0] for i, (b, s) in enumerate([(3, 1), (5, -1)] + [(0, 0)] * (NC - 2))])
        self.elbow[:2, 0] -= com[3, 0]
        self.blade_a, self.blade_b = L([0, 0, 1, 1]), L([0, 1, 0, 1])
        self.small, self.arena = 0.0, torch.full((n,), ARENA_R, device=device)
        self.foot = z(2, 2)
        self.bend, self.bendv = z(2, 2, 2), z(2, 2, 2)      # robot, left or right, roll and pitch: how each foot is turned, and how fast
        self.locked = torch.zeros(n, 2, dtype=torch.bool, device=device)      # ankles held rigid, for fighters that never had any
        # get-up practice: which robots started part way through a move, and how far down
        # the list of moments, from nearly up to flat on the floor, starts are drawn (red, blue)
        self.mid_move, self.reach = torch.zeros(n, 2, dtype=torch.bool, device=device), torch.full((2,), 0.05, device=device)
        self.odd_start, self.practice, self.tilted = ODD_START, PRACTICE, 0.0
        self.turned = 0.0
        self.tilt_x, self.tilt_q = self._tilted_stands(4096, TILT_MOST)
        self.steep_x, self.steep_q = self._tilted_stands(4096, STEEP_MOST)
        self.maimed = torch.zeros(n, dtype=torch.bool, device=device)      # fights where both start without a limb
        self.steep = torch.zeros(n, dtype=torch.bool, device=device)       # fights where those who start tilted do so by up to STEEP_MOST
        self.steady = torch.zeros(n, 2, dtype=torch.bool, device=device)      # these always start whole and standing straight
        self.beaten = torch.zeros(n, 2, dtype=torch.bool, device=device)   # motors cut
        self.sealed = torch.zeros(n, dtype=torch.bool, device=device)      # fight decided, no more cutting
        self.target = self.adef.expand(n, 2, ACT).clone()
        # compiled, a whole stretch of work goes to the GPU as a few jobs instead of hundreds of small ones
        fast = (lambda f: torch.compile(f, dynamic=False)) if compile else lambda f: f
        self._bp = self._broadphase
        self.go = self.loop
        if compile and torch.device(device).type == "cuda":         # one program for the whole loop is many times faster
            from .kernel import Kernel
            try:
                self.go = Kernel(self)
            except (OSError, RuntimeError, AttributeError) as e:
                print(f"physics as separate steps, which is slower: {e}", flush=True)
        self._sub, self._start, self._end = fast(self._substep), fast(self._begin), fast(self._finish)

    # -- poses -----------------------------------------------------------
    def fk(self, targets, root_x, root_q):
        """Body poses for joint rotation vectors (m,9,3) under a root pose."""
        xs, qs = [None] * NB, [None] * NB
        xs[0], qs[0] = root_x, root_q
        for j, jt in enumerate(_J):
            p, c = jt[0], jt[1]
            anc = torch.tensor(jt[2], device=self.device, dtype=torch.float32)
            qs[c] = qmul(qs[p], qexp(targets[:, j]))
            xs[c] = xs[p] + qrot(qs[p], (anc - self.com[p]).expand_as(root_x)) \
                - qrot(qs[c], (anc - self.com[c]).expand_as(root_x))
        return torch.stack(xs, 1), torch.stack(qs, 1)

    def _stand_pose(self):
        q0 = torch.tensor([[1., 0, 0, 0]], device=self.device)
        x, q = self.fk(self.jdef.unsqueeze(0), torch.zeros(1, 3, device=self.device), q0)
        g = x[:, self.gbody[:N_FOOT_PTS]] + qrot(q[:, self.gbody[:N_FOOT_PTS]], self.gloc[:, :N_FOOT_PTS])
        x = x - torch.tensor([0, 0, 1.], device=self.device) * g[..., 2].min()
        return x[0], q[0]

    def _odd_poses(self, m):
        """A bank of awkward poses: any tilt, limbs anywhere, just touching the floor, no blade through it."""
        d, want, m = self.device, m, 2 * m                  # about a quarter have a blade under the floor and are left out
        a = (torch.rand(m, ACT, device=d) * 2 - 1) * torch.rand(m, 1, device=d)
        t = self.action_to_target(a)
        rot = torch.zeros(m, NJ * 3, device=d)
        rot[:, self.act_idx] = t[:, :HINGES]
        t[:, HINGES:] = 0                                   # feet start unturned
        ang, tilt = torch.rand(m, device=d) * 2 * math.pi, torch.rand(m, device=d) ** 1.5 * math.pi
        root = torch.stack((torch.cos(ang) * tilt, torch.sin(ang) * tilt, torch.zeros_like(ang)), -1)
        x, q = self.fk(rot.view(m, NJ, 3), torch.zeros(m, 3, device=d), qexp(root))
        k = self.ng - len(_LOOSE)
        low = (x[:, self.gbody[:k]] + qrot(q[:, self.gbody[:k]], self.gloc[:, :k].expand(m, -1, -1)))[..., 2] - self.grad[0, :k, 0]
        x[..., 2] += 0.02 - low.amin(1, keepdim=True)
        b = self.gbody[_TIPS]
        tip = (x[:, b] + qrot(q[:, b], self.gloc[:, _TIPS].expand(m, -1, -1)))[..., 2].amin(1)
        ok = (tip < 0).float().argsort(stable=True)[:want]
        return x[ok], q[ok], t[ok]

    def _tilted_stands(self, m, most):
        """The guard stance leaning any way by up to most, on the edge of a foot: some can be saved with a quick step, some cannot."""
        d = self.device
        ang, tilt = torch.rand(m, device=d) * 2 * math.pi, torch.rand(m, device=d) * most
        root = qexp(torch.stack((torch.cos(ang) * tilt, torch.sin(ang) * tilt, torch.zeros_like(ang)), -1))[:, None].expand(-1, NB, -1)
        x, q = qrot(root, self.stand_x.expand(m, -1, -1)), qmul(root, self.stand_q.expand(m, -1, -1))
        k = self.ng - len(_LOOSE)
        low = (x[:, self.gbody[:k]] + qrot(q[:, self.gbody[:k]], self.gloc[:, :k].expand(m, -1, -1)))[..., 2] - self.grad[0, :k, 0]
        b = self.gbody[_TIPS]                               # far over forwards it is the blades that touch, not the feet
        tip = (x[:, b] + qrot(q[:, b], self.gloc[:, _TIPS].expand(m, -1, -1)))[..., 2] - 0.02
        x[..., 2] -= torch.cat((low, tip), 1).amin(1, keepdim=True)
        return x, q

    def add_moves(self, bank):
        """Most awkward starts will be poses from these ways up (see getup.py)."""
        x, q = bank["x"], bank["q"]
        head = (x[:, 1] + qrot(q[:, 1], self.head_loc.cpu().view(1, 3).expand(len(x), 3)))[:, 2]
        up = head + x[:, 0, 2]
        order = up.argsort(descending=True)                 # nearly up first, flat on the floor last
        bank = {k: v[order] for k, v in bank.items()}
        if bank["t"].shape[1] < ACT:                         # found before there were ankles
            bank["t"] = torch.cat((bank["t"], bank["t"].new_zeros(len(x), ACT - HINGES)), 1)
            bank["bend"] = bank["t"].new_zeros(len(x), 2, 2)
        for name, k in (("odd_x", "x"), ("odd_q", "q"), ("odd_v", "v"), ("odd_w", "w"), ("odd_t", "t"), ("odd_bend", "bend")):
            setattr(self, name, torch.cat((getattr(self, name)[:self.n_odd], bank[k].to(self.device))))

    def reset(self, mask, noise=1.0):
        """Respawn the masked envs at a random spot, with the robots facing each other or, if `turned`, any way."""
        n, d = self.n, self.device
        gap = 1.6 + 5.0 * torch.rand(n, device=d) ** 1.5 * noise + (1 - noise) * 1.4
        practice = (torch.rand(n, device=d) < self.practice) & (noise >= 1) & ~self.steady.any(-1)
        gap = torch.where(practice, 5 + 4 * torch.rand(n, device=d), gap)
        # a disc of random size for some fights; get-up practice keeps the full one
        some = (torch.rand(n, device=d) < self.small) & ~practice & (noise >= 1)
        arena = torch.where(some, SMALL_R + (ARENA_R - SMALL_R) * torch.rand(n, device=d) ** 2, ARENA_R)   # small ones more often
        self.arena = torch.where(mask, arena, self.arena)
        gap = torch.minimum(gap, 2 * (arena - 0.9))
        ang = torch.rand(n, device=d) * 2 * math.pi
        room = arena - 0.8 - gap / 2
        rad, th = room * torch.rand(n, device=d).sqrt() * noise, torch.rand(n, device=d) * 2 * math.pi
        cen = torch.stack((rad * torch.cos(th), rad * torch.sin(th)), -1)
        axis = torch.stack((torch.cos(ang), torch.sin(ang)), -1)
        pos = torch.stack((cen - axis * gap[:, None] / 2, cen + axis * gap[:, None] / 2), 1)
        yaw = torch.stack((ang, ang + math.pi), 1) + noise * 0.5 * torch.randn(n, 2, device=d)
        turned = (torch.rand(n, 1, device=d) < self.turned) & (noise >= 1) & ~self.steady
        yaw = torch.where(turned, torch.rand(n, 2, device=d) * 2 * math.pi, yaw)
        o = torch.zeros_like(yaw)
        qy = torch.stack((torch.cos(yaw / 2), o, o, torch.sin(yaw / 2)), -1)[:, :, None].expand(-1, -1, NB, -1)
        odd = ((torch.rand(n, 2, device=d) < self.odd_start) & (noise >= 1) & ~self.steady) | practice[:, None]
        pick = torch.randint(0, self.n_odd, (n, 2), device=d)
        moves = torch.zeros_like(odd)
        if len(self.odd_x) > self.n_odd:
            moves = odd & (torch.rand(n, 2, device=d) < 0.7)
            deep = torch.rand(n, 2, device=d)
            deep = torch.where(self.reach < 1, deep.sqrt(), deep) * self.reach      # until it can do them all, more of the hardest it is given
            pick = torch.where(moves, self.n_odd + (deep * (len(self.odd_x) - self.n_odd - 1)).long(), pick)
        self.mid_move = torch.where(mask.view(n, 1), moves, self.mid_move)
        o_ = odd[..., None, None]
        lean = ((torch.rand(n, 2, device=d) < self.tilted) & (noise >= 1) & ~self.steady)[..., None, None]
        which = torch.randint(0, len(self.tilt_x), (n, 2), device=d)
        steep = self.steep[:, None, None, None]
        tilt_x, tilt_q = torch.where(steep, self.steep_x[which], self.tilt_x[which]), torch.where(steep, self.steep_q[which], self.tilt_q[which])
        x = qrot(qy, torch.where(o_, self.odd_x[pick], torch.where(lean, tilt_x, self.stand_x)))
        x = x + torch.cat((pos, o[..., None]), -1)[:, :, None]
        q = qmul(qy, torch.where(o_, self.odd_q[pick], torch.where(lean, tilt_q, self.stand_q)))
        m = mask.view(n, 1, 1)
        self.x = torch.where(m, x.flatten(1, 2), self.x)
        self.q = torch.where(m, q.flatten(1, 2), self.q)
        kick = torch.randn(n, 2, 1, 3, device=d).expand(-1, -1, NB, -1).flatten(1, 2) * 0.25 * noise
        kick = kick + (qrot(qy, self.odd_v[pick]) * o_).flatten(1, 2)
        self.v = torch.where(m, kick, self.v)
        self.w = torch.where(m, (qrot(qy, self.odd_w[pick]) * o_).flatten(1, 2), self.w)
        self.target = torch.where(m, torch.where(odd[..., None], self.odd_t[pick], self.adef), self.target)
        self.cool = torch.where(m, 0.0, self.cool)
        self.bend = torch.where(m[..., None], self.odd_bend[pick] * o_, self.bend)
        self.bendv = torch.where(m[..., None], 0.0, self.bendv)
        m = mask.view(n, 1)
        self.kick_cool = torch.where(m, 0.0, self.kick_cool)
        self.side = torch.where(m, 0.0, self.side)
        self.beaten = self.beaten & ~m
        self.sealed = self.sealed & ~mask
        limb = torch.nn.functional.one_hot(torch.randint(2, 10, (n, 2), device=d), 10).float()     # an upper arm or thigh, and so all below it, or a forearm or shin
        self.cut = torch.where(mask.view(n, 1, 1), limb * self.maimed[:, None, None], self.cut)
        self.down, self.still = torch.where(m, 0.0, self.down), torch.where(m, 0.0, self.still)
        self.going = torch.where(mask.view(n, 1, 1), 0.0, self.going)

    def action_to_target(self, a):
        """[-1,1] action -> joint angles; 0 is the guard stance."""
        a = a.clamp(-1, 1)
        return self.adef + torch.where(a > 0, a * (self.ahi - self.adef), a * (self.adef - self.alo))

    # -- cuts --------------------------------------------------------------
    def gone(self):
        """(n,2,10): 1 for bodies no longer connected to the trunk."""
        off = (self.cut >= 1).float()
        up = off[..., 2::2]                                 # upper arms and thighs
        low = torch.maximum(off[..., 3::2], up)             # losing those takes the rest too
        return torch.cat((torch.zeros_like(off[..., :2]), torch.stack((up, low), -1).flatten(-2)), -1)

    # -- physics ---------------------------------------------------------
    def turn_feet(self, bend, pts):
        """Points pts (..., 2, k, 3) of the left and right foot, in their shins' frames, once the feet have turned by bend
        (n,2,2,2): (n,2,2,k,3). Also the axes they roll and pitch about, (n,2,2,3) each."""
        c, s = torch.cos(bend), torch.sin(bend)
        cr, cp, sr, sp = c[..., :1], c[..., 1:], s[..., :1], s[..., 1:]
        lx, ly, lz = (pts - self.ankle[:, None]).unbind(-1)
        y, z = cr * ly - sr * lz, sr * ly + cr * lz         # roll, then pitch
        o = torch.zeros_like(cp)
        return (torch.stack((cp * lx + sp * z, y, cp * z - sp * lx), -1) + self.ankle[:, None],
                torch.cat((cp, o, -sp), -1), torch.cat((o, o + 1, o), -1))

    def _caps_local(self, bend):
        """Both ends of every collision capsule in its body's frame, (n,2,NC,3) each; the last two are the feet."""
        feet = self.turn_feet(bend, torch.stack((self.ca[0, -2:], self.cb[0, -2:]), 1))[0]
        whole = lambda c, k: torch.cat((c[:, None, :-2].expand(self.n, 2, -1, -1), feet[..., k, :]), 2)
        return whole(self.ca, 0), whole(self.cb, 1)

    def _ground_local(self, bend):
        """Every point that can touch the floor, in its body's frame, (n,2*ng,3), and the ankles' axes."""
        g = self.gloc.view(1, 2, self.ng, 3)
        feet, roll, pitch = self.turn_feet(bend, g[:, :, :N_FOOT_PTS].reshape(1, 2, 2, 4, 3))
        return torch.cat((feet.flatten(2, 3), g[:, :, N_FOOT_PTS:].expand(bend.shape[0], -1, -1, -1)), 2).flatten(1, 2), roll, pitch

    def _caps_world(self, x, q, ca, cb):
        n = x.shape[0]
        bi = torch.cat((self.cbody, self.cbody + NB))
        X, Q = x[:, bi], q[:, bi]
        a = X + qrot(Q, ca.flatten(1, 2))
        b = X + qrot(Q, cb.flatten(1, 2))
        return a, b

    def _broadphase(self, x, q, v, w, capon, ca, cb):
        """The four pairs of blades, then the KPAIRS other red/blue capsule pairs that are closest, or will be within the tick: a
        fast blade comes from further off than the parts of two robots in a clinch are from each other. Then the same for each
        robot's own shapes against each other, OWN each."""
        n = x.shape[0]
        a, b = self._caps_world(x, q, ca, cb)
        ex = lambda t: t[:, :NC, None].expand(n, NC, NC, 3)
        ey = lambda t: t[:, None, NC:].expand(n, NC, NC, 3)
        p, r = seg_seg(ex(a), ex(b), ey(a), ey(b))
        dist = (p - r).square().sum(-1).clamp_min(1e-12).sqrt()
        i, j = (t.expand(NC, NC).flatten() for t in (self.cbody[:, None], self.cbody[None] + NB))
        p, r = p.flatten(1, 2), r.flatten(1, 2)
        at = lambda i, u: v[:, i] + cross(w[:, i], u - x[:, i])
        closing = dot(at(j, r) - at(i, p), p - r).view(n, NC, NC) / dist
        size = self.crad + self.disc                        # near enough for a plate here
        dist = dist - TICK * closing.clamp_min(0) - size[:, None] - size[None]
        dist = dist + 100 * (1 - capon[:, 0, :, None] * capon[:, 1, None])
        dist = dist + 1000 * self.both_blades
        blades = (self.blade_a * NC + self.blade_b).expand(n, 4)
        near = [blades, dist.flatten(1).topk(KPAIRS, dim=1, largest=False).indices]
        i, j = self.own_a, self.own_b
        for r in (0, 1):
            k, m, o = i + r * NC, j + r * NC, r * NB
            p, u = seg_seg(a[:, k], b[:, k], a[:, m], b[:, m])
            dist = (p - u).square().sum(-1).clamp_min(1e-12).sqrt()
            closing = dot(at(self.cbody[j] + o, u) - at(self.cbody[i] + o, p), p - u).squeeze(-1) / dist
            dist = dist - TICK * closing.clamp_min(0) - size[i] - size[j] + 100 * (1 - capon[:, r, i] * capon[:, r, j])
            k = dist.topk(OWN, dim=1, largest=False).indices
            near.append(i[k] * NC + j[k])
        return torch.cat(near, 1)

    def _substep(self, x, q, v, w, arena, qt, att, motor, gon, pairs, pon, best, bestp, bestc, bests, clash, clashp, kick, side,
                 ca, cb, bend, goal, akp, akd, atau, free):
        """att, motor (n,18,1): joint attached, motor strength. gon, pon: usable contacts.
        ca, cb: capsules. goal, akp, akd, atau (n,2,2,2): the ankles' targets and strength. free (n,2,1,1): 0 if locked."""
        n = x.shape[0]
        # integrate
        x0, q0 = x, q
        v = v + self.grav
        wl = qrot(qconj(q), w)
        wl = wl - H * self.iI * cross(wl, self.I * wl)
        w = qrot(q, wl)
        x = x + H * v
        q = qapply(q, H * w)
        iIw = sym_from(qmat(q), self.iI.expand(n, -1, -1))
        up = torch.zeros_like(x[:, :1]) + self.grav.new_tensor([0., 0., 1.])

        # contacts between the robots, and of each with itself
        ia = torch.div(pairs, NC, rounding_mode="floor")
        ib = pairs - ia * NC
        ba, bb = self.cbody[ia] + NB * self.rob_a, self.cbody[ib] + NB * self.rob_b
        ca2, cb2 = ca.flatten(1, 2), cb.flatten(1, 2)
        loc = lambda t, i: t[0][i]
        Xa, Xb, Qa, Qb = take(x, ba), take(x, bb), take(q, ba), take(q, bb)
        ends = lambda X, Q, i, rob: (X + qrot(Q, take(ca2, i + NC * rob)), X + qrot(Q, take(cb2, i + NC * rob)))
        A0, A1, B0, B1 = *ends(Xa, Qa, ia, self.rob_a), *ends(Xb, Qb, ib, self.rob_b)
        x0a, x0b, q0a, q0b = take(x0, ba), take(x0, bb), take(q0, ba), take(q0, bb)
        old = [*ends(x0a, q0a, ia, self.rob_a), *ends(x0b, q0b, ib, self.rob_b)]

        def plate(C, Q, i, P0, P1):
            """A guard is a round plate: what counts is the line on it from its middle C toward the other shape, P0 to P1."""
            face, along = qrot(Q, loc(self.cdir, i)), P1 - P0
            to = P0 + along * (dot(C - P0, along) / dot(along, along).clamp_min(1e-8)).clamp(0, 1) - C
            to = to - face * dot(to, face)
            return to * (self.disc[i].unsqueeze(-1) / dot(to, to).clamp_min(1e-12).sqrt())
        da, db = plate(A0, Qa, ia, B0, B1), plate(B0, Qb, ib, A0, A1)
        A1, B1 = A1 + da, B1 + db
        old[1], old[3] = old[1] + qrot(q0a, qrot(qconj(Qa), da)), old[3] + qrot(q0b, qrot(qconj(Qb), db))
        pa, pb = seg_seg(A0, A1, B0, B1)
        d = pa - pb
        dist = d.square().sum(-1, keepdim=True).clamp_min(1e-10).sqrt()
        nrm = d / dist
        thick = (self.crad[ia] + self.crad[ib]).unsqueeze(-1)
        depth = thick - dist
        # Pairs that jumped through each other in this step, and blades still on the wrong side of
        # each other: put the contact where they met, facing back the way they came.
        g0, s0, t0, c0 = crossing(*old)
        g1, s1, t1, c1 = crossing(A0, A1, B0, B1)
        side = torch.cat((torch.where(side == 0, g0[:, :4].sign(), side), g0[:, 4:].sign()), 1)
        was = side * g0
        side = side * torch.where(dot(c0, c1).squeeze(-1) < 0, -1.0, 1.0)     # the normal flips as they turn past parallel
        now = side * g1
        part = torch.where(was > 0, was / (was - now).clamp_min(1e-9), 1.0).clamp(0, 1)
        sa, sb = s0 + (s1 - s0) * part, t0 + (t1 - t0) * part
        through = (now < 0) & (sa > 0) & (sa < 1) & (sb > 0) & (sb < 1) & pon
        t_ = through.unsqueeze(-1)
        ma_, mb_ = A0 + sa.clamp(0, 1).unsqueeze(-1) * (A1 - A0), B0 + sb.clamp(0, 1).unsqueeze(-1) * (B1 - B0)
        mn = -side.unsqueeze(-1) * c1
        depth = torch.where(t_, thick - dot(ma_ - mb_, mn), depth)
        pa, pb, nrm = torch.where(t_, ma_, pa), torch.where(t_, mb_, pb), torch.where(t_, mn, nrm)
        side = torch.where(through, side, g1.sign())[:, :4]                   # only blades can stay crossed for long
        hit = (depth > 0) & pon.unsqueeze(-1)
        ra, rb = pa - Xa, pb - Xb
        va = take(v, ba) + cross(take(w, ba), ra)
        vb = take(v, bb) + cross(take(w, bb), rb)
        rel = va - vb
        speed = rel.square().sum(-1).clamp_min(1e-12).sqrt()
        Sa, Sb, ma, mb = take(iIw, ba), take(iIw, bb), take(self.im.expand(n, -1, -1), ba), take(self.im.expand(n, -1, -1), bb)

        def resp(dirn):
            ca_, cb_ = cross(ra, dirn), cross(rb, dirn)
            return ma + mb + dot(ca_, sym_mul(Sa, ca_)) + dot(cb_, sym_mul(Sb, cb_))
        # what comes in is stopped dead, and overlap left over is undone at up to 6 m/s
        most = torch.where(self.foe, 6.0, OWN_OUT)[None, :, None] * H + (-dot(rel, nrm) * H).clamp_min(0)
        lam = torch.where(hit, torch.minimum(depth, most), 0.0) / resp(nrm)
        slip = rel - dot(rel, nrm) * nrm
        sl = slip.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
        tdir = slip / sl
        lt = torch.minimum(sl * H / resp(tdir), MU_BODY * lam)
        P = lam * nrm - lt * tdir
        cnt = torch.zeros_like(x[..., :1]).scatter_add(1, ba.unsqueeze(-1), hit.float()) \
            .scatter_add(1, bb.unsqueeze(-1), hit.float()).clamp_min(1)
        # where several parts meet they share the push, but a blade is always stopped in full, or it sinks through; so is a jump
        whole = t_ | ((ia < 2) | (ib < 2)).unsqueeze(-1)
        P = P / torch.where(whole, 1.0, torch.maximum(take(cnt, ba), take(cnt, bb)))
        e3 = lambda i: i.unsqueeze(-1).expand(-1, -1, 3)
        x = x.scatter_add(1, e3(ba), ma * P).scatter_add(1, e3(bb), -mb * P)
        dth = torch.zeros_like(x).scatter_add(1, e3(ba), sym_mul(Sa, cross(ra, P))) \
            .scatter_add(1, e3(bb), -sym_mul(Sb, cross(rb, P)))

        # blade hits: slots are red-left, red-right, blue-left, blue-right
        h = hit.squeeze(-1) & self.foe                      # a robot neither cuts nor kicks itself
        a_blade, b_blade = ia < 2, ib < 2
        slot = torch.stack((h & ~b_blade & (ia == 0), h & ~b_blade & (ia == 1),
                            h & ~a_blade & (ib == 0), h & ~a_blade & (ib == 1)), 1)
        mult = torch.maximum(self.cdmg[ia], self.cdmg[ib])
        chest = torch.where(a_blade, 1, NB + 1)
        body = take(v, chest) + cross(take(w, chest), torch.where(a_blade.unsqueeze(-1), pa, pb) - take(x0, chest))
        path = torch.where(a_blade.unsqueeze(-1), rel, -rel) / speed.unsqueeze(-1)
        weight = (WEIGHT[0] + WEIGHT[1] * dot(body, path).squeeze(-1).clamp_min(0)).clamp(max=WEIGHT[2])
        elbow = torch.where(a_blade.unsqueeze(-1), pa - Xa - qrot(Qa, self.elbow[ia]), pb - Xb - qrot(Qb, self.elbow[ib]))
        behind = 1 / (BEHIND[0] * elbow.square().sum(-1).clamp_min(0.01) ** 1.2 + BEHIND[1])
        slash = (JOULE * 0.5 * behind * (speed.square() - HIT_SPEED ** 2).clamp_min(0)).clamp(max=SLASH_MOST) * weight
        da, db = qrot(Qa, loc(self.cdir, ia)), qrot(Qb, loc(self.cdir, ib))
        along = torch.where(a_blade, dot(rel, da).squeeze(-1), -dot(rel, db).squeeze(-1))
        off = torch.where(a_blade.unsqueeze(-1), pa - Xa - qrot(Qa, loc(self.cb, ia)), pb - Xb - qrot(Qb, loc(self.cb, ib)))
        point = (off.square().sum(-1) < STAB_TIP ** 2) & (along > STAB_LINE * speed)
        vic = torch.where(a_blade, ib, ia)
        stab = torch.where(point, torch.minimum((along - STAB_SPEED).clamp_min(0) * self.stab_gain[vic] * weight, self.stab_most[vic]), 0.0)
        score = torch.where(slot, torch.maximum(slash * mult, stab).unsqueeze(1), 0.0)
        s, k = score.max(-1)
        newp = take(pa, k)
        bestp = torch.where((s > best).unsqueeze(-1), newp, bestp)
        victim = torch.cat((torch.gather(ib, 1, k[:, :2]), torch.gather(ia, 1, k[:, 2:])), 1)
        bestc = torch.where(s > best, victim, bestc)
        bests = torch.where(s > best, torch.gather((stab > slash).float(), 1, k), bests)
        best = torch.maximum(best, s)
        cs, ck = torch.where(h & self.metal[ia] & self.metal[ib], speed, 0.0).max(-1, keepdim=True)
        clashp = torch.where(cs > clash, take(pa, ck).squeeze(1), clashp)
        clash = torch.maximum(clash, cs)

        # kicks: how fast the kicker's own leg drives into the other robot
        red = torch.where(h & self.kicker[ia] & self.kickable[ib], -dot(va, nrm).squeeze(-1), 0.0).amax(-1)
        blue = torch.where(h & self.kicker[ib] & self.kickable[ia], dot(vb, nrm).squeeze(-1), 0.0).amax(-1)
        kick = torch.maximum(kick, torch.stack((red, blue), -1))

        # Feet. Having no mass, a foot passes the floor's push straight on to its shin. The ankle's motor is a spring
        # and damper toward its target: here it turns the foot by itself, below it gives way to the push on the soles.
        was, _, _ = self._ground_local(bend)
        lo, hi = self.alo[HINGES:HINGES + 2], self.ahi[HINGES:HINGES + 2]
        bend = torch.minimum(torch.maximum(bend + ((goal - bend) * akp / (akp + akd)).clamp(-TURN_MOST * H, TURN_MOST * H), lo), hi) * free
        give = torch.where((bend < lo + 1e-3) | (bend > hi - 1e-3), 0.0, 1 / (akp + akd)) * free      # rigid at the end of its range
        gloc, roll, pitch = self._ground_local(bend)
        Qs = q.view(n, 2, NB, 4)[:, :, SHINS]
        hub = x.view(n, 2, NB, 3)[:, :, SHINS] + qrot(Qs, self.ankle.expand(n, 2, 2, 3))
        axes = [qrot(Qs, a)[:, :, :, None].expand(-1, -1, -1, 4, -1) for a in (roll, pitch)]
        feet = lambda t: t.view(n, 2, self.ng, -1)[:, :, :N_FOOT_PTS].reshape(n, 2, 2, 4, -1)           # by robot, foot, corner
        rest = lambda t, fill=0.0: torch.cat((t.reshape(n, 2, N_FOOT_PTS, 1), t.new_full((n, 2, self.ng - N_FOOT_PTS, 1), fill)), 2).flatten(1, 2)

        # ground contacts
        gx, gq = x[:, self.gbody], q[:, self.gbody]
        r = qrot(gq, gloc)
        p = gx + r
        # What is under the disc and nearer its rim than its top came in from the side: it is let go, not pulled up through it.
        rim, out = arena.view(-1, 1, 1), lambda u: u[..., :2].square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
        inside = rim - out(p)
        # Nor is a limb whose middle is under it. A blade is caught at any depth if its arm is above.
        on = (inside > 0) & (inside > -p[..., 2:]) & ((gx[..., 2:] > 0) | (inside > RIM)) & torch.where(self.steel, out(gx) < rim, p[..., 2:] > -0.25)
        r = r - up * self.grad
        depth = self.grad - p[..., 2:]
        touch = on & (depth > 0) & gon
        gim, gI = self.im[:, self.gbody], iIw[:, self.gbody]
        rn = cross(r, up.expand_as(r))
        turn = [cross(a, feet(p) - hub[:, :, :, None]) for a in axes]          # how each corner moves as its foot rolls and pitches
        soft = lambda u: rest(sum(give[..., None, k:k + 1] * dot(turn[k], u).square() for k in (0, 1)))
        prev = x0[:, self.gbody] + qrot(q0[:, self.gbody], was)
        most = (torch.where(inside > RIM, *LIFT) * H + (prev - p)[..., 2:]).clamp_min(0)
        ln = torch.where(touch, torch.minimum(depth, most), 0.0) / (gim + dot(rn, sym_mul(gI, rn)) + soft(up[:, None, None]))
        mv = (p - prev) * self.grav.new_tensor([1., 1., 0.])
        ml = mv.square().sum(-1, keepdim=True).clamp_min(1e-14).sqrt()
        td = mv / ml
        rt = cross(r, td)
        down = (feet(on * (2 + depth / EDGE[2])).clamp(0, 1)).sum(3, keepdim=True)
        edge = torch.where(akp[..., None, :1] > 0, (EDGE[0] + EDGE[1] * (down - 1)).clamp(EDGE[0], 1), 1.0)
        mu = MU_GROUND * rest(edge.expand(-1, -1, -1, 4, -1), 1.0) * torch.where(self.steel, BLADE_GRIP, 1.0)
        lt = torch.minimum(ml / (gim + dot(rt, sym_mul(gI, rt)) + soft(feet(td))), mu * ln)
        P = ln * up - lt * td
        cnt = torch.zeros_like(x[..., :1]).index_add(1, self.gbody, touch.float()).clamp_min(1)
        # the floor's torque about each ankle turns the foot; past the motor's strength it holds no more, and the foot gives way
        Pf = feet(P / cnt[:, self.gbody])
        twist = torch.cat([dot(t, Pf).sum(3) for t in turn], -1)
        keep = torch.where(give > 0, (atau / twist.abs().clamp_min(1e-12)).clamp(max=1), 1.0)
        held = keep.amin(-1, keepdim=True)
        rise = torch.cat([t[..., 2:] for t in turn], -1)
        sunk = feet(torch.where(touch, depth, 0.0)) * (1 - held)[..., None]
        yielded = ((keep <= held + 1e-6) & (keep < 1)) * (rise * sunk).sum(3) / rise.square().sum(3).clamp_min(1e-4)
        bend = torch.minimum(torch.maximum(bend + give * twist * held + yielded, lo), hi) * free
        held = rest(held[..., None, :].expand(-1, -1, -1, 4, -1), 1.0)
        P, ln, lt = P * held, ln * held, lt * held
        gloc, _, _ = self._ground_local(bend)
        P = P / cnt[:, self.gbody]
        x = x.index_add(1, self.gbody, gim * P)
        dth = dth.index_add(1, self.gbody, sym_mul(gI, cross(r, P)))
        q = qapply(q, dth)
        t = touch.float().view(n, 2, self.ng)
        foot = torch.stack((t[..., :4].amax(-1), t[..., 4:8].amax(-1)), -1)

        # joints
        for c in self.colors:
            a, b = c["a"], c["b"]
            qa, qb = q[:, a], q[:, b]
            Sa, Sb, ma, mb = iIw[:, a], iIw[:, b], self.im[:, a], self.im[:, b]
            rq = qmul(qconj(qa), qb)
            rq0 = qmul(qconj(q0[:, a]), q0[:, b])
            rv = rotvec(rq)
            lim = torch.minimum(torch.maximum(rv, c["lo"]), c["hi"])
            out = (rv - lim).abs() > 1e-6
            tgt = torch.where(out, lim, qt[:, c["j"]])
            err = qvec2(qmul(rq, qconj(qexp(tgt))))
            dq = qvec2(qmul(rq, qconj(rq0)))
            power = motor[:, c["j"]]
            dead = power < DEAD
            kp = torch.where(out, 4000.0, torch.where(dead, 0.0, c["kp"] * power)) * H * H
            kd = torch.where(out, torch.where(dead, 100.0, 20.0), c["kd"]) * H
            tau = torch.where(out, 1500.0, c["tau"] * torch.where(dead, DRAG, power)) * H * H
            Ra = qmat(qa)
            W = sym_conj(Sa + Sb, Ra)
            g = 1 / (kp + kd)
            o = torch.zeros_like(g[..., 0])
            W = W + torch.stack((g[..., 0], o, o, g[..., 1], o, g[..., 2]), -1)
            l = sym_solve(W, -(kp * err + kd * dq) * g)
            l = torch.maximum(torch.minimum(l, tau), -tau) * att[:, c["j"]]
            lw = (Ra * l.unsqueeze(-2)).sum(-1)
            qa = qapply(qa, -sym_mul(Sa, lw))
            qb = qapply(qb, sym_mul(Sb, lw))
            # ball-and-socket position
            ra, rb = qrot(qa, c["la"].expand(n, -1, -1)), qrot(qb, c["lb"].expand(n, -1, -1))
            xa, xb = x[:, a], x[:, b]
            C = xb + rb - xa - ra
            K = sym_skew(Sa, ra) + sym_skew(Sb, rb)
            m = (ma + mb).squeeze(-1).expand_as(o)
            K = K + torch.stack((m, o, o, m, o, m), -1)
            P = -sym_solve(K, C) * att[:, c["j"]]
            x = x.index_copy(1, a, xa - ma * P).index_copy(1, b, xb + mb * P)
            q = q.index_copy(1, a, qapply(qa, -sym_mul(Sa, cross(ra, P)))) \
                .index_copy(1, b, qapply(qb, sym_mul(Sb, cross(rb, P))))

        # The joints have just dragged the feet along, so grip again, with what is left of
        # the same grip: sideways force never exceeds MU_GROUND times the force on the floor.
        held = -lt * td
        for _ in range(GRIPS):
            gx, gq = x[:, self.gbody], q[:, self.gbody]
            r = qrot(gq, gloc)
            mv = (gx + r - prev) * self.grav.new_tensor([1., 1., 0.])
            r = r - up * self.grad
            ml = mv.square().sum(-1, keepdim=True).clamp_min(1e-14).sqrt()
            td = mv / ml
            rt = cross(r, td)
            want = held - td * ml / (gim + dot(rt, sym_mul(gI, rt)))
            size = want.square().sum(-1, keepdim=True).clamp_min(1e-20).sqrt()
            want = want * (mu * ln / size).clamp(max=1)
            P = (want - held) / cnt[:, self.gbody]
            held = want
            x = x.index_add(1, self.gbody, gim * P)
            q = qapply(q, torch.zeros_like(x).index_add(1, self.gbody, sym_mul(gI, cross(r, P))))

        v = ((x - x0) / H).clamp(-25, 25) * 0.9998
        w = (qvec2(qmul(q, qconj(q0))) / H).clamp(-45, 45) * 0.9995
        return x, q, v, w, best, bestp, bestc, bests, clash, clashp, kick, side, foot, bend

    def tick(self, target):
        """Advance 1/60 s with joint targets (n,2,ACT). Returns per-tick events."""
        fixed, start, hits, rest = self._start(target)
        x, q, v, w, bend = start
        x, q, v, w, *hits, side, foot, bend = self.go(x, q, v, w, self.arena, *fixed, *hits, self.side, *rest[:2], bend, *rest[2:])
        return self._end((x, q, v, w, bend), side, foot, fixed, hits, rest)

    def loop(self, x, q, v, w, arena, qt, att, motor, gon, pairs, pon, *more):
        """All the substeps of a tick. kernel.py does the same as one program."""
        *hits, side, ca, cb, bend, goal, akp, akd, atau, free = more
        foot = 0
        for _ in range(SUBSTEPS):
            x, q, v, w, *hits, side, f, bend = self._sub(x, q, v, w, arena, qt, att, motor, gon, pairs, pon, *hits, side, ca, cb, bend, goal, akp, akd, atau, free)
            foot = foot + f
        return x, q, v, w, *hits, side, foot, bend

    def _begin(self, target):
        """What stays the same through a tick, how it starts, no hits yet, and what else the substeps need."""
        n = self.n
        target = self.target + SMOOTH * (target - self.target)
        self.target = target
        qt = torch.zeros(n, 2, NJ * 3, device=self.device)
        qt[..., self.act_idx] = target[..., :HINGES]
        qt = qt.view(n, 2 * NJ, 3)
        x, q, v, w = self.x, self.q, self.v, self.w
        gone = self.gone()
        att = (self.cut[..., 1:] < 1).float().view(n, 2 * NJ, 1)
        motor = (1 - (1 - LIMP) * gone[..., 1:]) * (1 - HURT * self.cut[..., 1:])
        motor = (motor * torch.where(self.beaten, BEATEN, 1.0)[..., None]).view(n, 2 * NJ, 1)
        capon = 1 - gone[..., self.cbody]
        gon = torch.ones(n, 2, self.ng, dtype=torch.bool, device=self.device)
        gon[..., -len(_LOOSE):] = gone[..., self.loose] > 0
        gon = gon | self.steel.view(1, 2, self.ng)
        hips = x.view(n, 2, NB, 3)[:, :, :1]
        above = (hips[..., 2] > 0) | (hips[..., :2].norm(dim=-1) < self.arena.view(-1, 1, 1) - RIM)
        gon = (gon & (above | (gone[..., self.gbody[:self.ng]] > 0))).view(n, 2 * self.ng, 1)
        # an ankle is as strong as its knee
        power = motor.view(n, 2, NJ, 1)[:, :, [6, 8]]
        dead, bend, goal, free = power < DEAD, self.bend, target[..., HINGES:].reshape(n, 2, 2, 2), 1 - self.locked[..., None, None].float()
        akp = torch.where(dead, 0.0, self.ankle_kp * power) * H * H
        akd = self.ankle_kd * torch.where(dead, DRAG, 1.0) * H         # a dead foot hangs loose, so that a limp robot crumples
        atau = self.ankle_tau * torch.where(dead, DRAG, power) * H * H
        ca, cb = self._caps_local(bend)
        pairs = self._bp(x, q, v, w, capon, ca, cb)
        on = capon.flatten(1)
        pon = (torch.gather(on, 1, torch.div(pairs, NC, rounding_mode="floor") + NC * self.rob_a) * torch.gather(on, 1, pairs % NC + NC * self.rob_b)) > 0
        best = torch.zeros(n, 4, device=self.device)
        bestp = torch.zeros(n, 4, 3, device=self.device)
        bestc, bests = torch.zeros(n, 4, dtype=torch.long, device=self.device), torch.zeros(n, 4, device=self.device)
        clash, clashp = torch.zeros(n, 1, device=self.device), torch.zeros(n, 3, device=self.device)
        kick = torch.zeros(n, 2, device=self.device)
        return ((qt, att, motor, gon, pairs, pon), (x, q, v, w, bend),
                (best, bestp, bestc, bests, clash, clashp, kick), (ca, cb, goal, akp, akd, atau, free))

    def _finish(self, moved, side, foot, fixed, hits, rest):
        """After the substeps: the new state, the motors' work, the cuts, and who is down."""
        n, (x, q, v, w, bend), (qt, att, motor), goal, gone = self.n, moved, fixed[:3], rest[2], self.gone()
        best, bestp, bestc, bests, clash, clashp, kick = hits
        self.x, self.q, self.v, self.w, self.side = x, q, v, w, side
        self.bend, self.bendv = bend, (bend - self.bend) / TICK
        self.foot = (foot > 0).float() * (1 - gone[..., [7, 9]])

        # how hard the motors worked, in watts: every joint's torque times how fast it turns, braking too
        X, Q, V, W = self.robots()
        qp = Q[:, :, self.jpar]
        angle = rotvec(qmul(qconj(qp), Q[:, :, self.jch]))
        rate = qrot(qconj(qp), W[:, :, self.jch] - W[:, :, self.jpar])
        kp, kd, tau = self.drive
        f = (motor * att).view(n, 2, NJ, 1)
        power = ((kp * f * (qt.view(n, 2, NJ, 3) - angle) - kd * f * rate).clamp(-tau, tau) * rate).abs().sum((-1, -2))
        f = f[:, :, [6, 8]]
        power = power + (torch.maximum(torch.minimum(f * (self.ankle_kp * (goal - bend) - self.ankle_kd * self.bendv), self.ankle_tau), -self.ankle_tau) * self.bendv).abs().sum((-1, -2))

        best = best.view(n, 2, 2)
        live = (self.cool <= 0) & (best > 0)
        part = self.cpart[bestc].view(n, 2, 2)
        dmg = torch.where(live, best / self.tough[part], 0.0)   # by attacker, by blade
        self.cool = torch.where(live, HIT_COOLDOWN, (self.cool - TICK).clamp_min(0))
        dmg = torch.where(self.sealed[:, None, None], 0.0, dmg)
        # speed of a fresh kick by a robot on its feet, else 0
        kick = torch.where((kick > KICK_SPEED) & (self.kick_cool <= 0) & (self.down == 0) & ~self.beaten & ~self.sealed[:, None], kick, 0.0)
        self.kick_cool = torch.where(kick > 0, KICK_COOLDOWN, (self.kick_cool - TICK).clamp_min(0))
        before = self.cut
        self.cut = before.scatter_add(2, part.flip(1), dmg.flip(1)).clamp(max=1)

        # a stab shoves its victim along the blade, and the attacker equally the other way
        body = self.cbody[bestc].view(n, 2, 2)
        shove = self.stab_shove[bestc].view(n, 2, 2) * best * bests.view(n, 2, 2) * (dmg > 0) * (self.mass[body] / MASS[1]).clamp(max=1)
        hand, tip = self.blades()
        push = (shove / BLADE_LEN).unsqueeze(-1) * (tip - hand)                     # (n, attacker, blade, 3)
        far = body + NB * torch.tensor([1, 0], device=self.device).view(1, 2, 1)
        near = torch.tensor([1, NB + 1], device=self.device).view(1, 2, 1).expand(n, 2, 2)
        dv = torch.zeros_like(v)
        for b, sign in ((far, 1.0), (near, -1.0)):
            b = b.reshape(n, 4, 1)
            dv = dv.scatter_add(1, b.expand(n, 4, 3), sign * push.view(n, 4, 3) / self.mass[b % NB])
        self.v = v + dv

        # Any stance on the feet is fine, however low. Running back rather than clearing at
        # once means that bouncing on the floor does not stop the count.
        floor = self.on_floor() > 0
        self.down = torch.where(floor, self.down + TICK, (self.down - RISE * TICK).clamp_min(0))
        # The count to losing starts again whenever it moves: a robot that wriggles has to be finished off.
        self.going = self.going + (self.v - self.going) * (TICK / WRIGGLE_TIME)        # each part's velocity, shaking averaged out
        fastest = (self.going.view(n, 2, NB, 3).square().sum(-1) * (1 - gone)).amax(-1)
        self.still = torch.where(floor & (fastest < WRIGGLE ** 2), self.still + TICK, 0.0)
        return dict(dmg=dmg, stab=bests.view(n, 2, 2) * (dmg > 0), cuts=self.cut - before, hit_pos=bestp.view(n, 2, 2, 3), clash=clash[:, 0], clash_pos=clashp, kick=kick, power=power)

    # -- queries ---------------------------------------------------------
    def robots(self):
        n = self.n
        return (self.x.view(n, 2, NB, 3), self.q.view(n, 2, NB, 4),
                self.v.view(n, 2, NB, 3), self.w.view(n, 2, NB, 3))

    def head(self):
        X, Q, _, _ = self.robots()
        return X[:, :, 1] + qrot(Q[:, :, 1], self.head_loc.expand(self.n, 2, 3))

    def on_floor(self):
        """(n,2): 1 for a robot touching the floor with anything but its feet."""
        return (self.touching() > 0).float()

    def soles(self):
        """(n,2,8): how high each corner of the left foot, then the right, is above the floor."""
        X, Q, _, _ = self.robots()
        b = self.gbody[:N_FOOT_PTS]
        at = self._ground_local(self.bend)[0].view(self.n, 2, self.ng, 3)[:, :, :N_FOOT_PTS]
        return (X[:, :, b] + qrot(Q[:, :, b], at))[..., 2]

    def touching(self):
        """(n,2): how many of hips, chest, head, elbows, hands and knees are on the floor. Severed parts do not count."""
        X, Q, _, _ = self.robots()
        k = self.off_feet
        b = self.gbody[k]
        p = X[:, :, b] + qrot(Q[:, :, b], self.gloc[0, k].expand(self.n, 2, len(k), 3))
        on = (p[..., 2] - self.grad[0, k, 0] < 0.03) & (p[..., 2] > -0.25) & (p[..., :2].square().sum(-1) < self.arena[:, None, None] ** 2)
        return (on & (self.gone()[..., b] == 0)).float().sum(-1)

    def blades(self):
        """Hand and tip positions, (n, 2, 2, 3) each."""
        X, Q, _, _ = self.robots()
        f = self.cbody[:2]
        e = (self.n, 2, 2, 3)
        return (X[:, :, f] + qrot(Q[:, :, f], self.hand_loc.unsqueeze(0).expand(*e)),
                X[:, :, f] + qrot(Q[:, :, f], self.tip_loc.unsqueeze(0).expand(*e)))

    def joint_error(self):
        """Largest joint separation in metres: a solver health check."""
        X, Q, _, _ = self.robots()
        la = torch.stack([torch.tensor(j[2], device=self.device) - self.com[j[0]] for j in _J])
        lb = torch.stack([torch.tensor(j[2], device=self.device) - self.com[j[1]] for j in _J])
        e = (self.n, 2, NJ, 3)
        pa = X[:, :, self.jpar] + qrot(Q[:, :, self.jpar], la.expand(*e))
        pb = X[:, :, self.jch] + qrot(Q[:, :, self.jch], lb.expand(*e))
        return (pa - pb).norm(dim=-1)
