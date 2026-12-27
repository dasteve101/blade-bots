"""Fight rules, observations and rewards on top of the physics."""
import math
import torch
from .sim import (Sim, ACT, HINGES, SHINS, ARENA_R, CHUNK, DOWN_SECONDS, HIT_SPEED, KICK_SPEED, NB, NJ, TICK, cross, dot, qconj, qmul, qrot, qvec2)

ACT_DIM = ACT * CHUNK
OBS_DIM = 309
DT = TICK * CHUNK
REASONS = ["none", "beheaded", "halved", "disarmed", "ringout", "knockdown", "timeout"]


def to_frame(yaw_c, yaw_s, v):
    """Rotate world vectors into a robot's heading frame."""
    x, y, z = v.unbind(-1)
    return torch.stack((yaw_c * x + yaw_s * y, -yaw_s * x + yaw_c * y, z), -1)


AFTER_STEPS = 45     # the winner must keep its feet this long (1.5 s) after the fight

WIN = 10.0                                                  # for winning by cutting
# A winner without a scratch gets this much more. It shrinks with every injury, to nothing once they add up to a whole part
# cut off: at generation 33,500 only one winner in ten was untouched, too few to learn from if it were all or nothing. It was
# 2 until generation 45,000, when still only one in ten was.
UNHURT = 5.0
LOSS = 4.0                                                  # cost of losing, except over the edge
RING = 12.0                                                 # going over the edge costs this, and pays the other robot the same
TIMEOUT = 5.0                                               # what running out of time costs both
EVEN, SLOW, FADE = 30.0, 5.0, 20.0                          # s: a win pays in full until EVEN, then ever less, down to SLOW less at the time limit
# How much a reward keeps of its worth for every decision (30 a second) it lies ahead. All of it: fights are short and
# always end, so a win counts the same however far off it is.
GAMMA = 1.0
# Each decision with more than the feet on the floor costs FLOOR[0], and FLOOR[1] more for every part that
# touches, so that each one lifted pays at once. Lying there for a whole fight (1,800 decisions)
# must still cost less than losing, or a fallen robot would rather give up.
FLOOR = (.0005, .0002)
# Falling costs up to this much at once, the lower the body the more, and rising pays it back bit by bit: all of it once
# only the feet touch, however low the crouch. What is paid is only ever the change, so nothing is earned by falling and
# rising over and over, or by thrashing about, and a robot that loses on the floor never gets it back.
LOW = 3.0
# Stopping a blade with a blade pays the defender BLOCK, and costs the attacker nothing. It must have been coming at the
# body fast enough to cut, and if that blade cuts within HELD ticks after all, the block is paid back. BLOCKS a fight at
# most, so that winning always matters far more than tapping blades together.
BLOCK, BLOCKS, HELD = 0.35, 4, 20
# A small nudge to use the legs and the point of the blade: a kick pays KICK for each m/s over KICK_SPEED, 0.4 at most, and
# a stab STAB. HITS of each a fight at most, and kicks only at a robot on its feet: by generation 35,000 blue had learned
# to stand over a fallen red and kick it for a minute rather than finish it.
KICK, STAB, HITS = 0.08, 0.6, 4
# What the motors spend, per joule, so that they choose their moves rather than thrash. At generation 16,850 a robot ran at
# about 3.5 kW, which makes 0.5 for a fight of 15 s. Standing still must never pay better than winning.
EFFORT = 1e-5
STRIKE = 1.5                                                # hips this close (m) can reach each other with a blade


class FightEnv:
    def __init__(self, n, device, compile=True, max_seconds=60.0, down_limit=DOWN_SECONDS, noise=1.0):
        self.sim = Sim(n, device, compile)
        self.n, self.device, self.noise = n, device, noise
        self.max_steps, self.down_limit = int(max_seconds / DT), down_limit
        self.t = torch.zeros(n, device=device)
        self.finish = True                                  # a fallen robot is counted out only while it lies still
        self.style = None                                   # "stab" or "kick": pay extra for it, see taste()
        self.poise = 0.0                                    # extra pay for being on your feet (first lesson)
        self.worst = torch.zeros(n, 2, device=device)       # highest the count got since each was last properly up
        self.after = torch.zeros(n, device=device)          # steps since the fight was decided
        self.lost_parts = torch.zeros(n, 2, device=device)
        self._obs = torch.compile(self._observe, dynamic=False) if compile else self._observe
        self.sim.reset(torch.ones(n, dtype=torch.bool, device=device), noise)
        self.ground = torch.zeros(n, 2, device=device)      # metres each has closed so far
        self.met = self.gap() < STRIKE + 0.5                # already within striking distance, or started there
        self.stood = self.footing(self.sim.touching())      # as it was a decision ago
        self.hits = torch.zeros(n, 2, 2, device=device)     # kicks and stabs paid to each so far
        self.held = torch.zeros(n, 2, 2, device=device)     # ticks left in which each blade, once blocked, must not cut
        self.blocks = torch.zeros(n, 2, device=device)      # paid to each so far

    def gap(self):
        X = self.sim.robots()[0][:, :, 0, :2]
        return (X[:, 1] - X[:, 0]).square().sum(-1).clamp_min(1e-6).sqrt()

    def height(self):
        """0 flat on the floor .. 1 standing."""
        return ((self.sim.head()[..., 2] - 0.15) / 1.45).clamp(0, 1)

    def footing(self, touching):
        """(n,2): LOW with only the feet on the floor, down to 0 lying flat on it."""
        hips = ((self.sim.robots()[0][:, :, 0, 2] - 0.15) / 0.8).clamp(0, 1)
        return LOW * torch.where(touching == 0, 1.0, (self.height() + hips) / 2)

    def coming(self):
        """(n, attacker, blade): is its tip near the other's trunk, and closing in fast enough to cut?"""
        X, _, V, W = self.sim.robots()
        _, tip = self.sim.blades()
        fore, trunk = [3, 5], [0, 1]
        way = X.flip(1)[:, :, trunk].mean(2)[:, :, None] - tip
        gap = way.square().sum(-1).clamp_min(1e-6).sqrt()
        speed = V[:, :, fore] + cross(W[:, :, fore], tip - X[:, :, fore]) - V.flip(1)[:, :, trunk].mean(2)[:, :, None]
        return ((speed * way).sum(-1) / gap > HIT_SPEED) & (gap < 1.3)

    def blocked(self, ev, coming):
        """Pay (n,2) for one tick's blocks, and how many each robot made less those that failed after all."""
        hand, tip = self.sim.blades()
        line, at = tip - hand, ev["clash_pos"][:, None, None]
        near = at - hand - (((at - hand) * line).sum(-1) / line.square().sum(-1)).clamp(0, 1)[..., None] * line
        near = near.square().sum(-1)                        # the blade that met the other's is the one at the spot
        met = (near == near.amin(-1, keepdim=True)) & (ev["clash"] > 1.5)[:, None, None]
        cut = ev["dmg"] > 0
        failed = cut & (self.held > 0)
        new = coming & met & ~cut & (self.held == 0) & (self.blocks.flip(1) < BLOCKS)[..., None]
        self.held = torch.where(new, float(HELD), torch.where(cut, 0.0, (self.held - 1).clamp_min(0)))
        made = (new.float() - failed.float()).sum(-1).flip(1)
        self.blocks = self.blocks + made
        return BLOCK * made, made

    def obs(self):
        s = self.sim
        X, Q, V, W = s.robots()
        hand, tip = s.blades()
        return self._obs(X, Q, V, W, hand, tip, s.head(), s.cut, s.gone(), s.cool, s.foot, s.target, s.arena, s.bend, s.bendv, s.soles())

    def _observe(self, X, Q, V, W, hand, tip, head, cut, gone, cool, foot, target, arena, bend, bendv, soles):
        """Joint points, angles and velocities of both robots, in own heading frame."""
        n, s = self.n, self.sim
        ex = torch.zeros_like(X[:, :, 0]) + X.new_tensor([1., 0., 0.])
        ez = torch.zeros_like(X[:, :, 0]) + X.new_tensor([0., 0., 1.])
        fwd = qrot(Q[:, :, 0], ex)
        # heading that also makes sense lying down: where the front points, plus where it
        # would point if the robot were pitched back upright
        left = qrot(Q[:, :, 0], ex.roll(1, -1))
        hx, hy = fwd[..., 0] + left[..., 1], fwd[..., 1] - left[..., 0]
        l = (hx * hx + hy * hy).clamp_min(1e-6).sqrt()
        c, sn = hx / l, hy / l
        org = X[:, :, 0] * X.new_tensor([1., 1., 0.])
        C, S = c[..., None], sn[..., None]
        loc = lambda p: to_frame(C, S, p - org[:, :, None])
        vec = lambda v: to_frame(C, S, v)
        one = lambda v: to_frame(c, sn, v)
        f = lambda t: t.flatten(2)
        opp = lambda t: t.flip(1)

        # severed parts vanish from view
        has = (1 - gone)[..., None]
        arm = has[:, :, [3, 5]]
        shin = has[:, :, SHINS]
        jhas = has[:, :, 1:]
        qp, qc = Q[:, :, s.jpar], Q[:, :, s.jch]
        ang = qvec2(qmul(qconj(qp), qc)) * jhas
        jv = qrot(qconj(qp), W[:, :, s.jch] - W[:, :, s.jpar]) * jhas
        cen = one(-org)
        fore = [3, 5]                                       # the forearms carry the blades
        swing = V[:, :, fore] + cross(W[:, :, fore], tip - X[:, :, fore])       # how each blade's tip moves
        edge = arena.view(-1, 1, 1) - org.square().sum(-1, keepdim=True).clamp_min(1e-8).sqrt()
        parts = [
            f(loc(X) * has), 0.2 * f(vec(V) * has), f(ang), 0.1 * f(jv),                     # 30 30 27 27
            one(qrot(Q[:, :, 0], ez)), one(qrot(Q[:, :, 1], ez)), 0.2 * one(W[:, :, 0]),  # 9
            f(loc(tip) * arm),                                                          # 6
            f(loc(opp(X)) * opp(has)).clamp(-6, 6), 0.2 * f(vec(opp(V)) * opp(has)),                    # 60
            f(loc(opp(hand)) * opp(arm)).clamp(-6, 6), f(loc(opp(tip)) * opp(arm)).clamp(-6, 6),        # 12
            one(opp(head) - org).clamp(-6, 6), one(opp(fwd)),                     # 6
            cen[..., :2] / ARENA_R, edge.clamp(-1, 2),                            # 3
            2 * f(cool), 2 * f(opp(cool)), foot, opp(foot),                       # 8
            target[..., :HINGES],                                                 # 19
            (X[:, :, :1, 2]), (opp(X)[:, :, 0, :1] * 0 + dot(one(opp(X)[:, :, 0] - org), one(opp(X)[:, :, 0] - org)).clamp(1e-8, 36).sqrt()),
            opp(X)[:, :, :1, 2], opp(cen[..., :1] * 0 + edge).clamp(-1, 2),       # 4
            cut, opp(cut), gone[..., 2:], opp(gone)[..., 2:],                     # 36
            0.2 * f(vec(swing) * arm), 0.2 * f(vec(opp(swing)) * opp(arm)),       # 12
            # added with the ankles, at the end so that older fighters still see what they learned to
            f(bend * shin), 0.1 * f(bendv * shin), target[..., HINGES:],          # 12
            5 * f(soles.view(n, 2, 2, 4) * shin).clamp(-.4, .4),          # 8: how the soles meet the floor
        ]
        return torch.cat(parts, -1).clamp(-10, 10)

    def clock(self):
        """(n,2,2) Two views of how long the fight has been going, at a scale near 1: one steady, one that starts to fall
        at 15 s, to -1 when time runs out. For the critic only."""
        curve = lambda t: math.exp(-t / 20)
        late = ((-self.t * DT / 20).exp() - curve(15)).clamp(max=0) / (curve(15) - curve(self.max_steps * DT))
        return torch.stack((self.t * DT / 15 - 1, late), -1)[:, None].expand(-1, 2, -1)

    def haste(self):
        """(n,) What being slow costs the winner: nothing until EVEN seconds, then growing to SLOW when time runs out."""
        curve = lambda t: math.exp(-t / FADE)
        end = self.max_steps * DT
        return SLOW * ((-self.t * DT / FADE).exp() - curve(EVEN)).clamp(max=0) / (curve(EVEN) - curve(end))

    def judge(self):
        """Who has lost (n,2), why (index into REASONS), and whether time ran out."""
        s = self.sim
        gone = s.gone()
        head, half = s.cut[..., 0] >= 1, s.cut[..., 1] >= 1
        arms = (gone[..., 3] + gone[..., 5]) >= 2
        lost_ring = s.robots()[0][:, :, 0, 2] < -0.6
        lost_down = ((s.still if self.finish else s.down) > self.down_limit) & ~lost_ring
        lost = head | half | arms | lost_ring | lost_down
        timeout = (self.t >= self.max_steps) & ~lost.any(-1)
        reason = torch.zeros(self.n, dtype=torch.long, device=self.device)
        for k, why in reversed(list(enumerate((head, half, arms, lost_ring, lost_down), 1))):
            reason = torch.where(why.any(-1), k, reason)
        reason = torch.where(timeout, 6, reason)
        return lost, reason, timeout

    def struck(self, ev, standing):
        """Pay (n,2) for one tick's kicks and stabs. standing: which robots were on their feet."""
        kick = (ev["kick"] > 0) & standing.flip(1) & (self.hits[..., 0] < HITS)
        stab = torch.minimum(ev["stab"].sum(-1), HITS - self.hits[..., 1])
        self.hits = self.hits + torch.stack((kick.float(), stab), -1)
        return KICK * (ev["kick"] - KICK_SPEED).clamp(0, 5) * kick + STAB * stab

    def step(self, act):
        """act: (n, 2, CHUNK*ACT). Returns reward (n,2), end (n,), info.

        A decided fight keeps running for AFTER_STEPS with the loser's motors cut, so
        the winner learns to stay standing. info["over"] (n,2) marks whose episode
        finished on this step: the loser's when it loses, the winner's at the end.
        """
        s = self.sim
        after = s.sealed                                    # already decided before this step
        a = act.view(self.n, 2, CHUNK, ACT).clamp(-1, 1)
        kick, kicks, stabs, struck, joules, block, blocks = 0, 0, 0, 0, 0, 0, 0
        events = []
        for k in range(CHUNK):
            coming, standing = self.coming(), s.down == 0
            ev = s.tick(s.action_to_target(a[:, :, k]))
            pay, made = self.blocked(ev, coming)
            block, blocks = block + pay, blocks + made
            struck = struck + self.struck(ev, standing)
            kick = kick + (ev["kick"] - KICK_SPEED).clamp(0, 5)
            kicks = kicks + (ev["kick"] > 0)
            stabs = stabs + ev["stab"].sum(-1)
            joules = joules + ev["power"] * TICK
            events.append(ev)
        self.t += 1
        maimed = s.gone()[..., 2:].amax(-1)
        self.worst = torch.maximum(self.worst, s.down)
        rose = (self.worst > 0.5) & (s.down == 0) & ~s.beaten
        self.worst = torch.where(s.down == 0, 0.0, self.worst)

        tall = self.height()
        X, Q, V, W = s.robots()
        ez = torch.zeros_like(X[:, :, 0]) + X.new_tensor([0., 0., 1.])
        up = qrot(Q[:, :, 1], ez)[..., 2]
        to = (X.flip(1)[:, :, 0] - X[:, :, 0]) * X.new_tensor([1., 1., 0.])
        dist = to.square().sum(-1).clamp_min(1e-6).sqrt()
        dirn = to / dist[..., None]
        close = (V[:, :, 0] * dirn).sum(-1)
        touching = s.touching()
        floor = (touching > 0).float()
        stood = self.footing(touching)
        rise, self.stood = stood - self.stood, stood

        winner = after[:, None] & ~s.beaten
        fell = winner & (X[:, :, 0, 2] < -0.6)               # over the edge; a stumble can be saved
        self.after = torch.where(after, self.after + 1, self.after)
        after_end = after & (fell.any(-1) | (self.after >= AFTER_STEPS))

        lost, reason, timeout = self.judge()
        fresh = ~after
        lost, timeout = lost & fresh[:, None], timeout & fresh
        reason = torch.where(fresh, reason, 0)
        decided = lost.any(-1) | timeout
        won = lost.flip(1) & ~lost
        goes_on = won.any(-1)                               # someone is left to stay standing
        end = after_end | (decided & ~goes_on)
        over = lost | end[:, None]
        s.sealed = after | goes_on
        s.beaten = s.beaten | (lost & goes_on[:, None])

        # how fast each robot got to striking distance (for the log only)
        self.ground = self.ground + close * DT * ~self.met[:, None]
        arrive = (dist[:, 0] < STRIKE) & ~self.met & fresh
        self.met = self.met | arrive
        pace = self.ground / (self.t * DT).clamp_min(0.2)[:, None]
        # no pay for how it stands or where it looks, so that it can try any position
        reward = (self.poise * tall * up.clamp(0, 1)          # first lesson only
                  - FLOOR[0] * floor - FLOOR[1] * touching    # only feet belong on the floor
                  + rise
                  # cuts pay nothing in themselves, only the win they lead to
                  + struck
                  + block
                  - EFFORT * joules
                  - lost.float() * torch.where(X[:, :, 0, 2] < -0.6, RING, LOSS)
                  # a win because the other stayed on the floor pays less, unless it was maimed
                  + won.float() * torch.where(reason[:, None] <= 3, WIN, torch.where(reason[:, None] == 4, RING, WIN / 2 * (1 + maimed.flip(1))))
                  + won.float() * UNHURT * (1 - s.cut.sum(-1)).clamp_min(0)
                  + won.float() * self.haste()[:, None]     # only the winner's, or losing fast would pay
                  - TIMEOUT * timeout.float()[:, None])
        if self.style:
            reward = reward + self.taste(X, V, W, dirn, kick, stabs)
        # after the win: stand upright and calm
        calm = (0.05 * up.clamp(0, 1) * tall - 0.02 * floor - 0.02 * V[:, :, 0].square().sum(-1).clamp_min(1e-8).sqrt().clamp(max=2)
                - 4.0 * fell.float())
        reward = torch.where(after[:, None], calm * winner, reward)
        info = dict(won=won, reason=reason, decided=decided, over=over,
                    stood=after_end & (winner & (s.down == 0)).any(-1), fell=after_end & ~(winner & (s.down == 0)).any(-1),
                    # robots that started part way up: are they on their feet 2.5 s in?
                    tried=s.mid_move & (self.t == 75)[:, None], made=s.mid_move & (self.t == 75)[:, None] & (s.down == 0) & ~s.beaten,
                    rose=rose,
                    counted=lost & (reason == 5)[:, None], length=self.t.clone(), lost_parts=(s.cut >= 1).float().sum(-1) - self.lost_parts,
                    kicks=kicks, stabs=stabs, blocks=blocks * fresh[:, None], joules=joules * ~after[:, None], fresh=fresh, arrive=arrive, pace=pace.sum(-1), dist=dist[:, 0], events=events)
        return reward, end, info

    def taste(self, X, V, W, dirn, kick, stabs):
        """Extra pay that makes a specialist to spar against: for landing its move, and for real tries. Pay tries well
        at first to break old habits, then little, or it threatens for ever and never finishes a fight."""
        s = self.sim
        length = lambda v: v.square().sum(-1).clamp_min(1e-8).sqrt()
        if self.style == "kick":
            legs = [7, 9]
            swing = ((V[:, :, legs] - V[:, :, :1]) * dirn[:, :, None]).sum(-1)       # shins, faster than the hips
            gap = length(X[:, :, legs, None] - X.flip(1)[:, :, None, [0, 1, 6, 8]]).amin(-1)      # to its trunk or a thigh
            near = ((1.5 - gap) / 0.8).clamp(0, 1)          # they fight at sword's length, so draw it in gradually
            return 3.0 * kick + 0.3 * ((swing - 0.5).clamp(0, 5) * near * (1 - s.gone()[..., legs])).sum(-1)
        fore = [3, 5]
        hand, tip = s.blades()
        line = (tip - hand) / length(tip - hand)[..., None]
        speed = ((V[:, :, fore] + cross(W[:, :, fore], tip - X[:, :, fore])) * line).sum(-1)     # point first
        aim = X.flip(1)[:, :, None, [0, 1]] - tip[:, :, :, None]                    # from each tip to its hips and chest
        gap = length(aim)
        true = ((aim * line[:, :, :, None]).sum(-1) / gap.clamp_min(0.05) - 0.3).clamp(0, 0.6) / 0.6      # pointing at it
        good = (true * ((1.4 - gap) / 0.9).clamp(0, 1)).amax(-1)                    # both count more the closer to right
        return 10.0 * stabs + 0.05 * ((speed - 0.5).clamp(0, 5) * good * (1 - s.gone()[..., fore])).sum(-1)

    def reset(self, mask):
        self.sim.reset(mask, self.noise)
        self.t = torch.where(mask, 0.0, self.t)
        self.ground = torch.where(mask[:, None], 0.0, self.ground)
        self.met = torch.where(mask, self.gap() < STRIKE + 0.5, self.met)
        self.after = torch.where(mask, 0.0, self.after)
        self.worst = torch.where(mask[:, None], 0.0, self.worst)
        self.held = torch.where(mask[:, None, None], 0.0, self.held)
        self.blocks = torch.where(mask[:, None], 0.0, self.blocks)
        self.hits = torch.where(mask[:, None, None], 0.0, self.hits)
        m = mask[:, None]
        self.stood = torch.where(m, self.footing(self.sim.touching()), self.stood)
        # parts already missing at the start do not count as cut off in this fight
        self.lost_parts = torch.where(m, (self.sim.cut >= 1).float().sum(-1), self.lost_parts)
