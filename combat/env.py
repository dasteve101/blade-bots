"""Fight rules, observations and rewards on top of the physics."""
import torch
from .sim import (Sim, ACT, ARENA_R, CHUNK, DOWN_SECONDS, KICK_SPEED, NB, NJ, TICK, cross, dot, qconj, qmul, qrot, qvec2)

ACT_DIM = ACT * CHUNK
OBS_DIM = 277
DT = TICK * CHUNK
REASONS = ["none", "beheaded", "halved", "disarmed", "ringout", "knockdown", "timeout"]
# reward for cutting each part all the way off, paid as the cut deepens
VALUE = [6., 6., 2.5, 2., 2.5, 2., 4., 3.5, 4., 3.5]


def to_frame(yaw_c, yaw_s, v):
    """Rotate world vectors into a robot's heading frame."""
    x, y, z = v.unbind(-1)
    return torch.stack((yaw_c * x + yaw_s * y, -yaw_s * x + yaw_c * y, z), -1)


AFTER_STEPS = 100    # the winner must keep its feet this long (3.3 s) after the fight

RING_WIN = 10.0                                             # for putting the other robot over the edge; winning by cutting pays 5
STRIKE = 1.5                                                # hips this close (m) can reach each other with a blade


class FightEnv:
    def __init__(self, n, device, compile=True, max_seconds=20.0, down_limit=DOWN_SECONDS, noise=1.0):
        self.sim = Sim(n, device, compile)
        self.n, self.device, self.noise = n, device, noise
        self.max_steps, self.down_limit = int(max_seconds / DT), down_limit
        self.t = torch.zeros(n, device=device)
        self.poise = 0.0                                    # extra pay for being on your feet (first lesson)
        self.after = torch.zeros(n, device=device)          # steps since the fight was decided
        self.prev_a = torch.zeros(n, 2, ACT, device=device)
        self.lost_parts = torch.zeros(n, 2, device=device)
        self.value = torch.tensor(VALUE, device=device)
        self._obs = torch.compile(self._observe, dynamic=False) if compile else self._observe
        self.sim.reset(torch.ones(n, dtype=torch.bool, device=device), noise)
        self.tall = self.height()
        self.ground = torch.zeros(n, 2, device=device)      # metres each has closed so far
        self.met = self.gap() < STRIKE + 0.5                # already within striking distance, or started there

    def gap(self):
        X = self.sim.robots()[0][:, :, 0, :2]
        return (X[:, 1] - X[:, 0]).square().sum(-1).clamp_min(1e-6).sqrt()

    def height(self):
        """0 flat on the floor .. 1 standing."""
        return ((self.sim.head()[..., 2] - 0.15) / 1.45).clamp(0, 1)

    def obs(self):
        s = self.sim
        X, Q, V, W = s.robots()
        hand, tip = s.blades()
        return self._obs(X, Q, V, W, hand, tip, s.head(), s.cut, s.gone(), s.cool, s.foot, s.target, s.arena)

    def _observe(self, X, Q, V, W, hand, tip, head, cut, gone, cool, foot, target, arena):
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
        jhas = has[:, :, 1:]
        qp, qc = Q[:, :, s.jpar], Q[:, :, s.jch]
        ang = qvec2(qmul(qconj(qp), qc)) * jhas
        jv = qrot(qconj(qp), W[:, :, s.jch] - W[:, :, s.jpar]) * jhas
        cen = one(-org)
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
            target,                                                               # 19
            (X[:, :, :1, 2]), (opp(X)[:, :, 0, :1] * 0 + dot(one(opp(X)[:, :, 0] - org), one(opp(X)[:, :, 0] - org)).clamp(1e-8, 36).sqrt()),
            opp(X)[:, :, :1, 2], opp(cen[..., :1] * 0 + edge).clamp(-1, 2),       # 4
            cut, opp(cut), gone[..., 2:], opp(gone)[..., 2:]                      # 36
        ]
        return torch.cat(parts, -1).clamp(-10, 10)

    def judge(self):
        """Who has lost (n,2), why (index into REASONS), and whether time ran out."""
        s = self.sim
        gone = s.gone()
        head, half = s.cut[..., 0] >= 1, s.cut[..., 1] >= 1
        arms = (gone[..., 3] + gone[..., 5]) >= 2
        lost_ring = s.robots()[0][:, :, 0, 2] < -0.6
        lost_down = (s.down > self.down_limit) & ~lost_ring
        lost = head | half | arms | lost_ring | lost_down
        timeout = (self.t >= self.max_steps) & ~lost.any(-1)
        reason = torch.zeros(self.n, dtype=torch.long, device=self.device)
        for k, why in reversed(list(enumerate((head, half, arms, lost_ring, lost_down), 1))):
            reason = torch.where(why.any(-1), k, reason)
        reason = torch.where(timeout, 6, reason)
        return lost, reason, timeout

    def step(self, act):
        """act: (n, 2, CHUNK*19). Returns reward (n,2), end (n,), info.

        A decided fight keeps running for AFTER_STEPS with the loser's motors cut, so
        the winner learns to stay standing. info["over"] (n,2) marks whose episode
        finished on this step: the loser's when it loses, the winner's at the end.
        """
        s = self.sim
        after = s.sealed                                    # already decided before this step
        a = act.view(self.n, 2, CHUNK, ACT).clamp(-1, 1)
        gain, kick, kicks, stabs = 0, 0, 0, 0
        prev, rate = self.prev_a, 0
        events = []
        was_down = s.down
        for k in range(CHUNK):
            ev = s.tick(s.action_to_target(a[:, :, k]))
            gain = gain + (ev["cuts"] * self.value).sum(-1).flip(1)      # by attacker
            kick = kick + (ev["kick"] - KICK_SPEED).clamp(0, 5)
            kicks = kicks + (ev["kick"] > 0)
            stabs = stabs + ev["stab"].sum(-1)
            rate = rate + (a[:, :, k] - prev).square().mean(-1)
            prev = a[:, :, k]
            events.append(ev)
        self.prev_a = prev
        self.t += 1
        maimed = s.gone()[..., 2:].amax(-1)

        tall = self.height()
        rise, self.tall = tall - self.tall, tall
        X, Q, V, W = s.robots()
        ez = torch.zeros_like(X[:, :, 0]) + X.new_tensor([0., 0., 1.])
        ex = torch.zeros_like(X[:, :, 0]) + X.new_tensor([1., 0., 0.])
        up = qrot(Q[:, :, 1], ez)[..., 2]
        to = (X.flip(1)[:, :, 0] - X[:, :, 0]) * X.new_tensor([1., 1., 0.])
        dist = to.square().sum(-1).clamp_min(1e-6).sqrt()
        dirn = to / dist[..., None]
        face = (qrot(Q[:, :, 1], ex) * dirn).sum(-1)
        close = (V[:, :, 0] * dirn).sum(-1)
        _, tip = s.blades()
        buried = (-tip[..., 2]).clamp(0, .3).sum(-1)
        feet_v = V[:, :, [7, 9], :2].square().sum(-1).clamp_min(1e-8).sqrt()
        slip = (feet_v * s.foot).clamp(0, 3).sum(-1)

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

        # Standing around must not pay: reward closing in, and stepping while doing so.
        far = (dist > STRIKE).float()
        # and get there fast: on arrival, a one-off bonus for each robot's own average speed
        self.ground = self.ground + close * DT * ~self.met[:, None]
        arrive = (dist[:, 0] < STRIKE) & ~self.met & fresh
        self.met = self.met | arrive
        pace = self.ground / (self.t * DT).clamp_min(0.2)[:, None]
        ready = (tall > 0.7).float()                        # first get up, then go
        one_foot = (s.foot.sum(-1) == 1).float() * (close > 0.2)
        reward = (0.01 * up.clamp(0, 1) + self.poise * tall * up.clamp(0, 1) + 0.01 * face * ready + 3.0 * rise - 0.08 * (1 - tall)
                  + far * ready * (0.10 * close.clamp(-1, 4) + 0.02 * one_foot) - 0.02 * (dist - 1.3).clamp(0, 5)
                  + 0.25 * pace.clamp(0, 4) * arrive[:, None] * (tall > 0.7)
                  + 0.04 * kick                               # a small nudge to use the legs: 0.2 at most
                  + 0.3 * stabs                               # and to try the point of the blade
                  + gain - 0.7 * gain.flip(1)
                  - 0.008 * rate - 0.05 * buried * ready - 0.004 * slip * ready
                  - 4.0 * lost.float()
                  # cutting to win pays 5, over the edge twice that, a count on the floor less
                  + won.float() * torch.where(reason[:, None] <= 3, 5.0, torch.where(reason[:, None] == 4, RING_WIN, 2.5 + 2.5 * maimed.flip(1)))
                  - 5.0 * timeout.float()[:, None])
        # after the win: stand upright and calm
        calm = (0.05 * up.clamp(0, 1) * tall + 3.0 * rise - 0.08 * (1 - tall) - 0.02 * V[:, :, 0].square().sum(-1).clamp_min(1e-8).sqrt().clamp(max=2)
                - 0.008 * rate - 0.05 * buried * ready - 0.004 * slip * ready - 4.0 * fell.float())
        reward = torch.where(after[:, None], calm * winner, reward)
        info = dict(won=won, reason=reason, decided=decided, over=over,
                    stood=after_end & (winner & (s.down == 0)).any(-1), fell=after_end & ~(winner & (s.down == 0)).any(-1),
                    # robots that started part way up: are they standing 2.5 s in?
                    tried=s.mid_move & (self.t == 75)[:, None], made=s.mid_move & (self.t == 75)[:, None] & (s.down == 0) & (tall > 0.8) & ~s.beaten,
                    rose=(was_down > 0.5) & (s.down == 0) & ~s.beaten,
                    counted=lost & (s.down > self.down_limit), length=self.t.clone(), lost_parts=(s.cut >= 1).float().sum(-1) - self.lost_parts,
                    kicks=kicks, stabs=stabs, arrive=arrive, pace=pace.sum(-1), dist=dist[:, 0], events=events)
        return reward, end, info

    def reset(self, mask):
        self.sim.reset(mask, self.noise)
        self.t = torch.where(mask, 0.0, self.t)
        self.ground = torch.where(mask[:, None], 0.0, self.ground)
        self.met = torch.where(mask, self.gap() < STRIKE + 0.5, self.met)
        self.after = torch.where(mask, 0.0, self.after)
        self.tall = torch.where(mask[:, None], self.height(), self.tall)
        m = mask[:, None]
        self.prev_a = torch.where(m[..., None], 0.0, self.prev_a)
        # parts already missing at the start do not count as cut off in this fight
        self.lost_parts = torch.where(m, (self.sim.cut >= 1).float().sum(-1), self.lost_parts)
