"""Fight rules, observations and rewards on top of the physics."""
import torch
from .sim import (Sim, ACT, ARENA_R, CHUNK, MAX_HP, NB, NJ, TICK, cross, dot, qconj, qmul, qrot, qvec2)

ACT_DIM = ACT * CHUNK
OBS_DIM = 243
DT = TICK * CHUNK
REASONS = ["none", "blades", "ringout", "knockdown", "timeout"]


def to_frame(yaw_c, yaw_s, v):
    """Rotate world vectors into a robot's heading frame."""
    x, y, z = v.unbind(-1)
    return torch.stack((yaw_c * x + yaw_s * y, -yaw_s * x + yaw_c * y, z), -1)


class FightEnv:
    def __init__(self, n, device, compile=True, max_seconds=20.0, down_limit=0.4, noise=1.0):
        self.sim = Sim(n, device, compile)
        self.n, self.device, self.noise = n, device, noise
        self.max_steps, self.down_limit = int(max_seconds / DT), down_limit
        self.t = torch.zeros(n, device=device)
        self.prev_a = torch.zeros(n, 2, ACT, device=device)
        self.fight_dmg = torch.zeros(n, 2, device=device)
        self._obs = torch.compile(self._observe, dynamic=False) if compile else self._observe
        self.sim.reset(torch.ones(n, dtype=torch.bool, device=device), noise)

    def obs(self):
        s = self.sim
        X, Q, V, W = s.robots()
        hand, tip = s.blades()
        return self._obs(X, Q, V, W, hand, tip, s.head(), s.hp, s.cool, s.foot, s.target)

    def _observe(self, X, Q, V, W, hand, tip, head, hp, cool, foot, target):
        """Joint points, angles and velocities of both robots, in own heading frame."""
        n, s = self.n, self.sim
        ex = torch.zeros_like(X[:, :, 0]) + X.new_tensor([1., 0., 0.])
        ez = torch.zeros_like(X[:, :, 0]) + X.new_tensor([0., 0., 1.])
        fwd = qrot(Q[:, :, 0], ex)
        l = fwd[..., :2].square().sum(-1).clamp_min(1e-6).sqrt()
        c, sn = fwd[..., 0] / l, fwd[..., 1] / l
        org = X[:, :, 0] * X.new_tensor([1., 1., 0.])
        C, S = c[..., None], sn[..., None]
        loc = lambda p: to_frame(C, S, p - org[:, :, None])
        vec = lambda v: to_frame(C, S, v)
        one = lambda v: to_frame(c, sn, v)
        f = lambda t: t.flatten(2)
        opp = lambda t: t.flip(1)

        qp, qc = Q[:, :, s.jpar], Q[:, :, s.jch]
        ang = qvec2(qmul(qconj(qp), qc))
        jv = qrot(qconj(qp), W[:, :, s.jch] - W[:, :, s.jpar])
        cen = one(-org)
        edge = ARENA_R - org.square().sum(-1, keepdim=True).clamp_min(1e-8).sqrt()
        parts = [
            f(loc(X)), 0.2 * f(vec(V)), f(ang), 0.1 * f(jv),                     # 30 30 27 27
            one(qrot(Q[:, :, 0], ez)), one(qrot(Q[:, :, 1], ez)), 0.2 * one(W[:, :, 0]),  # 9
            f(loc(tip)),                                                          # 6
            f(loc(opp(X))).clamp(-6, 6), 0.2 * f(vec(opp(V))),                    # 60
            f(loc(opp(hand))).clamp(-6, 6), f(loc(opp(tip))).clamp(-6, 6),        # 12
            one(opp(head) - org).clamp(-6, 6), one(opp(fwd)),                     # 6
            cen[..., :2] / ARENA_R, edge.clamp(-1, 2),                            # 3
            hp[..., None] / MAX_HP, opp(hp)[..., None] / MAX_HP,                  # 2
            2 * f(cool), 2 * f(opp(cool)), foot, opp(foot),                       # 8
            target,                                                               # 19
            (X[:, :, :1, 2]), (opp(X)[:, :, 0, :1] * 0 + dot(one(opp(X)[:, :, 0] - org), one(opp(X)[:, :, 0] - org)).clamp(1e-8, 36).sqrt()),
            opp(X)[:, :, :1, 2], opp(cen[..., :1] * 0 + edge).clamp(-1, 2)        # 4
        ]
        return torch.cat(parts, -1).clamp(-10, 10)

    def judge(self):
        """Who has lost (n,2), why (index into REASONS), and whether time ran out."""
        s = self.sim
        lost_hp = s.hp <= 0
        lost_ring = s.robots()[0][:, :, 0, 2] < -0.6
        lost_down = (s.down > self.down_limit) & ~lost_ring
        lost = lost_hp | lost_ring | lost_down
        timeout = (self.t >= self.max_steps) & ~lost.any(-1)
        reason = torch.where(lost_hp.any(-1), 1, torch.where(lost_ring.any(-1), 2, torch.where(
            lost_down.any(-1), 3, torch.where(timeout, 4, 0))))
        return lost, reason, timeout

    def step(self, act):
        """act: (n, 2, CHUNK*19). Returns reward (n,2), done (n,), info."""
        s = self.sim
        a = act.view(self.n, 2, CHUNK, ACT).clamp(-1, 1)
        dmg = 0
        prev, rate = self.prev_a, 0
        events = []
        for k in range(CHUNK):
            ev = s.tick(s.action_to_target(a[:, :, k]))
            dmg = dmg + ev["dmg"].sum(-1)
            rate = rate + (a[:, :, k] - prev).square().mean(-1)
            prev = a[:, :, k]
            events.append(ev)
        self.prev_a = prev
        self.t += 1
        self.fight_dmg += dmg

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

        lost, reason, timeout = self.judge()
        done = lost.any(-1) | timeout
        won = lost.flip(1) & ~lost

        # Standing around must not pay: reward closing in, and stepping while doing so.
        far = (dist > 1.5).float()
        one_foot = (s.foot.sum(-1) == 1).float() * (close > 0.2)
        reward = (0.01 * up.clamp(0, 1) + 0.01 * face
                  + far * (0.10 * close.clamp(-1, 1.2) + 0.02 * one_foot) - 0.02 * (dist - 1.3).clamp(0, 5)
                  + 0.05 * dmg - 0.035 * dmg.flip(1)
                  - 0.008 * rate - 0.05 * buried - 0.004 * slip
                  - 4.0 * lost.float()
                  + won.float() * torch.where(reason == 1, 5.0, 2.5)[:, None]
                  - 3.0 * timeout.float()[:, None])
        info = dict(won=won, reason=reason, dmg=dmg, length=self.t.clone(), fight_dmg=self.fight_dmg.clone(),
                    dist=dist[:, 0], events=events)
        return reward, done, info

    def reset(self, mask):
        self.sim.reset(mask, self.noise)
        self.t = torch.where(mask, 0.0, self.t)
        m = mask[:, None]
        self.prev_a = torch.where(m[..., None], 0.0, self.prev_a)
        self.fight_dmg = torch.where(m, 0.0, self.fight_dmg)
