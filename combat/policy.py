"""Small MLPs, stacked so several robots' brains run in one batched call."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .env import OBS_DIM, ACT_DIM
from .sim import CHUNK

HIDDEN = (256, 256)
# What only the critic is told, before the robot's own inputs: two views of the clock, then what the opponent is (today's
# rival, an older generation, a specialist or the croucher) and how far that older generation had got. Of these, fighters see only the time.
KINDS = ("rival", "older", "specialist", "croucher")
TOLD = 2 + len(KINDS) + 1
EXTRA = 4       # further layers of the last width that add to what they are given: x + elu(W x + b)


class StackedMLP(nn.Module):
    """p independent MLPs. Input (p, b, in) -> output (p, b, out)."""

    def __init__(self, p, sizes, out_gain):
        super().__init__()
        self.w, self.b = nn.ParameterList(), nn.ParameterList()
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            w = torch.empty(p, a, b)
            for k in range(p):
                nn.init.orthogonal_(w[k], out_gain if i == len(sizes) - 2 else math.sqrt(2))
            self.w.append(nn.Parameter(w))
            self.b.append(nn.Parameter(torch.zeros(p, 1, b)))
        # all zeros, so each starts out passing its input straight through
        self.rw = nn.ParameterList(nn.Parameter(torch.zeros(p, a, a)) for _ in range(EXTRA))
        self.rb = nn.ParameterList(nn.Parameter(torch.zeros(p, 1, a)) for _ in range(EXTRA))

    def forward(self, x):
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            if i == len(self.w) - 1:
                for rw, rb in zip(self.rw, self.rb):
                    x = x + F.elu(torch.baddbmm(rb, x, rw), inplace=True)
            x = torch.baddbmm(b, x, w)
            if i < len(self.w) - 1:
                x = F.elu(x, inplace=True)
        return x


class Brains(nn.Module):
    """p fighters, each with an actor, a critic and its own observation scaling."""

    def __init__(self, p, spread=0.3):
        super().__init__()
        self.p = p
        self.std_cap = 0.8
        # random outputs big enough that an untrained robot collapses, small enough to learn from
        self.actor = StackedMLP(p, (OBS_DIM, *HIDDEN, ACT_DIM), spread)
        self.critic = StackedMLP(p, (TOLD + OBS_DIM, *HIDDEN, 1), 1.0)
        self.log_std = nn.Parameter(torch.full((p, 1, ACT_DIM), math.log(0.45)))
        self.register_buffer("mean", torch.zeros(p, 1, OBS_DIM))
        self.register_buffer("var", torch.ones(p, 1, OBS_DIM))
        self.register_buffer("count", torch.tensor(1e-4))

    def norm(self, obs):
        return ((obs - self.mean) / (self.var + 1e-4).sqrt()).clamp(-6, 6)

    def value(self, obs, told):
        """How much reward each expects from here on. obs comes from norm()."""
        return self.critic(torch.cat((told, obs), -1)).squeeze(-1)

    @torch.no_grad()
    def update_norm(self, obs):
        b = obs.shape[1]
        m, v = obs.mean(1, keepdim=True), obs.var(1, keepdim=True)
        tot = self.count + b
        d = m - self.mean
        self.var.copy_((self.var * self.count + v * b + d.square() * self.count * b / tot) / tot)
        self.mean.add_(d * b / tot)
        self.count.copy_(tot.clamp(max=2e8))
        # the last input is the time, already at a scale near 1. Few fights last long, so scaling it by how it usually
        # varies would push everything after 20 s or so past the limit in norm(), where it all looks the same
        self.mean[..., -1], self.var[..., -1] = 0, 1

    def std(self):
        return self.log_std.clamp(math.log(0.08), math.log(self.std_cap)).exp()

    def act(self, obs, sample=True):
        mu = self.actor(self.norm(obs))
        return mu + self.std() * torch.randn_like(mu) if sample else mu


class Nudges:
    """The random part of the learners' moves. Each is a normal draw at every step, but for robots marked in `smooth`
    (p, b, 1) it drifts, holding its direction for about `memory` seconds, so that whole movements get tried out
    and not only jitter. `halves` are the consecutive moves within one decision, `tick` seconds apart."""

    def __init__(self, smooth, memory, tick, halves):
        self.smooth, self.halves = smooth, halves
        self.keep = math.exp(-tick / memory) if memory > 0 else 0.0
        self.drift = torch.randn(*smooth.shape[:2], ACT_DIM // halves, device=smooth.device)

    def draw(self):
        steps = []
        for _ in range(self.halves):
            self.drift = self.keep * self.drift + math.sqrt(1 - self.keep ** 2) * torch.randn_like(self.drift)
            steps.append(self.drift)
        drift = torch.cat(steps, -1)
        return torch.where(self.smooth, drift, torch.randn_like(drift))


def widen(t, dim, value=0.0, extra=0):
    """Room for the inputs added since t was saved; new inputs always go at the end."""
    more = list(t.shape)
    more[dim] = OBS_DIM + extra - t.shape[dim]
    return torch.cat((t, torch.zeros_like(t[:1, :1, :1]).expand(more) + value), dim) if more[dim] else t


def tell(t, value=0.0):
    """Room at the front of a critic's first layer (p, in, out) for what it is told."""
    return torch.cat((torch.zeros_like(t[:, :1]).expand(-1, TOLD, -1) + value, t), 1)


def more_moves(t, value=0.0):
    """Room for the joints added since t was saved, at the end of each of the CHUNK moves in its last dimension."""
    if t.shape[-1] == ACT_DIM:
        return t
    t = t.unflatten(-1, (CHUNK, -1))
    return torch.cat((t, torch.zeros_like(t[..., :1]).expand(*t.shape[:-1], ACT_DIM // CHUNK - t.shape[-1]) + value), -1).flatten(-2)


def grow(state):
    """Give brains saved with fewer extra layers, inputs or joints the missing ones, as zeros: they act exactly as before,
    and hold new joints at their middle (the bias of the last layer, which training moves like any other weight)."""
    state = dict(state)
    p, n = state["log_std"].shape[0], HIDDEN[-1]
    told = TOLD if state["critic.w.0"].shape[1] > state["mean"].shape[-1] else 0      # what this critic was already told
    for net in ("actor", "critic"):
        for l in range(EXTRA):
            state.setdefault(f"{net}.rw.{l}", state["mean"].new_zeros(p, n, n))
            state.setdefault(f"{net}.rb.{l}", state["mean"].new_zeros(p, 1, n))
    state["actor.w.0"] = widen(state["actor.w.0"], 1)
    state["critic.w.0"] = widen(state["critic.w.0"] if told else tell(state["critic.w.0"]), 1, extra=TOLD)
    last = len(HIDDEN)
    for k in ("actor.w", "actor.b"):
        state[f"{k}.{last}"] = more_moves(state[f"{k}.{last}"])
    state["log_std"] = more_moves(state["log_std"], math.log(0.15))      # new joints start out trying small moves
    state["mean"], state["var"] = widen(state["mean"], 2), widen(state["var"], 2, 1.0)      # new inputs come at a scale near 1
    return state


def grow_opt(opt, brains):
    """Line up a smaller network's Adam state with today's parameters; the new ones start fresh."""
    names = [k for k, _ in brains.named_parameters()]
    group = opt["param_groups"][0]
    extra = lambda k: int(k.split(".")[-1]) if ".rw." in k or ".rb." in k else -1
    had = EXTRA - (len(names) - len(group["params"])) // 4      # each has weights and biases, in actor and critic
    old = [i for i, k in enumerate(names) if extra(k) < had]
    assert len(group["params"]) == len(old)
    state = {new: dict(opt["state"][k]) for k, new in zip(group["params"], old) if k in opt["state"]}
    first = {k: names.index(k) for k in ("actor.w.0", "critic.w.0")}
    if all(i in state for i in first.values()):              # new inputs learn at the pace of the others
        actor, critic = state[first["actor.w.0"]], state[first["critic.w.0"]]
        pace = lambda s: s["exp_avg_sq"].mean(1, keepdim=True)
        if critic["exp_avg"].shape[1] == actor["exp_avg"].shape[1]:
            critic["exp_avg"], critic["exp_avg_sq"] = tell(critic["exp_avg"]), tell(critic["exp_avg_sq"], pace(critic))
        for s, extra_in in ((actor, 0), (critic, TOLD)):
            s["exp_avg"], s["exp_avg_sq"] = widen(s["exp_avg"], 1, extra=extra_in), widen(s["exp_avg_sq"], 1, pace(s), extra_in)
    for i, s in state.items():
        if names[i] in (f"actor.w.{len(HIDDEN)}", f"actor.b.{len(HIDDEN)}", "log_std") and s["exp_avg"].shape[-1] < ACT_DIM:
            s["exp_avg"] = more_moves(s["exp_avg"])
            s["exp_avg_sq"] = more_moves(s["exp_avg_sq"], s["exp_avg_sq"].mean(-1, keepdim=True)[..., None])
    return dict(state=state,
                param_groups=[dict(group, params=list(range(len(names))))])


def has_ankles(state):
    """Whether these brains were saved by fighters that could turn their feet. The others keep theirs rigid."""
    return state["log_std"].shape[-1] == ACT_DIM


def actor_params(state):
    return sum(v[0].numel() for k, v in state.items() if k.startswith("actor"))


def stack_fighters(picks, device):
    """picks: list of (state_dict, index) -> Brains holding one fighter each."""
    b = Brains(len(picks)).to(device)
    picks = [(grow(s), i) for s, i in picks]
    out = {}
    for k in b.state_dict():
        out[k] = picks[0][0][k] if k == "count" else torch.stack([s[k][i % s[k].shape[0]] for s, i in picks])
    b.load_state_dict(out)
    return b.requires_grad_(False)
