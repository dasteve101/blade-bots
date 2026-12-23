"""Small MLPs, stacked so several robots' brains run in one batched call."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .env import OBS_DIM, ACT_DIM

HIDDEN = (256, 256)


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

    def forward(self, x):
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b, x, w)
            if i < len(self.w) - 1:
                x = F.elu(x)
        return x


class Brains(nn.Module):
    """p fighters, each with an actor, a critic and its own observation scaling."""

    def __init__(self, p, spread=0.3):
        super().__init__()
        self.p = p
        self.std_cap = 0.8
        # random outputs big enough that an untrained robot collapses, small enough to learn from
        self.actor = StackedMLP(p, (OBS_DIM, *HIDDEN, ACT_DIM), spread)
        self.critic = StackedMLP(p, (OBS_DIM, *HIDDEN, 1), 1.0)
        self.log_std = nn.Parameter(torch.full((p, 1, ACT_DIM), math.log(0.45)))
        self.register_buffer("mean", torch.zeros(p, 1, OBS_DIM))
        self.register_buffer("var", torch.ones(p, 1, OBS_DIM))
        self.register_buffer("count", torch.tensor(1e-4))

    def norm(self, obs):
        return ((obs - self.mean) / (self.var + 1e-4).sqrt()).clamp(-6, 6)

    @torch.no_grad()
    def update_norm(self, obs):
        b = obs.shape[1]
        m, v = obs.mean(1, keepdim=True), obs.var(1, keepdim=True)
        tot = self.count + b
        d = m - self.mean
        self.var.copy_((self.var * self.count + v * b + d.square() * self.count * b / tot) / tot)
        self.mean.add_(d * b / tot)
        self.count.copy_(tot.clamp(max=2e8))

    def std(self):
        return self.log_std.clamp(math.log(0.08), math.log(self.std_cap)).exp()

    def act(self, obs, sample=True):
        mu = self.actor(self.norm(obs))
        return mu + self.std() * torch.randn_like(mu) if sample else mu


def actor_params(state):
    return sum(v[0].numel() for k, v in state.items() if k.startswith("actor"))


def stack_fighters(picks, device):
    """picks: list of (state_dict, index) -> Brains holding one fighter each."""
    b = Brains(len(picks)).to(device)
    out = {}
    for k in b.state_dict():
        out[k] = picks[0][0][k] if k == "count" else torch.stack([s[k][i % s[k].shape[0]] for s, i in picks])
    b.load_state_dict(out)
    return b.requires_grad_(False)
