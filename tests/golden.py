"""Write reference states from the Python simulator for tests/check_port.mjs."""
import json
import sys
from pathlib import Path
import torch
from combat.env import FightEnv
from combat.export import RUNS, brain_bytes, model_json
from combat.policy import stack_fighters

out = Path(sys.argv[1])
torch.manual_seed(3)
torch.set_num_threads(2)
N = 48
env = FightEnv(N, "cpu", compile=False)
s = env.sim
ck = RUNS / "main" / "latest.pt"
ck = ck if ck.exists() else next(RUNS.glob("*/latest.pt"))
weights = torch.load(ck, map_location="cpu", weights_only=True)["brains"]
brain = stack_fighters([(weights, 0), (weights, 1)], "cpu")
for r, side in enumerate(("red", "blue")):
    (out / f"{side}.bin").write_bytes(brain_bytes(ck, r))
cases = []
snap = lambda: {k: getattr(s, k).tolist() for k in ("x", "q", "v", "w", "cut", "cool", "down", "foot", "target", "beaten", "sealed")}
with torch.no_grad():
    for step in range(75):
        # trained fighters plus noise, so states include real clashes and stumbles
        o = env.obs()
        mu = brain.act(o.transpose(0, 1), sample=False).transpose(0, 1)
        if step % 5 == 4 and step > 40:
            before, tgt = snap(), s.action_to_target(mu.view(N, 2, 2, -1)[:, :, 0])
            keep = [getattr(s, k) for k in before]
            ev = s.tick(tgt)
            cases.append(dict(before=before, obs=o.tolist(), act=mu.tolist(), target_in=tgt.tolist(), after=snap(),
                              dmg=ev["dmg"].view(N, 4).tolist(), gone=s.gone().tolist(), clash=ev["clash"].tolist()))
            for k, v in zip(before, keep):
                setattr(s, k, v)
        env.reset(env.step(mu + 0.2 * torch.randn_like(mu))[1])
(out / "golden.json").write_text(json.dumps(dict(model=json.loads(model_json()), cases=cases)))
