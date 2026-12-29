# Blade Bots

Two humanoid robots with a blade in each hand learn to fight on a disc in the
void. They learn only by reinforcement learning against themselves: no motion
capture, no scripted moves. You watch in the browser.

**Play it: https://dasteve101.github.io/blade-bots/**

## Setup

Watching the link above needs only a browser. To train, you need Python 3.12
and a GPU that PyTorch supports. For AMD on Linux:

    python3 -m venv .venv
    .venv/bin/pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/rocm6.4
    .venv/bin/pip install numpy aiohttp

Then:

    ./run.sh train                 # learn on the GPU; Ctrl-C to stop, run again to resume
    ./run.sh train --rivals        # fork the shared brain into separate red and blue brains
    ./run.sh watch                 # then open http://127.0.0.1:8666
    ./run.sh export                # static site in dist/, no Python needed (--add: append newest)
    ./run.sh check                 # physics tests, and browser port vs Python

You can train and watch at the same time. Each new fight loads the newest brain.

## Watching

Click to capture the mouse, then fly with WASD, Space/C for up/down, Shift for
speed. N new fight, P pause, F slow motion, left and right arrows back
or on a second, O back to the chase view, H HUD,
K sound and announcer, I about the robots, M menu. The mouse wheel zooms the chase view. In the menu you can pit
any generation against any other, or, when run locally, against the croucher: a scripted opponent that
squats, stays put and slashes diagonally, so that high slashes miss it.

On a phone, drag to move around the fight on a dome and pinch to zoom.

## Rules

- There is no health. A blade moving faster than 3.5 m/s cuts what it hits, and cuts deepen until the part comes off.
  A part gets weaker as it is cut, down to half its strength. Slashes cut by their energy, so faster swings cut much
  deeper, and a hit with the tip does a little less than one with the middle of the blade. A stab, landing point first,
  counts from 2 m/s, cuts deepest in the head and trunk, and shoves the victim back. Blows cut up to three times as deep
  with the body moving into them as with a flick of the arm; thighs and the trunk are tougher than forearms. A lost arm
  takes its blade with it.
- A robot is solid to itself too: its arms, blades and legs stop at its own body, but its own blades never cut it.
- The fight runs on for a second and a half after a win, and the winner is trained
  to stay on its feet.
- You lose when you are beheaded, cut in half, left with no arms, off the edge,
  or lying still for 4 seconds with more than your feet on the floor. Any real movement starts that count again, so a robot
  that wriggles has to be finished off. Crouching is fine. A foot on its edge grips worse than a flat one.
  Each blade has a round guard like a samurai sword's, 10 cm across, that stops a blade sliding down it before it reaches the hand.
  Blades meet the floor as well, and driving one into it pushes the robot back. A fight lasts a minute at most, and in training a win
  pays the same for the first 15 seconds and then steadily less, and up to half as much again the less the winner was hurt, down to nothing extra at two whole parts cut off. Otherwise every win pays the same and every loss costs the same, however it came about, and nothing they do in a fight earns anything in itself.
  The energy their motors use costs a little. Falling and lying on the floor cost nothing in themselves.
  About half of training fights are on
  smaller discs, so that they learn to push.
- In training, and when watched at home, robots start facing any way and many lean by up to 45 degrees, so they have to
  find their balance and their opponent. In training fights between the newest red and blue they lean by up to 90 degrees, so that
  many fall and have to get up with an opponent about. The published site starts them upright and face to face. In training some also start lying down, and they can lie still for 10 seconds before they lose, so that they learn to
  get up. Until they could, nearly a third of fights were practice at just that,
  far apart, which began from a crouch and started lower as they managed it, each colour at its own pace. Now they learn it as they fight.
- A few training fights, always between the newest red and blue, start with each robot missing one arm or leg.

## How it works

| File | Role |
|---|---|
| `combat/sim.py` | Rigid-body physics for thousands of fights at once, in PyTorch |
| `combat/tick.cpp`, `combat/kernel.py` | The same physics as one GPU program, which training uses because it is much faster. `tests/check_kernel.py` holds it to `sim.py` |
| `combat/env.py` | What a robot sees, the rules, the rewards |
| `combat/policy.py` | The brains: 310 inputs, six layers of 256, 46 outputs (420k weights), and the critic that judges them in training, which is also told what the opponent is |
| `combat/train.py` | PPO self-play; a quarter of fights are against older generations |
| `combat/critic.py` | Checks how well the critics foresee fights, red's and blue's apart, now and then during training |
| `combat/versus.py` | Plays two generations against each other, with red and blue apart: `python -m combat.versus NEW.pt OLD.pt` |
| `combat/winrates.py` | Plays every kept fighter against every other, 1,000 fights each, for the win rate chart |
| `combat/export.py`, `combat/serve.py` | Checkpoints to browser files |
| `web/sim.js` | The same physics and rules for one fight, in JavaScript |
| `web/brain.js` | Runs both brains in a WebGPU compute shader (CPU if unavailable) |
| `web/world.js`, `web/hud.js`, `web/main.js` | Rendering, HUD, camera, playback |
| `web/rates.js` | The win rate chart: one fighter against the red and blue of every generation |
| `web/looks.js` | Costumes to pick in the menu: Santa for red, a green grump for blue. Looks only |

Each robot has 10 rigid bodies and 23 driven joint axes. Blades are part of the
forearms, so there are no wrists to learn. Feet turn on ankles, which came at
generation 15,000: fighters from before that keep theirs rigid. A brain sees the positions, joint angles and velocities of its own body,
the opponent's body and blades, how deeply each part of both robots is cut,
what is missing, and the edge of the disc. It
runs 30 times a second and outputs a batch of two joint targets, one for each
60 Hz tick.

If you change the physics or rules in Python, change `web/sim.js` to match and
run `./run.sh check`. Robot dimensions and constants are shared automatically.

## Notes

- `run.sh` sets `HSA_OVERRIDE_GFX_VERSION=10.3.0`, which the RX 6700 XT needs
  under ROCm.
- Training may use at most 10% of GPU memory (`--vram`). The first start after
  a physics change compiles for a minute or two.
- WebGPU needs `localhost` or HTTPS.
- The announcer in `web/voice/` was made with the open Chatterbox voice model
  (MIT), then deepened and given an arena echo.
