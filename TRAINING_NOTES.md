# Training notes: what changed at each generation

What was changed in Blade Bots' main training run, at which generation, and what
happened next. Pieced together from the commit history, the training log and
the test reports. Up to date to generation 101,600 (29 December 2026).

- **"From 14,646"** means that was the first generation trained with the change. Every change needs a restart, so these are exact unless marked "about".
- **"Kept"** generations are the ones you can pick in the game: every 100 up to 1,000, every 1,000 up to 10,000, then every 5,000. A kept generation has only had the changes listed above it.
- **Test results** are fights without the random movement used in training. "Red 50,000 v blue 45,000" means those two brains against each other.
- **Cause and effect:** changes often went in close together, so "what happened next" is not proof that a change caused it.

## Contents

1. [Kept generations at a glance](#kept-generations-at-a-glance)
2. [Changes by generation](#changes-by-generation)
3. [History of each reward](#history-of-each-reward)
4. [Side experiments and specialists](#side-experiments-and-specialists)
5. [Changes to the game only](#changes-to-the-game-only)
6. [Things to know when comparing generations](#things-to-know-when-comparing-generations)

## Kept generations at a glance

Averages over the 100 generations up to each one, from the training log. Training
fights include random movement, small discs, awkward starts and older opponents, so
they differ from what you see in the game. Blocks, stabs and kicks count both robots.
A dash means it was not counted yet.

| Generation | Fight length | Blocks | Stabs | Kicks | Red / blue wins | Main changes since the one before |
|---|---|---|---|---|---|---|
| 1,000 | 6.1 s | – | – | – | 49 / 48% | Three lessons, red and blue split at 400, new get-up practice |
| 2,000 | 5.6 s | – | – | 0.02 | 46 / 52% | Solid feet, pay for kicks and for arriving fast |
| 3,000 | 4.9 s | – | 0.03 | 0.01 | 50 / 47% | Stabs cut deep and shove, fewer hits needed |
| 4,000 | 4.9 s | – | 0.04 | 0.01 | 48 / 47% | One stab takes a head, bigger brain, small discs |
| 5,000 | 4.6 s | – | 0.02 | 0.00 | 48 / 46% | Blades stop each other, simpler rewards |
| 6,000 | 4.5 s | – | 0.02 | 0.00 | 48 / 46% | Smaller discs, ring-out ±12, one-minute fights |
| 7,000 | 4.6 s | – | 0.02 | 0.00 | 50 / 46% | Crouching allowed, bigger brain again |
| 8,000 | 4.7 s | – | 0.02 | 0.00 | 50 / 47% | Blade speed inputs, twice the fights, more randomness |
| 9,000 | 4.3 s | – | 0.02 | 0.00 | 51 / 46% | Opponents from all of history, stabber and kicker, quick-win pay |
| 10,000 | 4.4 s | – | 0.02 | 0.00 | 51 / 46% | None |
| 15,000 | 21.3 s | – | 0.08 | 0.35 | 37 / 40% | Foot grip, croucher, tilted and one-leg starts, new damage rules, plans further ahead |
| 20,000 | 10.6 s | – | 0.07 | 0.18 | 36 / 58% | Ankles, blades meet the floor, energy cost, longer slices |
| 25,000 | 9.3 s | – | 0.11 | 0.16 | 44 / 54% | No quick-win pay, rewards never fade, falling costs |
| 30,000 | 7.0 s | 1.1 | 0.12 | 0.09 | 43 / 55% | Pay for blocks, rebuilt get-up practice |
| 35,000 | 9.9 s | 2.3 | 0.51 | 4.38 | 43 / 56% | No time penalty, everyone starts whole, uninjured bonus |
| 40,000 | 4.6 s | 1.5 | 0.06 | 0.10 | 51 / 49% | Kicking loophole closed |
| 45,000 | 3.5 s | 1.5 | 0.03 | 0.03 | 59 / 41% | Steeper starts, no get-up practice, blades stop at bodies |
| 50,000 | 3.3 s | 1.3 | 0.02 | 0.03 | 61 / 38% | Clock input, much simpler rewards, solid to themselves |
| 55,000 | 4.3 s | 1.2 | 0.03 | 0.04 | 58 / 41% | Uninjured bonus 10 |
| 60,000 | 3.4 s | 1.5 | 0.03 | 0.03 | 64 / 36% | Uninjured bonus back to 5, fading over two parts |
| 65,000 | 3.3 s | 1.2 | 0.02 | 0.04 | 64 / 36% | None |
| 70,000 | 3.5 s | 1.1 | 0.02 | 0.04 | 62 / 38% | None |
| 75,000 | 6.8 s | 3.3 | 0.02 | 0.02 | 58 / 41% | A few fights with a limb missing |
| 80,000 | 3.3 s | 0.8 | 0.02 | 0.08 | 61 / 38% | None |
| 85,000 | 3.7 s | 0.9 | 0.08 | 0.07 | 60 / 40% | None |
| 90,000 | 3.2 s | 0.9 | 0.08 | 0.09 | 62 / 38% | Falling costs less for robots that start without a leg |
| 95,000 | 3.5 s | 0.9 | 0.06 | 0.09 | 65 / 35% | Falling and lying down cost nothing |
| 100,000 | 3.5 s | 2.0 | 0.83 | 0.06 | 70 / 29% | Samurai-style guards |

## Changes by generation

### Before this run

Two earlier runs came first, with hit points instead of cutting at the start. The
rules for cutting off limbs, staying up after a win and awkward starts were
worked out there. They were then dropped and training began again from random brains,
so that generation 0 can do nothing at all.

### 0 to 1,000: learning to stand and fight

| From | Change |
|---|---|
| 0 | Untouched random brain. On the floor within 3 seconds in 60 of 60 tests. Two hidden layers, about 147,000 weights. |
| 1 | Lesson 1, balance: 0.4 seconds on the floor loses. |
| 74 | Lesson 2, fighting: started by itself once they could stand. |
| 268 | Lesson 3, getting up: awkward starts, and a 4 second count on the floor. |
| 401 | The one shared brain is copied into separate red and blue brains. |
| 508 | Get-up practice starts part way through get-up moves found by an evolutionary search (it supplies starting positions only, not actions). |
| About 728 | Practice starts from calm poses instead, easiest first, with no lifting help. |

**What happened next:** by 500, 58 of 60 test fights had a real finish and 55 of 58
winners stayed up, but none could get up from the floor. That took until 29,000 for
blue and about 33,500 for red.

### 1,000 to 5,000: kicks, stabs and solid blades

| From | Change |
|---|---|
| 1,246 | Solid feet, and up to +0.2 for landing a kick. |
| 1,600 | Up to +1 for reaching striking distance fast. Also fixed a bug that made walking slowly pay better. |
| 1,733 | Run extended from 2,000 to 10,000 generations, exploring for longer. |
| 2,223 | Stabs cut deep, and every part takes fewer hits to cut off. |
| 2,327 | A stab shoves the victim back, and the attacker the other way. |
| 2,970 | +0.3 for landing a stab. |
| 3,036 | One full stab takes the head, two go through the trunk. |
| 3,092 | Two more layers: 278,000 weights. They began as pass-throughs, so nothing was lost. |
| 3,380 | Half of the fights, get-up practice aside, are on smaller discs, to encourage pushing. |
| 3,962 | Winning over the edge pays 10, twice a cutting win. |
| 4,435 | Blades stop each other at any speed. Fast ones used to jump past. |
| 4,886 | **Simpler rewards led by winning:** a win pays 10, over the edge 24. Cuts pay much less, and being cut costs the same as cutting pays. A small cost for touching the floor with anything but the feet. Gone: pay for closing in, stepping and arriving fast, and costs for distance, being low, foot slip and jerky moves. |

### 5,000 to 10,000: freedom to move, bigger brain, tougher opponents

| From | Change |
|---|---|
| 5,316 | Training discs go down to 1.7 m in radius (from 2.5 m), small ones more often. |
| 5,610 | Going over the edge costs 12 and pays the other robot 12. |
| 5,823 | Nothing for being upright, facing the opponent or holding the head up, and no cost for a blade in the floor. Fights last up to a minute, not 20 seconds. |
| 6,097 | Crouching allowed: only touching the floor counts as being down. |
| 6,300 | Two more layers: 410,000 weights. |
| 6,696 | Run extended to 150,000 generations. |
| 7,576 | They see how fast, and which way, all four blade tips move (12 new inputs). |
| 7,807 | 8,192 fights at once instead of 4,096, more random movement, and 16 other fighters faced at a time. |
| 8,162 | Past opponents drawn evenly from every saved generation, 0 included. It used to favour recent ones. |
| 8,519 | The stabber and the kicker join as opponents. A quick win pays up to 6 more, a slow one up to 5 less. |

**What happened next:** by 10,000 they beat the stabber 70% and the kicker 64% of the
time, but hardly stabbed or kicked themselves. 10,000 was barely stronger than 8,000 (52%).

### 10,000 to 15,000: new physics and damage

| From | Change |
|---|---|
| 12,464 | Planted feet grip properly. Feet carrying weight used to slide at about 0.5 m/s; now 0.02. |
| 12,659 | The scripted croucher joins, in about 3% of fights. 40% of standing starts are tilted, up to 34°. In training a robot has 10 seconds on the floor before losing, not 4. |
| 12,716 | Up to 8% of fights start with both robots on one leg. |
| 12,893 | Those legs are gone at the knee half of the time, at the hip the other half. |
| 13,026 | Blows cut deeper with the body moving behind them: 0.7 times for a flick of the arm, up to 2 times with body weight. |
| 13,101 | Only lying **still** is counted out; wriggling restarts the count. A robot whose head or trunk is cut goes limp. |
| 14,135 | Robots start facing any direction, and lean by up to 45°. |
| 14,324 | Blades no longer jump through bodies (4 times instead of 75 in the same length of fighting). Slashes cut by momentum. The floor cost grows with how much of the body touches. |
| 14,534 | Slashes cut by energy instead, and a part gets weaker as it is cut. |
| 14,646 | Nothing for cuts any more. Stabs and kicks pay twice as much (0.6, and up to 0.4). They plan further ahead: a reward 5 seconds away counts 47%, up from 22%. |
| 14,871 | Smoother random movement for half the robots. The explorer joins as an opponent. |

**What happened next:** 15,000 beat 10,000 in 90–94% of fights, the biggest late step at the time. Fights got much longer, and about 23% of training fights ran out of time.

### 15,000 to 20,000: ankles and the critic

| From | Change |
|---|---|
| 15,120 | **Ankles:** each foot tilts and turns on its own. 20 new inputs, 420,000 weights. Older fighters keep their ankles locked. |
| 16,418 | Grip depends on how flat the foot is: 50% on one corner, 75% on two, 100% on three or four. |
| 16,846 | Blades meet the floor and it pushes back. The rim no longer flings robots up. |
| 16,956 | Moving costs a little energy. |
| 17,595 | Each generation learns from 1.6 seconds of every fight, not 0.8: twice the batch. |
| 17,667 | The critic (the part that predicts how a fight will go) sees the clock and what kind of opponent it is. |
| 18,852 | Smoother random movement turned off. The learning rate doubled within 20 generations. |

**What happened next:** ankles were worth about 11–14 points of win rate at 20,000. Blue
pulled ahead from about 16,000, and beat red 64% of the time at 20,000.

### 20,000 to 25,000: more care, longer view

| From | Change |
|---|---|
| 20,424 | Each generation is 4,096 fights for 3.2 seconds each (same batch), and the critic learns from what really happens further ahead. |
| 20,601 | The extra pay for a quick win is cut to a quarter. |
| 20,942 | No extra pay for a quick win. A win after 15 seconds still pays less. |
| 21,694 | Rewards fade half as fast with time, about 7% a second. |
| 22,336 | Rewards no longer fade: a win counts the same however far off it is. The floor cost is cut to match. |
| 24,399 | Falling costs up to 3 at once, and getting up pays it back. |

### 25,000 to 30,000: blocking and getting up

| From | Change |
|---|---|
| 25,372 | Blocking a blade that was about to cut pays 0.25 and costs the attacker 0.25, up to 4 times a fight. |
| 28,267 | Get-up practice positions rebuilt: about half of the old ones had a blade under the floor. |

**What happened next:** blue went from never getting up at 28,266 to 51% at 29,000 and 94% at
30,000, from practice positions. Red still could not.

### 30,000 to 35,000: whole robots, separate practice

| From | Change |
|---|---|
| 30,313 | A win pays the same however long it takes. Blocks pay 0.35 and cost the attacker nothing. |
| 30,362 | Every robot starts whole. The stabber, kicker, explorer and croucher are drawn at random along with the older generations. |
| 30,394 | Winners stay on for 1.5 seconds after a fight, not 3.3, which leaves more time for fights. |
| 32,629 | Red and blue each get get-up practice at their own depth. Blue's success had been taking red to starts that were too hard. |
| 33,742 | A win pays up to 2 more, the less the winner is hurt. |

**What happened next:** by 31,000, blocks had risen from 0.9 to 2.5 a fight. Red began to get up
from the floor by 33,500. From about 33,000 blue found a loophole: it stood over red and kicked it for the pay.

### 35,000 to 40,000: closing the loophole

| From | Change |
|---|---|
| 35,671 | Nothing for kicking a fallen robot, and at most 4 kicks and 4 stabs paid per fight. |

**What happened next:** within 530 generations kicks fell from 7–8 to 0.3 a fight, and fights from 13.8
to 6.1 seconds. By 40,000 both colours got up 99–100% of the time in practice, and were nearly even (red 54%).

### 40,000 to 45,000: real fights instead of practice

| From | Change |
|---|---|
| 41,800 | Fights between the newest red and blue start with leans of up to 90°, not 45°. |
| 41,846 | No more get-up practice (it was 30% of fights). |
| 44,676 | Blades no longer go through bodies in a clinch: from 0.38 times a fight to 0.04. |

**What happened next:** red 45,000 beat blue 40,000 83% of the time, and blue 45,000 beat red 40,000 80%.

### 45,000 to 50,000: win, lose or run out of time

| From | Change |
|---|---|
| 45,300 | The uninjured bonus goes up to 5. A win after 30 seconds pays less. |
| 45,477 | The fighters and critics see the time. A win pays steadily less from 15 seconds, down to 5 less at one minute. |
| 46,220 | **Rewards simplified:** every win pays 10 and every loss costs 4, over the edge included. Nothing for blocks, stabs or kicks. |
| 46,719 | Robots are solid to themselves: arms, blades and legs stop at their own body. |
| 46,875 | Faster training: less wasted work, half precision for the learning step only. A generation takes 7.9 seconds, not 10.7. |
| 46,972 | The physics runs as one GPU program: 3.0 seconds a generation. Same rules and results. |

**What happened next:** red 50,000 beat blue 45,000 87% of the time, and blue 50,000 beat red 45,000 47% (up from 35%).

### 50,000 to 60,000: how much to pay for care

| From | Change |
|---|---|
| 50,002 | The uninjured bonus goes up to 10. |
| 57,017 | Back to 5, but it now fades out at two parts' worth of injuries instead of one, so most winners gain from every cut they avoid. |

**What happened next:** at 55,000 they hung back before going in (first cut at 3.2 seconds, up from
2.1). By 58,000 they were quick again. Untouched wins stayed rare throughout, at 5–8%.

### 60,000 to 75,000: steady improvement

| From | Change |
|---|---|
| 73,966 | 5% of the fights running at once start with each robot missing one random arm or leg. |

**What happened next:** red 70,000 beat blue 60,000 80% of the time, and blue 70,000 beat red 60,000 70%. A slow, defensive
spell began shortly **before** the 73,966 change and peaked around 76,500 (9 second fights, about 5 blocks in tests at 75,000).

### 75,000 to 95,000: no more pay for staying up

| From | Change |
|---|---|
| 85,254 | Falling and lying down cost half as much for a robot that **starts** without a leg. |
| 91,104 | Falling and lying on the floor cost nothing. They were there to teach getting up, which now works 99% of the time. |

**What happened next:** the slow spell was over by about 77,500. Progress slowed: red 90,000 beat blue 85,000 58% of the time, blue 90,000 drew level with red 85,000.

### 95,000 to 100,000: guards

| From | Change |
|---|---|
| 95,646 | **Round guards like a samurai sword's**, 10 cm across, stop a blade sliding down into the hand. The old crossbars were only drawn. |

**What happened next**, each generation against itself:

| | 90,000 | 100,000 |
|---|---|---|
| Red / blue wins | 62 / 38% | 71 / 28% |
| Blocks per fight | 1.0 | 2.7 |
| Fights with at least one stab | 11% | 73% |
| Fights won by cutting off both arms | about 55% | 35% |
| Typical time to first cut | 1.3 s | 1.2 s |
| Average fight length | 3.2 s | 3.9 s |
| Red's / blue's wins untouched | 10 / 11% | 12 / 8% |
| Get-ups, red / blue | 100 / 99% | 99 / 100% |
| One leg each: fights that run out of time | 25% | 25% |
| One leg each: time on the floor | about 77% | about 81% |

Against each other, red 100,000 beat blue 90,000 86% of the time, and blue 100,000 beat red 90,000
51%. Both of those had guards, which 90,000 never trained with. Apart from the stabs, the 90,000 column is
from before guards; giving its fighters guards takes them to about 1.9 blocks a fight without any training. Dropping the cost of
falling has not hurt getting up.

### After 110,000

| From | Change |
|---|---|
| 112,193 | Random movement in training halved in one step (the cap on each nudge went from 0.32 to 0.16 of a joint's travel). It was planned for 120,000 and brought forward because the fighting style had stopped changing much. The learning rate roughly halved within 20 generations. |
| 121,167 | No more training fights that start with a limb missing. They were there because robots gave up without one, and they no longer do. |
| 130,001 | Random movement halved again, from 0.16 to 0.08, the smallest the brain allows. |
| 141,561 | Training stopped, on 31 December 2026. The last kept generation is 140,000. |

**What happened next:** 120,000 and 130,000 were a little better each time, and 130,000 is the strongest generation: 3.6 blocks a
fight, and red and blue at their closest (55 / 44%). After 130,000 both got worse. Red 140,000 won only 31% against blue 130,000, and
blue 140,000 25% against red 130,000. At 140,000 get-ups were down from 99% to about 93%, and 9% of fights were lost by staying down.
The likely reason is that such small random movements hardly affect who wins, so the robots learned mostly from luck.
Rounding in half precision was checked, and is too small to be the main cause.

Fights with one leg each ran out of time 24% of the time at 120,000, 55% at 130,000 and 62% at 140,000. That began after the
training fights with a missing limb ended.

## History of each reward

| Reward | History | Now |
|---|---|---|
| Win | 5, then 10 from 4,886 | **+10** |
| Loss | 4 throughout | **−4** |
| Time runs out | 5 each throughout | **−5 each** |
| Win over the edge | 5; 10 from 3,962; 24 from 4,886; 12 from 5,610; like any win from 46,220 | +10 |
| Going over the edge | 4; 12 from 5,610; like any loss from 46,220 | −4 |
| Winning uninjured | up to 2 from 33,742; 5 from 45,300; 10 from 50,002; 5 fading over two parts from 57,017 | **up to +5** |
| Quick win | up to 6.2 from 8,519; a quarter from 20,601; gone from 20,942 | – |
| Slow win | up to 5 less from 8,519; gone from 30,313; after 30 s from 45,300; after 15 s from 45,477 | **up to −5** |
| Energy used | from 16,956 | **about −0.09 in a 3 s fight** |
| Standing after a win | throughout; 1.5 s instead of 3.3 from 30,394 | **up to about +2** |
| Cutting parts | large; much smaller from 4,886; gone from 14,646 | – |
| Landing a stab | 0.3 from 2,970; 0.6 from 14,646; at most 4 a fight from 35,671; gone from 46,220 | – |
| Landing a kick | up to 0.2 from 1,246; 0.4 from 14,646; at most 4, standing opponents only, from 35,671; gone from 46,220 | – |
| Blocking | 0.25 from 25,372; 0.35 from 30,313; gone from 46,220 | – |
| Falling | up to 3 from 24,399; half for robots that start without a leg from 85,254; gone from 91,104 | – |
| Touching the floor | from 4,886; by how much touches from 14,324; cut at 14,646, 21,694 and 22,336; gone from 91,104 | – |
| Arriving fast | up to 1 from 1,600; gone from 4,886 | – |
| Posture, facing, head up | gone from 5,823 | – |

## Side experiments and specialists

These are separate brains. They only ever appear as sparring partners, and never on the public site.

| Fighter | Where it came from |
|---|---|
| **Stabber** | Copy of 8,518, trained to 9,310 with extra pay for stabs. An opponent from 8,519. |
| **Kicker** | Copy of 8,518, trained to 9,110 with extra pay for kicks. An opponent from 8,519. |
| **Croucher** | Scripted, not trained. Stays put, crouches and slashes diagonally. An opponent from 12,659. |
| **Explorer** | Copy of 13,350, allowed to change three times (later six times) as much per generation, with smoother random movement added at 13,974. Main beat it about 73% of the time near 15,000, so main carried on and the explorer became an opponent from 14,871. |

A first try at the explorer, from 12,350, was stopped after a few minutes to put the foot grip fix in.

## Changes to the game only

None of these affect training.

| When | Change |
|---|---|
| 23 Dec | Browser game and public site, phone controls, better graphics |
| 24 Dec | Announcer, automatic publishing, info key, chase view key, ring size (local only), Santa and green grump outfits |
| 25–26 Dec | Win rate chart; the full version up to 25,000 went live on the 26th |
| 26 Dec | Replay slider |
| 27 Dec | "Flawless!" call |
| 28 Dec | Random limb missing (local only) |
| 29 Dec | Guards drawn as samurai-style plates |

## Things to know when comparing generations

- **All generations fight under today's physics.** Older ones never trained with solid bodies or guards, so they may look a bit worse in the game now than they did at the time.
- **The win rate chart mixes physics.** Fights up to 40,000 came before the clinch fix (44,676), 45,000's came before bodies were solid to themselves (46,719), and 50,000 to 95,000's came before guards. From 100,000 on they have guards.
- **Two short stretches were trained twice:** 13,101–13,141 and 13,851–13,890, after going back to the last save. Only the second try counts.
- **The training log is unreliable for about 10 to 75 generations after each restart**, because all fights begin at once.
