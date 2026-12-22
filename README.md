# <img src="assets/logo.svg" alt="logo" width="128" height="128" align="middle"> Space Invaders

A Space Invaders game implementation using the `ai-game-framework` (version 1.3.0 or newer).
Template for the student groups: fork this repository and develop your agent on top of it.
Documentation: <https://detiuaveiro.github.io/ai-space-invader-template/>

## Features
- Real-time backend server.
- Web-based viewer with Canvas API.
- Dummy agent (random walker/shooter).
- Manual agent (terminal-based A/D/Space control).
- Reproducible runs with `--seed`.

## Game Rules and Difficulty
- The player moves one cell West or East per action and shoots a laser (0.5 s cooldown).
- A diving alien that touches the player costs a life and resets the score to the last checkpoint.
- A diving alien that reaches the bottom costs 10 points (never below the checkpoint).
- Clearing a wave gives 100 points, sets a checkpoint and starts a harder wave.
- Difficulty grows with the wave and the score:
  - dive speed: 8 up to 14 (+0.5 per wave, +0.01 per point);
  - time between dives: 3 s down to 1 s (-0.2 s per wave, -0.005 s per point);
  - simultaneous divers: 1, plus one every two waves, up to 3;
  - from wave 3 the squad has three rows (15 aliens).

## Setup & Running the Game

### 1. Prerequisites
- Python 3.10+ installed on your host.

### 2. Create and Activate Virtual Environment
Create a virtual environment (`venv`) to isolate dependencies:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install the project and its dependencies (declared in `pyproject.toml`: `ai-game-framework`, `numpy`, `websockets`):
```bash
pip install -e .
```

### 4. Run the Game Server
Start the backend server (which also serves the frontend web viewer):
```bash
python3 -m server.server
```
Options (`python3 -m server.server --help`):

| Option | Default | Meaning |
|---|---|---|
| `--host`, `-H` | `0.0.0.0` | Address to bind |
| `--port`, `-p` | `8765` | Port of the viewer and of the WebSocket (`/ws`) |
| `--seed`, `-s` | none | Seed of the numpy random generator; without it the seed comes from system entropy |
| `--fps`, `-f` | `30` | Simulation frames per second |

With a seed, every reset replays the same alien dive sequence.

### 5. Open the Viewer
Open your web browser and navigate to:
```
http://localhost:8765/
```

### 6. Run the Agents
In a separate terminal (ensure the virtual environment is activated):

- **Dummy Agent**:
  ```bash
  python3 -m agents.dummy_agent [--seed N] [--uri ws://localhost:8765/ws]
  ```

- **Manual Agent (Terminal A/D/Space control)**:
  ```bash
  python3 -m agents.manual_agent
  ```

## Development
The project structure:
- `server/`: Game logic, server implementation, and visualizer assets (inside `server/viewer/`). Not changed by the group.
- `agents/`: Autonomous and manual agent implementations. Ours are `q_agent.py` (the delivered agent) and `heuristic_agent.py` (the scripted baseline).
- `sim/`: Headless simulator, training, hyper-parameter search, final test, failure analysis and figures.
- `results/`: Every training run, validation game and test game, as CSV files, and the Q-tables of the winning configuration.
- `figures/`: The figures of this report.
- `tests/`: Game unit tests.

---

# Project Report

| Section asked in the brief | Where |
|---|---|
| 1. Identification | [Group Identification](#group-identification) |
| 2. Problem | [Problem](#problem) |
| 3. Approach | [Agent Architecture](#agent-architecture) |
| 4. Methodology | [Methodology](#methodology) |
| 5. Evaluation and conclusion | [Evaluation](#evaluation) and [Conclusion](#conclusion) |
| 6. Issues | [Issues Found in the Template](#issues-found-in-the-template) |

## Group Identification

| Number | Name | E-mail |
|---|---|---|
| | | |
| 139425| Gonçalo Correia | gon.correia19@ua.pt |
| 114947| Guilherme Gabino| guilherme.gabino@ua.pt|
|113602 | João Pinho | joaocbpinho@ua.pt

- Group number:
- Course and academic year: Fundamentos de Aprendizagem Automática (41010), Universidade de Aveiro, 2026/2027
- Date: 22 December 2026
- Topic: Space Invaders agent (topic 2)
- The project in one line: a tabular Q-learning agent that learns to play Space Invaders from a five-number summary of the game state, compared with a random and a scripted agent.

## Problem

**The game.** The player stands at the bottom of an 11-column board, moves one column at a time and shoots upwards, at most once every 0.5 s. Aliens swing in formation, and one at a time dives at the player. A diver follows the player until it is 3 cells above the ground. From then on it flies to the column where the player was. Touching it costs one of the 3 lives and takes the score back to the last checkpoint (the last cleared wave). Shooting an alien gives 10 points, clearing a wave gives 100, and a diver that reaches the ground costs 10.

**Observations and actions.** At each frame (30 per second) the agent receives the state as JSON: its column, the position of every alien and whether it is diving, the lasers, and the valid actions. It answers `move WEST`, `move EAST`, `shoot` or nothing.

**Goal.** Get the highest possible score without losing the 3 lives. The two parts conflict: the points come from being under the aliens, which is also where the divers land.

**Why this topic.** Nobody can label the right action for each frame, but the game gives a score, and an action (a shot, a step under a diver) only pays off several frames later. That is a reinforcement learning problem (Class 13). The game is also fast to simulate and fully controlled by a seed, so agents can be compared on thousands of identical games.

**What makes it hard.** The difficulty grows with the score and the wave: dives go from 8 to 14 cells/s and from one every 3 s to one every second. An agent that plays well reaches the maximum difficulty around wave 4 and spends almost the whole game there. A dive then lasts less than 0.7 s, about 20 decisions.

## Agent Architecture

### 1. Overview
- **Type of agent: a reactive learning agent.** It is reactive because each decision depends only on the current frame, with no memory and no planning. It is a learning agent because nobody wrote its rules: they come from a table of action values learned by playing.
- **Method: tabular Q-learning.** The state arrives as numbers, not pixels, and the situation that matters (where the diver is, where the target is, whether a shot is ready) fits in a few integers. A table is then enough. It trains on a CPU in a few minutes and can be read cell by cell (Figure 2). A neural network (DQN) would avoid the discretization, but it needs more compute, has more hyper-parameters and is harder to inspect.

```mermaid
flowchart LR
    S["server state<br/>player_x, aliens, valid_actions, ..."] --> F["features(state)<br/>dx of nearest diver (8)<br/>height of nearest diver (3)<br/>side of other divers (4)<br/>dx of formation target (3)<br/>can shoot (2)"]
    F -->|"s: 1 of 576 states"| Q["Q-table<br/>576 states x 4 actions"]
    Q -->|"argmax_a Q(s, a)"| A["action<br/>stay / WEST / EAST / shoot"]
    A --> S
```

**Figure 1. The agent.** One pass through this loop per frame. All the learning is in the Q-table: the features are fixed and the action is the one with the highest value.

### 2. Perception
- **Fields used:** `player_x`, `aliens` (`x`, `y`, `is_diving`) and `valid_actions`.
- **Derived features:** every position is taken relative to the player, so that what is learned in one column holds in the others.

| Feature | Values | Meaning | Why |
|---|:-:|---|---|
| `dx_diver` | 8 | Columns between the nearest diver and the player, rounded and clipped to -3..3, or "no diver" | Says whether to dodge, aim or do neither. Beyond 3 columns the exact distance does not change the decision |
| `y_diver` | 3 | Height of that diver: far (y > 3), medium (1.5 to 3), near (up to 1.5) | y = 3 is where the diver stops following the player. Below 1.5 there is almost no time to react |
| `other_side` | 4 | Side of the other divers: none, left, right, both | Avoids dodging one diver into another (in practice always "none", see below) |
| `dx_target` | 3 | Closest alien in formation: to the left, above (within 0.5), to the right | Where to go when nothing threatens |
| `can_shoot` | 2 | Whether a shot is ready | Decides between aiming and shooting |

The table has 8 x 3 x 4 x 3 x 2 = 576 states and 4 actions, 2304 values.

**Only 132 of these states can occur.** We designed `other_side` from the game rules, which allow up to 3 divers at the same time. Only later, when we looked for problems in the template, did we find that there is never more than one diver ([Issue 1](#1-there-is-never-more-than-one-diver-although-the-rules-allow-up-to-3)). So `other_side` is always "none". We kept the feature so that the delivered table and all the results stay exactly as they were trained. It costs nothing: a state that never occurs is never visited and keeps its initial zeros. The reachable states are 7 x 3 x 3 x 2 = 126 with a diver, plus 3 x 2 = 6 without one. The delivered table has values in exactly these 132 states.

### 3. Decision Making
- **Algorithm:** Q-learning. After each frame, the value of the action just taken moves towards the reward plus the best value of the next state:

  ```math
  Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \right]
  ```

  At game over there is no future and the target is `r` alone. A game cut by the time limit is not a death, so its future still counts.
- **Reward:** the change of the game score, minus a penalty for each life lost. The score alone punishes death too little: right after a checkpoint, dying costs no points at all.
- **Priorities when goals conflict (dodge, shoot, reposition):** none are programmed. Every action of a state has a value in the same unit (expected future reward), and the highest one wins. Figure 2 shows the priorities that resulted.

### 4. Actions
- The agent takes the action with the highest Q in the current state, and ties are broken at random with a fixed seed.
- During training it explores: with probability ε it takes a random action. ε falls linearly from 1 to its final value over the first 60% of the training and stays there. When the agent plays, ε is 0.

![Greedy action of the delivered table](figures/policy_map.png)

**Figure 2. What the agent learned.** Best action for each position of the nearest diver, when a formation alien is above the player. Left: a shot is ready. Right: the shot is in cooldown. In the figure, `fire` is the `shoot` action.

The table reads as a sensible strategy that nobody programmed:
- **Aligned with the diver (dx = 0) and with a shot ready, it shoots**, at any height.
- **While the diver is far, it moves under it** to line up the shot. It attacks instead of running away.
- **When the diver is near and to one side, it mostly steps away** from it.
- **With no diver and a target above, it shoots** the formation, and waits while the shot is in cooldown.

A few cells look odd, such as `fire` during the cooldown. An invalid shot has no effect, so there it is the same as staying.

### 5. Parameters and Training
Training runs without the server or the browser. `sim/env.py` calls the same `server/logic.py`, so the rules are the same. Each training run has a budget of **1.5 million frames** (almost 14 hours of game time; about 7 minutes on average during the search, with several trainings in parallel). The budget is counted in frames, not in games, so that every configuration gets the same amount of experience.

| Hyper-parameter | One at a time (phase 1) | Random search (phase 2) | **Chosen** |
|---|---|---|:-:|
| Step size α | 0.05, 0.1, 0.3, 0.5 | 0.03 to 0.6, log scale | **0.04** |
| Decay of α | none, to 0.01, to 0.001 | none, or down to 1/3 to 1/100 of the start | **none** |
| Discount γ | 0.9, 0.95, 0.99 | 0.9 to 0.995, log scale of 1 - γ | **0.9288** |
| Final ε | 0.01, 0.05, 0.1 | 0.005 to 0.15, log scale | **0.054** |
| Length of a training game | 2, 5, 10 min | 2, 5, 10 min | **5 min** |
| Penalty per life lost | 0, 50, 100, 300 | 0 to 400 | **131** |
| Mask of invalid actions | no, yes | no, yes | **no** |

The chosen γ gives a horizon of 1 / (1 - γ) ≈ 14 frames, about half a second. That is close to the length of a dive at full speed, the time in which an action still matters.

**Seeds:** the delivered table comes from training seed 2 of the winning configuration. [Methodology](#methodology) explains how the configuration and the table were chosen.

### 6. Results
The delivered agent on the first five test seeds, in games of up to 10 minutes. The full evaluation, with 250 seeds, the baselines and the spread, is in [Evaluation](#evaluation).

| Seed | Waves cleared | Final score | Lives lost |
|---|---|---|---|
| 1000 | 59 | 13910 | 0 |
| 1001 | 59 | 13910 | 0 |
| 1002 | 60 | 14010 | 0 |
| 1003 | 59 | 13910 | 0 |
| 1004 | 61 | 14470 | 0 |

### 7. Limitations and Future Work
See [Limits](#limits) and [Conclusion](#conclusion).

### 8. Run Instructions
With the server running (steps 4 and 5 of the setup), in a second terminal:
```bash
python3 -m agents.q_agent --table results/sweep/tables/a0.04_g0.9288_e0.054_m5_p131_k0_s2_best.npz
```
For the scripted baseline:
```bash
python3 -m agents.heuristic_agent
```

## Methodology

### Baselines
- **Random:** the rule of the template's dummy agent, a valid action or nothing, with equal probability. It shows what the game gives for free.
- **Heuristic** (`agents/heuristic_agent.py`): a scripted agent. It predicts where the diver will land from its last two positions. In this order, it (1) leaves the landing column and the two next to it, (2) shoots at the formation, or at a diver only when the shot is going to hit it, and (3) moves under the closest alien. It is a demanding baseline: it uses the exact positions and the speed of the diver, which the Q-learning state does not have.

### Metrics
- **Score** is the main metric, since it is the goal of the game.
- **Waves cleared** measures progress without the penalties.
- **Lives lost** and **games survived** (still alive at the time limit) measure safety, which the score alone hides.

A good agent can play for hours, so games need a time limit. We use two: **10 minutes**, where nearly every good agent survives and the score measures speed, and **60 minutes**, where rare mistakes add up and safety also counts.

### Protocol and leakage
The seed of a game fixes the sequence of dives. Each stage has its own seeds, and no seed is used in two stages:

```mermaid
flowchart LR
    T["training games<br/>seeds 0-899<br/>epsilon-greedy, Q-learning update<br/>1.5 M frames"] -->|"every 100 k frames"| C["checkpoint games<br/>seeds 900-904<br/>keep the best table"]
    C --> V["validation games<br/>seeds 910-929<br/>search: 70 configurations x 3 trainings<br/>finalists: 11 x 5 trainings, 60 min"]
    V -->|"one configuration,<br/>its best table"| X["test games<br/>seeds 1000-1249<br/>vs heuristic and random"]
```

**Figure 3. Training and evaluation.** Each arrow is a choice, always made on seeds that the previous stage did not use. The test seeds take part in no choice.

The search and the finalists share the 20 validation seeds, so the validation scores are slightly optimistic. The test scores are not affected. The failure analysis replays test games, but only to explain the results: nothing was changed because of it.

1. **Training.** Games are drawn from seeds 0-899. Every 100 000 frames the table plays 5 games without exploration, and the best table of the run is kept.
2. **Search.** Phase 1 changes one hyper-parameter at a time from a base configuration (30 configurations). Phase 2 draws 40 random configurations, which cover each hyper-parameter better than a grid of the same size. Each configuration is trained 3 times with different training seeds and validated on 20 games of 10 minutes.
3. **Finalists.** The 10 best configurations and the base are trained with 5 seeds and play 60-minute games on the same 20 validation seeds. The rule was fixed in advance: the highest mean wins, unless the runner-up is within one standard deviation and varies less between trainings, in which case the runner-up wins. The delivered table is the best of the 5 trainings of the winner on validation.
4. **Test.** The 5 tables of the winner and the two baselines play 250 new seeds, at 10 and at 60 minutes: 3500 games in total.

**Two kinds of spread.** For a single agent, ± is the standard deviation between games. For the method ("Q-learning, 5 trainings"), ± is the standard deviation between the means of the 5 trainings, and it says how much the result depends on the luck of the training.

There is no other preprocessing: the features have fixed bins, taken from the rules of the game and not fitted to data.

## Evaluation

### Comparison with the baselines

| Game limit | Agent | Score (mean ± std) | Median | Waves cleared | Lives lost | Survived |
|:-:|---|--:|--:|--:|--:|--:|
| 10 min | Random | 236 ± 121 | 260 | 1.5 | 3.00 | 0/250 |
| 10 min | Heuristic | 11894 ± 315 | 11890 | 54.1 | **0.00** | **250/250** |
| 10 min | **Q-learning (delivered)** | **13940 ± 406** | 13930 | 59.3 | 0.14 | 248/250 |
| 10 min | Q-learning (5 trainings) | 13742 ± 561 | 13870 | 58.4 | 0.19 | 1248/1250 |
| 60 min | Random | 236 ± 121 | 260 | 1.5 | 3.00 | 0/250 |
| 60 min | Heuristic | 71295 ± 797 | 71225 | 324.5 | **0.00** | **250/250** |
| 60 min | **Q-learning (delivered)** | **81717 ± 9415** | 83510 | 347.7 | 0.78 | 235/250 |
| 60 min | Q-learning (5 trainings) | 79682 ± 2402 | 83080 | 338.6 | 1.06 | 1105/1250 |

![Test scores of the three agents](figures/test_comparison.png)

**Figure 4. Test scores.** One dot per game, 250 per agent. The black diamonds are the means of each of the 5 trainings. The random agent is at the bottom of both plots.

- **Q-learning has the highest score.** On the same seeds, the delivered agent beats the heuristic by 2046 ± 61 points in 10 minutes (± is the 95% confidence interval of the mean difference; 17%) and wins on 249 of the 250 seeds. In 60 minutes it wins by 10422 ± 1173 points (15%) and on 240 seeds.
- **It is not luck of one training.** The worst of the 5 trainings also beats the heuristic on average: 12792 against 11894 in 10 minutes, and 76803 against 71295 in 60.
- **The heuristic is safer.** It did not lose a single life in 500 games. The delivered agent lost all three in 15 of the 250 long games. Those games are the low dots on the right of Figure 4, and they explain why its standard deviation is about 12 times larger.

### Why Q-learning scores more
Both agents hit equally well: about 18.4 shots per cleared wave. The difference is in how they treat the divers. `sim/dives.py` follows every dive of 50 test games of 10 minutes (about 28 500 per agent):

| Agent | Shot down | Reached the ground | Hit the player | Shots per minute |
|---|--:|--:|--:|--:|
| Q-learning (delivered) | 84.9% | 15.1% | 5 dives | 109 |
| Heuristic | 71.5% | 28.5% | 0 dives | 100 |

The learned agent goes to meet the diver. The heuristic saves the shot until it is sure to hit, and steps aside otherwise. As a result, about 86 divers per game reach the ground with Q-learning and 163 with the heuristic, at 10 points each. The learned agent also shoots more often, and clears 5 more waves in 10 minutes.

![Direction reversals per minute](figures/jitter.png)

**Figure 5. The cost of attacking.** Direction reversals per minute, mean ± std over the 20 validation games. With a diver in the air, Q-learning reverses 804 times per minute and the heuristic 49.

This is visible in the viewer: the agent trembles under the diver. The state only has the rounded distance to the diver, so one step changes `dx_diver` to the next value and the best action can flip. In Figure 2, for example, with the diver far and the shot in cooldown, the agent steps WEST at dx = 0, which gives dx = 1, where it steps EAST, back to dx = 0. With no diver in the air the two agents move alike (67 and 58).

### Where it fails
In the 250 long games the delivered agent lost 196 lives. 109 games had no loss, 101 lost one life, 25 lost two and 15 lost all three. We replayed the 141 games with losses and described each dive at the moment its target is fixed (y = 3):

| Situation when the target is fixed | Dives | Deaths | Deaths per 1000 dives |
|---|--:|--:|--:|
| Shot ready | 54517 | 0 | 0.00 |
| Shot in cooldown | 178683 | 196 | 1.10 |
| Diver aligned (dx = 0) | 105625 | 4 | 0.04 |
| Diver one column to the right (dx = 1) | 109874 | 48 | 0.44 |
| Diver one column to the left (dx = -1) | 17691 | 144 | 8.14 |
| Player in the rightmost column | 5194 | 31 | 5.97 |
| Player in any other column | 228006 | 165 | 0.72 |

- **Every death starts with the shot in cooldown.** The agent goes under the diver to shoot it, the shot is not ready, and it is left in the landing zone without a weapon.
- **The trembling then kills it.** In the deaths we inspected, the agent alternates between the two columns around the diver until the diver touches it, instead of walking away.
- **The right wall is dangerous, and the agent does not know it is there.** The state has no player column, so the table can choose to step into the wall.
- **The policy is not symmetric**, although the game nearly is. A diver on the left is much more deadly than one on the right. The two sides are learned separately, each with its own noise.

Even so, a death is rare: less than one per thousand of the dives in those games.

### Learning curves

![Learning curves](figures/learning_curves.png)

**Figure 6. Learning curves.** Score of the greedy policy on the 5 checkpoint games during training, for the winner (left) and the base configuration (right). Thin lines are the 5 trainings, the thick line is their mean and the band is ± 1 standard deviation.

The agent learns early: in 400 000 frames the winner already averages more than 5000 points in 5 minutes. After that the curve does not rise steadily. A single training can fall from 6000 points to 200 and recover at the next checkpoint, even with ε already at its minimum. With a constant α the values never stop moving, and a small change in one frequent state is enough to flip its best action. For this reason we do not claim that the table converged to the optimal values.

![Best checkpoint against last table](figures/best_vs_final.png)

**Figure 7. Why we keep the best checkpoint.** Each dot is one of the 210 trainings of the search. Above the diagonal, the best checkpoint is better than the last table. The scores come from the validation games, which did not choose the checkpoint.

The best checkpoint wins in 156 of the 210 trainings. On average it scores 12823 and the last table 9874. In 41 trainings the last table does not reach half the score of the checkpoint. Keeping the best checkpoint is one of the choices with the largest effect in the whole project.

### Effect of the hyper-parameters

![Sensitivity to each hyper-parameter](figures/sensitivity.png)

**Figure 8. Sensitivity.** One hyper-parameter changed at a time from the base configuration, with and without the mask of invalid actions. Top: validation score. Bottom: lives lost per game. Mean ± std of 3 trainings.

- **α matters most.** Without the mask, the score falls from 13632 with α = 0.05 to 8743 with α = 0.3. Large steps chase the noise of the last games.
- **Decaying α shows no clear benefit**, although the theory asks for it to converge. From α = 0.1 it did not improve the score, and with the mask it made the trainings much less stable. Among the 10 finalists (the best configurations of both phases), 5 decay α and 5 do not.
- **The life penalty buys safety, not points.** Without the mask, going from 0 to 300 cuts the lives lost from 1.42 to 0.13 per game, and the score barely changes.
- **γ, the final ε, the length of the training games and the mask** make differences that are mostly inside the spread of 3 trainings, so we draw no conclusion from them alone.

### Choice of the configuration

![Finalists](figures/finalists.png)

**Figure 9. The finalists.** Left: validation score in 60-minute games, mean ± std of 5 trainings. Right: rank of each configuration in the search (10 minutes) and in the final (60 minutes). The names are listed in [`figures/finalists_legend.txt`](figures/finalists_legend.txt).

In 10-minute games the 10 best configurations are almost tied (13823 to 14472), so that ranking is mostly noise. The 60-minute games separate them, and the order changes: the first of the search ends third. F4 had the highest mean (81194 ± 5838), and F7 came right after it with less variation between trainings (80450 ± 3718), so the rule chose **F7**. The two are equivalent within the noise. The search itself was worth it: the base configuration stays at 50162 ± 18239.

### Limits
- **The state is incomplete.** It has no player column (walls), no landing column of the diver, no speed and no time left in the cooldown. Two different situations can look the same, so the problem is only approximately Markov. The failures above come from here.
- **The horizon is short.** With about half a second of lookahead, the agent does not prepare the next dive or choose which alien to shoot first.
- **5 trainings per finalist** show the spread but do not separate close configurations.
- **The 60-minute score is capped by time** for most games: 235 of 250 end with the agent alive. How long it would last is not measured.
- **The results are from the simulator.** The rules are the same in the live server, but there the agent and the server exchange messages in real time, and a delay can change a move. So the same seed gives a similar game, not the same one. The delivered agent with seed 1000, after 60 s:

  | | Score | Waves cleared | Lives lost |
  |---|--:|--:|--:|
  | Live server | 1350 | 6 | 0 |
  | Simulator | 1470 | 6 | 0 |

  The numbers of this report are exactly reproducible in the simulator, which runs the same `server/logic.py` with a fixed time step.

## Conclusion
A table with 2304 numbers, trained for a few minutes on a CPU, plays Space Invaders far better than chance and scores **15 to 17% more than a careful scripted agent**. All 5 trainings beat that agent on average. It does so with an attacking strategy that we did not program: it goes to meet the divers and shoots them down.

The price is safety. The heuristic never died in 500 games, and the learned agent loses a little less than one life per hour of play. If the goal is the score, Q-learning is the better agent. If the goal is to stay alive, the heuristic is.

What we would do next, in this order:
1. **Add the player column (at least "next to a wall") and the predicted landing column to the state.** These are the two things missing in the failures.
2. **Combine the two agents:** the learned policy to attack, and the dodge rule of the heuristic when a diver is about to land and there is no shot.
3. **Share what is learned between left and right** by mirroring the state, which halves the table and removes the asymmetry.
4. **Compare with a DQN** on the raw positions, with the same budget and the same test seeds, to measure what the discretization costs.

## Reproducibility
All generators have fixed seeds, and the same seed gives the same game. Retraining the winning configuration with its 5 seeds gives exactly the same tables. The environment used to check the results was Linux, Python 3.14.4, numpy 2.5.5, ai-game-framework 1.3.1 and matplotlib 3.11.2. Retraining the delivered table on Windows with Python 3.14.7 also gives the same table, bit for bit.

Run everything from the root of the repository, in the virtual environment of the setup:

| Step | Command |
|---|---|
| Figures (needs matplotlib) | `pip install -e ".[analysis]"` and `python3 -m sim.plots` |
| Final test | `python3 -m sim.final_test` |
| Failure analysis | `python3 -m sim.dives` |
| Retrain the delivered table | `python3 -m sim.train_q --alpha 0.04 --gamma 0.9288 --eps-end 0.054 --episode-minutes 5 --life-penalty 131 --seed 2 --out results/q_seed2` |
| Search, phase 1 | `python3 -m sim.sweep --phase 1 --train-seeds 3` |
| Search, phase 2 | `python3 -m sim.sweep --phase 2 --configs 40 --train-seeds 3` |
| Finalists | `python3 -m sim.finalists --top 10 --train-seeds 5` |

The search, the finalists and the final test skip what is already in `results/`. To repeat one from zero, first move its CSV file away (for example `results/final_test/games.csv`), or give the search another folder with `--out`. The full search is long: the 232 trainings took about 35 hours of CPU, divided by the number of processes.

## Issues Found in the Template

### 1. There is never more than one diver, although the rules allow up to 3
**Description.** The game rules say that the number of simultaneous divers grows up to 3, and `max_divers()` returns 3 from wave 5 on. In practice there is never a second one. A new dive can only start when the dive cooldown ends, and the cooldown is always longer than a dive. At full difficulty, for example, it is 1 s, and a dive from the top at 14 cells/s takes less than 0.7 s. The game is easier than its rules say, and `MAX_SIMULTANEOUS_DIVERS` has no effect.

**How to reproduce.** From the root of the repository, with a player that never moves or shoots:
```python
from sim.env import SpaceInvadersEnv

env, most = SpaceInvadersEnv(), 0
for seed in range(40):
    env.reset(seed)
    env.game.wave = 9                      # 3 divers are allowed here
    env.game._init_aliens()
    done = False
    while not done:
        state, done, _ = env.step(None)
        most = max(most, sum(a["is_diving"] for a in state["aliens"]))
print("allowed:", env.game.max_divers(), "seen:", most)
```
Output: `allowed: 3 seen: 1`.

**Possible fix.** Make the minimum cooldown shorter than a dive, or start several dives at once from wave 3 on.

### 2. The number of moves per frame has no limit
**Description.** The server applies each `move` as soon as the message arrives, without waiting for the next frame. A client that sends 5 messages in a row moves 5 columns while the aliens stand still, and can escape any dive at the last moment. This is unfair to agents that send one action per frame. Shots do not have the problem, because they have a cooldown. Our agent does not use this: it takes one action per frame.

**How to reproduce.**
```python
import asyncio
from server.server import SpaceInvadersGameServer

async def main():
    server = SpaceInvadersGameServer(seed=1)
    await server.on_player_connect(1)
    for _ in range(5):
        await server.process_action(1, {"action": "move", "direction": "WEST"})
    print("x after 5 moves and 0 frames:", server.game.player_x)

asyncio.run(main())
```
Output: `x after 5 moves and 0 frames: 0.0` (the player starts at 5.0).

**Possible fix.** Keep only the last action received and apply it in `tick()`.

### 3. START does nothing after a game over
**Description.** After a game over the server goes back to the lobby but does not restart the game. If the user presses Start, the server starts running, sees that the game is still over and stops again. The only way out is to press Reset first.

**How to reproduce.** Let the agent lose its 3 lives and press Start in the viewer: the game stays over. Press Reset and then Start: it runs.

**Possible fix.** Call `self.game.reset_game()` in `on_start_sim()` when the game is over.

### 4. A diver that reaches the ground jumps back to the formation in one frame
**Description.** When a diver reaches the ground, the game only marks it as no longer diving and leaves it where it is. On the next frame it is drawn again at its place in the formation, about 9 cells away. In the viewer it disappears at the bottom and reappears at the top. The rules do not say that the alien survives or returns. An agent that estimates speeds from two frames gets a wrong value at that moment. Our heuristic agent has to ignore such jumps (`velocity()` in `agents/heuristic_agent.py`).

**How to reproduce.**
```python
from sim.env import SpaceInvadersEnv
from agents.heuristic_agent import HeuristicPolicy

env, policy = SpaceInvadersEnv(), HeuristicPolicy()
state = env.reset(1)
while True:
    state, done, _ = env.step(policy(state))
    landed = [a for a in state["aliens"] if a["y"] <= 0.0 and not a["is_diving"]]
    if landed:
        a = landed[0]
        print(f"frame {env.frames}: alien {a['index']} at the bottom, ({a['x']:.1f}, {a['y']:.2f})")
        state, done, _ = env.step(None)
        b = next(x for x in state["aliens"] if x["index"] == a["index"])
        print(f"frame {env.frames}: alien {b['index']} back in the formation, ({b['x']:.1f}, {b['y']:.1f})")
        break
```
Output:
```
frame 289: alien 9 at the bottom, (3.2, -0.03)
frame 290: alien 9 back in the formation, (8.6, 8.5)
```

**Possible fix.** Let the alien leave through the bottom and fly back to its place from the top, or at least describe this behaviour in the rules.
