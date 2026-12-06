# F1 — Diagram of the agent and of the pipeline

Paste the two blocks into the README: GitHub renders Mermaid natively.

## The agent (one decision per frame)

```mermaid
flowchart LR
    S["server state<br/>player_x, aliens, valid_actions, ..."] --> F["features(state)<br/>dx of nearest diver (8)<br/>height of nearest diver (3)<br/>side of other divers (4)<br/>dx of formation target (3)<br/>can shoot (2)"]
    F -->|"s: 1 of 576 states"| Q["Q-table<br/>576 states x 4 actions"]
    Q -->|"argmax_a Q(s, a)"| A["action<br/>stay / WEST / EAST / shoot"]
    A --> S
```

## Training and evaluation (seeds never mixed)

```mermaid
flowchart LR
    T["training games<br/>seeds 0-899<br/>epsilon-greedy, Q-learning update<br/>1.5 M frames"] -->|"every 100 k frames"| C["checkpoint games<br/>seeds 900-904<br/>keep the best table"]
    C --> V["validation games<br/>seeds 910-929<br/>sweep: 70 configurations x 3 seeds<br/>finalists: 11 x 5 seeds, 60 min"]
    V -->|"rule D1: one configuration,<br/>its best table"| X["test games, once<br/>seeds 1000-1249<br/>vs heuristic and random"]
```
