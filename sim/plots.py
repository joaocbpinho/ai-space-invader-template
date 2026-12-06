"""Figures of the Q-learning study, from the CSV files in results/ (figures/*.png).

    F2a  policy_map.png          greedy action of the delivered table over the diver's position
    F2b  jitter.png              direction reversals per minute, with and without divers
    F3   test_comparison.png     test scores against the baselines (10 and 60 min)
    F4   learning_curves.png     checkpoint score during training, winner against base
    F5   sensitivity.png         phase 1: one hyper-parameter at a time
    F6   best_vs_final.png       best checkpoint against the last table, all sweep runs
    F7   finalists.png           60-minute validation of the finalists, and the change of rank
The diagram of the agent (F1) is figures/agent_diagram.md (Mermaid).

Usage:
    pip install -e .[analysis]
    python -m sim.plots
"""

import csv
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from agents.heuristic_agent import HeuristicPolicy  # noqa: E402
from agents.q_agent import ACTIONS, DX_CLIP, NO_DIVER, QAgent, features, valid_mask  # noqa: E402
from sim.env import DEFAULT_FPS, SpaceInvadersEnv  # noqa: E402
from sim.finalists import BASE, read_csv  # noqa: E402
from sim.sweep import config_id  # noqa: E402
from sim.train_q import VALIDATION_SEEDS  # noqa: E402

FIG_DIR = "figures"
SWEEP = "results/sweep"

# Reference palette (dataviz skill): fixed categorical order, text inks, recessive grid
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#c8c8c8"
AGENT_COLOR = {"q-learning": BLUE, "heuristic": ORANGE, "random": AQUA}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titlesize": 10,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6,
})


def winner() -> tuple[str, int]:
    config, table = open("results/finalists/winner.txt").read().split()
    return config, int(table.rsplit("_s", 1)[1].split("_")[0])


def save(fig, name: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name))
    plt.close(fig)
    print(f"  {FIG_DIR}/{name}")


# ---------------------------------------------------------------- F2a policy map
def policy_map() -> None:
    config, seed = winner()
    agent = QAgent.load(f"{SWEEP}/tables/{config}_s{seed}_best.npz")
    names = {0: "stay", 1: "←", 2: "→", 3: "fire"}
    colors = {0: NEUTRAL, 1: BLUE, 2: ORANGE, 3: AQUA}
    dx_labels = [str(d) for d in range(-DX_CLIP, DX_CLIP + 1)] + ["none"]
    y_labels = ["far\n(y > 3)", "medium\n(1.5-3)", "near\n(y ≤ 1.5)"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
    for ax, can_shoot in zip(axes, (1, 0)):
        for yi in range(3):
            for xi in range(NO_DIVER + 1):
                q = agent.Q[xi, yi, 0, 1, can_shoot]   # no other diver, formation target above
                visited = np.any(q != 0)
                a = int(np.argmax(q)) if visited else None
                if xi == NO_DIVER and yi > 0:   # "no diver" only exists with y index 0
                    a, visited = None, None
                face = colors[a] if a is not None else "white"
                ax.add_patch(plt.Rectangle((xi, yi), 0.94, 0.94, facecolor=face, edgecolor="white", linewidth=2))
                label = names[a] if a is not None else ("not visited" if visited is False else "")
                ax.text(xi + 0.47, yi + 0.47, label, ha="center", va="center", fontsize=8 if a is not None else 6,
                        color=INK if a in (0, 3) else ("white" if a is not None else INK2))
        ax.set_xlim(0, NO_DIVER + 1)
        ax.set_ylim(3, 0)
        ax.set_xticks(np.arange(NO_DIVER + 1) + 0.47, dx_labels)
        ax.set_yticks(np.arange(3) + 0.47, y_labels)
        ax.grid(False)
        ax.tick_params(length=0)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("dx of the nearest diver (cells, diver - player)")
        ax.set_title("can shoot" if can_shoot else "shot in cooldown")
    axes[0].set_ylabel("height of the diver")
    fig.suptitle("Greedy action of the delivered Q-table (no other diver, formation target above)",
                 color=INK, fontsize=10, y=1.03)
    save(fig, "policy_map.png")


# ---------------------------------------------------------------- F2b jitter
def _reversals(kind: str, game_seed: int) -> tuple[int, int, int, int]:
    """Direction reversals and frames, split by whether a diver is in the air."""
    config, seed = winner()
    policy = (HeuristicPolicy() if kind == "heuristic"
              else QAgent.load(f"{SWEEP}/tables/{config}_s{seed}_best.npz"))
    env = SpaceInvadersEnv(max_frames=10 * 60 * DEFAULT_FPS)
    state = env.reset(game_seed)
    last, done = 0, False
    rev = {True: 0, False: 0}
    frames = {True: 0, False: 0}
    while not done:
        diving = any(a["is_diving"] for a in state["aliens"])
        action = policy(state)
        mask = valid_mask(state)
        direction = 0
        if action is not None and action.get("action") == "move":
            direction = -1 if action["direction"] == "WEST" else 1
            if not mask[ACTIONS.index(action)]:
                direction = 0                      # into a wall: no move
        if direction:
            rev[diving] += int(last != 0 and direction != last)
            last = direction
        frames[diving] += 1
        state, done, _ = env.step(action)
    return rev[True], frames[True], rev[False], frames[False]


def jitter() -> None:
    kinds = ["q-learning", "heuristic"]
    with ProcessPoolExecutor() as pool:
        res = {k: list(pool.map(_reversals, [k] * len(VALIDATION_SEEDS), VALIDATION_SEEDS)) for k in kinds}
    fig, ax = plt.subplots(figsize=(5.5, 3))
    x = np.arange(2)
    width = 0.36
    for i, k in enumerate(kinds):
        r = np.array(res[k], dtype=float)
        # per game rate, then mean and std over the games
        with_div = r[:, 0] / (r[:, 1] / DEFAULT_FPS / 60)
        without = r[:, 2] / (r[:, 3] / DEFAULT_FPS / 60)
        means = [with_div.mean(), without.mean()]
        stds = [with_div.std(ddof=1), without.std(ddof=1)]
        bars = ax.bar(x + (i - 0.5) * width, means, width * 0.92, yerr=stds, color=AGENT_COLOR[k], label="Q-learning" if k == "q-learning" else k,
                      error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m / 2, f"{m:.0f}", ha="center", va="center", color="white",
                    fontsize=8)
    ax.set_xticks(x, ["a diver in the air", "no diver"])
    ax.set_ylabel("direction reversals per minute")
    ax.set_title("Left-right 'jitter': reversals of direction (validation seeds, 10 min)")
    ax.legend(loc="upper right")
    save(fig, "jitter.png")


# ---------------------------------------------------------------- F3 test comparison
def test_comparison() -> None:
    games = read_csv("results/final_test/games.csv")
    _, seed = winner()
    delivered = f"q_s{seed}"
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, minutes in zip(axes, ("10.0", "60.0")):
        sel = [g for g in games if g["minutes"] == minutes]
        groups = [("random", "random", AGENT_COLOR["random"]),
                  ("heuristic", "heuristic", AGENT_COLOR["heuristic"]),
                  (delivered, "Q-learning\n(delivered table)", AGENT_COLOR["q-learning"])]
        data = [np.array([float(g["score"]) for g in sel if g["agent"] == a]) for a, _, _ in groups]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                        medianprops={"color": INK, "linewidth": 1.5}, whiskerprops={"color": INK2},
                        capprops={"color": INK2}, boxprops={"linewidth": 0})
        rng = np.random.default_rng(0)
        for i, ((a, _, color), d) in enumerate(zip(groups, data), 1):
            bp["boxes"][i - 1].set_facecolor(color)
            bp["boxes"][i - 1].set_alpha(0.35)
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=5, color=color, alpha=0.6, linewidths=0)
            survived = sum(g["survived"] == "True" for g in sel if g["agent"] == a)
            ax.annotate(f"survived {survived}/{len(d)}", (i, 0), xytext=(0, -42), textcoords="offset points",
                        xycoords=("data", "axes fraction"), ha="center", fontsize=7.5, color=INK2)
        # mean of each of the 5 training runs: the spread of the method
        runs = sorted({g["agent"] for g in sel if g["agent"].startswith("q_s")})
        means = [np.mean([float(g["score"]) for g in sel if g["agent"] == r]) for r in runs]
        ax.scatter([3.42] * len(means), means, marker="D", s=22, color=INK, zorder=3,
                   label="mean of each of the 5 training runs")
        ax.set_xticks(range(1, 4), [lbl for _, lbl, _ in groups])
        ax.set_title(f"{float(minutes):g}-minute games, test seeds 1000-1249")
        ax.set_ylabel("score")
        ax.set_ylim(bottom=0)
    axes[1].legend(loc="upper left", fontsize=7.5)
    save(fig, "test_comparison.png")


# ---------------------------------------------------------------- F4 learning curves
def learning_curves() -> None:
    config, _ = winner()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, (cfg, label, color) in zip(axes, [(config, "winner", BLUE), (config_id(BASE), "base", ORANGE)]):
        curves = [read_csv(f"{SWEEP}/logs/{cfg}_s{s}_curve.csv") for s in range(5)]
        n = min(len(c) for c in curves)
        frames = np.mean([[float(c[i]["frames_done"]) for i in range(n)] for c in curves], axis=0) / 1e6
        scores = np.array([[float(c[i]["ckpt_score"]) for i in range(n)] for c in curves])
        for row in scores:
            ax.plot(frames, row, color=color, alpha=0.25, linewidth=1)
        ax.plot(frames, scores.mean(axis=0), color=color, label="mean of 5 training seeds")
        ax.fill_between(frames, scores.mean(axis=0) - scores.std(axis=0, ddof=1),
                        scores.mean(axis=0) + scores.std(axis=0, ddof=1), color=color, alpha=0.15, linewidth=0,
                        label="± 1 std")
        row = next(r for r in read_csv(f"{SWEEP}/runs.csv") if r["config"] == cfg)
        end = float(row["eps_frac"]) * float(row["budget_frames"]) / 1e6   # where eps reaches eps_end
        ax.axvline(end, color=INK2, linewidth=1, linestyle=":")
        ax.text(end, 0.02, " ε at its minimum", transform=ax.get_xaxis_transform(), color=INK2, fontsize=7.5)
        ax.set_title(f"{label}: {cfg}", fontsize=8.5)
        ax.set_xlabel("training frames (millions)")
        ax.legend(loc="upper left", fontsize=7.5)
    axes[0].set_ylabel("checkpoint score\n(greedy, 5 games of 5 min, seeds 900-904)")
    fig.suptitle("Learning curves: thin lines are the 5 training seeds", color=INK, fontsize=10, y=1.02)
    save(fig, "learning_curves.png")


# ---------------------------------------------------------------- F5 sensitivity
def sensitivity() -> None:
    rows = [r for r in read_csv(f"{SWEEP}/runs.csv") if r["phase"] == "1"]
    base = {"alpha": "0.1", "alpha_end": "", "gamma": "0.99", "eps_end": "0.05", "episode_minutes": "2.0",
            "life_penalty": "100.0"}
    params = [("alpha", "α (constant)"), ("alpha_end", "α decays 0.1 →"), ("gamma", "γ"),
              ("eps_end", "final ε"), ("episode_minutes", "training game (min)"),
              ("life_penalty", "life penalty P")]
    fig, axes = plt.subplots(2, len(params), figsize=(13, 5), sharey="row")
    for j, (param, title) in enumerate(params):
        for mask, color, label in (("False", BLUE, "no mask"), ("True", ORANGE, "mask of invalid actions")):
            groups = defaultdict(list)
            for r in rows:
                if r["mask_invalid"] != mask:
                    continue
                if all(r[k] == v for k, v in base.items() if k != param):
                    groups[r[param]].append(r)
            keys = sorted(groups, key=lambda v: (v != "", float(v) if v else 0.0))
            if param == "alpha_end":
                keys = [""] + sorted((k for k in keys if k), key=float, reverse=True)
            xs = np.arange(len(keys)) + (-0.08 if mask == "False" else 0.08)
            for i, metric in enumerate(("val_score_mean", "val_lives_lost_mean")):
                vals = [np.array([float(r[metric]) for r in groups[k]]) for k in keys]
                axes[i, j].errorbar(xs, [v.mean() for v in vals], yerr=[v.std(ddof=1) for v in vals], color=color,
                                    marker="o", capsize=3, elinewidth=1, label=label)
            ticks = ["const" if k == "" else f"{float(k):g}" for k in keys]
            for i in range(2):
                axes[i, j].set_xticks(np.arange(len(keys)), ticks)
        axes[0, j].set_title(title)
        axes[1, j].set_xlabel(title)
    axes[0, 0].set_ylabel("validation score\n(10 min, seeds 910-929)")
    axes[1, 0].set_ylabel("lives lost per game")
    axes[0, 0].legend(loc="lower left", fontsize=7.5)
    fig.suptitle("Phase 1: one hyper-parameter changed at a time from the base "
                 "(α 0.1, γ 0.99, ε 0.05, 2 min, P 100); mean ± std of 3 training seeds",
                 color=INK, fontsize=10, y=1.01)
    save(fig, "sensitivity.png")


# ---------------------------------------------------------------- F6 best vs final
def best_vs_final() -> None:
    rows = [r for r in read_csv(f"{SWEEP}/runs.csv") if r["phase"] in ("1", "2")]
    best = np.array([float(r["val_score_mean"]) for r in rows])
    final = np.array([float(r["final_score_mean"]) for r in rows])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.scatter(final, best, s=14, color=BLUE, alpha=0.55, linewidths=0)
    lim = [0, max(best.max(), final.max()) * 1.04]
    ax.plot(lim, lim, color=INK2, linewidth=1, linestyle="--")
    ax.text(lim[1] * 0.62, lim[1] * 0.55, "best = final", color=INK2, ha="center", va="top", fontsize=7.5,
            rotation=45, rotation_mode="anchor")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("last table of the run (validation score)")
    ax.set_ylabel("best checkpoint (validation score)")
    ax.set_title(f"{len(rows)} sweep runs: best checkpoint above the last table in {(best > final).sum()}",
                 fontsize=9)
    save(fig, "best_vs_final.png")


# ---------------------------------------------------------------- F7 finalists
def finalists() -> None:
    config, _ = winner()
    summary = read_csv("results/finalists/summary.csv")
    runs = read_csv(f"{SWEEP}/runs.csv")
    sweep_score = {c["config"]: np.mean([float(r["val_score_mean"]) for r in runs
                                         if r["config"] == c["config"] and int(r["seed"]) < 3]) for c in summary}
    by_sweep = sorted(sweep_score, key=lambda c: -sweep_score[c])
    names = {c["config"]: f"F{i + 1}" for i, c in enumerate(sorted(summary, key=lambda c: by_sweep.index(c["config"])))}
    base = config_id(BASE)
    names[base] = "base"

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    for i, c in enumerate(summary):
        color = BLUE if c["config"] == config else (ORANGE if c["config"] == base else INK2)
        ax.errorbar(float(c["score_mean"]), i, xerr=float(c["score_std_between_seeds"]), color=color, marker="o",
                    capsize=3, elinewidth=1)
        tag = "  ← winner (rule D1)" if c["config"] == config else ""
        ax.text(float(c["score_mean"]) + float(c["score_std_between_seeds"]) + 800, i,
                f"{int(c['survived'])}/{int(c['games'])} survived{tag}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(range(len(summary)), [names[c["config"]] for c in summary])
    ax.set_ylim(len(summary) - 0.5, -0.5)
    ax.set_xlabel("validation score, 60-min games (mean ± std of the 5 training seeds)")
    ax.set_title("Finalists on 60-minute games", fontsize=9.5)
    ax.set_xlim(right=ax.get_xlim()[1] + 22000)

    ax = axes[1]
    final_rank = {c["config"]: i + 1 for i, c in enumerate(summary)}
    sweep_rank = {c: by_sweep.index(c) + 1 for c in by_sweep}
    for c in summary:
        cid = c["config"]
        color = BLUE if cid == config else (ORANGE if cid == base else NEUTRAL)
        ax.plot([0, 1], [sweep_rank[cid], final_rank[cid]], color=color, marker="o",
                linewidth=2.5 if color != NEUTRAL else 1.5, zorder=3 if color != NEUTRAL else 2)
        ax.text(-0.06, sweep_rank[cid], names[cid], ha="right", va="center", fontsize=7.5, color=INK2)
        ax.text(1.06, final_rank[cid], names[cid], ha="left", va="center", fontsize=7.5, color=INK2)
    ax.set_xticks([0, 1], ["sweep\n(10 min, 3 seeds)", "finalists\n(60 min, 5 seeds)"])
    ax.set_yticks([])
    ax.set_ylim(len(summary) + 0.5, 0.5)
    ax.set_xlim(-0.35, 1.35)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_title("Rank before and after (1 = best)", fontsize=9.5)
    save(fig, "finalists.png")
    with open(os.path.join(FIG_DIR, "finalists_legend.txt"), "w") as f:
        for cid, n in sorted(names.items(), key=lambda t: (t[1] == "base", int(t[1][1:]) if t[1] != "base" else 0)):
            f.write(f"{n}\t{cid}\n")


def main() -> None:
    print("Writing figures:")
    policy_map()
    test_comparison()
    learning_curves()
    sensitivity()
    best_vs_final()
    finalists()
    jitter()


if __name__ == "__main__":
    main()
