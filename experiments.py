"""Run the full sweep, then write results/*.csv and results/*.png."""
from itertools import product
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mrta.sim import METHODS, run

SIZES, LOSSES, FAILS, SEEDS = (5, 10, 20), (0.0, 0.1, 0.3, 0.5, 0.9), (0.0, 0.1, 0.25), range(30)


def one(cfg):
    method, n, loss, fail, seed = cfg
    return dict(method=method, robots=n, loss=loss, fail=fail, seed=seed,
                **run(method, n, loss, fail, seed))


def plot(df, x, fixed, xlabel, name):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, n in zip(axes, SIZES):
        sub = df[(df.robots == n) & (df[fixed[0]] == fixed[1])]
        for m in METHODS:
            g = sub[sub.method == m].groupby(x).makespan
            ax.errorbar(g.mean().index * 100, g.mean(), yerr=1.96 * g.sem(),
                        marker="o", capsize=3, label=m)
        ax.set(title=f"{n} robots", xlabel=xlabel, ylabel="ticks to finish all tasks")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(f"results/{name}.png", dpi=150)


if __name__ == "__main__":
    cfgs = list(product(METHODS, SIZES, LOSSES, FAILS, SEEDS))
    with Pool() as pool:
        df = pd.DataFrame(pool.map(one, cfgs, chunksize=10))
    df.to_csv("results/raw.csv", index=False)
    cols = ["completed", "makespan", "distance", "messages", "wasted_visits", "recovery"]
    df.groupby(["method", "robots", "loss", "fail"])[cols].mean().round(2).to_csv("results/summary.csv")
    plot(df, "loss", ("fail", 0.0), "message loss (%)", "message_loss")
    plot(df, "fail", ("loss", 0.0), "robots that fail (%)", "robot_failure")
    print(len(df), "runs")
    print("min completed:", df.completed.min())
    t = df[df.robots == 10].groupby(["method", "loss", "fail"])[["makespan", "distance", "wasted_visits"]].mean()
    print(t.round(1).to_string())
    print(df.groupby(["method", "robots"])[["makespan", "distance"]].mean().round(1))
