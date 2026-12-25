"""同一组线性约束下，比较连续解与整数解。"""

import matplotlib.pyplot as plt
import numpy as np


# 两条约束直线与坐标轴围成的多边形，按边界顺序给出顶点。
VERTICES = np.array([[0, 0], [0, 4], [1, 3], [2.5, 0]])
OBJECTIVE = np.array([3, 1])


def plot_region(points, *, integer, figsize, show_grid):
    """用相同的坐标范围、底图和目标系数对比两类候选点。"""
    values = points @ OBJECTIVE
    best = values.argmax()
    optimum, z = points[best], values[best]
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.set(xlim=(-0.24, 4.45), ylim=(-0.26, 5.2), xlabel="x", ylabel="y",
           xticks=np.arange(5), yticks=np.arange(6), aspect="equal")
    ax.set_axisbelow(True)
    if show_grid:
        ax.grid(color="#dde3ea", linewidth=0.7, linestyle=":")
    ax.axhline(0, color="#475569", lw=1)
    ax.axvline(0, color="#475569", lw=1)
    ax.fill(*VERTICES.T, color="#d7edf2", label="LP feasible region")
    ax.plot([0, 4], [4, 0], color="#12678c", lw=2, label=r"$x+y \leq 4$")
    ax.plot([0, 2.5], [5, 0], color="#128269", lw=2, label=r"$2x+y \leq 5$")

    # 对每个给定的 z，等值线满足 y = z - 3x。
    for level in np.arange(2, 7, 2):
        ax.plot([max(0, (level - 5) / 3), level / 3], [min(5, level), 0],
                "--", color="#8293a4", lw=1, label="Other contours" if level == 2 else None)
    ax.plot([(z - 5) / 3, z / 3], [5, 0], color="#a33b16", lw=1.9,
            label=f"Optimal contour  z = {z:g}")
    if integer:
        ax.scatter(*VERTICES.T, marker="D", s=105, facecolors="white",
                   edgecolors="#12678c", linewidths=1.4, zorder=3, label="LP vertices")
    ax.scatter(*points.T, s=40, color="#163755", zorder=4,
               label="Integer points" if integer else "LP vertices")
    ax.scatter(*optimum, marker="*", s=260, edgecolors="#842f0c", color="#ffb644",
               zorder=5, label="Optimal point")
    for i, (x, y) in enumerate(points):
        label = f"({x:g}, {y:g})"
        if not integer or i == best:
            label += f"\nz = {values[i]:g}"
        ax.annotate(label, (x, y), xytext=(11 if i == best else 6, 6),
                    textcoords="offset points", fontsize=10, zorder=6,
                    color="#8c300b" if i == best else "#163755",
                    fontweight="bold" if i == best else "normal",
                    bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.2))

    title = "Integer program" if integer else "Linear program"
    ax.set_title(title + r"   $\max\ z=3x+y$", loc="left", fontsize=14, pad=12)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, labelspacing=1)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax, points, optimum, z


def plot_linear_programming_with_objective(figsize=(8, 6), show_grid=True):
    return plot_region(VERTICES.copy(), integer=False, figsize=figsize, show_grid=show_grid)


if __name__ == "__main__":
    plot_linear_programming_with_objective()
    plt.show()
