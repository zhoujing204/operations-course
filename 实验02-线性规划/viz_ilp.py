"""枚举可行整数点，与连续松弛的顶点比较。"""

import matplotlib.pyplot as plt
import numpy as np

from viz_lp import plot_region


def plot_integer_linear_programming(figsize=(8, 6), show_grid=True):
    # 由 x + y <= 4 且 x, y 非负，只需检查从 0 到 4 的整数坐标。
    x, y = np.indices((5, 5))
    feasible = (x + y <= 4) & (2 * x + y <= 5)
    points = np.column_stack((x[feasible], y[feasible]))
    return plot_region(points, integer=True, figsize=figsize, show_grid=show_grid)


if __name__ == "__main__":
    plot_integer_linear_programming()
    plt.show()
