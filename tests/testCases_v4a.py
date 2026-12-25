"""实验三的原版测试接口。局部生成器复现各题数据，避免改变学生代码的随机状态。"""

import numpy as np

__all__ = [
    "linear_forward_test_case", "linear_activation_forward_test_case",
    "L_model_forward_test_case", "L_model_forward_test_case_2hidden",
    "compute_cost_test_case", "linear_backward_test_case",
    "linear_activation_backward_test_case", "L_model_backward_test_case",
    "update_parameters_test_case", "print_grads",
]


def _parameters(rng, widths, prefix=""):
    values = {}
    for l, (n_in, n_out) in enumerate(zip(widths, widths[1:]), 1):
        values[f"{prefix}W{l}"] = rng.randn(n_out, n_in)
        values[f"{prefix}b{l}"] = rng.randn(n_out, 1)
    return values


def _linear_inputs(seed):
    rng = np.random.RandomState(seed)
    return rng.randn(3, 2), rng.randn(1, 3), rng.randn(1, 1)


def linear_forward_test_case():
    return _linear_inputs(1)


def linear_activation_forward_test_case():
    return _linear_inputs(2)


def L_model_forward_test_case():
    """单隐藏层前向传播示例，4 个特征、2 个样本，网络宽度为 4、3、1。"""
    rng = np.random.RandomState(1)
    return rng.randn(4, 2), _parameters(rng, [4, 3, 1])


def L_model_forward_test_case_2hidden():
    rng = np.random.RandomState(6)
    return rng.randn(5, 4), _parameters(rng, [5, 4, 3, 1])


def compute_cost_test_case():
    return np.array([[1, 1, 0]]), np.array([[0.8, 0.9, 0.4]])


def linear_backward_test_case():
    rng = np.random.RandomState(1)
    return rng.randn(3, 4), (rng.randn(5, 4), rng.randn(3, 5), rng.randn(3, 1))


def _cache(rng, n_in, n_out):
    linear = rng.randn(n_in, 2), rng.randn(n_out, n_in), rng.randn(n_out, 1)
    return linear, rng.randn(n_out, 2)


def linear_activation_backward_test_case():
    rng = np.random.RandomState(2)
    return rng.randn(1, 2), _cache(rng, 3, 1)


def L_model_backward_test_case():
    # 与原题一致，这组独立生成的数值只用于核对梯度运算，不表示真实预测。
    rng = np.random.RandomState(3)
    return rng.randn(1, 2), np.array([[1, 0]]), [_cache(rng, 4, 3), _cache(rng, 3, 1)]


def update_parameters_test_case():
    return (_parameters(np.random.RandomState(2), [4, 3, 1]),
            _parameters(np.random.RandomState(3), [4, 3, 1], "d"))


def print_grads(grads):
    """按原题顺序展示第一层权重、偏置和激活值的梯度。"""
    for key in ("dW1", "db1", "dA1"):
        print(key, "=", grads[key])
