"""实验三第二部分提供的激活函数。前向函数同时返回激活值和输入缓存。"""

import numpy as np


def sigmoid(Z):
    """计算任意形状数组的 Sigmoid 激活值，保存 Z 供反向传播使用。"""
    return np.exp(-np.logaddexp(0, -Z)), Z


def relu(Z):
    """将非正输入置零，保留与 Z 相同的形状。"""
    return np.maximum(0, Z), Z


def sigmoid_backward(dA, cache):
    """将激活值的梯度转换成线性输出的梯度。"""
    A, _ = sigmoid(cache)
    return dA * A * (1 - A)


def relu_backward(dA, cache):
    """仅让正输入处的梯度通过，约定零点处取零。"""
    return np.where(cache > 0, dA, 0)
