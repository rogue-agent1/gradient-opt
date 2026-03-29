#!/usr/bin/env python3
"""gradient_opt - Gradient descent variants: vanilla, momentum, Adam."""
import sys, math

def gradient_descent(f, grad, x0, lr=0.01, steps=1000):
    x = list(x0)
    for _ in range(steps):
        g = grad(x)
        x = [xi - lr * gi for xi, gi in zip(x, g)]
    return x, f(x)

def momentum_gd(f, grad, x0, lr=0.01, beta=0.9, steps=1000):
    x = list(x0)
    v = [0] * len(x)
    for _ in range(steps):
        g = grad(x)
        v = [beta * vi + gi for vi, gi in zip(v, g)]
        x = [xi - lr * vi for xi, vi in zip(x, v)]
    return x, f(x)

def adam(f, grad, x0, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, steps=1000):
    x = list(x0)
    m = [0] * len(x)
    v = [0] * len(x)
    for t in range(1, steps + 1):
        g = grad(x)
        m = [beta1 * mi + (1 - beta1) * gi for mi, gi in zip(m, g)]
        v = [beta2 * vi + (1 - beta2) * gi**2 for vi, gi in zip(v, g)]
        mh = [mi / (1 - beta1**t) for mi in m]
        vh = [vi / (1 - beta2**t) for vi in v]
        x = [xi - lr * mhi / (math.sqrt(vhi) + eps) for xi, mhi, vhi in zip(x, mh, vh)]
    return x, f(x)

def test():
    # Minimize (x-3)^2 + (y-4)^2
    f = lambda x: (x[0]-3)**2 + (x[1]-4)**2
    grad = lambda x: [2*(x[0]-3), 2*(x[1]-4)]
    x1, v1 = gradient_descent(f, grad, [0, 0], lr=0.1, steps=100)
    assert abs(x1[0] - 3) < 0.01 and abs(x1[1] - 4) < 0.01
    x2, v2 = momentum_gd(f, grad, [0, 0], lr=0.05, steps=200)
    assert abs(x2[0] - 3) < 0.1
    x3, v3 = adam(f, grad, [0, 0], lr=0.1, steps=200)
    assert abs(x3[0] - 3) < 0.1 and abs(x3[1] - 4) < 0.1
    print("gradient_opt: all tests passed")

if __name__ == "__main__":
    test() if "--test" in sys.argv else print("Usage: gradient_opt.py --test")
