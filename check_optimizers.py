import numpy as np
from layers import Param
from optimizers import SGD, Adam, step_decay

for Opt, lr in [(SGD, 0.05), (Adam, 0.1)]:
    w = Param(np.array([0.0, 10.0]))
    opt = Opt([w], lr=lr)
    for step in range(200):
        opt.zero_grad()
        w.grad += 2 * (w.value - 3)
        opt.step()
    print(Opt.__name__, "w =", np.round(w.value, 4))

print("lr by epoch:", [step_decay(0.01, e) for e in [0, 4, 5, 10, 15]])