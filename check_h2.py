"""Checks for the H2 ortho/para cases (T in units of theta_rot unless noted)."""
import numpy as np
from rotcore import h2_rot_heat_capacity as H, rot_heat_capacity as C, spin_weight

th = 1.0
T = np.linspace(0.1, 6, 300)
para, ortho = H(T, th, "para"), H(T, th, "ortho")
normal, eq = H(T, th, "normal"), H(T, th, "equilibrium")

# 1. frozen mix is the weighted sum
assert np.allclose(normal, 0.25 * para + 0.75 * ortho)

# 2. every case -> classical 1 at high T
for m in ("para", "ortho", "normal", "equilibrium"):
    assert abs(H(np.array([200.0]), th, m)[0] - 1.0) < 1e-3, m

# 3. low T: para & equilibrium -> 0 (all para, J=0); ortho -> 0 (J=1 only, no excitations visible)
for m in ("para", "ortho", "normal", "equilibrium"):
    assert H(np.array([0.05]), th, m)[0] < 1e-6, m

# 4. equilibrium C/k = dU/dT of the full weighted partition function
def U(T):
    J = np.arange(0, 400)
    E = th * J * (J + 1.0)
    w = spin_weight(J) * (2 * J + 1) * np.exp(-E[None, :] / T[:, None])
    return (w * E).sum(1) / w.sum(1)
h = 1e-5
num = (U(T + h) - U(T - h)) / (2 * h)
assert np.allclose(eq, num, rtol=1e-6, atol=1e-9)

# 5. equilibrium exceeds the frozen mixture near its peak (conversion heat)
i = eq.argmax()
assert eq[i] > normal.max()
print(f"equilibrium peak C/k = {eq[i]:.3f} at T/theta = {T[i]:.2f}")
print(f"normal (frozen) peak C/k = {normal.max():.3f} at T/theta = {T[normal.argmax()]:.2f}")
print(f"para peak C/k = {para.max():.3f}, ortho peak C/k = {ortho.max():.3f}")

# 6. para fraction at equilibrium -> 1/4 at high T, ~1 at low T
def para_frac(T):
    J = np.arange(0, 400)
    w = spin_weight(J) * (2 * J + 1) * np.exp(-th * J * (J + 1.0) / T)
    return w[J % 2 == 0].sum() / w.sum()
print(f"para fraction: T=0.1th {para_frac(0.1):.4f}, T=100th {para_frac(100):.4f}")
assert para_frac(0.1) > 0.999 and abs(para_frac(100) - 0.25) < 1e-3

# 7. real hydrogen (theta_rot ~ 85.4 K): peak location in kelvin
Tk = np.linspace(10, 500, 5000)
e = H(Tk, 85.4, "equilibrium")
print(f"H2 equilibrium peak at {Tk[e.argmax()]:.0f} K, C/k = {e.max():.3f}")
print("ALL H2 CHECKS PASSED")
