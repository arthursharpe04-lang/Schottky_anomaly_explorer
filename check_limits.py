"""Sanity checks for rotcore.rot_heat_capacity (units: T in units of theta_rot)."""
import numpy as np
from rotcore import rot_heat_capacity as C

th = 1.0  # work in reduced units, T/theta_rot

# 1. High T: C/k -> 1 + (1/45)(theta/T)^2 + ...
T = np.array([20.0, 50.0, 100.0])
print("high T  (numeric, 1+1/45 x^2):")
for t, c in zip(T, C(T, th)):
    print(f"  T={t:6.1f}  {c:.8f}  {1 + (1/45)/t**2:.8f}")
assert np.allclose(C(T, th), 1 + (1/45)/T**2, atol=1e-6)

# 2. Low T: C/k -> 12 x^2 exp(-2x), x = theta/T  (first excited level J=1, g=3)
T = np.array([0.05, 0.08, 0.1])
x = th / T
print("low T   (numeric, 12x^2e^-2x):")
for t, c, a in zip(T, C(T, th), 12 * x**2 * np.exp(-2 * x)):
    print(f"  T={t:6.2f}  {c:.6e}  {a:.6e}")
assert np.allclose(C(T, th), 12 * x**2 * np.exp(-2 * x), rtol=0.05)

# 3. Variance formula vs. numerical derivative of U = k T^2 dlnQ/dT
def U(T, th, deg):
    J = np.arange(0, 400)
    E = th * J * (J + 1.0)
    g = (2 * J + 1.0) if deg else np.ones_like(E)
    w = g * np.exp(-E[None, :] / T[:, None])
    return (w * E).sum(1) / w.sum(1)

for deg in (True, False):
    T = np.linspace(0.15, 6, 40)
    h = 1e-5
    num = (U(T + h, th, deg) - U(T - h, th, deg)) / (2 * h)
    assert np.allclose(C(T, th, degeneracy=deg), num, rtol=1e-6, atol=1e-9)
print("variance formula == dU/dT (both degeneracy settings): OK")

# 4. Convergence in J_max, and no NaN/overflow at very low T
T = np.logspace(-2, 2, 200)
a, b = C(T, th), C(T, th, j_max=500)
assert np.allclose(a, b, atol=1e-10) and np.all(np.isfinite(a))
assert C(np.array([1e-3]), th)[0] >= 0
print("J_max convergence and low-T stability: OK")

# 5. Degeneracy off -> classical limit 1/2; peak positions and heights
T = np.linspace(0.05, 5, 20000)
for deg in (True, False):
    c = C(T, th, degeneracy=deg)
    i = c.argmax()
    print(f"degeneracy={deg!s:5}: max C/k = {c[i]:.4f} at T/theta = {T[i]:.3f}; "
          f"C/k at T=100 theta = {C(np.array([100.0]), th, degeneracy=deg)[0]:.4f}")

# 6. Two-level limit: only J=0,1 allowed, g off -> Schottky C/k = (d/T)^2 e^(d/T)/(1+e^(d/T))^2
d = 2 * th
T = np.linspace(0.1, 5, 50)
s = (d / T) ** 2 * np.exp(d / T) / (1 + np.exp(d / T)) ** 2
assert np.allclose(C(T, th, degeneracy=False, parity=[0, 1]), s, atol=1e-10)
print("two-level Schottky curve reproduced exactly: OK")
print("ALL CHECKS PASSED")
