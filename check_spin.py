"""Checks for the general nuclear-spin weights (rotcore.spin_weights etc.)."""
import numpy as np
from rotcore import (spin_weights, spin_mixture_heat_capacity as M, h2_rot_heat_capacity as H,
                     rot_heat_capacity as C, decompose, levels)

def ratio(I, stat, s_e=+1):
    we, wo = spin_weights(I, stat, s_e)(np.array([0, 1]))
    return float(we), float(wo)

# 1. weights for known molecules  (even, odd)
assert ratio(0.5, "fermion") == (1.0, 3.0)            # H2: odd:even = 3:1
assert ratio(1, "boson") == (2.0, 1.0)                # D2: even:odd = 2:1 (ortho-D2 = even J)
assert ratio(1.5, "fermion") == (3.0, 5.0)            # 35Cl2: odd:even = 5:3
assert ratio(2.5, "fermion") == (5.0, 7.0)            # 127I2: odd:even = 7:5
assert ratio(4, "boson") == (5.0, 4.0)                # I = 4: (I+1):I = 5:4 even:odd
w_odd_frac = spin_weights(0.3, "fermion")(np.array([0, 1]))   # non-half-integer I still works
assert np.allclose(w_odd_frac, [0.3, 1.3])
assert ratio(0, "boson", -1) == (0.0, 1.0)            # 16O2: odd J only
assert ratio(0, "boson", +1) == (1.0, 0.0)            # I = 0 boson, Sigma_g+: even J only (e.g. 12C2-like)
print("weights for H2, D2, 35Cl2, I2, 16O2: OK")

# 2. flipping either the electronic sign or the statistics swaps the parities
for I in (0.5, 1, 1.5, 2):
    stat = "fermion" if I % 1 else "boson"
    other = "boson" if stat == "fermion" else "fermion"
    a = ratio(I, stat)
    assert ratio(I, stat, -1) == a[::-1] and ratio(I, other) == a[::-1]
print("sign / statistics flip swaps even and odd: OK")

# 3. I = 1/2 fermion reproduces the existing H2 functions exactly
T = np.linspace(0.05, 8, 400)
assert np.allclose(M(T, 1.0, "frozen", 0.5), H(T, 1.0, "normal"), atol=1e-13)
assert np.allclose(M(T, 1.0, "equilibrium", 0.5), H(T, 1.0, "equilibrium"), atol=1e-13)
print("I = 1/2 matches h2_rot_heat_capacity (frozen 3:1 and equilibrium): OK")

# 4. 16O2: only odd J exist; equals the odd-J curve; levels start at J = 1
J, E, g = levels(8.0, 1.0, True, "all", None, spin_weights(0, "boson", -1))
assert J[0] == 1 and np.all(J % 2 == 1)
for mode in ("equilibrium", "frozen"):
    assert np.allclose(M(T, 1.0, mode, 0, "boson", -1), C(T, 1.0, parity="odd"), atol=1e-13)
d = decompose(T, 1.0, weights=spin_weights(0, "boson", -1))
assert list(d["J"]) == [1, 3, 5] and np.allclose(d["total"], C(T, 1.0, parity="odd"))
assert np.all(np.isfinite(M(np.array([1e-3, 1e-2]), 1.0, "equilibrium", 0, "boson", -1)))
print("16O2 -> odd J only, stable at low T, decomposition finite: OK")

# 5. large I -> no restriction -> 'all J'
assert np.allclose(M(T, 1.0, "equilibrium", np.inf), C(T, 1.0), atol=1e-13)   # HD
# (a *frozen* 1:1 mix is not 'all J': it is a 50/50 blend of the even-J and odd-J species)
assert np.allclose(M(T, 1.0, "frozen", np.inf),
                   0.5 * C(T, 1.0, parity="even") + 0.5 * C(T, 1.0, parity="odd"), atol=1e-13)
big = M(T, 1.0, "equilibrium", 1000.5, "fermion")
assert np.allclose(big, C(T, 1.0), atol=2e-3)
print("I = inf equals all-J (HD); I = 1000.5 is within 2e-3: OK")

# 6. equilibrium curve equals dU/dT of the weighted partition function (Cl2-like, I = 3/2)
th = 1.0
w = spin_weights(1.5, "fermion")
def U(T):
    j = np.arange(0, 400)
    e = th * j * (j + 1.0)
    ww = w(j) * (2 * j + 1) * np.exp(-e[None, :] / T[:, None])
    return (ww * e).sum(1) / ww.sum(1)
Tn = np.linspace(0.15, 6, 40); h = 1e-5
num = (U(Tn + h) - U(Tn - h)) / (2 * h)
assert np.allclose(M(Tn, th, "equilibrium", 1.5), num, rtol=1e-6, atol=1e-9)
print("equilibrium C/k == dU/dT for I = 3/2: OK")

# 7. decomposition sums to total for several spin cases
for args in ((0.5, "fermion", 1), (1, "boson", 1), (2.5, "fermion", 1), (0, "boson", -1)):
    w = spin_weights(*args)
    d = decompose(T, 1.0, weights=w)
    assert np.allclose(d["total"], M(T, 1.0, "equilibrium", *args), atol=1e-12)
print("decomposition == equilibrium total for H2, D2, I2, O2 cases: OK")

# 8. every case -> classical limit 1 (g on) at high T
for args in ((0.5, "fermion", 1), (1, "boson", 1), (0, "boson", -1), (np.inf, "fermion", 1)):
    for mode in ("equilibrium", "frozen"):
        assert abs(M(np.array([300.0]), 1.0, mode, *args)[0] - 1.0) < 1e-3
print("high-T limit 1: OK")

# 9. peak heights: how the ratio changes the equilibrium hump (theta = 1)
Tg = np.linspace(0.05, 6, 6000)
for lab, args in (("H2  I=1/2 ", (0.5, "fermion", 1)), ("D2  I=1   ", (1, "boson", 1)),
                  ("Cl2 I=3/2 ", (1.5, "fermion", 1)), ("I2  I=5/2 ", (2.5, "fermion", 1)),
                  ("O2  I=0   ", (0, "boson", -1)), ("HD  none   ", (np.inf, "fermion", 1))):
    c = M(Tg, 1.0, "equilibrium", *args)
    print(f"  {lab} equilibrium peak C/k = {c.max():.3f} at T/theta = {Tg[c.argmax()]:.2f}")
print("ALL SPIN CHECKS PASSED")
