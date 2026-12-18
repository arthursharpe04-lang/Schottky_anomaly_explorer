"""Core calculation of rotational heat capacity from the partition function.

Energy levels (in units of k_B):  E_J / k = theta_rot * J (J + 1)
Degeneracy:                       g_J = (2J + 1)  (or 1 if switched off)

Heat capacity is computed as the energy variance,
    C / k = (<E^2> - <E>^2) / (k T)^2,
so no numerical differentiation is needed.  Energies are shifted by the
lowest accessible level before exponentiating, which avoids underflow
at low T.  The J sum is explicit (no integral approximation).
"""
import numpy as np


def j_max_for(T_max, theta_rot, cutoff=60.0):
    """Smallest J_max such that exp(-theta J(J+1)/T) < exp(-cutoff) at T_max."""
    return int(np.ceil(0.5 * (-1 + np.sqrt(1 + 4 * cutoff * T_max / theta_rot)))) + 1


def levels(T_max, theta_rot, degeneracy=True, parity="all", j_max=None, weights=None):
    """Accessible rotational levels: returns (J, E/k, g), sorted by increasing J (and E)."""
    if j_max is None:
        # at least J = 0..5, so three levels of either parity are kept even when T_max is
        # so low that the upper ones are empty (the two-level split needs them)
        j_max = max(j_max_for(T_max, theta_rot), 5)
    J = np.arange(0, j_max + 1)
    if isinstance(parity, str):
        mask = {"all": np.ones_like(J, bool), "even": J % 2 == 0,
                "odd": J % 2 == 1}[parity]
    else:
        mask = np.isin(J, np.asarray(list(parity)))
    J = J[mask]
    E = theta_rot * J * (J + 1.0)                      # in kelvin (E/k)
    g = (2 * J + 1.0) if degeneracy else np.ones_like(E)
    if weights is not None:
        g = g * (weights(J) if callable(weights) else np.asarray(weights)[mask])
    keep = g > 0                                       # levels with zero weight do not exist
    if not keep.any():
        raise ValueError("no accessible levels (all weights are zero)")
    return J[keep], E[keep], g[keep]


def rot_heat_capacity(T, theta_rot, degeneracy=True, parity="all", j_max=None,
                      weights=None):
    """Rotational C/k over temperatures T (same units as theta_rot).

    parity  : 'all', 'even' (para-H2), 'odd' (ortho-H2), or an iterable of J.
    weights : optional extra per-J weights (e.g. nuclear spin: 1 for even J,
              3 for odd J). Callable f(J_array) or array matching the J grid.
    """
    T = np.atleast_1d(np.asarray(T, dtype=float))
    _, E, g = levels(T.max(), theta_rot, degeneracy, parity, j_max, weights)

    dE = E - E.min()                                   # shift for stability
    x = dE[None, :] / T[:, None]                       # shape (nT, nJ)
    w = g[None, :] * np.exp(-x)
    q = w.sum(axis=1)
    e1 = (w * dE).sum(axis=1) / q                      # <E - E0>
    e2 = (w * dE**2).sum(axis=1) / q
    return (e2 - e1**2) / T**2


def spin_weight(J):
    """Nuclear-spin weight for homonuclear spin-1/2 nuclei (H2): para (even J) 1, ortho (odd J) 3."""
    return np.where(np.asarray(J) % 2 == 0, 1.0, 3.0)


def h2_rot_heat_capacity(T, theta_rot, mode, degeneracy=True, j_max=None):
    """Rotational C/k of H2 for the four standard cases.

    'para'        : even J only
    'ortho'       : odd J only
    'normal'      : frozen 1:3 para:ortho mixture (no conversion),
                    C = 1/4 C_para + 3/4 C_ortho
    'equilibrium' : ortho/para in equilibrium at every T, i.e. one partition
                    function over all J with spin weights 1 (even) and 3 (odd).
                    Includes the heat absorbed by ortho<->para conversion.
    """
    kw = dict(degeneracy=degeneracy, j_max=j_max)
    if mode == "para":
        return rot_heat_capacity(T, theta_rot, parity="even", **kw)
    if mode == "ortho":
        return rot_heat_capacity(T, theta_rot, parity="odd", **kw)
    if mode == "normal":
        return (0.25 * rot_heat_capacity(T, theta_rot, parity="even", **kw)
                + 0.75 * rot_heat_capacity(T, theta_rot, parity="odd", **kw))
    if mode == "equilibrium":
        return rot_heat_capacity(T, theta_rot, parity="all", weights=spin_weight, **kw)
    raise ValueError(mode)


def decompose(T, theta_rot, degeneracy=True, parity="all", j_max=None, weights=None):
    """Exact three-part split of C/k (law of total variance).

    Group A = the two lowest accessible levels, group B = all higher levels.
        C/k = P_A * Var_A/T^2        two-level (Schottky) part
            + P_B * Var_B/T^2        ladder part
            + P_A P_B (U_B - U_A)^2 / T^2   pseudo-ladder term (group-mean energies)
    P_A, P_B are the populations of the groups; Var_X, U_X are the energy
    variance and mean within group X.  Not applicable to the frozen 1:3 H2
    mixture, which is a sum of two separate ensembles (use the other cases).

    Returns a dict: total, two_level, ladder, cross, P_A, P_B, schottky_A
    (the bare two-level curve Var_A/T^2, before weighting by P_A), and the
    level info J, E (first three levels: J values, energies in K), g (first three degeneracies),
    gap_ratio = (E3-E2)/(E2-E1) (nan if fewer than three levels).
    """
    T = np.atleast_1d(np.asarray(T, dtype=float))
    J, E, g = levels(T.max(), theta_rot, degeneracy, parity, j_max, weights)
    if len(E) < 2:
        raise ValueError("need at least two accessible levels")
    dE = E - E[0]
    w = g[None, :] * np.exp(-dE[None, :] / T[:, None])      # (nT, nJ)

    def stats(sl):
        ws, e = w[:, sl], dE[sl]
        Q = ws.sum(axis=1)
        if e.size == 0:
            z = np.zeros_like(T)
            return z, z, z
        safe = np.where(Q > 0, Q, 1.0)
        U = (ws * e).sum(axis=1) / safe
        V = (ws * e**2).sum(axis=1) / safe - U**2
        return Q, U, np.where(Q > 0, V, 0.0)

    QA, UA, VA = stats(slice(0, 2))
    QB, UB, VB = stats(slice(2, None))
    Q = QA + QB
    PA, PB = QA / Q, QB / Q
    out = dict(
        two_level=PA * VA / T**2,
        ladder=PB * VB / T**2,
        cross=PA * PB * (UB - UA) ** 2 / T**2,
        P_A=PA, P_B=PB, schottky_A=VA / T**2,
        J=J[:3], E=E[:3], g=g[:3],
        gap_ratio=(E[2] - E[1]) / (E[1] - E[0]) if len(E) >= 3 else float("nan"),
    )
    out["total"] = out["two_level"] + out["ladder"] + out["cross"]
    return out


# ---------------------------------------------------------------------------
# General nuclear-spin weights for a homonuclear diatomic (Sigma electronic state)
# ---------------------------------------------------------------------------
def spin_weights(I, statistics="fermion", s_e=+1):
    """Return a function w(J) giving the nuclear-spin weight of rotational level J.

    Exchanging the two identical nuclei must multiply the total wavefunction by
    S = +1 (bosons, integer I) or -1 (fermions, half-integer I).  The sign is the
    product of  rotation (-1)^J  x  electronic s_e  x  nuclear spin, so
        spin symmetric   needed when  S * s_e * (-1)^J = +1   (weight  I + 1)
        spin antisymmetric needed otherwise                     (weight  I)
    (the common factor 2I+1 is dropped).  Vibration and translation are even.

    I = np.inf means 'no exchange symmetry' (e.g. HD): all J weighted equally.
    s_e = +1 for Sigma_g^+ / Sigma_u^- states (H2, N2, Cl2, I2), -1 for
    Sigma_g^- / Sigma_u^+ (O2).
    """
    if statistics not in ("fermion", "boson"):
        raise ValueError("statistics must be 'fermion' or 'boson'")
    if s_e not in (+1, -1):
        raise ValueError("s_e must be +1 or -1")
    S = +1 if statistics == "boson" else -1

    # Only the ratio matters, so use the smallest integers when 2I is an integer:
    # (sym, antisym) = (2I+2, 2I) / gcd  ->  H2 (3, 1), D2 (2, 1), 35Cl2 (5, 3).
    if np.isinf(I):
        w_sym = w_anti = 1.0
    elif float(2 * I).is_integer():
        a, b = int(2 * I + 2), int(2 * I)
        g = np.gcd(a, b)
        w_sym, w_anti = a / g, b / g
    else:
        w_sym, w_anti = I + 1.0, float(I)

    def w(J):
        J = np.asarray(J)
        if np.isinf(I):
            return np.ones(J.shape, dtype=float)
        sym = (S * s_e * (-1.0) ** J) > 0
        return np.where(sym, w_sym, w_anti)

    return w


def spin_mixture_heat_capacity(T, theta_rot, mode, I, statistics="fermion", s_e=+1,
                               degeneracy=True, j_max=None):
    """Rotational C/k of a homonuclear diatomic with general nuclear-spin weights.

    mode = 'equilibrium' : even/odd J interconvert; one partition function over all
                           allowed J weighted by spin_weights (includes the heat
                           absorbed by the conversion).
    mode = 'frozen'      : no conversion; a fixed mixture of the even-J and odd-J
                           species, with composition equal to the ratio of their
                           spin weights (the high-temperature equilibrium
                           composition), C = f_even C_even + f_odd C_odd.
    """
    w = spin_weights(I, statistics, s_e)
    kw = dict(degeneracy=degeneracy, j_max=j_max)
    if mode == "equilibrium":
        return rot_heat_capacity(T, theta_rot, parity="all", weights=w, **kw)
    if mode == "frozen":
        we, wo = (float(x) for x in w(np.array([0, 1])))
        fe, fo = we / (we + wo), wo / (we + wo)
        T = np.atleast_1d(np.asarray(T, dtype=float))
        c = np.zeros_like(T)
        if fe > 0:
            c += fe * rot_heat_capacity(T, theta_rot, parity="even", **kw)
        if fo > 0:
            c += fo * rot_heat_capacity(T, theta_rot, parity="odd", **kw)
        return c
    raise ValueError(mode)
