"""Interactive rotational heat capacity explorer.

Easiest: open Schottky_explorer.ipynb and run its cells in order.
Or from a terminal:   py rot_app.py

The "decomposition" view splits C/k exactly into
  two-level part (two lowest accessible levels, weighted by their population),
  ladder part    (all higher levels, weighted by their population),
  pseudo-ladder  (variance of the two groups' mean energies: the in-between part),
either stacked on one set of axes (adding up to the total curve) or, with
"split into 3 panels", one panel per component.

The two "mix" options in the level selector take their even/odd-J weights from the
nuclear spin I, the nuclear statistics (fermion/boson) and the electronic sign under
nuclear exchange (see rotcore.spin_weights).
"""
from fractions import Fraction
from math import gcd

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.widgets import Slider, CheckButtons, RadioButtons, Button
from rotcore import (rot_heat_capacity, decompose, spin_weights,
                     spin_mixture_heat_capacity)

# label -> (kind, value).  'parity' = plain J subset; 'spin' = mix set by the spin controls
CHOICES = {
    "all J (e.g. HD)": ("parity", "all"),
    "even J (e.g. p-H$_2$)": ("parity", "even"),
    "odd J (e.g. o-H$_2$)": ("parity", "odd"),
    "frozen odd:even mix (set by I)": ("spin", "frozen"),
    "odd-even eqm (set by I)": ("spin", "equilibrium"),
}

# Nuclear spin I of each nucleus: slider positions 0..10 are I = 0, 1/2, ..., 9/2, then
# 'none' (np.inf) = no exchange symmetry (heteronuclear, e.g. HD): all J weighted equally.
I_VALUES = [0.0] + [0.5 * k for k in range(1, 10)] + [np.inf]
STATS = ["fermion", "boson"]
SIGNS = [+1, -1]
DEFAULT_SPIN = (1, 0, 0)            # slider index (I = 1/2), fermion, sign +  (H2-like)

# Typical rotational temperatures theta_rot = h c B / k  (hc/k = 1.4388 K cm), from the
# equilibrium rotational constants B_e (cm^-1): H2 60.85, HD 45.66, 14N2 1.998,
# 16O2 1.446, 35Cl2 0.2441.  (Tables differ slightly, e.g. H2 = 85.4-87.6 K.)
# Each entry: (label, theta_rot K, I, statistics, electronic sign under nuclear exchange).
MOLECULES = [("H$_2$", 87.6, 0.5, "fermion", +1),
             ("HD", 65.7, np.inf, "fermion", +1),
             ("$^{14}$N$_2$", 2.88, 1.0, "boson", +1),
             ("$^{16}$O$_2$", 2.08, 0.0, "boson", -1),
             ("$^{35}$Cl$_2$", 0.351, 1.5, "fermion", +1)]


def make_scale(vmin, vknee, vmax):
    """Slider scale: logarithmic from vmin to vknee, then linear up to vmax.

    The slider position u is log10(value) up to the knee; beyond it the value
    continues as the straight-line (tangent) extension, so the slider speed is
    continuous at the join.  Returns (to_value, to_position, u_min, u_max).
    """
    u0 = np.log10(vknee)

    def to_value(u):
        return 10 ** u if u <= u0 else vknee * (1 + (u - u0) * np.log(10))

    def to_position(v):
        return np.log10(v) if v <= vknee else u0 + (v / vknee - 1) / np.log(10)

    return to_value, to_position, to_position(vmin), to_position(vmax)


THETA_SCALE = make_scale(0.05, 100.0, 200.0)   # theta_rot (K): log to 100, linear to 200
TMAX_SCALE = make_scale(0.1, 500.0, 2000.0)    # T max (K):     log to 500, linear to 2000

FROZEN_NOTE = ("A frozen odd:even mixture is already a sum of\n"
               "two separate ensembles (odd J + even J), so it\n"
               "doesn't fit a single two-level / ladder split.")
COLORS = {"two_level": "#E69F00", "cross": "#009E73", "ladder": "#0072B2"}
LABELS = {"two_level": "two level system",
          "cross": "pseudo-ladder",
          "ladder": "ladder"}
PANEL_TITLES = {"two_level": "two-level part", "cross": "pseudo-ladder",
                "ladder": "ladder part"}


def fmt_I(I):
    """Nuclear spin as text: 0, 1/2, 1, 3/2, ... or 'none'."""
    if np.isinf(I):
        return "none"
    return str(Fraction(int(round(2 * I)), 2))


def ratio_text(we, wo):
    """'odd:even' weight ratio as smallest integers, e.g. 3:1."""
    a, b = int(round(2 * wo)), int(round(2 * we))
    g = gcd(a, b) or 1
    return f"{a // g}:{b // g}"


def compute(T, th, deg, choice, spin):
    """Total C/k only.  spin = (I, statistics, electronic sign)."""
    kind, val = CHOICES[choice]
    if kind == "parity":
        return rot_heat_capacity(T, th, degeneracy=deg, parity=val)
    return spin_mixture_heat_capacity(T, th, val, *spin, degeneracy=deg)


def compute_decomp(T, th, deg, choice, spin):
    """Decomposition dict, or None for a frozen mix of two species."""
    kind, val = CHOICES[choice]
    if kind == "parity":
        return decompose(T, th, degeneracy=deg, parity=val)
    w = spin_weights(*spin)
    if val == "equilibrium":
        return decompose(T, th, degeneracy=deg, weights=w)
    we, wo = (float(x) for x in w(np.array([0, 1])))
    if we == 0 or wo == 0:                    # frozen, but only one parity exists
        return decompose(T, th, degeneracy=deg, parity="odd" if we == 0 else "even")
    return None


def build_app(theta0=85.4, tmax0=500.0):
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0.32, 0.47, 0.64, 0.46])          # stacked / plain view
    axp = fig.add_axes([0.32, 0.30, 0.64, 0.12], sharex=ax)
    ax.set_ylabel(r"$C_{rot}/k$")
    ax.set_title("Rotational heat capacity (explicit sum over J)")
    ax.grid(alpha=0.3)
    plt.setp(ax.get_xticklabels(), visible=False)
    axp.set_xlabel("T (K)")
    axp.set_ylabel("P(2 level)")
    axp.set_ylim(0, 1.05)
    axp.grid(alpha=0.3)

    # split view: three small panels occupying the same region as `ax`
    keys = ["two_level", "cross", "ladder"]
    panels = {}
    for k, y0 in zip(keys, (0.79, 0.63, 0.47)):
        a = fig.add_axes([0.32, y0, 0.64, 0.14], sharex=ax)
        a.grid(alpha=0.3)
        a.set_ylabel(PANEL_TITLES[k], fontsize=8)
        plt.setp(a.get_xticklabels(), visible=False)
        (ref,) = a.plot([], [], lw=1.5, color="0.7")             # total, for scale
        (main,) = a.plot([], [], lw=2, color=COLORS[k])
        panels[k] = (a, ref, main)
        a.set_visible(False)
    (bare,) = panels["two_level"][0].plot([], [], lw=1.5, ls="--", color=COLORS["two_level"])
    panels["two_level"][0].set_title("Rotational heat capacity: components (same scale)")
    peak_txt2 = panels["two_level"][0].text(0.98, 0.92, "", transform=panels["two_level"][0].transAxes,
                                            ha="right", va="top", fontsize=9)

    (tot,) = ax.plot([], [], lw=2, color="black")
    (pa_line,) = axp.plot([], [], lw=2, color=COLORS["two_level"])
    peak_txt = ax.text(0.98, 0.95, "", transform=ax.transAxes, ha="right", va="top")
    note_txt = ax.text(0.98, 0.70, "", transform=ax.transAxes, ha="right", va="top",
                       fontsize=9, bbox=dict(boxstyle="round", fc="#fff8dc", ec="gray"))
    info_txt = fig.text(0.03, 0.965, "", va="top", fontsize=8.5, family="monospace")
    # the three filled layers of the stacked view, made once and reshaped in update()
    stack = ax.stackplot([0, 1], *np.zeros((3, 2)), colors=[COLORS[k] for k in keys], alpha=0.65)
    for layer in stack:
        layer.set_visible(False)
    legend_shown = [None]            # which set of entries the legend currently holds

    # ---- controls ---------------------------------------------------------------
    # theta / T max sliders use a log-then-linear scale (see make_scale);
    # their value text is rewritten in update()
    th_val, th_pos, th_lo, th_hi = THETA_SCALE
    tm_val, tm_pos, tm_lo, tm_hi = TMAX_SCALE
    s_theta = Slider(fig.add_axes([0.32, 0.19, 0.60, 0.03]), r"$\theta_{rot}$ (K)",
                     th_lo, th_hi, valinit=th_pos(np.clip(theta0, 0.05, 200.0)))
    s_tmax = Slider(fig.add_axes([0.32, 0.14, 0.60, 0.03]), "T max (K)",
                    tm_lo, tm_hi, valinit=tm_pos(np.clip(tmax0, 0.1, 2000.0)))
    fig.text(0.32, 0.225, "log scale up to 100 K, then linear to 200 K",
             fontsize=7, color="0.45")
    fig.text(0.32, 0.175, "log scale up to 500 K, then linear to 2000 K",
             fontsize=7, color="0.45")

    # nuclear spin slider and wavefunction-symmetry radios
    s_spin = Slider(fig.add_axes([0.32, 0.09, 0.36, 0.03]), "nuclear spin I",
                    0, len(I_VALUES) - 1, valinit=DEFAULT_SPIN[0], valstep=1)
    fig.text(0.32, 0.125, "sets the odd:even weights of the two mix options (frozen / equilibrium)",
             fontsize=7, color="0.45")
    STAT_TITLE = "nuclei (set by I; can be flipped by hand)"
    stat_title = fig.text(0.32, 0.077, STAT_TITLE, fontsize=7.5)   # turns into a warning
    r_stat = RadioButtons(fig.add_axes([0.32, 0.005, 0.17, 0.065]), ["fermion", "boson"],
                          active=DEFAULT_SPIN[1], label_props={"fontsize": [8, 8]})
    fig.text(0.52, 0.077, "electronic sign under nuclear exchange", fontsize=7.5)
    r_sign = RadioButtons(fig.add_axes([0.52, 0.005, 0.21, 0.065]),
                          [r"+  ($\Sigma_g^+$, $\Sigma_u^-$)", r"$-$  ($\Sigma_g^-$, $\Sigma_u^+$)"],
                          active=DEFAULT_SPIN[2], label_props={"fontsize": [8, 8]})

    c_deg = CheckButtons(fig.add_axes([0.03, 0.67, 0.22, 0.14]),
                         ["degeneracy (2J+1)", "decomposition",
                          "split into 3 panels"],
                         [True, True, False])
    r_par = RadioButtons(fig.add_axes([0.03, 0.35, 0.22, 0.26]),
                         list(CHOICES), active=0,
                         label_props={"fontsize": [8] * len(CHOICES)})
    fig.text(0.03, 0.62, "accessible levels / spin mixture", fontsize=10)
    warn_txt = fig.text(0.04, 0.648, "", fontsize=8, color="0.45", style="italic")
    SPLIT_I, DECOMP_I = 2, 1           # positions in the checkbox list
    busy = [False]                     # guards against re-entry when we revert a click

    def spin_state():
        """(I, statistics, electronic sign) from the controls."""
        return (I_VALUES[int(round(s_spin.val))], STATS[r_stat.index_selected],
                SIGNS[r_sign.index_selected])

    def set_silently(radio, index):
        radio.eventson = False
        radio.set_active(index)
        radio.eventson = True

    # typical rotational temperatures: click to set theta_rot, T max and the spin controls
    fig.text(0.03, 0.283, "Example molecules", fontsize=10)
    mol_buttons = []
    for i, mol in enumerate(MOLECULES):
        name = mol[0]
        b = Button(fig.add_axes([0.03, 0.253 - 0.028 * i, 0.16, 0.024]),
                   name, color="0.93", hovercolor="0.82")
        b.label.set_fontsize(8.5)

        def _click(_event, mol_=mol):
            _name, th_, I_, stat_, se_ = mol_
            for w in (s_theta, s_tmax, s_spin):
                w.eventson = False                    # set everything, redraw once
            s_theta.set_val(th_pos(np.clip(th_, 0.05, 200.0)))
            s_tmax.set_val(tm_pos(np.clip(6 * th_, 0.1, 500.0)))
            s_spin.set_val(I_VALUES.index(I_))
            for w in (s_theta, s_tmax, s_spin):
                w.eventson = True
            set_silently(r_stat, STATS.index(stat_))
            set_silently(r_sign, SIGNS.index(se_))
            set_silently(r_par, list(CHOICES).index("odd-even eqm (set by I)"))
            if not c_deg.get_status()[0]:             # real molecules have (2J+1) degeneracy
                c_deg.eventson = False
                c_deg.set_active(0)
                c_deg.eventson = True
            update()

        b.on_clicked(_click)
        mol_buttons.append(b)
    fig._buttons = mol_buttons         # keep references alive

    # ---- fast redraw for slider moves ("blitting") -------------------------------
    # A full redraw costs ~0.1 s, mostly spent on things a slider never changes (buttons,
    # labels, legend).  Keep a picture of those and repaint only the parts below on top.
    moving = [ax, axp] + [panels[k][0] for k in keys]
    moving += [s_theta.ax, s_tmax.ax, s_spin.ax, info_txt, stat_title, warn_txt]
    background = {"image": None, "layout": None, "capturing": False}
    for w in (s_theta, s_tmax, s_spin):
        w.drawon = False                             # update() does the redrawing

    def forget_background(_event=None):
        if not background["capturing"]:              # any full redraw or resize
            background["image"] = None

    fig.canvas.mpl_connect("draw_event", forget_background)
    fig.canvas.mpl_connect("resize_event", forget_background)

    def refresh(blit):
        canvas = fig.canvas
        if not (blit and canvas.supports_blit):
            background["image"] = None
            canvas.draw_idle()
            return
        # things outside `moving` that a slider can still change: retake the picture then
        layout = ([t.get_text() for lg in fig.legends for t in lg.get_texts()],
                  [a.get_visible() for a in moving], r_stat.index_selected)
        if background["image"] is None or layout != background["layout"]:
            shown = [a.get_visible() for a in moving]
            background["capturing"] = True
            for a in moving:
                a.set_visible(False)
            canvas.draw()
            background["image"] = canvas.copy_from_bbox(fig.bbox)
            background["layout"] = layout
            for a, v in zip(moving, shown):
                a.set_visible(v)
            background["capturing"] = False
        canvas.restore_region(background["image"])
        for a in moving:
            if a.get_visible():
                fig.draw_artist(a)
        canvas.blit(fig.bbox)

    def update(_=None, blit=False):
        th = th_val(s_theta.val)
        tmax = tm_val(s_tmax.val)
        s_theta.valtext.set_text(f"{th:.4g}")
        s_tmax.valtext.set_text(f"{tmax:.4g}")
        spin = spin_state()
        we, wo = (float(x) for x in spin_weights(*spin)(np.array([0, 1])))
        if np.isinf(spin[0]):
            s_spin.valtext.set_text("none (no exchange symmetry), odd:even 1:1")
        else:
            s_spin.valtext.set_text(f"I = {fmt_I(spin[0])},  odd:even = {ratio_text(we, wo)}")
        # spin-statistics: integer I nuclei are bosons, half-integer I nuclei are fermions
        natural = None if np.isinf(spin[0]) else ("fermion" if (2 * spin[0]) % 2 == 1 else "boson")
        hypothetical = natural is not None and spin[1] != natural
        stat_title.set_text(f"HYPOTHETICAL (real: {natural})" if hypothetical else STAT_TITLE)
        stat_title.set_color("red" if hypothetical else "black")
        deg, decomp, split = c_deg.get_status()
        c_deg.labels[SPLIT_I].set_color("black" if decomp else "0.6")
        warn_txt.set_color("0.45")
        warn_txt.set_text("" if decomp else "split requires decomposition")
        choice = r_par.value_selected
        tlo = 0.01 * min(th, tmax)
        # even spacing for the whole curve plus log spacing, which crowds points at low T
        # so that a sharp peak (small theta_rot, large T max) is not stepped over
        T = np.union1d(np.linspace(tlo, tmax, 500), np.geomspace(tlo, tmax, 300))

        d = compute_decomp(T, th, deg, choice, spin)
        use_split = bool(split and decomp and d is not None)
        ax.set_visible(not use_split)
        for k in keys:
            panels[k][0].set_visible(use_split)

        handles = []
        filled = d is not None and decomp and not use_split
        for layer in stack:
            layer.set_visible(filled)
        if d is None:                                   # frozen mix of two species
            c = compute(T, th, deg, choice, spin)
            note_txt.set_text(FROZEN_NOTE)
            pa_line.set_data([], [])
            axp.set_title("", loc="left")
            info_txt.set_text(f"frozen mixture,\nodd:even = {ratio_text(we, wo)}:\nno single split")
        else:
            c = d["total"]
            note_txt.set_text("")
            if filled:
                base = np.zeros_like(T)
                outline_x = np.r_[T, T[::-1]]
                for layer, k in zip(stack, keys):
                    top = base + d[k]
                    layer.set_verts([np.column_stack([outline_x, np.r_[top, base[::-1]]])])
                    base = top
                handles += [Patch(fc=COLORS[k], alpha=0.65, label=LABELS[k]) for k in keys]
            pa_line.set_data(*((T, d["P_A"]) if decomp else ([], [])))
            Jl, E, g, gr = d["J"], d["E"], d["g"], d["gap_ratio"]
            p2_label = f"P(2 level) = P(J={Jl[0]}) + P(J={Jl[1]})"
            axp.set_title(p2_label if decomp else "", fontsize=9, loc="left")
            info_txt.set_text(
                "lowest levels J:\n  " + ", ".join(f"{j}" for j in Jl) +
                "\nenergies E/k (K):\n  " + ", ".join(f"{e:.3g}" for e in E) +
                "\ndegeneracies g:\n  " + ", ".join(f"{x:.3g}" for x in g) +
                f"\ng2/g1 = {g[1] / g[0]:.2f}" +
                f"\n(E3-E2)/(E2-E1) = {gr:.2f}")
        tot.set_data(T, c)
        tot.set_label(r"total $C_{rot}/k$")

        if use_split:
            ymax = max(1.2, 1.1 * c.max(), 1.1 * d["schottky_A"].max())
            for k in keys:
                a, ref, main = panels[k]
                ref.set_data(T, c)
                main.set_data(T, d[k])
                a.set_ylim(0, ymax)
            bare.set_data(T, d["schottky_A"])
            i = c.argmax()
            peak_txt2.set_text(f"max total C/k = {c[i]:.3f} at T = {T[i]:.3g} K")
            handles = [Line2D([], [], color="0.7", lw=1.5, label=r"total $C_{rot}/k$"),
                       Line2D([], [], color=COLORS["two_level"], lw=2, label="two level system x P(2 level)"),
                       Line2D([], [], color=COLORS["two_level"], lw=1.5, ls="--",
                              label="bare two level system"),
                       Line2D([], [], color=COLORS["cross"], lw=2, label="pseudo-ladder"),
                       Line2D([], [], color=COLORS["ladder"], lw=2, label="ladder")]
        else:
            handles = [tot] + handles
        entries = [h.get_label() for h in handles]
        if entries != legend_shown[0]:                  # rebuild only when the entries change
            legend_shown[0] = entries
            for lg in list(fig.legends):
                lg.remove()
            fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.0),
                       fontsize=7.5, frameon=True)

        ax.set_xlim(T[0], T[-1])
        ax.set_ylim(0, max(1.2, 1.1 * c.max()))
        i = c.argmax()
        peak_txt.set_text(f"max C/k = {c[i]:.3f} at T = {T[i]:.3g} K")
        refresh(blit)

    def on_spin(_val=None):
        """Slider moved: statistics follow I (integer -> boson, half-integer -> fermion)."""
        I = I_VALUES[int(round(s_spin.val))]
        if not np.isinf(I):
            set_silently(r_stat, 0 if (2 * I) % 2 == 1 else 1)
        update(blit=True)

    # reset everything to the start-up state
    checkbox_defaults = [True, True, False]          # degeneracy, decomposition, split

    def reset(_event=None):
        widgets = (s_theta, s_tmax, s_spin, c_deg, r_par, r_stat, r_sign)
        for w in widgets:
            w.eventson = False                       # change everything silently, redraw once
        s_theta.set_val(th_pos(np.clip(theta0, 0.05, 200.0)))
        s_tmax.set_val(tm_pos(np.clip(tmax0, 0.1, 2000.0)))
        s_spin.set_val(DEFAULT_SPIN[0])
        for i, want in enumerate(checkbox_defaults):
            if c_deg.get_status()[i] != want:
                c_deg.set_active(i)
        r_par.set_active(0)
        r_stat.set_active(DEFAULT_SPIN[1])
        r_sign.set_active(DEFAULT_SPIN[2])
        for w in widgets:
            w.eventson = True
        update()

    reset_btn = Button(fig.add_axes([0.80, 0.03, 0.16, 0.04]), "reset to default",
                       color="0.93", hovercolor="0.82")
    reset_btn.on_clicked(reset)
    fig._reset_button = reset_btn      # keep reference alive

    for w in (s_theta, s_tmax):
        w.on_changed(lambda _value: update(blit=True))
    s_spin.on_changed(on_spin)

    def on_check(_label):
        if busy[0]:
            return
        status = c_deg.get_status()
        decomp, split = status[DECOMP_I], status[SPLIT_I]
        if split and not decomp:
            # Either split was just ticked with decomposition off (refuse), or
            # decomposition was just turned off while split was on (untick split).
            busy[0] = True
            c_deg.set_active(SPLIT_I)
            busy[0] = False
            update()
            if _label.startswith("split"):
                warn_txt.set_color("red")
                warn_txt.set_text("split requires decomposition - turn it on first")
                fig.canvas.draw_idle()
            return
        update()

    c_deg.on_clicked(on_check)
    r_par.on_clicked(update)
    r_stat.on_clicked(update)
    r_sign.on_clicked(update)
    update()
    fig._widgets = (s_theta, s_tmax, c_deg, r_par)   # keep references alive
    fig._spin = (s_spin, r_stat, r_sign)
    return fig


if __name__ == "__main__":
    build_app()
    plt.show()
