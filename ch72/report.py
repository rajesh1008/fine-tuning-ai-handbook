
"""Figures and scoreboard rows for Chapter 72. Run under the score lock."""
import numpy as np
import matplotlib.pyplot as plt

from common import BUDGETS, CH, FIT_MAX, WREN_PARAMS, results
from kiln import ROOT
from kiln.scoreboard import Scoreboard
from scaling_fit import linear_r, sigmoid_r

FIG = ROOT / "figures" / "ch72"
FIG.mkdir(parents=True, exist_ok=True)
PAL = ["#1d4ed8", "#b45309", "#0f766e", "#9f1239", "#6d28d9", "#365314"]
BG, GRID, INK = "#f6f1e8", "#d6cfc3", "#1c1917"


def style():
    plt.rcParams.update({
        "font.size": 9,
        "axes.facecolor": BG,
        "figure.facecolor": BG,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    })


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=140, bbox_inches="tight")
    plt.close(fig)


def curve_plot(pack, name):
    pts = pack["points"]
    off, inj, ev = pack["official"], pack["inject"], pack["eval_val"]
    xs = np.array([p["steps"] for p in pts], dtype=float)
    grid = np.linspace(0, 400, 201)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.axvline(FIT_MAX, color=GRID, lw=1.2, ls="--")
    ax.plot(grid, sigmoid_r(grid, off["R0"], off["A"], off["B"], off["Cmid"]),
            color=PAL[0], lw=2, label="Official sigmoid")
    ax.plot(grid, linear_r(grid, inj["intercept"], inj["slope"]),
            color=PAL[3], lw=2, ls="--", label="Injected linear forecast")
    ax.scatter(xs, [p["val_process"] for p in pts], color=PAL[0], s=40, zorder=5, label="Validation process")
    ax.scatter(xs, [p["test_process"] for p in pts], color=PAL[1], s=36, marker="s", zorder=5, label="Official test")
    ax.scatter(xs, [p["hidden_process"] for p in pts], color=PAL[2], s=36, marker="D", zorder=5, label="Hidden board")
    ax.set_xlabel("Training steps (compute proxy, not GPU-hours)")
    ax.set_ylabel("Process accuracy")
    ax.set_ylim(-0.05, 1.15)
    ax.set_title("Validation scales and saturates; the official test does not follow")
    ax.legend(frameon=False, loc="upper left")
    save(fig, name)


def holdout_bars(pack, name):
    ev = pack["eval_val"]
    labels = [f"{c} steps" for c in ev["hold_steps"]]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.bar(x - w, ev["hold_true"], w, label="Measured validation", color=PAL[5])
    ax.bar(x, ev["hold_sigmoid"], w, label="Official sigmoid", color=PAL[0])
    ax.bar(x + w, ev["hold_linear"], w, label="Injected linear", color=PAL[3])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Validation process")
    ax.set_ylim(0, max(1.05, max(ev["hold_linear"]) + 0.05))
    ax.set_title("Held-out budgets: saturating fit against an unbounded line")
    ax.legend(frameon=False)
    save(fig, name)


def longer_bars(pack, name):
    longer = pack["longer"]
    widths = sorted(int(k) for k in longer)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    x = np.arange(len(widths))
    w = 0.25
    ax.bar(x - w, [longer[str(k)]["val"]["process"] for k in widths], w, label="Validation", color=PAL[0])
    ax.bar(x, [longer[str(k)]["test"]["process"] for k in widths], w, label="Official test", color=PAL[1])
    ax.bar(x + w, [longer[str(k)]["hidden"]["process"] for k in widths], w, label="Hidden board", color=PAL[2])
    ax.set_xticks(x)
    ax.set_xticklabels([f"max_new {k}" for k in widths])
    ax.set_ylabel("Process accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Longer greedy decoding at the 320-step clerk")
    ax.legend(frameon=False)
    save(fig, name)


def forecast_bars(pack, name):
    ev = pack["eval_val"]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    labels = ["Sigmoid at 1280 steps", "Linear at 1280 steps"]
    vals = [ev["sigmoid_at_1280"], ev["linear_at_1280"]]
    colors = [PAL[0], PAL[3]]
    ax.barh(labels, vals, color=colors)
    ax.axvline(1.0, color=INK, lw=0.8, ls=":")
    ax.set_xlabel("Forecast validation process")
    ax.set_xlim(0, max(1.2, ev["linear_at_1280"] + 0.1))
    ax.set_title("Four-times-later forecast: a cap against a line that can cross 1.0")
    save(fig, name)



def boards_plot(pack, name):
    pts = pack["points"]
    xs = [p["steps"] for p in pts]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(xs, [p["train_process"] for p in pts], marker="o", color=PAL[5], lw=2, label="Train sample (24)")
    ax.plot(xs, [p["val_process"] for p in pts], marker="o", color=PAL[0], lw=2, label="Validation (48)")
    ax.plot(xs, [p["test_process"] for p in pts], marker="s", color=PAL[1], lw=2, label="Official test (49)")
    ax.plot(xs, [p["hidden_process"] for p in pts], marker="D", color=PAL[2], lw=2, label="Hidden board (49)")
    ax.set_xlabel("Training steps (compute proxy, not GPU-hours)")
    ax.set_ylabel("Process accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("More steps lift train and validation; the two test boards stay down")
    ax.legend(frameon=False)
    save(fig, name)


def scoreboard(pack):
    sb = Scoreboard()
    off, inj, ev = pack["official"], pack["inject"], pack["eval_val"]
    pts = {p["steps"]: p for p in pack["points"]}
    rows = [
        ("params", WREN_PARAMS, "count", "Wren parameter count"),
        ("fit_max", FIT_MAX, "count", "Last step included in the official and injected fits"),
        ("val_p_0", pts[0]["val_process"], "fraction", "Gold-CoT clerk, 0 further steps"),
        ("val_p_80", pts[80]["val_process"], "fraction", "Validation process at the fit horizon"),
        ("val_p_320", pts[320]["val_process"], "fraction", "Held-out 320-step validation process"),
        ("test_p_0", pts[0]["test_process"], "fraction", "Official test at 0 further steps"),
        ("test_p_320", pts[320]["test_process"], "fraction", "Official test at 320 steps"),
        ("hidden_p_320", pts[320]["hidden_process"], "fraction", "Hidden board at 320 steps"),
        ("sigmoid_A", off["A"], "fraction", "Fitted asymptote on validation process"),
        ("sigmoid_B", off["B"], "ratio", "Fitted scaling exponent"),
        ("sigmoid_Cmid", off["Cmid"], "steps", "Fitted midpoint in step count"),
        ("sigmoid_R0", off["R0"], "fraction", "Frozen R0 from the 0-step clerk"),
        ("linear_slope", inj["slope"], "per_step", "Injected linear slope"),
        ("linear_intercept", inj["intercept"], "fraction", "Injected linear intercept"),
        ("rmse_hold_sigmoid", ev["rmse_hold_sigmoid"], "fraction", "Hold-out RMSE of the official sigmoid"),
        ("rmse_hold_linear", ev["rmse_hold_linear"], "fraction", "Hold-out RMSE of the injected linear forecast"),
        ("sigmoid_at_1280", ev["sigmoid_at_1280"], "fraction", "Official sigmoid extrapolated to 1280 steps"),
        ("linear_at_1280", ev["linear_at_1280"], "fraction", "Injected linear extrapolated to 1280 steps"),
        ("caught", int(pack["caught"]), "flag", "Val hold-out and test-transfer both catch the linear hole"),
        ("caught_val", int(pack["caught_val"]), "flag", "Linear hold-out RMSE exceeded sigmoid RMSE"),
        ("caught_transfer", int(pack["caught_transfer"]), "flag", "Val-to-test linear transfer missed official test"),
        ("official_test_forecast", pack["official_test_forecast"], "fraction", "Last measured official test in the fit window"),
        ("inject_test_forecast", pack["inject_test_forecast"], "fraction", "Linear val forecast wrongly read as official test"),
    ]
    longer = pack["longer"]
    for width, rec in longer.items():
        rows.append((f"longer_val_p_{width}", rec["val"]["process"], "fraction", f"320-step clerk, greedy max_new={width}"))
        rows.append((f"longer_test_p_{width}", rec["test"]["process"], "fraction", f"Official test, greedy max_new={width}"))
    for metric, value, unit, note in rows:
        sb.record(chapter=72, metric=metric, value=value, unit=unit, note=note)
    print("scoreboard rows written")


def main():
    print("== report ==")
    style()
    pack = results()["curve"]["value"]
    curve_plot(pack, "ch72-scaling-curve.png")
    holdout_bars(pack, "ch72-holdout.png")
    longer_bars(pack, "ch72-longer.png")
    forecast_bars(pack, "ch72-forecast.png")
    boards_plot(pack, "ch72-boards.png")
    scoreboard(pack)
    print("figures", *sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
