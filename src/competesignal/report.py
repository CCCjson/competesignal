"""Write every table and figure, and the cost report from the usage ledger."""

import json
import textwrap
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator, PercentFormatter  # noqa: E402

from competesignal.benchmark import BenchmarkResult
from competesignal.config import Config
from competesignal.llm.store import write_atomic
from competesignal.simulate import SimulationResult
from competesignal.winmodel import WinResult

PROVISIONAL = "provisional"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b5b5b5"
LEDGER = "usage_ledger.jsonl"
LEDGER_COLUMNS = [
    "cache_key",
    "at",
    "phase",
    "vendor",
    "model",
    "outcome",
    "input_tokens",
    "cached_input_tokens",
    "cache_write_tokens",
    "output_tokens",
    "cost_usd",
]
TOKENS = ["input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens"]
NOT_AVAILABLE = "not available yet"


def read_ledger(cache: Path) -> pd.DataFrame:
    path = cache / LEDGER
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    ledger = pd.DataFrame([json.loads(line) for line in lines], columns=LEDGER_COLUMNS)
    # A vendor error returned no answer. Every other outcome was cached and is paid in any run.
    ledger["answered"] = ~ledger["outcome"].astype(str).str.startswith("error_")
    return ledger.astype({"cost_usd": float, **dict.fromkeys(TOKENS, float)})


def cost_by_phase(ledger: pd.DataFrame) -> pd.DataFrame:
    """Live attempts per phase and model. Unknown costs are counted, never read as zero."""
    grouped = ledger.groupby(["phase", "vendor", "model"])
    table = grouped.agg(attempts=("outcome", "size"), answered=("answered", "sum"))
    table["attempts_with_unknown_cost"] = grouped["cost_usd"].agg(lambda cost: cost.isna().sum())
    table[[*TOKENS, "known_cost_usd"]] = grouped[[*TOKENS, "cost_usd"]].sum(min_count=1)
    return table.reset_index()


def production_cost(ledger: pd.DataFrame, production_keys: set[str] | None) -> pd.DataFrame:
    """What one production run costs with an empty cache.

    Answers first paid for in the bake-off count here too, because a fresh run would buy them
    again. Retries are left out, since a fresh run need not repeat them.
    """
    if not production_keys:
        rows = [("estimated cost of a fresh production run, USD", NOT_AVAILABLE)]
    else:
        paid = ledger[ledger["answered"] & ledger["cache_key"].isin(production_keys)]
        paid = paid.sort_values("at").drop_duplicates("cache_key", keep="last")
        complete = len(paid) == len(production_keys) and paid["cost_usd"].notna().all()
        rows = [
            ("requests used by production", len(production_keys)),
            ("requests missing from the ledger", len(production_keys) - len(paid)),
            ("requests with unknown cost", int(paid["cost_usd"].isna().sum())),
            (
                "estimated cost of a fresh production run, USD",
                round(paid["cost_usd"].sum(), 4) if complete else NOT_AVAILABLE,
            ),
        ]
    rows.append(("cost of a replay from the cache, USD", 0))
    return pd.DataFrame(rows, columns=["quantity", "value"])


def _figure(title: str, subtitle: str, provisional: bool, height: float = 4.2):
    """A blank chart whose message and reading notes are wrapped above the plot."""
    if provisional:
        subtitle = f"[{PROVISIONAL}] {subtitle}"
    heading = textwrap.wrap(title, 72)
    notes = textwrap.wrap(subtitle, 118)
    figure, axes = plt.subplots(figsize=(8, height), dpi=200, layout="constrained")
    title_space = 0.1 + 0.25 * len(heading)
    space = title_space + 0.18 * len(notes) + 0.12
    figure.text(
        0.012,
        1 - 0.08 / height,
        "\n".join(heading),
        va="top",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    figure.text(
        0.012, 1 - title_space / height, "\n".join(notes), va="top", fontsize=9.5, color=MUTED
    )
    figure.get_layout_engine().set(rect=(0, 0, 1, 1 - space / height))
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.tick_params(length=0, colors=INK, labelsize=10)
    return figure, axes


def _percent_axis(axis) -> None:
    axis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.grid(color=GRID, linewidth=0.8)
    axis.axes.set_axisbelow(True)


def plot_loadings(market, win, provisional):
    """Size effect in our prices beside the size effect in competitor prices."""
    ours = win.tables["our_price_loadings"].query("dimension == 'sme_size_band'")
    theirs = market.tables["market_size_test"]
    medium = [table.set_index("group").loc["Medium", "effect"] for table in (ours, theirs)]
    figure, axes = _figure(
        f"Medium against Micro premium: ours {medium[0]:+.0%}, competitors {medium[1]:+.0%}",
        f"Net premium against Micro, same risk type, 95% interval. Ours: "
        f"{ours['lines_in_group'].sum() + ours['lines_in_base'].iloc[0]:,} lines. "
        f"Competitors: {theirs['rows_in_fit'].iloc[0]} offers.",
        provisional,
    )
    for offset, table, colour, name in (
        (-0.2, ours, BLUE, "Ours"),
        (0.2, theirs, ORANGE, "Competitors"),
    ):
        x = np.arange(len(table)) + offset
        axes.bar(x, table["effect"], width=0.36, color=colour, label=name)
        errors = [table["effect"] - table["ci_low"], table["ci_high"] - table["effect"]]
        axes.errorbar(x, table["effect"], yerr=errors, fmt="none", ecolor=INK, lw=1, capsize=3)
        for position, row in zip(x, table.itertuples(), strict=True):
            axes.annotate(
                f"{name} {row.effect:+.1%}",
                (position, max(row.ci_high, 0)),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                color=INK,
            )
    axes.axhline(0, color=MUTED, lw=1)
    axes.set_xticks(range(len(ours)), [f"{size} businesses" for size in ours["group"]])
    axes.yaxis.set_major_locator(MultipleLocator(0.05))
    _percent_axis(axes.yaxis)
    return figure


def plot_price_response(simulation, provisional):
    table = simulation.tables["price_response"].query(
        "reference == 'document' and sme_size_band == 'all'"
    )
    below = table[table["price_band"].astype(str).str.endswith("below")]
    top = table.iloc[-1]
    figure, axes = _figure(
        f"Bind rate is {below['bound_lines'].sum() / below['lines'].sum():.0%} at or below the "
        f"market reference and {top['bind_rate']:.0%} when over 20% above",
        f"Coverage lines bound / quoted, by our net premium against the document-based reference. "
        f"{table['lines'].sum():,} lines.",
        provisional,
    )
    above = ~table["price_band"].astype(str).str.endswith("below")
    axes.bar(range(len(table)), table["bind_rate"], width=0.72, color=np.where(above, ORANGE, BLUE))
    for position, row in enumerate(table.itertuples()):
        axes.annotate(
            f"{row.bind_rate:.0%}",
            (position, row.bind_rate),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
            color=INK,
        )
    labels = [
        f"{str(band).replace(' below', '').replace(' above', '')}\n"
        f"{'below' if str(band).endswith('below') else 'above'}\n{bound:,} / {lines:,}"
        for band, bound, lines in zip(
            table["price_band"], table["bound_lines"], table["lines"], strict=True
        )
    ]
    axes.set_xticks(range(len(table)), labels, fontsize=8.5)
    axes.set_yticks([])
    return figure


def plot_segments(simulation, provisional):
    table = simulation.tables["segments"].query("reference == 'document'").copy()
    table["gap"] = table["bind_rate_at_or_below"] - table["bind_rate"]
    table = table.sort_values("gap").reset_index(drop=True)
    worst = table.iloc[-1]
    figure, axes = _figure(
        f"{worst['channel']} × {worst['sme_size_band']} binds far less often than its lines at "
        "or below the reference",
        "Bind rate of all lines in the segment, and of its lines at or below the market reference "
        "(count in brackets). Right: share of all lines more than 10% above it.",
        provisional,
        height=4.8,
    )
    axes.hlines(table.index, table["bind_rate"], table["bind_rate_at_or_below"], color=GREY, lw=2)
    axes.scatter(table["bind_rate"], table.index, s=70, color=ORANGE, zorder=3)
    axes.scatter(table["bind_rate_at_or_below"], table.index, s=70, color=BLUE, zorder=3)
    for row in table.itertuples():
        for value, text, side, align in (
            (row.bind_rate, f"{row.bind_rate:.0%}", -8, "right"),
            (
                row.bind_rate_at_or_below,
                f"{row.bind_rate_at_or_below:.0%} ({row.lines_at_or_below:,})",
                8,
                "left",
            ),
        ):
            axes.annotate(
                text,
                (value, row.Index),
                xytext=(side, 0),
                textcoords="offset points",
                ha=align,
                va="center",
                fontsize=9,
                color=INK,
            )
        axes.text(
            0.68,
            row.Index,
            f"{row.share_over_10pct_above:.0%} of {row.lines:,}",
            va="center",
            ha="right",
            fontsize=9,
            color=MUTED,
        )
    top = len(table) - 1
    for value, text, align in (
        (worst["bind_rate"], "all lines", "center"),
        (worst["bind_rate_at_or_below"], "at or below reference", "center"),
    ):
        axes.annotate(
            text,
            (value, top),
            xytext=(0, 10),
            textcoords="offset points",
            ha=align,
            fontsize=9,
            color=MUTED,
        )
    axes.set_yticks(
        table.index, table["channel"].astype(str) + " × " + table["sme_size_band"].astype(str)
    )
    axes.set_ylim(-0.6, top + 0.8)
    axes.set_xlim(0.25, 0.68)
    _percent_axis(axes.xaxis)
    axes.set_xticks([0.3, 0.4, 0.5])
    return figure


def plot_review_queue(simulation, provisional):
    table = simulation.tables["review_queue"]
    overall = table.query("cell_support == 'all'").reset_index(drop=True)
    middle = overall.iloc[1]
    figure, axes = _figure(
        f"A {middle['threshold']:.0%} threshold flags {middle['share_of_lines']:.0%} of lines, "
        f"which bind at {middle['bind_rate']:.0%}",
        f"Coverage lines above the document-based reference, of {middle['lines_total']:,} lines "
        f"in {middle['quotes_total']:,} quotes. "
        "Weak support: fewer than 3 competitor offers in the cell. "
        "Similar quotes: no line over the threshold, same number of lines.",
        provisional,
        height=3.4,
    )
    left = np.zeros(len(overall))
    for support, colour, label in (
        ("supported by 3 or more offers", BLUE, "supported"),
        ("weakly supported", GREY, "weak support"),
    ):
        counts = table.loc[table["cell_support"] == support, "lines_flagged"].to_numpy()
        axes.barh(overall.index, counts, left=left, height=0.55, color=colour, edgecolor="white")
        for position, (start, count) in enumerate(zip(left, counts, strict=True)):
            axes.text(
                start + count / 2,
                position,
                f"{count:,}\n{label}" if position == 0 else f"{count:,}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if colour == BLUE else INK,
            )
        left += counts
    for row in overall.itertuples():
        axes.annotate(
            f"{row.lines_flagged:,} lines, {row.quotes_flagged:,} quotes, "
            f"bind rate {row.bind_rate:.0%}\n"
            f"quotes convert at {row.quote_conversion:.0%}, "
            f"similar quotes at {row.unflagged_quote_conversion_same_line_mix:.0%}",
            (row.lines_flagged, row.Index),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=INK,
        )
    axes.set_yticks(overall.index, [f"over {value:.0%} above" for value in overall["threshold"]])
    axes.invert_yaxis()
    axes.set_xlim(0, overall["lines_flagged"].max() * 1.75)
    axes.set_xticks([])
    axes.spines["bottom"].set_visible(False)
    return figure


def plot_scenario(simulation, provisional):
    table = simulation.tables["scenario_conversion"]
    figure, axes = _figure(
        "Pilot hypothesis: modelled quote conversion if flagged lines moved to the reference",
        f"Quotes with at least one bound line, of {table['quotes'].iloc[0]:,}. Association in past "
        "quotes, not a promised effect. Ignores loss cost.",
        provisional,
        height=3.2,
    )
    before = table["modelled_quote_conversion_before"]
    after = table["modelled_quote_conversion_after"]
    axes.hlines(table.index, before, after, color=GREY, lw=2)
    axes.scatter(before, table.index, s=70, color=GREY, zorder=3)
    axes.scatter(after, table.index, s=70, color=BLUE, zorder=3)
    for row in table.itertuples():
        start, end = row.modelled_quote_conversion_before, row.modelled_quote_conversion_after
        first = row.Index == 0
        for value, text, side, align in (
            (start, f"{'model today ' if first else ''}{start:.1%}", -8, "right"),
            (end, f"{end:.1%}{' modelled' if first else ''}", 8, "left"),
        ):
            axes.annotate(
                text,
                (value, row.Index),
                xytext=(side, 0),
                textcoords="offset points",
                ha=align,
                va="center",
                color=INK,
            )
    axes.set_yticks(
        table.index,
        [
            f"over {threshold:.0%} above\n{quotes:,} quotes changed"
            for threshold, quotes in zip(table["threshold"], table["quotes_repriced"], strict=True)
        ],
    )
    axes.invert_yaxis()
    axes.margins(x=0.45, y=0.25)
    axes.set_xticks([])
    axes.spines["bottom"].set_visible(False)
    return figure


def plot_non_price(simulation, provisional):
    table = simulation.tables["non_price_gaps"].query("reference == 'document'")
    table = pd.concat(
        group.sort_values("bind_rate", ascending=False)
        for _, group in table.groupby("dimension", sort=False)
    )
    lowest = table.groupby("dimension", sort=False)["bind_rate"].idxmin()
    channel, product = table.loc[lowest, "group"]
    figure, axes = _figure(
        f"Even at or below the reference, {channel} and {product} bind least",
        "Bind rate of lines priced at or below the document-based reference, with bound / all "
        "lines.",
        provisional,
        height=4.4,
    )
    channels = (table["dimension"] == "channel").sum()
    positions = np.arange(len(table)) + (np.arange(len(table)) >= channels) * 0.6
    colours = np.where(table.index.isin(lowest), ORANGE, GREY)
    axes.barh(positions, table["bind_rate"], height=0.68, color=colours)
    for position, row in zip(positions, table.itertuples(), strict=True):
        axes.annotate(
            f"{row.bind_rate:.0%}   {row.bound_lines:,} / {row.lines:,}",
            (row.bind_rate, position),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            color=INK,
        )
    axes.set_yticks(positions, table["group"])
    axes.invert_yaxis()
    axes.set_xlim(0, table["bind_rate"].max() * 1.3)
    axes.set_xticks([])
    axes.spines["bottom"].set_visible(False)
    return figure


def plot_calibration(win, provisional):
    chosen = "model == 'logistic' and features == 'controls + document price'"
    table = win.tables["win_model_calibration"].query(chosen)
    auc = win.tables["win_model_metrics"].query(chosen)["auc"].iloc[0]
    figure, axes = _figure(
        "Predicted bind rates track observed bind rates",
        f"Ten equal groups of {table['lines'].sum():,} lines, out-of-fold. AUC {auc:.2f}: good for "
        "a price curve, not for single lines.",
        provisional,
        height=4.6,
    )
    limits = [0.1, 0.6]
    axes.plot(limits, limits, color=GREY, lw=1.5, zorder=1)
    axes.text(0.56, 0.575, "perfect match", ha="right", fontsize=9, color=MUTED)
    axes.scatter(table["predicted_rate"], table["observed_rate"], s=60, color=BLUE, zorder=3)
    axes.set(xlim=limits, ylim=limits, xlabel="Predicted bind rate", ylabel="Observed bind rate")
    _percent_axis(axes.xaxis)
    _percent_axis(axes.yaxis)
    return figure


def run(
    config: Config,
    benchmark_result: BenchmarkResult,
    win_result: WinResult,
    simulation_result: SimulationResult,
    provisional: bool,
    production_keys: set[str] | None = None,
) -> None:
    """Write all outputs. Provisional input is marked in every table and figure title."""
    tables = {**benchmark_result.tables, **win_result.tables, **simulation_result.tables}
    if provisional:
        tables = {name: table.assign(basis=PROVISIONAL) for name, table in tables.items()}
    ledger = read_ledger(config.paths.cache)
    tables["cost_by_phase_and_model"] = cost_by_phase(ledger)
    tables["cost_of_production"] = production_cost(ledger, production_keys)
    folder = config.paths.outputs / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        write_atomic(folder / f"{name}.csv", table.to_csv(index=False, float_format="%.10g"))

    figures = {
        "price_loadings": plot_loadings(benchmark_result, win_result, provisional),
        "price_response": plot_price_response(simulation_result, provisional),
        "segments": plot_segments(simulation_result, provisional),
        "review_queue": plot_review_queue(simulation_result, provisional),
        "scenario": plot_scenario(simulation_result, provisional),
        "non_price_gaps": plot_non_price(simulation_result, provisional),
        "calibration": plot_calibration(win_result, provisional),
    }
    folder = config.paths.outputs / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        # A fixed metadata block keeps repeated runs byte-identical.
        figure.savefig(folder / f"{name}.png", metadata={"Software": None})
        plt.close(figure)
