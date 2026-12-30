"""Step 10: the paper's tables and figures from the results of the other steps.

Reads whatever results exist and skips the rest.

    results/tables/decoder_r2.md      R² per parameter (decoder check)
    results/tables/learning_curve_<enc>.md  test R² and DEV accuracy per training-set size
    results/tables/main_<enc>.md      directional accuracy per axis and method, 95 % CI (RQ1-3)
    results/tables/gains_<enc>.md     G1 - G0 and G3 - G0 per axis, 95 % CI (RQ2)
    results/tables/main_words_<enc>.md, gains_words_<enc>.md
                                      the same with the word bootstrap CI (robustness check)
    results/tables/words_<enc>.md     accuracy of each TEST word, per method (which words fail)
    results/tables/verdicts.md        the pre-set answers to RQ1 and RQ2, and the same rule
                                      with the word bootstrap CI
    results/tables/specificity_<enc>.md  each axis' pairs measured on all four metrics, not
                                      only their own (exploratory, added after the TEST results)
    results/tables/*_test2.md         all of the tables from main_<enc>.md down again, for the
                                      replication on the TEST2 words (./zk evaluate <enc>
                                      --split test2)
    results/tables/optimize.md        B4 vs decoder and B2 on the same prompts, accuracy, speed
    results/figures/learning_curve.png  the same as a figure, one line per encoder
    results/figures/gap.png           nearest-audio similarity per group (RQ2)
    results/figures/budget.png        B4 accuracy vs render budget, decoder and B2 as lines,
                                      with 95 % CIs (RQ3)
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from zeroknob.config import ENCODERS, RESULTS, load_config
from zeroknob.evaluate import axis_pairs, axis_scores
from zeroknob.prompts import prompts
from zeroknob.stats import bootstrap_ci, summary, word_bootstrap_ci

TABLES, FIGURES = RESULTS / "tables", RESULTS / "figures"


def cell(scores) -> str:
    s = summary(scores)
    return f"{s['accuracy']:.2f} [{s['ci_low']:.2f}, {s['ci_high']:.2f}]"


def word_cell(scores, words, paired_with=None) -> str:
    """Like cell, with the word bootstrap CI; signed when it is a difference."""
    lo, hi = word_bootstrap_ci(scores, *words, paired_with=paired_with)
    if paired_with is None:
        return f"{scores.mean():.2f} [{lo:.2f}, {hi:.2f}]"
    return f"{(scores - paired_with).mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def verdict(enc, question, method, passed, word_passed) -> dict:
    """A verdicts.md row: yes if at least 3 of the 4 axes passed, with each CI."""
    return {"encoder": enc, "question": question, "method": method,
            "axes passed": ", ".join(passed) or "-",
            "answer": "yes" if len(passed) >= 3 else "no",
            "axes passed, word CI": ", ".join(word_passed) or "-",
            "answer, word CI": "yes" if len(word_passed) >= 3 else "no"}


def word_rows(scores: dict, words: dict, axes: list[str]) -> list[dict]:
    """One row per TEST word: the mean score of its pairs (every opposite word × template)."""
    rows = []
    for a in axes:
        plus, minus = (np.asarray(w) for w in words[a])
        for pole, of_pair in (("plus", plus), ("minus", minus)):
            for word in dict.fromkeys(of_pair):  # unique, in config order
                rows.append({"axis": a, "pole": pole, "word": word,
                             **{m: f"{s[a][of_pair == word].mean():.2f}"
                                for m, s in scores.items()}})
    return rows


def write(name: str, table: pd.DataFrame, note: str = "") -> None:
    (TABLES / name).write_text(table.to_markdown(index=False) + ("\n\n" + note if note else "")
                               + "\n")
    print(f"wrote results/tables/{name}")


# The prompt splits with zero-shot results: {split: (file suffix, name in the table notes)}.
SPLITS = {"test": ("", "TEST"), "test2": ("_test2", "TEST2 (replication)")}


def zero_shot_tables(split: str, suffix: str, label: str) -> list[str]:
    """The tables of the zero-shot evaluation on one prompt split, for every encoder with results.

    Reads results/evaluate_<enc><suffix>.csv; writes main, gains, their word-bootstrap versions,
    words and specificity as <name>_<enc><suffix>.md, and verdicts<suffix>.md.
    Returns the encoders that had results.
    """
    cfg = load_config()
    AXES = list(cfg["axes"])
    items = prompts(split)
    words = {a: ([items[i].word for i in plus], [items[j].word for j in minus])
             for a, (plus, minus) in axis_pairs(items).items()}  # (plus, minus) word per pair
    verdicts = []
    done = []
    for enc in ENCODERS:
        path = RESULTS / f"evaluate_{enc}{suffix}.csv"
        if not path.exists():
            continue
        done.append(enc)
        results = pd.read_csv(path)
        scores = {m: axis_scores(rows, items) for m, rows in results.groupby("method", sort=False)}
        write(f"main_{enc}{suffix}.md", pd.DataFrame(
            [{"method": m, **{a: cell(s[a]) for a in AXES}} for m, s in scores.items()]),
            f"Directional accuracy on {label} minimal pairs, 95 % bootstrap CI. Chance = 0.50.")

        gains = []
        for method in ("G1", "G3"):
            row = {"comparison": f"{method} - G0"}
            for a in AXES:
                diff = scores[method][a] - scores["G0"][a]
                lo, hi = bootstrap_ci(scores[method][a], scores["G0"][a])
                row[a] = f"{diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"
            gains.append(row)
        write(f"gains_{enc}{suffix}.md", pd.DataFrame(gains),
              "Difference in directional accuracy, paired by minimal pair, 95 % bootstrap CI.")

        # Robustness check: the same with the CI that resamples words instead of pairs.
        word_note = ("95 % CI that resamples the descriptor words (5 plus and 5 minus per axis) "
                     "instead of the pairs; a robustness check on ")
        write(f"main_words_{enc}{suffix}.md", pd.DataFrame(
            [{"method": m, **{a: word_cell(s[a], words[a]) for a in AXES}}
             for m, s in scores.items()]),
            f"Directional accuracy on {label} minimal pairs, " + word_note
            + f"main_{enc}{suffix}.md. Chance = 0.50.")
        write(f"gains_words_{enc}{suffix}.md", pd.DataFrame(
            [{"comparison": f"{m} - G0",
              **{a: word_cell(scores[m][a], words[a], scores["G0"][a]) for a in AXES}}
             for m in ("G1", "G3")]),
            "Difference in directional accuracy, paired by minimal pair, " + word_note
            + f"gains_{enc}{suffix}.md.")

        # Which words fail: each word's accuracy against every opposite word.
        word_methods = ("G0", "G1", "G3", "B2", "B2-G1")
        write(f"words_{enc}{suffix}.md", pd.DataFrame(word_rows(
            {m: scores[m] for m in word_methods if m in scores}, words, AXES)),
            f"Directional accuracy of each {label} word: the mean over its 25 pairs (the 5 words "
            "of the opposite pole × 5 templates), averaged over seeds. No CI: 25 pairs that share "
            "one word. Chance = 0.50.")

        # Specificity: the pairs of each axis measured on every axis' metric, not only their own.
        arrow = {b: f"{cfg['axes'][b]['metric']} {'↑' if cfg['axes'][b]['sign'] > 0 else '↓'}"
                 for b in AXES}
        rows = []
        for m in word_methods:
            if m in scores:
                on_metric = {b: axis_scores(results[results.method == m], items, metric_of=b)
                             for b in AXES}
                rows += [{"method": m, "prompts": a,
                          **{arrow[b]: cell(on_metric[b][a]) for b in AXES}} for a in AXES]
        write(f"specificity_{enc}{suffix}.md", pd.DataFrame(rows),
              f"Directional accuracy of each axis' {label} minimal pairs (rows) on each metric "
              "(columns), 95 % bootstrap CI. A pair is correct when the plus prompt has the "
              "higher value (↑) or the lower one (↓), the direction of the axis that owns the "
              f"metric. The diagonal is main_{enc}{suffix}.md. 0.50 = the prompts of that axis "
              "do not move the metric; below 0.50 = they move it the other way. Exploratory: "
              "added after the TEST results, no pre-set rule.")

        # RQ1: CI lower bound above 0.5 on at least 3 of the 4 axes.
        for method in ("G0", "G1", "G3"):
            s = scores[method]
            verdicts.append(verdict(
                enc, "RQ1", method, [a for a in AXES if summary(s[a])["ci_low"] > 0.5],
                [a for a in AXES if word_bootstrap_ci(s[a], *words[a])[0] > 0.5]))
        # RQ2: G1 or G3 better than G0 (CI of the difference above 0) on at least 3 of 4 axes.
        for method in ("G1", "G3"):
            s, g0 = scores[method], scores["G0"]
            verdicts.append(verdict(
                enc, "RQ2", f"{method} vs G0",
                [a for a in AXES if bootstrap_ci(s[a], g0[a])[0] > 0],
                [a for a in AXES if word_bootstrap_ci(s[a], *words[a], paired_with=g0[a])[0] > 0]))
    if verdicts:
        write(f"verdicts{suffix}.md", pd.DataFrame(verdicts),
              ("" if split == "test" else f"The same rules on the {label} minimal pairs. ")
              + "RQ1: yes if the CI lower bound is above 0.50 on at least 3 of 4 axes. "
              "RQ2: yes if the CI of the gain over G0 is above 0 on at least 3 of 4 axes. "
              "\"answer\" is the pre-set verdict (pair bootstrap); \"answer, word CI\" applies the "
              "same rule with the CI that resamples descriptor words, a robustness check.")
    return done


def main() -> None:
    cfg = load_config()
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    AXES = list(cfg["axes"])

    # Decoder check.
    r2 = {e: pd.read_csv(RESULTS / f"decoder_r2_{e}.csv") for e in ENCODERS
          if (RESULTS / f"decoder_r2_{e}.csv").exists()}
    if r2:
        table = pd.concat([t.set_index("parameter").add_prefix(f"{e} ") for e, t in r2.items()],
                          axis=1).reset_index()
        write("decoder_r2.md", table.round(3), "R² on the test split's audio embeddings.")

    # Learning curve: does the training-set size change the results?
    curve = [e for e in ENCODERS if (RESULTS / f"curve_r2_{e}.csv").exists()
             and (RESULTS / f"curve_dev_{e}.csv").exists()]
    if curve:
        fig, axs = plt.subplots(1, 1 + len(AXES), figsize=(3.2 * (1 + len(AXES)), 3))
        sizes = set()
        for j, enc in enumerate(curve):
            r2 = pd.read_csv(RESULTS / f"curve_r2_{enc}.csv")
            dev = pd.read_csv(RESULTS / f"curve_dev_{enc}.csv")
            sizes |= set(r2.n_train)
            rows = []
            for n, seeds in r2.groupby("n_train"):
                m = seeds["mean"]
                row = {"training sounds": n,
                       "test R²": f"{m.mean():.3f} [{m.min():.3f}, {m.max():.3f}]"}
                for a in AXES:
                    d = dev[(dev.n_train == n) & (dev.axis == a)].iloc[0]
                    row[a] = f"{d.accuracy:.2f} [{d.ci_low:.2f}, {d.ci_high:.2f}]"
                rows.append(row)
            write(f"learning_curve_{enc}.md", pd.DataFrame(rows),
                  "Plain decoders trained on nested subsets of the training split. Test R²: "
                  "mean over parameters, mean [min, max] over seeds. Axes: directional accuracy "
                  "on DEV minimal pairs, 95 % bootstrap CI.")

            by_size = r2.groupby("n_train")["mean"].agg(["mean", "min", "max"])
            axs[0].errorbar(by_size.index, by_size["mean"],
                            yerr=[by_size["mean"] - by_size["min"],
                                  by_size["max"] - by_size["mean"]],
                            fmt="o-", color=f"C{j}", label=enc)
            for ax, a in zip(axs[1:], AXES, strict=True):
                d = dev[dev.axis == a].sort_values("n_train")
                ax.plot(d.n_train, d.accuracy, "o-", color=f"C{j}", label=enc)
                ax.fill_between(d.n_train, d.ci_low, d.ci_high, color=f"C{j}", alpha=0.2)
        axs[0].set(title="test R² (audio)", ylabel="mean R² over parameters")
        for ax, a in zip(axs[1:], AXES, strict=True):
            ax.axhline(0.5, color="grey", linewidth=0.8)
            ax.set(title=f"{a} (DEV)", ylim=(0, 1))
        axs[1].set_ylabel("directional accuracy")
        sizes = sorted(sizes)
        for ax in axs:
            ax.set(xscale="log", xlabel="training sounds")
            ax.set_xticks(sizes, [f"{n / 1000:.3g}k" if n >= 1000 else str(n) for n in sizes])
            ax.minorticks_off()
        axs[-1].legend()
        fig.tight_layout()
        fig.savefig(FIGURES / "learning_curve.png", dpi=200)
        print("wrote results/figures/learning_curve.png")

    # Main results, gains and verdicts: on TEST, and on TEST2 when the replication has run.
    evaluated = {split: zero_shot_tables(split, suffix, label)
                 for split, (suffix, label) in SPLITS.items()}  # {split: encoders with results}

    # Gap figure.
    gap_files = [e for e in ENCODERS if (RESULTS / f"gap_{e}.csv").exists()]
    if gap_files:
        fig, axs = plt.subplots(1, len(gap_files), figsize=(5 * len(gap_files), 3.5), squeeze=False)
        for ax, enc in zip(axs[0], gap_files, strict=True):
            df = pd.read_csv(RESULTS / f"gap_{enc}.csv")
            for group, rows in df.groupby("group", sort=False):
                ax.hist(rows.nearest_similarity, bins=40, alpha=0.6, density=True, label=group)
            ax.set(title=enc, xlabel="cosine similarity to nearest training audio",
                   ylabel="density")
            ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES / "gap.png", dpi=200)
        print("wrote results/figures/gap.png")

    # B4 vs decoder on the same prompts.
    opt = cfg["optimize"]
    if (RESULTS / "optimize.csv").exists() and opt["encoder"] in evaluated["test"]:
        sub_items = prompts("test", templates=[opt["template"]])
        b4 = pd.read_csv(RESULTS / "optimize.csv")
        # The decoder's rows for the same prompts, re-indexed into the subset's prompt numbers.
        results = pd.read_csv(RESULTS / f"evaluate_{opt['encoder']}.csv")
        template = cfg["templates"].index(opt["template"])
        results = results[results.template == template].copy()
        results["prompt"] = results.groupby(["method", "seed"]).cumcount()

        rows, curve = [], {}
        for budget, b in b4.groupby("budget"):
            s = axis_scores(b, sub_items)
            curve[budget] = {a: summary(s[a]) for a in AXES}
            rows.append({"method": f"B4, {budget} renders", **{a: cell(s[a]) for a in AXES}})
        decoder_lines = {}  # one-shot methods, drawn as horizontal lines in the figure
        for method, label in (("G0", "decoder"), ("G1", "decoder"), ("G3", "decoder"),
                              ("B2", "retrieval")):
            s = axis_scores(results[results.method == method], sub_items)
            decoder_lines[method] = {a: summary(s[a]) for a in AXES}
            rows.append({"method": f"{method} ({label})", **{a: cell(s[a]) for a in AXES}})
        speed = json.loads((RESULTS / "optimize.json").read_text())
        m = speed["machine"]
        write("optimize.md", pd.DataFrame(rows),
              f"Same {len(sub_items)} prompts ('{opt['template']}'). Median time per prompt: "
              f"B4 {speed['b4_seconds_per_prompt_median']:.1f} s "
              f"({speed['render_workers']} render processes), decoder "
              f"{speed['decoder_seconds_per_prompt_median'] * 1000:.1f} ms, B2 "
              f"{speed['b2_seconds_per_prompt_median'] * 1000:.1f} ms. "
              f"Measured on {m['cpu']} ({m['cpu_count']} logical CPUs), {m['gpu']} "
              f"(NVIDIA driver {m['nvidia_driver']}, CUDA {m['cuda']}), PyTorch {m['torch']}, "
              f"Python {m['python']}, in Docker {m['docker']}.")

        fig, axs = plt.subplots(1, len(AXES), figsize=(3.2 * len(AXES), 3), sharey=True)
        budgets = sorted(curve)
        for ax, a in zip(axs, AXES, strict=True):
            # B4 with its 95 % CI as error bars; one-shot methods as lines with shaded CIs.
            b4 = [curve[b][a] for b in budgets]
            ax.errorbar(budgets, [c["accuracy"] for c in b4],
                        yerr=[[c["accuracy"] - c["ci_low"] for c in b4],
                              [c["ci_high"] - c["accuracy"] for c in b4]],
                        fmt="o-", color="black", capsize=3, label="B4", zorder=3)
            for j, (method, value) in enumerate(decoder_lines.items()):
                ax.axhline(value[a]["accuracy"], linestyle="--", label=method, color=f"C{j}")
                ax.axhspan(value[a]["ci_low"], value[a]["ci_high"], color=f"C{j}", alpha=0.08)
            ax.axhline(0.5, color="grey", linewidth=0.8)
            ax.set(title=a, xlabel="renders per prompt", xscale="log")
            ax.set_xticks(budgets, [str(b) for b in budgets])
            ax.minorticks_off()
        axs[0].set_ylabel("directional accuracy")
        fig.legend(*axs[-1].get_legend_handles_labels(), loc="center right")  # outside the data
        fig.tight_layout(rect=(0, 0, 0.93, 1))
        fig.savefig(FIGURES / "budget.png", dpi=200)
        print("wrote results/figures/budget.png")


if __name__ == "__main__":
    main()
