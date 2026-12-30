"""Step 2: check the synth before rendering the dataset.

1. Determinism: the same parameters render to the same samples, every time.
2. Each axis' parameters move the axis' metric in the expected direction: sweep one parameter
   from 0 to 1 with the others at 0.5 (or as the axis' `check_with` sets them) and report the
   Spearman correlation with the metric (times the axis' sign, so a positive value is the
   expected direction).

Writes results/check.csv.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from zeroknob import metrics, synth
from zeroknob.config import RESULTS, load_config, save_json


def main() -> None:
    cfg = load_config()
    names = synth.parameter_names()
    sr = cfg["render"]["sample_rate"]

    p = np.full(len(names), 0.5)
    a, b = synth.render_many(np.stack([p, p]))
    identical = bool(np.array_equal(a, b))
    print(f"determinism: two renders identical = {identical}")

    steps = np.linspace(0, 1, 11)
    rows = []
    for axis, spec in cfg["axes"].items():
        for param in spec["params"]:
            P = np.tile(p, (len(steps), 1))
            for other, value in spec.get("check_with", {}).get(param, {}).items():
                P[:, names.index(other)] = value
            P[:, names.index(param)] = steps
            values = [metrics.compute(x, sr)[spec["metric"]] for x in synth.render_many(P)]
            rho = spec["sign"] * spearmanr(steps, values).statistic
            rows.append({"axis": axis, "param": param, "metric": spec["metric"], "rho": rho,
                         "values": " ".join(f"{v:.4g}" for v in values)})
            print(f"{axis:<11} {param:<14} {spec['metric']:<13} rho = {rho:+.2f}")

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "check.csv", index=False)
    save_json(RESULTS / "check.json", {"deterministic": identical,
                                       "all_expected_direction": bool((df.rho > 0).all())})


if __name__ == "__main__":
    main()
