"""
Dataset Generator & Rule Accuracy Analyzer
===========================================
Generates a 1×8 frequency vector (like case1 in the Accuracies file) and
computes empirical accuracy for every possible rule.

Usage:  streamlit run app.py
"""

import itertools
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import minimize

# ──────────────────────────────────────────────
# Case‑1 structure (var1, var2, _, outcome)
# Each row is a unique (var1, var2, outcome) realization.
# ──────────────────────────────────────────────
CASE1 = np.array([
    [0, 0, 0, 0],  # row 0: var1=0 var2=0 outcome=0
    [0, 0, 0, 1],  # row 1: var1=0 var2=0 outcome=1
    [0, 1, 0, 0],  # row 2: var1=0 var2=1 outcome=0
    [0, 1, 0, 1],  # row 3: var1=0 var2=1 outcome=1
    [1, 1, 0, 0],  # row 4: var1=1 var2=1 outcome=0
    [1, 1, 0, 1],  # row 5: var1=1 var2=1 outcome=1
    [1, 0, 0, 0],  # row 6: var1=1 var2=0 outcome=0
    [1, 0, 0, 1],  # row 7: var1=1 var2=0 outcome=1
])

# Pair labels in case1 row order
PAIR_LABELS = ["(0,0)", "(0,1)", "(1,1)", "(1,0)"]
PAIR_INDICES = {
    (0, 0): (0, 1),  # rows 0,1
    (0, 1): (2, 3),  # rows 2,3
    (1, 1): (4, 5),  # rows 4,5
    (1, 0): (6, 7),  # rows 6,7
}


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def freq_from_params(N, cond_probs, pair_weight_ranges):
    """
    Build an integer 1×8 frequency vector that:
      • sums to exactly N
      • respects P(outcome=1 | var1, var2) as closely as possible
      • distributes observations across the four (var1,var2) groups
        using the midpoint of each pair's weight range.

    pair_weight_ranges[i] = (lo, hi) fraction of N for i‑th (var1,var2) pair
    cond_probs[(v1,v2)] = P(outcome=1 | var1=v1, var2=v2)
    """
    freq = np.zeros(8, dtype=float)
    pairs = [(0, 0), (0, 1), (1, 1), (1, 0)]

    # Use midpoints, then normalise so they sum to 1
    mids = [(lo + hi) / 2 for lo, hi in pair_weight_ranges]
    mid_sum = sum(mids)
    weights = [m / mid_sum for m in mids] if mid_sum > 0 else [0.25] * 4

    for pair, w in zip(pairs, weights):
        n_pair = N * w
        p1 = cond_probs[pair]
        r0, r1 = PAIR_INDICES[pair]
        freq[r1] = n_pair * p1        # outcome=1
        freq[r0] = n_pair * (1 - p1)  # outcome=0

    # Round to integers that still sum to N
    freq_int = smart_round(freq, N)
    return freq_int


def smart_round(vals, target_sum):
    """Largest‑remainder rounding so integers sum to target_sum."""
    floors = np.floor(vals).astype(int)
    remainders = vals - floors
    deficit = int(target_sum - floors.sum())
    indices = np.argsort(-remainders)
    for i in range(deficit):
        floors[indices[i]] += 1
    return floors


def build_dataframe(freq):
    """Expand freq into an observation‑level DataFrame."""
    x1 = CASE1[:, 0]
    x2 = CASE1[:, 1]
    z = CASE1[:, 3]
    rows = []
    for i, f in enumerate(freq):
        for _ in range(f):
            rows.append([x1[i], x2[i], z[i]])
    df = pd.DataFrame(rows, columns=["x1", "x2", "z"])
    return df


def evaluate_rule(df, pred_fn):
    """Fraction of rows where pred_fn(row) == z."""
    if len(df) == 0:
        return np.nan
    pred = df.apply(pred_fn, axis=1)
    return (pred == df["z"]).mean()


def all_rules(df):
    """Return a dict {rule_name: accuracy} for every 1‑var and 2‑var rule."""
    rules = {}

    # 1‑variable rules
    for var in ["x1", "x2"]:
        for val in [0, 1]:
            for pred_z in [0, 1]:
                def make_rule(v, vl, pz):
                    return lambda row, v=v, vl=vl, pz=pz: (
                        pz if row[v] == vl else 1 - pz
                    )
                rname = f"{var}={val} → z={pred_z}, else z={1-pred_z}"
                rules[rname] = evaluate_rule(df, make_rule(var, val, pred_z))

    # 2‑variable rules: every mapping (x1,x2)→z
    for mapping in itertools.product([0, 1], repeat=4):
        def make_rule(m):
            return lambda row, m=m: m[int(row["x1"]) * 2 + int(row["x2"])]
        rname = (
            f"(0,0)→{mapping[0]}  (0,1)→{mapping[1]}  "
            f"(1,0)→{mapping[2]}  (1,1)→{mapping[3]}"
        )
        rules[rname] = evaluate_rule(df, make_rule(mapping))

    return rules


# ──────────────────────────────────────────────
# Accuracy‑constrained optimiser
# ──────────────────────────────────────────────
def solve_freq_with_accuracy_constraints(
    N, cond_probs, pair_weight_ranges, accuracy_specs
):
    """
    Find an integer freq vector (length 8, summing to N) that:
      1. Keeps P(outcome=1|var1,var2) as close as possible to cond_probs
      2. Keeps each pair's share of N within its specified [lo, hi] range
      3. Keeps specified rule accuracies as close as possible to targets

    pair_weight_ranges: list of (lo, hi) tuples – allowed fraction of N
                        for each (var1,var2) pair.
    accuracy_specs: list of dicts with keys
        var1, var2, pred_z, target_accuracy

    Returns freq (int array length 8).
    """
    pairs = [(0, 0), (0, 1), (1, 1), (1, 0)]

    # --- Build the baseline from midpoints of weight ranges ---
    mids = [(lo + hi) / 2 for lo, hi in pair_weight_ranges]
    mid_sum = sum(mids)
    mid_weights = [m / mid_sum for m in mids] if mid_sum > 0 else [0.25] * 4

    baseline = np.zeros(8, dtype=float)
    for pair, w in zip(pairs, mid_weights):
        n_pair = N * w
        p1 = cond_probs[pair]
        r0, r1 = PAIR_INDICES[pair]
        baseline[r1] = n_pair * p1
        baseline[r0] = n_pair * (1 - p1)

    if not accuracy_specs:
        return smart_round(baseline, N)

    # --- Optimise ---
    # Decision variable: 8 real‑valued frequencies
    def objective(f):
        # Penalty 1: deviation from target conditional probs
        loss_cond = 0.0
        for pair in pairs:
            r0, r1 = PAIR_INDICES[pair]
            n_pair = f[r0] + f[r1]
            if n_pair > 0:
                empirical_p1 = f[r1] / n_pair
            else:
                empirical_p1 = 0.5
            target_p1 = cond_probs[pair]
            loss_cond += (empirical_p1 - target_p1) ** 2

        # Penalty 2: accuracy constraints
        loss_acc = 0.0
        df_tmp = build_dataframe(smart_round(np.maximum(f, 0), N))
        if len(df_tmp) > 0:
            for spec in accuracy_specs:
                v1, v2, pz, target_acc = (
                    spec["var1"], spec["var2"], spec["pred_z"], spec["target_accuracy"]
                )
                def rule_fn(row, v1=v1, v2=v2, pz=pz):
                    if row["x1"] == v1 and row["x2"] == v2:
                        return pz
                    else:
                        return 1 - pz
                acc = evaluate_rule(df_tmp, rule_fn)
                if not np.isnan(acc):
                    loss_acc += (acc - target_acc) ** 2

        return 10 * loss_cond + 50 * loss_acc

    x0 = baseline.copy()
    bounds = [(0, N)] * 8

    # Hard constraints
    from scipy.optimize import LinearConstraint

    # 1) Sum of all frequencies == N
    A_eq = np.ones((1, 8))
    constraints = [LinearConstraint(A_eq, N, N)]

    # 2) Each pair's share of N within [lo, hi]
    for idx, pair in enumerate(pairs):
        r0, r1 = PAIR_INDICES[pair]
        lo, hi = pair_weight_ranges[idx]
        A_pair = np.zeros(8)
        A_pair[r0] = 1.0
        A_pair[r1] = 1.0
        constraints.append(LinearConstraint(A_pair.reshape(1, -1),
                                            lo * N, hi * N))

    res = minimize(objective, x0, bounds=bounds, constraints=constraints,
                   method="SLSQP", options={"maxiter": 2000, "ftol": 1e-12})

    freq_opt = np.maximum(res.x, 0)
    return smart_round(freq_opt, N)


# ══════════════════════════════════════════════
# STREAMLIT UI
# ══════════════════════════════════════════════
def main():
    st.set_page_config(page_title="Dataset Generator", layout="wide")
    st.title("📊 Dataset Generator & Rule Accuracy Analyzer")
    st.markdown(
        "Generate a **1×8 frequency vector** (case1 format) and compute "
        "empirical accuracy of all classification rules."
    )

    # ── Sidebar: global parameters ────────────────
    st.sidebar.header("⚙️ Global Parameters")
    N = st.sidebar.number_input("Total observations N", min_value=4, max_value=10000, value=28, step=1)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Pair weight ranges  (fraction of N)")
    st.sidebar.caption(
        "Specify the allowed **min–max** share of observations for each "
        "(var1, var2) group. The optimiser is free to choose any value "
        "within the range."
    )
    w00_range = st.sidebar.slider("w(0,0) range", 0.0, 1.0, (0.15, 0.35), 0.01)
    w01_range = st.sidebar.slider("w(0,1) range", 0.0, 1.0, (0.15, 0.35), 0.01)
    w11_range = st.sidebar.slider("w(1,1) range", 0.0, 1.0, (0.15, 0.35), 0.01)
    w10_range = st.sidebar.slider("w(1,0) range", 0.0, 1.0, (0.15, 0.35), 0.01)
    pair_weight_ranges = [w00_range, w01_range, w11_range, w10_range]

    # Feasibility check: can the ranges sum to 1?
    lo_sum = sum(r[0] for r in pair_weight_ranges)
    hi_sum = sum(r[1] for r in pair_weight_ranges)
    if lo_sum > 1.0:
        st.sidebar.error(
            f"⚠️ The minimum weights already sum to {lo_sum:.2f} (> 1). "
            "Lower some minimums so a feasible solution exists."
        )
    elif hi_sum < 1.0:
        st.sidebar.error(
            f"⚠️ The maximum weights only sum to {hi_sum:.2f} (< 1). "
            "Raise some maximums so a feasible solution exists."
        )

    # ── Main area: conditional probabilities ──────
    st.header("1️⃣  Conditional Probabilities  P(outcome=1 | var1, var2)")
    st.caption("Set the theoretical benchmark for each (var1, var2) pair.")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        p00 = st.slider("P(z=1 | 0,0)", 0.0, 1.0, 0.14, 0.01, key="p00")
    with col2:
        p01 = st.slider("P(z=1 | 0,1)", 0.0, 1.0, 0.00, 0.01, key="p01")
    with col3:
        p11 = st.slider("P(z=1 | 1,1)", 0.0, 1.0, 0.92, 0.01, key="p11")
    with col4:
        p10 = st.slider("P(z=1 | 1,0)", 0.0, 1.0, 0.40, 0.01, key="p10")

    cond_probs = {(0, 0): p00, (0, 1): p01, (1, 1): p11, (1, 0): p10}

    # ── Accuracy constraints ──────────────────────
    st.header("2️⃣  Accuracy Constraints (optional)")
    st.caption(
        'Specify rules of the form "given var1=a AND var2=b → predict outcome = 0 or 1" '
        "and the desired overall accuracy (fraction correct across **all** observations)."
    )
    num_constraints = st.number_input(
        "Number of accuracy constraints", min_value=0, max_value=8, value=0, step=1
    )
    accuracy_specs = []
    for k in range(int(num_constraints)):
        st.markdown(f"**Constraint {k+1}**")
        cc1, cc2, cc3, cc4 = st.columns(4)
        with cc1:
            av1 = st.selectbox(f"var1 (C{k+1})", [0, 1], key=f"av1_{k}")
        with cc2:
            av2 = st.selectbox(f"var2 (C{k+1})", [0, 1], key=f"av2_{k}")
        with cc3:
            apz = st.selectbox(f"predict z (C{k+1})", [0, 1], key=f"apz_{k}")
        with cc4:
            atacc = st.slider(
                f"target accuracy (C{k+1})", 0.0, 1.0, 0.75, 0.01, key=f"atacc_{k}"
            )
        accuracy_specs.append(
            {"var1": av1, "var2": av2, "pred_z": apz, "target_accuracy": atacc}
        )

    # ── Generate ──────────────────────────────────
    st.markdown("---")
    if st.button("🚀 Generate Dataset", type="primary"):
        with st.spinner("Optimising frequencies…"):
            freq = solve_freq_with_accuracy_constraints(
                N, cond_probs, pair_weight_ranges, accuracy_specs
            )

        # ── Results ───────────────────────────────
        st.header("3️⃣  Generated Frequency Vector")
        freq_df = pd.DataFrame({
            "Row": [f"row {i}" for i in range(8)],
            "var1": CASE1[:, 0],
            "var2": CASE1[:, 1],
            "outcome": CASE1[:, 3],
            "freq": freq,
        })
        st.dataframe(freq_df, use_container_width=True)
        st.code(f"freq = np.array({list(freq)})", language="python")

        # Empirical conditional probs & weights
        st.subheader("Empirical vs Target Conditional Probabilities & Weights")
        emp_rows = []
        pairs = [(0, 0), (0, 1), (1, 1), (1, 0)]
        for idx, pair in enumerate(pairs):
            r0, r1 = PAIR_INDICES[pair]
            n_pair = freq[r0] + freq[r1]
            emp_p1 = freq[r1] / n_pair if n_pair > 0 else np.nan
            emp_w = n_pair / N
            lo, hi = pair_weight_ranges[idx]
            emp_rows.append({
                "(var1,var2)": str(pair),
                "n_pair": int(n_pair),
                "Weight range": f"[{lo:.2f}, {hi:.2f}]",
                "Empirical weight": f"{emp_w:.4f}",
                "Target P(z=1|·)": f"{cond_probs[pair]:.2f}",
                "Empirical P(z=1|·)": f"{emp_p1:.4f}" if not np.isnan(emp_p1) else "—",
            })
        st.table(pd.DataFrame(emp_rows))

        # ── All rule accuracies ───────────────────
        st.header("4️⃣  Empirical Accuracy of All Rules")
        st.caption(
            "Mapping index for 2-var rules: (0,0) (0,1) (1,0) (1,1)"
        )
        df = build_dataframe(freq)
        rules = all_rules(df)
        rules_df = (
            pd.DataFrame(
                [{"Rule": k, "Accuracy": v} for k, v in rules.items()]
            )
            .sort_values("Accuracy", ascending=False)
            .reset_index(drop=True)
        )
        st.dataframe(rules_df, use_container_width=True, height=600)

        # Highlight constrained rules
        if accuracy_specs:
            st.subheader("Constrained‑Rule Check")
            check_rows = []
            for spec in accuracy_specs:
                v1, v2, pz = spec["var1"], spec["var2"], spec["pred_z"]
                target_acc = spec["target_accuracy"]
                def rule_fn(row, v1=v1, v2=v2, pz=pz):
                    if row["x1"] == v1 and row["x2"] == v2:
                        return pz
                    else:
                        return 1 - pz
                emp_acc = evaluate_rule(df, rule_fn)
                check_rows.append({
                    "Rule": f"var1={v1}, var2={v2} → z={pz}",
                    "Target Accuracy": f"{target_acc:.2%}",
                    "Empirical Accuracy": f"{emp_acc:.2%}" if not np.isnan(emp_acc) else "—",
                    "Δ": f"{abs(emp_acc - target_acc):.4f}" if not np.isnan(emp_acc) else "—",
                })
            st.table(pd.DataFrame(check_rows))

        # Unconditional accuracy
        st.metric("Unconditional accuracy (predict z=1 always)", f"{df['z'].mean():.4f}")


if __name__ == "__main__":
    main()
