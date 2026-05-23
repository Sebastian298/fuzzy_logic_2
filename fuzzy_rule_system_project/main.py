"""
Educational fuzzy rule-based system with fuzzy relations and composition.

Demonstrates Mamdani inference, rule-base mapping to a fuzzy relation matrix,
and comparison of max-min vs max-product composition.
"""

from __future__ import annotations

import os
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Linguistic labels
# ---------------------------------------------------------------------------

TEMPERATURE_LABELS = ["Cold", "Warm", "Hot"]
HUMIDITY_LABELS = ["Low", "Medium", "High"]
FAN_SPEED_LABELS = ["Slow", "Medium", "Fast"]

# Rule base: (temperature_label, humidity_label) -> fan_speed_label
RULE_BASE: dict[tuple[str, str], str] = {
    ("Cold", "Low"): "Slow",
    ("Cold", "Medium"): "Slow",
    ("Cold", "High"): "Medium",
    ("Warm", "Low"): "Slow",
    ("Warm", "Medium"): "Medium",
    ("Warm", "High"): "Fast",
    ("Hot", "Low"): "Medium",
    ("Hot", "Medium"): "Fast",
    ("Hot", "High"): "Fast",
}

INPUT_COMBINATIONS: list[tuple[str, str]] = [
    (temp, hum)
    for temp in TEMPERATURE_LABELS
    for hum in HUMIDITY_LABELS
]

OUTPUT_DIR = "output"


# ---------------------------------------------------------------------------
# Membership functions
# ---------------------------------------------------------------------------


def triangular_mf(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Triangular membership function with peak at b."""
    left = np.where(x <= a, 0.0, np.where(x >= b, 1.0, (x - a) / (b - a)))
    right = np.where(x <= b, 1.0, np.where(x >= c, 0.0, (c - x) / (c - b)))
    return np.minimum(left, right)


def trapezoidal_mf(
    x: np.ndarray, a: float, b: float, c: float, d: float
) -> np.ndarray:
    """Trapezoidal membership function with flat top between b and c."""
    result = np.zeros_like(x, dtype=float)

    if b > a:
        rising_mask = (x > a) & (x < b)
        result = np.where(rising_mask, (x - a) / (b - a), result)
    result = np.where(x >= b, 1.0, result)
    result = np.where(x <= a, 0.0, result)

    if d > c:
        falling_mask = (x > c) & (x < d)
        falling = np.where(falling_mask, (d - x) / (d - c), 1.0)
        result = np.where((x > c) & (x < d), np.minimum(result, falling), result)
        result = np.where(x >= d, 0.0, result)

    return result


def build_membership_functions(
    x: np.ndarray,
) -> dict[str, dict[str, Callable[[np.ndarray], np.ndarray]]]:
    """Define membership functions for all linguistic variables."""
    return {
        "Temperature": {
            "Cold": lambda values: trapezoidal_mf(values, 0, 0, 10, 25),
            "Warm": lambda values: triangular_mf(values, 15, 25, 35),
            "Hot": lambda values: trapezoidal_mf(values, 30, 40, 50, 50),
        },
        "Humidity": {
            "Low": lambda values: trapezoidal_mf(values, 0, 0, 30, 50),
            "Medium": lambda values: triangular_mf(values, 30, 50, 70),
            "High": lambda values: trapezoidal_mf(values, 50, 70, 100, 100),
        },
        "Fan Speed": {
            "Slow": lambda values: trapezoidal_mf(values, 0, 0, 20, 45),
            "Medium": lambda values: triangular_mf(values, 30, 50, 70),
            "Fast": lambda values: trapezoidal_mf(values, 55, 75, 100, 100),
        },
    }


def fuzzify(
    crisp_value: float,
    labels: list[str],
    membership_functions: dict[str, Callable[[np.ndarray], np.ndarray]],
) -> dict[str, float]:
    """Compute membership degrees for a crisp input."""
    x = np.array([crisp_value], dtype=float)
    return {label: float(mf(x)[0]) for label, mf in membership_functions.items()}


# ---------------------------------------------------------------------------
# Fuzzy inference (Mamdani)
# ---------------------------------------------------------------------------


def evaluate_rules(
    temp_memberships: dict[str, float],
    hum_memberships: dict[str, float],
) -> pd.DataFrame:
    """Evaluate all rules using min for AND; return firing strengths."""
    rows: list[dict[str, object]] = []
    for temp_label, hum_label in INPUT_COMBINATIONS:
        firing_strength = min(
            temp_memberships[temp_label], hum_memberships[hum_label]
        )
        output_label = RULE_BASE[(temp_label, hum_label)]
        rows.append(
            {
                "Temperature": temp_label,
                "Humidity": hum_label,
                "Output (Fan Speed)": output_label,
                "Firing Strength": firing_strength,
            }
        )
    return pd.DataFrame(rows)


def aggregate_output(
    rule_results: pd.DataFrame,
    output_universe: np.ndarray,
    fan_speed_mfs: dict[str, Callable[[np.ndarray], np.ndarray]],
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Aggregate clipped output fuzzy sets using max.
    Returns aggregated membership curve and per-label peak memberships.
    """
    aggregated = np.zeros_like(output_universe, dtype=float)
    label_peaks: dict[str, float] = {label: 0.0 for label in FAN_SPEED_LABELS}

    for _, row in rule_results.iterrows():
        strength = float(row["Firing Strength"])
        if strength <= 0.0:
            continue
        output_label = str(row["Output (Fan Speed)"])
        clipped = np.minimum(strength, fan_speed_mfs[output_label](output_universe))
        aggregated = np.maximum(aggregated, clipped)
        label_peaks[output_label] = max(label_peaks[output_label], strength)

    return aggregated, label_peaks


def centroid_defuzzify(x: np.ndarray, membership: np.ndarray) -> float:
    """Defuzzify using the centroid (center of gravity) method."""
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    total_area = float(integrate(membership, x))
    if total_area == 0.0:
        return float(np.mean(x))
    moment = float(integrate(x * membership, x))
    return moment / total_area


# ---------------------------------------------------------------------------
# Fuzzy relations and composition
# ---------------------------------------------------------------------------


def build_fuzzy_relation_matrix() -> pd.DataFrame:
    """
    Map the rule base to a fuzzy relation matrix.

    Rows: input linguistic combinations (Temperature, Humidity).
    Columns: output linguistic values (Fan Speed).
    Values: 1.0 when a rule maps to that output, else 0.0.
    """
    row_labels = [f"{t}, {h}" for t, h in INPUT_COMBINATIONS]
    matrix = np.zeros((len(row_labels), len(FAN_SPEED_LABELS)), dtype=float)

    for row_index, (temp_label, hum_label) in enumerate(INPUT_COMBINATIONS):
        output_label = RULE_BASE[(temp_label, hum_label)]
        col_index = FAN_SPEED_LABELS.index(output_label)
        matrix[row_index, col_index] = 1.0

    return pd.DataFrame(matrix, index=row_labels, columns=FAN_SPEED_LABELS)


def build_input_relation_vector(
    rule_results: pd.DataFrame,
) -> np.ndarray:
    """Build a 1 x n relation from current input activations (firing strengths)."""
    return rule_results["Firing Strength"].to_numpy(dtype=float).reshape(1, -1)


def max_min_composition(r_matrix: np.ndarray, s_matrix: np.ndarray) -> np.ndarray:
    """
    Max-min composition: T(x, z) = max_y min(R(x, y), S(y, z)).

    R shape: (m, n), S shape: (n, p), result shape: (m, p).
    """
    m_rows, n_cols_r = r_matrix.shape
    n_rows_s, p_cols = s_matrix.shape
    if n_cols_r != n_rows_s:
        raise ValueError("Inner dimensions of R and S must match for composition.")

    result = np.zeros((m_rows, p_cols), dtype=float)
    for i in range(m_rows):
        for k in range(p_cols):
            values = [
                min(r_matrix[i, j], s_matrix[j, k]) for j in range(n_cols_r)
            ]
            result[i, k] = max(values) if values else 0.0
    return result


def max_product_composition(r_matrix: np.ndarray, s_matrix: np.ndarray) -> np.ndarray:
    """
    Max-product composition: T(x, z) = max_y (R(x, y) * S(y, z)).

    Uses product t-norm instead of min; aggregation still uses max (s-norm).
    """
    m_rows, n_cols_r = r_matrix.shape
    n_rows_s, p_cols = s_matrix.shape
    if n_cols_r != n_rows_s:
        raise ValueError("Inner dimensions of R and S must match for composition.")

    result = np.zeros((m_rows, p_cols), dtype=float)
    for i in range(m_rows):
        for k in range(p_cols):
            values = [r_matrix[i, j] * s_matrix[j, k] for j in range(n_cols_r)]
            result[i, k] = max(values) if values else 0.0
    return result


def rules_dataframe() -> pd.DataFrame:
    """Return the complete rule base as a readable DataFrame."""
    rows = [
        {
            "Rule": index + 1,
            "IF Temperature": temp,
            "AND Humidity": hum,
            "THEN Fan Speed": RULE_BASE[(temp, hum)],
        }
        for index, (temp, hum) in enumerate(INPUT_COMBINATIONS)
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_membership_functions(
    membership_functions: dict[str, dict[str, Callable[[np.ndarray], np.ndarray]]],
    output_path: str,
) -> None:
    """Plot membership functions for Temperature, Humidity, and Fan Speed."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    settings = [
        ("Temperature", np.linspace(0, 50, 500), "Temperature (°C)", "Degree of Membership"),
        ("Humidity", np.linspace(0, 100, 500), "Humidity (%)", ""),
        ("Fan Speed", np.linspace(0, 100, 500), "Fan Speed", ""),
    ]

    for ax, (variable, universe, x_label, y_label) in zip(axes, settings):
        for label, mf in membership_functions[variable].items():
            ax.plot(universe, mf(universe), label=label, linewidth=2)
        ax.set_title(f"{variable} Membership Functions")
        ax.set_xlabel(x_label)
        if y_label:
            ax.set_ylabel(y_label)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(
    data: pd.DataFrame,
    title: str,
    output_path: str,
    cmap: str = "YlOrRd",
) -> None:
    """Plot a matrix as a heatmap."""
    fig, ax = plt.subplots(figsize=(6, max(4, 0.45 * len(data.index))))
    im = ax.imshow(data.values, aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0)

    ax.set_xticks(range(len(data.columns)))
    ax.set_xticklabels(data.columns)
    ax.set_yticks(range(len(data.index)))
    ax.set_yticklabels(data.index)
    ax.set_title(title)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(
                j,
                i,
                f"{data.values[i, j]:.3f}",
                ha="center",
                va="center",
                color="black",
                fontsize=8,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_aggregated_output(
    output_universe: np.ndarray,
    aggregated: np.ndarray,
    defuzzified_value: float,
    output_path: str,
) -> None:
    """Plot aggregated output membership with defuzzified value marker."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(output_universe, aggregated, color="steelblue", linewidth=2, label="Aggregated output")
    ax.axvline(
        defuzzified_value,
        color="crimson",
        linestyle="--",
        linewidth=2,
        label=f"Defuzzified = {defuzzified_value:.2f}",
    )
    ax.fill_between(output_universe, aggregated, alpha=0.25, color="steelblue")
    ax.set_title("Aggregated Fan Speed Membership (Mamdani Inference)")
    ax.set_xlabel("Fan Speed")
    ax.set_ylabel("Degree of Membership")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------


def print_section(title: str) -> None:
    """Print a formatted section header."""
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main() -> None:
    """Run the fuzzy rule-based system example."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Example crisp inputs
    temperature_crisp = 32.0
    humidity_crisp = 70.0

    temp_universe = np.linspace(0, 50, 500)
    hum_universe = np.linspace(0, 100, 500)
    fan_universe = np.linspace(0, 100, 500)

    membership_functions = build_membership_functions(temp_universe)

    temp_mfs = membership_functions["Temperature"]
    hum_mfs = membership_functions["Humidity"]
    fan_mfs = membership_functions["Fan Speed"]

    print_section("FUZZY RULE-BASED SYSTEM EXAMPLE")
    print(f"Crisp inputs: Temperature = {temperature_crisp}, Humidity = {humidity_crisp}")

    # 1. Fuzzification
    temp_memberships = fuzzify(temperature_crisp, TEMPERATURE_LABELS, temp_mfs)
    hum_memberships = fuzzify(humidity_crisp, HUMIDITY_LABELS, hum_mfs)

    print_section("MEMBERSHIP DEGREES - TEMPERATURE")
    for label, degree in temp_memberships.items():
        print(f"  {label:6s}: {degree:.4f}")

    print_section("MEMBERSHIP DEGREES - HUMIDITY")
    for label, degree in hum_memberships.items():
        print(f"  {label:6s}: {degree:.4f}")

    # 2. Rule base
    print_section("COMPLETE RULE BASE")
    rules_df = rules_dataframe()
    print(rules_df.to_string(index=False))

    # 3. Rule evaluation
    rule_results = evaluate_rules(temp_memberships, hum_memberships)
    print_section("ACTIVATED RULES AND FIRING STRENGTHS")
    print(rule_results.to_string(index=False))

    activated = rule_results[rule_results["Firing Strength"] > 0.0]
    print(f"\nRules with non-zero activation: {len(activated)} of {len(rule_results)}")

    # 4. Aggregation and defuzzification
    aggregated, label_peaks = aggregate_output(rule_results, fan_universe, fan_mfs)
    defuzzified_fan_speed = centroid_defuzzify(fan_universe, aggregated)

    print_section("AGGREGATED OUTPUT MEMBERSHIP VALUES (peak per label)")
    for label, peak in label_peaks.items():
        print(f"  {label:6s}: {peak:.4f}")

    print_section("DEFUZZIFIED FAN SPEED (centroid method)")
    print(f"  Fan Speed = {defuzzified_fan_speed:.2f}")

    # 5. Fuzzy relation matrix
    relation_matrix = build_fuzzy_relation_matrix()
    print_section("FUZZY RELATION MATRIX (rule base mapping)")
    print(relation_matrix.to_string())

    # 6. Composition: input activations composed with rule relation
    input_relation = build_input_relation_vector(rule_results)
    s_matrix = relation_matrix.values

    max_min_result = max_min_composition(input_relation, s_matrix)
    max_product_result = max_product_composition(input_relation, s_matrix)

    max_min_df = pd.DataFrame(
        max_min_result, index=["Current Input"], columns=FAN_SPEED_LABELS
    )
    max_product_df = pd.DataFrame(
        max_product_result, index=["Current Input"], columns=FAN_SPEED_LABELS
    )

    print_section("MAX-MIN COMPOSITION RESULT")
    print("Formula: T(x, z) = max_y min(R(x, y), S(y, z))")
    print(max_min_df.to_string())

    print_section("MAX-PRODUCT COMPOSITION RESULT")
    print("Formula: T(x, z) = max_y (R(x, y) * S(y, z))")
    print(max_product_df.to_string())

    print_section("COMPOSITION COMPARISON")
    print(
        "Max-min composition uses the minimum operator as the t-norm when "
        "combining relation memberships. This produces a conservative (often "
        "higher) activation because min(R, S) stays close to the smaller value."
    )
    print(
        "Max-product composition multiplies memberships (product t-norm), so "
        "combined values are typically lower or smoother when both inputs are "
        "less than 1.0."
    )
    print(
        "\nNote: When S contains crisp 0/1 rule mappings, min(r, 1) equals "
        "r * 1, so both methods return the same output activations. The "
        "difference appears when both relations carry graded (partial) values."
    )
    print("\nSide-by-side output activations:")
    comparison = pd.DataFrame(
        {
            "Max-Min": max_min_df.iloc[0],
            "Max-Product": max_product_df.iloc[0],
        }
    )
    print(comparison.to_string())

    # Illustrative example with graded relations to highlight method differences
    print_section("SOFT-RELATION COMPOSITION EXAMPLE (illustrative)")
    r_soft = np.array([[0.8, 0.4, 0.2], [0.3, 0.7, 0.5]])
    s_soft = np.array([[0.9, 0.1], [0.6, 0.5], [0.2, 0.8]])
    soft_max_min = max_min_composition(r_soft, s_soft)
    soft_max_product = max_product_composition(r_soft, s_soft)
    soft_min_df = pd.DataFrame(soft_max_min, index=["Row 1", "Row 2"], columns=["Col 1", "Col 2"])
    soft_prod_df = pd.DataFrame(
        soft_max_product, index=["Row 1", "Row 2"], columns=["Col 1", "Col 2"]
    )
    print("R (soft relation, 2x3):")
    print(pd.DataFrame(r_soft, index=["Row 1", "Row 2"], columns=["Y1", "Y2", "Y3"]).to_string())
    print("\nS (soft relation, 3x2):")
    print(pd.DataFrame(s_soft, index=["Y1", "Y2", "Y3"], columns=["Z1", "Z2"]).to_string())
    print("\nMax-min result (2x2):")
    print(soft_min_df.to_string())
    print("\nMax-product result (2x2):")
    print(soft_prod_df.to_string())
    print(
        "\nWith graded memberships, max-product values are lower than or equal "
        "to max-min values (e.g., min(0.8, 0.9)=0.8 vs 0.8*0.9=0.72)."
    )

    # 7. Visualizations
    print_section("GENERATING PLOTS")
    plot_membership_functions(
        membership_functions,
        os.path.join(OUTPUT_DIR, "membership_functions.png"),
    )
    plot_heatmap(
        relation_matrix,
        "Fuzzy Relation Matrix (Rule Base)",
        os.path.join(OUTPUT_DIR, "fuzzy_relation_matrix.png"),
        cmap="Blues",
    )
    plot_heatmap(
        max_min_df,
        "Max-Min Composition Result",
        os.path.join(OUTPUT_DIR, "max_min_composition.png"),
    )
    plot_heatmap(
        max_product_df,
        "Max-Product Composition Result",
        os.path.join(OUTPUT_DIR, "max_product_composition.png"),
    )
    plot_aggregated_output(
        fan_universe,
        aggregated,
        defuzzified_fan_speed,
        os.path.join(OUTPUT_DIR, "aggregated_output.png"),
    )

    print("Saved plots to the 'output/' directory:")
    for filename in sorted(os.listdir(OUTPUT_DIR)):
        if filename.endswith(".png"):
            print(f"  - output/{filename}")


if __name__ == "__main__":
    main()
