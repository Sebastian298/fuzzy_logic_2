# Fuzzy Rule-Based System Project

An educational Python project that simulates a **Mamdani-style fuzzy rule-based system** with two input variables (Temperature, Humidity) and one output variable (Fan Speed). The project demonstrates how linguistic rules map to **fuzzy relations**, and compares **max-min** vs **max-product** fuzzy composition.

## Project Context

Real-world control problems often involve vague concepts such as "cold," "warm," or "high humidity." Classical logic requires exact true/false values, but human reasoning works with degrees of truth. **Fuzzy logic** extends classical logic by allowing partial membership in sets (values between 0 and 1).

This project builds and analyzes fuzzy relations generated from linguistic values. You will:

1. Define membership functions for input and output variables.
2. Encode a complete rule base (all combinations of input linguistic values).
3. Run Mamdani fuzzy inference on crisp inputs.
4. Represent the rule base as a fuzzy relation matrix.
5. Apply max-min and max-product composition and compare the results.

The example models a simple fan controller: given temperature and humidity, the system infers an appropriate fan speed.

## Key Concepts

### Linguistic Values

**Linguistic values** are human-readable labels that describe a variable in natural language instead of numeric form. For example:

| Variable     | Linguistic Values        |
|--------------|--------------------------|
| Temperature  | Cold, Warm, Hot          |
| Humidity     | Low, Medium, High        |
| Fan Speed    | Slow, Medium, Fast       |

Each linguistic value corresponds to a fuzzy set on the variable's numeric universe.

### Membership Functions

A **membership function** assigns a degree of membership μ(x) ∈ [0, 1] to each crisp value x. This project uses simple **triangular** and **trapezoidal** functions:

- **Triangular**: rises to a peak, then falls (e.g., "Warm" temperature).
- **Trapezoidal**: flat top between two points (e.g., "Cold" or "Hot" at the extremes).

Higher membership means the crisp value better matches that linguistic label.

### Fuzzy Rules

A **fuzzy rule** has the form:

```text
IF <antecedent> THEN <consequence>
```

Antecedents combine conditions with **AND** (implemented here with the **min** operator). Example:

```text
IF Temperature is Warm AND Humidity is High THEN Fan Speed is Fast
```

This project includes all 3 × 3 = **9 rules** (every Temperature–Humidity combination).

### Fuzzy Relations

A **fuzzy relation** is a fuzzy set defined on the Cartesian product of two universes. It expresses the strength of association between elements of two sets.

Here, the rule base is mapped to a relation matrix **S**:

- **Rows**: input combinations (Cold+Low, Cold+Medium, …, Hot+High).
- **Columns**: output linguistic values (Slow, Medium, Fast).
- **Values**: 1.0 when a rule maps to that output, 0.0 otherwise.

For the current crisp inputs, a **1 × 9 input relation vector R** holds the firing strength of each input combination. Composing R with S yields output activations for Slow, Medium, and Fast.

### Max-Min Composition

**Max-min composition** combines two fuzzy relations R (m×n) and S (n×p):

```text
T(x, z) = max over y [ min(R(x, y), S(y, z)) ]
```

- **min** is the t-norm (AND operator for combining memberships).
- **max** is the s-norm (OR operator for aggregating over intermediate index y).

Max-min is the standard composition in classical fuzzy relation theory. It is conservative: the result is limited by the smaller of the two memberships being combined.

### Max-Product Composition

**Max-product composition** uses a different t-norm:

```text
T(x, z) = max over y [ R(x, y) * S(y, z) ]
```

- **Product** replaces **min** as the t-norm.
- **max** remains the s-norm.

When both R and S are less than 1.0, the product is typically **smaller** than the minimum, so max-product often yields lower or smoother activations than max-min.

### Mamdani Inference

This project implements a simple **Mamdani** inference pipeline:

1. **Fuzzification** — Convert crisp inputs to membership degrees.
2. **Rule evaluation** — For each rule, compute firing strength = min(Temp membership, Humidity membership).
3. **Implication** — Clip each output membership function at its rule's firing strength.
4. **Aggregation** — Combine clipped outputs with **max**.
5. **Defuzzification** — Compute the **centroid** (center of gravity) of the aggregated output set to obtain a crisp Fan Speed value.

## Rule Base

| # | IF Temperature | AND Humidity | THEN Fan Speed |
|---|----------------|--------------|----------------|
| 1 | Cold           | Low          | Slow           |
| 2 | Cold           | Medium       | Slow           |
| 3 | Cold           | High         | Medium         |
| 4 | Warm           | Low          | Slow           |
| 5 | Warm           | Medium       | Medium         |
| 6 | Warm           | High         | Fast           |
| 7 | Hot            | Low          | Medium         |
| 8 | Hot            | Medium       | Fast           |
| 9 | Hot            | High         | Fast           |

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the example

```bash
python main.py
```

No additional configuration is required.

## Example Input

The default example uses:

- **Temperature** = 32 °C
- **Humidity** = 70 %

You can change these values at the top of the `main()` function in `main.py`.

## How to Interpret the Output

### Console output

The program prints:

1. **Membership degrees** — How much the crisp inputs belong to each linguistic label.
2. **Complete rule base** — All 9 rules in tabular form.
3. **Activated rules** — Each rule's firing strength (rules with strength 0 are inactive).
4. **Aggregated output memberships** — Peak activation per output label after Mamdani inference.
5. **Defuzzified Fan Speed** — Final crisp output from the centroid method.
6. **Fuzzy relation matrix** — The 9×3 rule-base mapping.
7. **Max-min and max-product composition results** — Output activations from each method.
8. **Comparison** — Side-by-side values explaining the difference between composition methods.

### Generated plots (`output/` directory)

| File                         | Description                                      |
|------------------------------|--------------------------------------------------|
| `membership_functions.png`   | Membership functions for all three variables     |
| `fuzzy_relation_matrix.png`| Heatmap of the rule-base relation matrix         |
| `max_min_composition.png`  | Heatmap of max-min composition result            |
| `max_product_composition.png` | Heatmap of max-product composition result     |
| `aggregated_output.png`    | Aggregated fan speed with defuzzified value line |

For the example inputs (Temperature = 32, Humidity = 70):

- Temperature is mostly **Warm** with some **Hot** membership.
- Humidity is mostly **High** with some **Medium** membership.
- Rules involving (Warm, High) and (Hot, High) activate most strongly.
- The defuzzified fan speed should be in the **Fast** range.
- Max-min composition values are typically equal to or higher than max-product values for the same inputs.

## Project Structure

```text
fuzzy_rule_system_project/
├── README.md
├── requirements.txt
└── main.py
```

## Dependencies

- **numpy** — Numerical arrays and membership function evaluation
- **pandas** — Tabular display of rules and relation matrices
- **matplotlib** — Membership function plots and heatmaps

## Learning Notes

- This project intentionally avoids external fuzzy libraries (e.g., scikit-fuzzy) so the mathematics remain visible in the source code.
- Functions are kept simple and procedural for classroom use.
- The relation matrix uses crisp 0/1 entries because each input combination maps to exactly one output label; composition then combines these with graded input activations from fuzzification.

## License

Educational use — feel free to adapt for coursework or self-study.
