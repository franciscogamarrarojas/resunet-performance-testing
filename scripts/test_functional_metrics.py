import numpy as np

from evaluate_predictions import calculate_metrics


# ==================================================
# 1. MÁSCARAS SINTÉTICAS
# ==================================================

ground_truth = np.array([
    [1, 1, 0, 0],
    [1, 1, 0, 0],
    [1, 1, 0, 0],
    [1, 1, 0, 0]
], dtype=bool)

prediction = np.array([
    [1, 1, 0, 0],
    [1, 1, 1, 0],
    [1, 0, 0, 0],
    [1, 0, 1, 0]
], dtype=bool)


# ==================================================
# 2. RESULTADOS ESPERADOS
# ==================================================

expected = {
    "precision": 0.75,
    "recall": 0.75,
    "dice": 0.75,
    "iou": 0.60,
    "accuracy": 0.75
}


# ==================================================
# 3. VALIDACIÓN DE MÉTRICAS
# ==================================================

results = calculate_metrics(
    ground_truth,
    prediction
)

print("Functional Performance Metrics - Unit Test")
print("=" * 65)

for metric, expected_value in expected.items():

    actual_value = results[metric]

    assert np.isclose(actual_value, expected_value), (
        f"{metric}: expected {expected_value}, "
        f"obtained {actual_value}"
    )

    print(
        f"{metric:12s} | "
        f"Expected: {expected_value:.4f} | "
        f"Actual: {actual_value:.4f} | PASS"
    )


# ==================================================
# 4. VALIDACIÓN DE PREDICCIÓN PERFECTA
# ==================================================

perfect_results = calculate_metrics(
    ground_truth,
    ground_truth
)

for metric, value in perfect_results.items():

    assert np.isclose(value, 1.0), (
        f"Perfect prediction failed: {metric}"
    )

print("\nPerfect prediction test: PASS")


# ==================================================
# 5. VALIDACIÓN DE DIMENSIONES INCORRECTAS
# ==================================================

try:

    calculate_metrics(
        ground_truth,
        np.zeros((2, 2), dtype=bool)
    )

except ValueError:

    print("Shape mismatch test: PASS")

else:

    raise AssertionError(
        "Shape mismatch was not detected"
    )


print("\nAll functional metric tests passed.")
