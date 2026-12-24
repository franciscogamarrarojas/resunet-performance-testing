from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd
import numpy as np

import consolidate_results as cr


# ==================================================
# 1. CONFIGURACIÓN DE DATOS SINTÉTICOS
# ==================================================

base_time = pd.Timestamp("2026-12-16T23:00:00Z")

request_ids = [
    str(uuid4()) for _ in range(5)
]


def timestamp_ms(seconds):

    timestamp = base_time + pd.Timedelta(
        seconds=seconds
    )

    return timestamp.value // 1_000_000


# ==================================================
# 2. SIMULAR RESULTADOS DE JMETER
# ==================================================

performance = pd.DataFrame({
    "timeStamp": [
        timestamp_ms(s)
        for s in [2, 12, 22, 32, 60]
    ],
    "elapsed": [420, 850, 1700, 3000, 950],
    "Latency": [400, 820, 1650, 2900, 920],
    "Connect": [20, 15, 15, 20, 15],
    "allThreads": [1, 5, 10, 20, 20],
    "responseCode": ["200", "200", "200", "500", "200"],
    "success": [True, True, True, False, True],
    "REQUEST_ID": request_ids,
    "IMAGE_ID": ["18", "35", "51", "22", "18"]
})


# ==================================================
# 3. SIMULAR MÉTRICAS FUNCIONALES
# ==================================================

functional = pd.DataFrame({
    "request_id": [
        request_ids[i] for i in [0, 1, 2, 4]
    ],
    "image_id": ["18", "35", "51", "18"],
    "prediction_file": [
        f"prediction_{i}.png" for i in [0, 1, 2, 4]
    ],
    "ground_truth_file": [
        "18.png", "35.png", "51.png", "18.png"
    ],
    "precision": [0.970, 0.982, 0.951, 0.970],
    "recall": [0.960, 0.974, 0.962, 0.960],
    "dice": [0.965, 0.978, 0.956, 0.965],
    "iou": [0.932, 0.957, 0.916, 0.932],
    "accuracy": [0.986, 0.991, 0.979, 0.986]
})


# ==================================================
# 4. SIMULAR MONITOREO DE SAGEMAKER
# ==================================================

monitoring = pd.DataFrame({
    "Timestamp": [
        (
            base_time + pd.Timedelta(seconds=s)
        ).isoformat()
        for s in [0, 10, 20, 30]
    ],
    "ElapsedSeconds": [0, 10, 20, 30],
    "EndpointStatus": ["InService"] * 4,
    "CurrentInstanceCount": [1, 1, 2, 3],
    "DesiredInstanceCount": [1, 2, 3, 3],
    "CollectionError": [""] * 4
})


# ==================================================
# 5. EJECUTAR CONSOLIDACIÓN EN DIRECTORIO TEMPORAL
# ==================================================

with TemporaryDirectory() as temp_dir:

    root = Path(temp_dir)

    cr.JMETER_FILE = root / "performance_results.jtl"

    cr.FUNCTIONAL_FILE = root / "functional_results.csv"

    cr.MONITORING_FILE = root / "instance_monitoring.csv"

    cr.OUTPUT_FILE = root / "consolidated_results.csv"

    performance.to_csv(
        cr.JMETER_FILE,
        index=False
    )

    functional.to_csv(
        cr.FUNCTIONAL_FILE,
        index=False
    )

    monitoring.to_csv(
        cr.MONITORING_FILE,
        index=False
    )

    cr.main()

    result = pd.read_csv(cr.OUTPUT_FILE)


    # ==============================================
    # 6. VALIDAR RESULTADOS
    # ==============================================

    print("\nConsolidation - Integration Test")
    print("=" * 65)

    assert len(result) == 5

    print("Preserve all JMeter samples: PASS")

    assert result["request_id"].tolist() == request_ids

    print("Request ID traceability: PASS")

    np.testing.assert_allclose(
        result["dice"].to_numpy(),
        [0.965, 0.978, 0.956, np.nan, 0.965],
        equal_nan=True
    )

    print("Functional metrics association: PASS")

    np.testing.assert_allclose(
        result["current_instances"].to_numpy(),
        [1, 1, 2, 3, np.nan],
        equal_nan=True
    )

    print("Current instance count association: PASS")

    np.testing.assert_allclose(
        result["desired_instances"].to_numpy(),
        [1, 2, 3, 3, np.nan],
        equal_nan=True
    )

    print("Desired instance count association: PASS")

    assert pd.isna(result.loc[3, "dice"])

    assert str(result.loc[3, "response_code"]) == "500"

    print("Failed HTTP request preservation: PASS")

    assert pd.isna(result.loc[4, "current_instances"])

    print("15-second monitoring tolerance: PASS")

    assert np.isclose(result.loc[4, "dice"], 0.965)

    print("Independent functional association: PASS")

    print("\nAll consolidation tests passed.")
