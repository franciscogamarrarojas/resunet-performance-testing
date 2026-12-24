from pathlib import Path

import pandas as pd


# ==================================================
# 1. CONFIGURACIÓN
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

JMETER_FILE = RESULTS_DIR / "performance_results.jtl"
FUNCTIONAL_FILE = RESULTS_DIR / "functional_results.csv"
MONITORING_FILE = RESULTS_DIR / "instance_monitoring.csv"

OUTPUT_FILE = RESULTS_DIR / "consolidated_results.csv"

METRICS = [
    "precision",
    "recall",
    "dice",
    "iou",
    "accuracy"
]


# ==================================================
# 2. CARGAR PERFORMANCE METRICS
# ==================================================

def load_performance_results():

    df = pd.read_csv(
        JMETER_FILE,
        dtype={
            "REQUEST_ID": "string",
            "IMAGE_ID": "string",
            "responseCode": "string"
        }
    )

    df = df.rename(columns={
        "REQUEST_ID": "request_id",
        "IMAGE_ID": "image_id",
        "elapsed": "response_time_ms",
        "Latency": "latency_ms",
        "Connect": "connect_time_ms",
        "allThreads": "active_threads",
        "responseCode": "response_code"
    })

    df["request_start_utc"] = pd.to_datetime(
        df["timeStamp"],
        unit="ms",
        utc=True
    )

    df["test_elapsed_seconds"] = (
        df["request_start_utc"]
        - df["request_start_utc"].min()
    ).dt.total_seconds()

    return df


# ==================================================
# 3. CARGAR FUNCTIONAL PERFORMANCE METRICS
# ==================================================

def load_functional_results():

    df = pd.read_csv(
        FUNCTIONAL_FILE,
        dtype={
            "request_id": "string",
            "image_id": "string"
        }
    )

    if df["request_id"].isna().any():
        raise ValueError(
            "Missing request_id in functional results"
        )

    columns = [
        "request_id",
        "prediction_file",
        "ground_truth_file",
        *METRICS
    ]

    return df[columns]


# ==================================================
# 4. CARGAR INFRASTRUCTURE METRICS
# ==================================================

def load_monitoring_results():

    df = pd.read_csv(MONITORING_FILE)

    # Excluir mediciones fallidas
    df = df[
        df["CollectionError"].fillna("").eq("")
    ].copy()

    df = df.rename(columns={
        "Timestamp": "monitoring_timestamp_utc",
        "EndpointStatus": "endpoint_status",
        "CurrentInstanceCount": "current_instances",
        "DesiredInstanceCount": "desired_instances"
    })

    df["monitoring_timestamp_utc"] = pd.to_datetime(
        df["monitoring_timestamp_utc"],
        utc=True
    )

    columns = [
        "monitoring_timestamp_utc",
        "endpoint_status",
        "current_instances",
        "desired_instances"
    ]

    return df[columns].sort_values(
        "monitoring_timestamp_utc"
    )


# ==================================================
# 5. CONSOLIDAR RESULTADOS
# ==================================================

def main():

    for path in [
        JMETER_FILE,
        FUNCTIONAL_FILE,
        MONITORING_FILE
    ]:

        if not path.is_file():
            raise FileNotFoundError(path)

    performance = load_performance_results()
    functional = load_functional_results()
    monitoring = load_monitoring_results()

    if performance.empty:
        raise ValueError("No JMeter samples found")

    print("Input records")
    print("=" * 60)

    print(f"JMeter samples:       {len(performance)}")
    print(f"Functional results:   {len(functional)}")
    print(f"Monitoring samples:   {len(monitoring)}")

    # Asociar JMeter y métricas funcionales
    consolidated = performance.merge(
        functional,
        on="request_id",
        how="left",
        validate="many_to_one"
    )

    consolidated = consolidated.sort_values(
        "request_start_utc"
    )

    # Asociar mediciones de infraestructura
    consolidated = pd.merge_asof(
        consolidated,
        monitoring,
        left_on="request_start_utc",
        right_on="monitoring_timestamp_utc",
        direction="backward",
        tolerance=pd.Timedelta(seconds=15)
    )

    # ==================================================
    # 6. EXPORTAR RESULTADOS
    # ==================================================

    assert len(consolidated) == len(performance), (
        "Unexpected change in number of samples"
    )

    consolidated.to_csv(
        OUTPUT_FILE,
        index=False,
        float_format="%.8f"
    )

    print("\nConsolidation completed.")
    print(f"Total records: {len(consolidated)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
