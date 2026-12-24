from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "charts"
OUTPUT.mkdir(exist_ok=True)

df = pd.read_csv(
    RESULTS / "consolidated_results.csv",
    low_memory=False
)

INTERVAL = 10

# Agrupación temporal cada 10 segundos
df["interval"] = (
    df["test_elapsed_seconds"] // INTERVAL
).astype(int) * INTERVAL

df["failed"] = (
    df["success"].astype(str).str.lower() != "true"
).astype(int)

grouped = df.groupby("interval")

summary = grouped.agg(
    requests=("request_id", "count"),
    avg_response_ms=("response_time_ms", "mean"),
    p90_response_ms=(
        "response_time_ms",
        lambda x: x.quantile(0.90)
    ),
    error_rate=("failed", "mean"),
    precision=("precision", "mean"),
    recall=("recall", "mean"),
    accuracy=("accuracy", "mean"),
    dice=("dice", "mean"),
    iou=("iou", "mean"),
    current_instances=("current_instances", "last"),
    desired_instances=("desired_instances", "last"),
    active_threads=("active_threads", "max")
)

summary["throughput"] = summary["requests"] / INTERVAL
summary["error_rate"] *= 100

metrics = ["precision", "recall", "accuracy", "dice", "iou"]
summary[metrics] *= 100

summary["minutes"] = summary.index / 60

# Identificar el primer scale-out observado
scaled = df[df["current_instances"] >= 2]

scale_out = (
    scaled["test_elapsed_seconds"].min() / 60
    if not scaled.empty else None
)

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 17,
    "axes.labelsize": 12,
    "legend.fontsize": 11
})


def create_chart(title, ylabel, series, filename,
                 step=False, integer=False, ylim=None):

    fig, ax = plt.subplots(figsize=(16, 6))

    for column, label in series.items():
        if step:
            ax.step(
                summary["minutes"],
                summary[column],
                where="post",
                label=label,
                linewidth=2
            )
        else:
            ax.plot(
                summary["minutes"],
                summary[column],
                label=label,
                linewidth=2
            )

    if scale_out is not None:
        ax.axvline(
            scale_out,
            linestyle="--",
            linewidth=1.5,
            label="Scale-out observed"
        )

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Elapsed Time (minutes)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, max(20, summary["minutes"].max()))
    ax.set_xticks(range(0, 21, 2))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    if integer:
        ax.yaxis.set_major_locator(
            MaxNLocator(integer=True)
        )

    if ylim:
        ax.set_ylim(*ylim)

    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=200)
    plt.close(fig)

    print(f"Generated: {filename}")


# 1. Response Time
create_chart(
    "Performance Metrics - Response Time",
    "Response Time (ms)",
    {
        "avg_response_ms": "Average",
        "p90_response_ms": "P90"
    },
    "01_response_time.png"
)

# 2. Throughput
create_chart(
    "Performance Metrics - Throughput",
    "Requests / second",
    {"throughput": "Throughput"},
    "02_throughput.png"
)

# 3. Error Rate
create_chart(
    "Performance Metrics - Error Rate",
    "Error Rate (%)",
    {"error_rate": "Error Rate"},
    "03_error_rate.png"
)

# 4. Functional Performance Metrics
create_chart(
    "Functional Performance Metrics - ResUNet",
    "Metric (%)",
    {
        "precision": "Precision",
        "recall": "Recall",
        "accuracy": "Accuracy",
        "dice": "Dice",
        "iou": "IoU"
    },
    "04_functional_metrics.png",
    ylim=(0, 100)
)

# 5. Auto Scaling
create_chart(
    "Amazon SageMaker - Auto Scaling",
    "GPU Instances",
    {
        "current_instances": "Current Instances",
        "desired_instances": "Desired Instances"
    },
    "05_auto_scaling.png",
    step=True,
    integer=True,
    ylim=(0, 3.5)
)

# 6. Concurrent Users
create_chart(
    "Apache JMeter - Concurrent Users",
    "Active Threads",
    {"active_threads": "Concurrent Users"},
    "06_concurrent_users.png",
    step=True,
    integer=True
)

summary.to_csv(OUTPUT / "aggregated_results_10s.csv")

print("\nAll charts generated successfully.")
print(f"Output directory: {OUTPUT}")

if scale_out is not None:
    print(f"Scale-out observed at minute: {scale_out:.2f}")
