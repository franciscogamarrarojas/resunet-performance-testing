import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.config import Config

parser = argparse.ArgumentParser()
parser.add_argument("--endpoint", required=True)
parser.add_argument("--region", default="us-east-1")
parser.add_argument("--duration", type=int, default=1200)
parser.add_argument("--interval", type=int, default=10)
parser.add_argument(
    "--output",
    default="results/instance_monitoring.csv"
)
args = parser.parse_args()

if not 0 < args.duration <= 1200:
    parser.error("Duration must be between 1 and 1200 seconds")

if args.interval <= 0:
    parser.error("Interval must be positive")

client = boto3.client(
    "sagemaker",
    region_name=args.region,
    config=Config(
        connect_timeout=2,
        read_timeout=3,
        retries={"total_max_attempts": 1}
    )
)

output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)

fields = [
    "Timestamp",
    "ElapsedSeconds",
    "EndpointStatus",
    "CurrentInstanceCount",
    "DesiredInstanceCount",
    "CollectionError"
]

print(f"Endpoint: {args.endpoint}")
print(f"Duration: {args.duration} seconds")
print(f"Interval: {args.interval} seconds")
print(f"Output: {output}")

start = time.monotonic()
deadline = start + args.duration
next_sample = start

with output.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()

    try:
        while time.monotonic() < deadline:

            elapsed = round(time.monotonic() - start, 2)

            row = {
                "Timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "ElapsedSeconds": elapsed,
                "EndpointStatus": "",
                "CurrentInstanceCount": "",
                "DesiredInstanceCount": "",
                "CollectionError": ""
            }

            try:
                response = client.describe_endpoint(
                    EndpointName=args.endpoint
                )

                variant = next(
                    v for v in response["ProductionVariants"]
                    if v["VariantName"] == "AllTraffic"
                )

                row.update({
                    "EndpointStatus":
                        response["EndpointStatus"],
                    "CurrentInstanceCount":
                        variant.get("CurrentInstanceCount", ""),
                    "DesiredInstanceCount":
                        variant.get("DesiredInstanceCount", "")
                })

            except Exception as error:
                row["CollectionError"] = str(error)

            writer.writerow(row)
            file.flush()

            print(row, flush=True)

            next_sample += args.interval

            while next_sample < time.monotonic():
                next_sample += args.interval

            time.sleep(max(
                0,
                min(next_sample, deadline) - time.monotonic()
            ))

    except KeyboardInterrupt:
        print("\nMonitoring interrupted.")

print(f"Monitoring completed. Results: {output}")
