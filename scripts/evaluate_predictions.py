from pathlib import Path
from datetime import datetime
import re

import numpy as np
import pandas as pd
from PIL import Image


# ==================================================
# 1. CONFIGURACIÓN DE DIRECTORIOS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
MASKS_DIR = DATA_DIR / "Masks (Radiograph-wise)"
PREDICTIONS_DIR = DATA_DIR / "Predicciones"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RESULTS_DIR / "functional_results.csv"

METRICS = [
    "precision",
    "recall",
    "dice",
    "iou",
    "accuracy"
]

IMAGE_SIZE = 640

def resize_with_padding(image, target_size=IMAGE_SIZE):

    width, height = image.size

    scale = min(
        target_size / width,
        target_size / height
    )

    new_width = int(round(width * scale))
    new_height = int(round(height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.NEAREST
    )

    canvas = Image.new(
        "L",
        (target_size, target_size),
        color=0
    )

    left = (target_size - new_width) // 2
    top = (target_size - new_height) // 2

    canvas.paste(
        image,
        (left, top)
    )

    return canvas

# ==================================================
# 2. CARGA DE MÁSCARAS BINARIAS
# ==================================================

def load_mask(path, preprocess=False):

    with Image.open(path) as image:

        image = image.convert("L")

        if preprocess:
            image = resize_with_padding(
                image,
                target_size=IMAGE_SIZE
            )

        mask = np.array(image)

    if not np.isin(mask, [0, 255]).all():
        raise ValueError(
            f"Non-binary mask: {path.name}"
        )

    if mask.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"Invalid mask dimensions: "
            f"{path.name}, shape={mask.shape}"
        )

    return mask > 127

# ==================================================
# 3. CÁLCULO DE MÉTRICAS FUNCIONALES
# ==================================================

def safe_divide(numerator, denominator):

    if denominator == 0:
        return np.nan

    return numerator / denominator


def calculate_metrics(ground_truth, prediction):

    if ground_truth.shape != prediction.shape:
        raise ValueError(
            f"Shape mismatch: "
            f"GT={ground_truth.shape}, "
            f"Prediction={prediction.shape}"
        )

    tp = np.count_nonzero(
        ground_truth & prediction
    )

    fp = np.count_nonzero(
        ~ground_truth & prediction
    )

    fn = np.count_nonzero(
        ground_truth & ~prediction
    )

    tn = np.count_nonzero(
        ~ground_truth & ~prediction
    )

    return {
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "dice": safe_divide(
            2 * tp, 2 * tp + fp + fn
        ),
        "iou": safe_divide(tp, tp + fp + fn),
        "accuracy": safe_divide(
            tp + tn, tp + tn + fp + fn
        )
    }


# ==================================================
# 4. EXTRAER TRAZABILIDAD DE LA PREDICCIÓN
# ==================================================

FILENAME_PATTERN = re.compile(
    r"^(?P<image_id>.+)_"
    r"(?P<timestamp>\d{8}T\d{9}Z)_"
    r"(?P<request_id>[0-9a-fA-F-]{36})$"
)


def parse_prediction_name(path):

    match = FILENAME_PATTERN.fullmatch(path.stem)

    if match is None:
        raise ValueError(
            f"Invalid prediction filename: {path.name}"
        )

    timestamp = datetime.strptime(
        match.group("timestamp"),
        "%Y%m%dT%H%M%S%fZ"
    )

    return {
        "image_id": match.group("image_id"),
        "request_id": match.group("request_id"),
        "timestamp_utc": (
            timestamp.isoformat(timespec="milliseconds")
            + "Z"
        )
    }


# ==================================================
# 5. EVALUACIÓN DE PREDICCIONES
# ==================================================

def main():

    if not MASKS_DIR.is_dir():
        raise FileNotFoundError(MASKS_DIR)

    if not PREDICTIONS_DIR.is_dir():
        raise FileNotFoundError(PREDICTIONS_DIR)

    predictions = sorted(
        PREDICTIONS_DIR.glob("*.png")
    )

    if not predictions:
        print("No predictions found.")
        return

    results = []
    errors = []
    ground_truth_cache = {}

    print(f"Predictions found: {len(predictions)}")
    print("Starting functional evaluation...\n")

    for index, prediction_path in enumerate(
        predictions, start=1
    ):

        try:

            metadata = parse_prediction_name(
                prediction_path
            )

            image_id = metadata["image_id"]

            ground_truth_path = (
                MASKS_DIR / f"{image_id}.png"
            )

            if not ground_truth_path.exists():
                raise FileNotFoundError(
                    ground_truth_path
                )

            if image_id not in ground_truth_cache:
                ground_truth_cache[image_id] = load_mask(
                ground_truth_path,
                preprocess=True
            )

            ground_truth = ground_truth_cache[image_id]

            prediction = load_mask(prediction_path)

            metrics = calculate_metrics(
                ground_truth,
                prediction
            )

            results.append({
                **metadata,
                "prediction_file": prediction_path.name,
                "ground_truth_file": ground_truth_path.name,
                **metrics
            })

        except Exception as error:

            errors.append({
                "prediction_file": prediction_path.name,
                "error": str(error)
            })

        if index % 100 == 0 or index == len(predictions):

            print(
                f"Processed: {index}/{len(predictions)}"
            )

    # ==============================================
    # 6. EXPORTAR RESULTADOS
    # ==============================================

    if errors:

        error_file = RESULTS_DIR / "evaluation_errors.csv"

        pd.DataFrame(errors).to_csv(
            error_file,
            index=False
        )

        print(f"\nEvaluation errors: {error_file}")

    if not results:
        print("No predictions could be evaluated.")
        return

    df = pd.DataFrame(results)

    df = df.sort_values("timestamp_utc")

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        float_format="%.8f"
    )

    # ==============================================
    # 7. RESUMEN ESTADÍSTICO
    # ==============================================

    summary = df[METRICS].agg(
        ["mean", "std", "min", "max"]
    ).T

    summary.to_csv(
        RESULTS_DIR / "functional_summary.csv",
        float_format="%.8f"
    )

    print("\nFunctional Performance Metrics")
    print("=" * 60)
    print(summary.round(6).to_string())

    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
