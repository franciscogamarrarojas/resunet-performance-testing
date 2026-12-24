from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image

from evaluate_predictions import (
    load_mask,
    IMAGE_SIZE
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGES_DIR = PROJECT_ROOT / "data" / "Images"

MASKS_DIR = (
    PROJECT_ROOT / "data" / "Masks (Radiograph-wise)"
)

EXPECTED_PAIRS = 200


def main():

    images = {
        p.stem: p
        for p in IMAGES_DIR.glob("*.jpg")
    }

    masks = {
        p.stem: p
        for p in MASKS_DIR.glob("*.png")
    }

    image_ids = set(images)
    mask_ids = set(masks)

    common_ids = image_ids & mask_ids

    missing_masks = image_ids - mask_ids
    missing_images = mask_ids - image_ids

    errors = []
    processed_shapes = Counter()

    valid_pairs = 0

    print("DenPAR - Dataset Validation")
    print("=" * 65)

    print(f"Images:          {len(images)}")
    print(f"Masks:           {len(masks)}")
    print(f"Matching IDs:    {len(common_ids)}")
    print(f"Missing masks:   {len(missing_masks)}")
    print(f"Missing images:  {len(missing_images)}")

    for image_id in sorted(missing_masks):
        errors.append(
            f"{image_id}: Missing ground truth mask"
        )

    for image_id in sorted(missing_images):
        errors.append(
            f"{image_id}: Missing radiograph"
        )

    if len(common_ids) != EXPECTED_PAIRS:
        errors.append(
            f"Expected {EXPECTED_PAIRS} matching pairs, "
            f"found {len(common_ids)}"
        )

    print("\nValidating image-mask pairs...\n")

    for index, image_id in enumerate(
        sorted(common_ids),
        start=1
    ):

        try:

            image_path = images[image_id]
            mask_path = masks[image_id]

            with Image.open(image_path) as image:
                image_size = image.size
                image.load()

            with Image.open(mask_path) as mask:

                mask_size = mask.size

                original_mask = np.array(
                    mask.convert("L")
                )

            if image_size != mask_size:
                raise ValueError(
                    f"Dimension mismatch: "
                    f"Image={image_size}, "
                    f"Mask={mask_size}"
                )

            if not np.isin(
                original_mask, [0, 255]
            ).all():

                raise ValueError(
                    "Non-binary original mask"
                )

            processed_mask = load_mask(
                mask_path,
                preprocess=True
            )

            expected_shape = (
                IMAGE_SIZE,
                IMAGE_SIZE
            )

            if processed_mask.shape != expected_shape:
                raise ValueError(
                    "Invalid processed dimensions"
                )

            if processed_mask.dtype != np.bool_:
                raise ValueError(
                    "Invalid processed data type"
                )

            if not processed_mask.any():
                raise ValueError(
                    "Empty foreground mask"
                )

            processed_shapes[
                processed_mask.shape
            ] += 1

            valid_pairs += 1

        except Exception as error:

            errors.append(
                f"{image_id}: {error}"
            )

        if index % 25 == 0 or index == len(common_ids):

            print(
                f"Processed: {index}/{len(common_ids)}"
            )

    print("\nValidation Summary")
    print("=" * 65)

    print(f"Expected pairs:     {EXPECTED_PAIRS}")
    print(f"Valid pairs:        {valid_pairs}")
    print(f"Validation errors:  {len(errors)}")

    print("\nProcessed mask dimensions:")

    for shape, count in processed_shapes.items():

        print(f"{shape}: {count}")

    if errors:

        print("\nErrors:")

        for error in errors:
            print(f" - {error}")

        raise SystemExit(1)

    print("\nDataset validation: PASS")


if __name__ == "__main__":
    main()
