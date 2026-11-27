import random
import shutil
from pathlib import Path

def main():
    # Constants Setup
    VALIDATION_SPLIT = 0.1
    TEST_SPLIT = 0.1

    image_source = Path('../data/all_images')
    label_source = Path('../data/all_labels')

    image_extensions = {".jpg", ".jpeg", ".png"}


    # Retrieves every image (and indirectly, every label)
    images = [img for img in image_source.iterdir() if img.suffix.lower() in image_extensions]
    random.seed(42)
    random.shuffle(images)

    # Split the images into train, validation, and test
    total_count = len(images)
    validation_end = int(total_count * VALIDATION_SPLIT)
    test_end = validation_end + int(total_count * TEST_SPLIT)

    splits = {
        "val": images[:validation_end],
        "test": images[validation_end:test_end],
        "train": images[test_end:]
    }

    # Refresh the data/images and data/labels folders with the new split
    for type, image_set in splits.items():
        # Sets the output directory
        image_dest = Path('../data/images/' + type)
        lbl_dest = Path('../data/labels/' + type)
        # Deletes previous content if exists
        if image_dest.exists():
            shutil.rmtree(image_dest)
        if lbl_dest.exists():
            shutil.rmtree(lbl_dest)
        # Refreshes Folders
        image_dest.mkdir(parents=True, exist_ok=True)
        lbl_dest.mkdir(parents=True, exist_ok=True)

        # Copy each image and corresponding label to output directory
        for image in image_set:
            shutil.copy2(image, image_dest / image.name)
            shutil.copy2(label_source / image.with_suffix('.txt').name, lbl_dest / image.with_suffix('.txt').name)

        # Output Data Distribution
        print(type, ": ", len(image_set))

if __name__ == '__main__':
    main()