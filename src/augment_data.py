import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def augment_data(input_dir, output_dir, augment_count=2):
    """
    Augment images in input_dir and save to output_dir.
    Each original image will have `augment_count` new versions.
    """
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.2,
        shear_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    for subdir in ['cover', 'stego']:
        path = os.path.join(input_dir, subdir)
        save_path = os.path.join(output_dir, subdir)
        os.makedirs(save_path, exist_ok=True)

        generator = datagen.flow_from_directory(
            input_dir,
            classes=[subdir],
            target_size=(128, 128),
            batch_size=1,
            save_to_dir=save_path,
            save_prefix='aug',
            save_format='jpg'
        )

        total = len(os.listdir(path)) * augment_count
        print(f"🔄 Augmenting {subdir} ({total} images)...")
        i = 0
        for _ in generator:
            i += 1
            if i >= total:
                break
        print(f"✅ {subdir} done: {i} new images saved.")
