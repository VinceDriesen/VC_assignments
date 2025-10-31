import tensorflow as tf
import os

def create_augment_data(rotation_factor=0.1, width_factor=0.05, height_factor=0.05,
                        shear_factor=0.05, zoom_factor=0.05, horizontal_flip=False,
                        fill_mode='nearest', brightness_factor=0.1, contrast_factor=0.1, saturation_factor=0.1, hue_factor=0.1):
    augment_layers = []

    if rotation_factor > 0:
        augment_layers.append(tf.keras.layers.RandomRotation(
            factor=rotation_factor, 
            fill_mode=fill_mode
        ))

    if width_factor > 0:
        augment_layers.append(tf.keras.layers.RandomTranslation(
            height_factor=0,
            width_factor=width_factor,
            fill_mode=fill_mode
        ))

    if height_factor > 0:
        augment_layers.append(tf.keras.layers.RandomTranslation(
            height_factor=height_factor,
            width_factor=0,
            fill_mode=fill_mode
        ))

    if zoom_factor > 0:
        augment_layers.append(tf.keras.layers.RandomZoom(
            height_factor=zoom_factor,
            width_factor=zoom_factor, 
            fill_mode=fill_mode
        ))

    if horizontal_flip:
        augment_layers.append(tf.keras.layers.RandomFlip(
            mode="horizontal"
        ))

    if brightness_factor > 0:
        augment_layers.append(tf.keras.layers.RandomBrightness(
            factor=brightness_factor
        ))

    if contrast_factor > 0:
        augment_layers.append(tf.keras.layers.RandomContrast(
            factor=contrast_factor
        ))

    if saturation_factor > 0:
        augment_layers.append(tf.keras.layers.RandomSaturation(
            factor=saturation_factor
        ))

    if hue_factor > 0:
        augment_layers.append(tf.keras.layers.RandomHue(
            factor=hue_factor
        ))

    data_augmentation_model = tf.keras.Sequential(augment_layers)

    return data_augmentation_model
