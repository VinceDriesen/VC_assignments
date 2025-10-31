import tensorflow as tf
import os
import numpy as np
from tensorflow import keras
from keras import layers, models, Input
from ..utils.dataset_functions import load_images
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from ..utils.data_augmentation import create_augment_data
import pandas as pd
from ..utils.transfer_learning import build_transfer_learning_model

def build_cnn_model_v1(input_shape, num_classes, data_augmentation):
    model = models.Sequential()
    model.add(Input(shape=input_shape))
    # model.add(data_augmentation)
    
    model.add(layers.Conv2D(32, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))

    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))

    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(num_classes, activation='softmax'))
    
    model.compile(optimizer='adam',
                    loss='categorical_crossentropy',
                    metrics=['accuracy'])
    return model

def build_cnn_model_v2(input_shape, num_classes, data_augmentation):
    model = models.Sequential()
    model.add(Input(shape=input_shape))
    # if data_augmentation:
    #     model.add(data_augmentation)

    model.add(layers.Conv2D(32, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))

    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))

    model.add(layers.Conv2D(128, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))

    model.add(layers.Conv2D(128, (3, 3), activation='relu'))

    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dense(num_classes, activation='softmax'))

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def build_cnn_model_v3(input_shape, num_classes, data_augmentation=None):
    """
    CNN model met Batch Normalisatie en Dropout lagen.
    """
    model = models.Sequential()
    model.add(Input(shape=input_shape))
    # if data_augmentation:
    #     model.add(data_augmentation)

    model.add(layers.Conv2D(32, (3, 3), activation='relu'))
    model.add(layers.BatchNormalization()) 
    model.add(layers.MaxPooling2D((2, 2)))

    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.BatchNormalization()) 
    model.add(layers.MaxPooling2D((2, 2)))

    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.BatchNormalization()) 

    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dropout(0.5)) 
    model.add(layers.Dense(num_classes, activation='softmax'))

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def build_cnn_model_v4(input_shape, num_classes, data_augmentation=None):
    """
    CNN model met Leaky ReLU activatie en Global Average Pooling.
    """
    model = models.Sequential()
    model.add(Input(shape=input_shape))
    # if data_augmentation:
    #     model.add(data_augmentation)

    model.add(layers.Conv2D(32, (3, 3)))
    model.add(layers.LeakyReLU(alpha=0.1)) 
    model.add(layers.MaxPooling2D((2, 2)))

    model.add(layers.Conv2D(64, (3, 3)))
    model.add(layers.LeakyReLU(alpha=0.1)) 
    model.add(layers.MaxPooling2D((2, 2)))

    model.add(layers.Conv2D(64, (3, 3)))
    model.add(layers.LeakyReLU(alpha=0.1)) 

    model.add(layers.GlobalAveragePooling2D()) 
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(num_classes, activation='softmax'))

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def build_cnn_model_v5(input_shape, num_classes, data_augmentation=None):
    """
    CNN model met kleinere filters in de eerste laag.
    """
    model = models.Sequential()
    model.add(Input(shape=input_shape))
    # if data_augmentation:
    #     model.add(data_augmentation)

    model.add(layers.Conv2D(32, (5, 5), activation='relu')) 
    model.add(layers.MaxPooling2D((2, 2)))

    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))

    model.add(layers.Conv2D(64, (3, 3), activation='relu'))

    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(num_classes, activation='softmax'))

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def build_cnn_model_v6(input_shape, num_classes, data_augmentation=None):
    """
    CNN model met een combinatie van meer filters, Batch Norm, Dropout en Leaky ReLU.
    """
    model = models.Sequential()
    model.add(Input(shape=input_shape))
    # if data_augmentation:
    #     model.add(data_augmentation)

    model.add(layers.Conv2D(32, (3, 3)))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(alpha=0.1))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    model.add(layers.Conv2D(64, (3, 3)))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(alpha=0.1))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    model.add(layers.Conv2D(128, (3, 3)))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(alpha=0.1))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    model.add(layers.Flatten())
    model.add(layers.Dense(128))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(alpha=0.1))
    model.add(layers.Dropout(0.5))

    model.add(layers.Dense(num_classes, activation='softmax'))

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def train_model(model, x_train, y_train, x_val, y_val, epochs=10, batch_size=32):
    history = model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_val, y_val)
        )
    return history

def plot_training_history(history):

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()
    
def evaluate_model(model, x_test, y_test):
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
    print('\nTest accuracy:', test_acc)
    return test_loss, test_acc

def training(dataset_location, image_size, num_classes, batch_size, epochs, output_dir, model_name):
    try:
        (x_train_val, y_train_val), (x_test, y_test) = load_images(dataset_location, image_size)
        validation_split = 0.2
        x_train, x_val, y_train, y_val = train_test_split(x_train_val, y_train_val,
                                                          test_size=validation_split,
                                                          random_state=42,
                                                          stratify=y_train_val)
        print(f"Dataset geladen. Training: {len(x_train)} samples, Validation: {len(x_val)} samples, Test: {len(x_test)} samples.")
    except Exception as e:
        print(f"FOUT bij het laden van de dataset: {e}")
        exit()
    
    x_train = x_train.astype('float32') / 255.0
    x_val = x_val.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    y_train = keras.utils.to_categorical(y_train, num_classes)
    y_val = keras.utils.to_categorical(y_val, num_classes)
    y_test = keras.utils.to_categorical(y_test, num_classes)
    
    input_shape = (image_size[1], image_size[0], 3)
    data_augmentation = create_augment_data(
                            rotation_factor=0.01,
                            width_factor=0.01, 
                            height_factor=0.01,
                            shear_factor=0.01,
                            zoom_factor=0.01,
                            horizontal_flip=False,
                            fill_mode='nearest',
                            brightness_factor=0.01,
                            contrast_factor=0.01,
                            saturation_factor=0.01,
                            hue_factor=0.01
                        )
    
    models_to_test = {
        "Original": build_cnn_model_v1,
        "V2_More_Filters": build_cnn_model_v2,
        "V3_BatchNorm_Dropout": build_cnn_model_v3,
        "V4_LeakyReLU_GAP": build_cnn_model_v4,
        "V5_Larger_Filters": build_cnn_model_v5,
        "V6_Combined": build_cnn_model_v6,
        "TransferLearning_MobileNetV2": build_transfer_learning_model,
    }
    results = []
    best_val_accuracy = -1
    best_model_name = None
    best_model = None
    best_history = None

    for model_name, build_fn in models_to_test.items():
        print(f"\n--- Testing Model: {model_name} ---")
        model = build_fn(input_shape, num_classes, data_augmentation)

        model.summary()

        history = train_model(model, x_train, y_train, x_val, y_val, epochs, batch_size)

        test_loss, test_acc = evaluate_model(model, x_test, y_test)

        final_val_acc = history.history['val_accuracy'][-1]
        results.append({
            "Model": model_name,
            "Final Validation Accuracy": final_val_acc,
            "Test Accuracy": test_acc,
            "Test Loss": test_loss,
            "History": history
        })

        if final_val_acc > best_val_accuracy:
            best_val_accuracy = final_val_acc
            best_model_name = model_name
            best_model = model
            best_history = history

    print("\n--- Model Comparison Results ---")
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="Final Validation Accuracy", ascending=False)

    print(results_df[["Model", "Final Validation Accuracy", "Test Accuracy", "Test Loss"]].to_markdown(index=False))

    print(f"\nBest performing model based on Final Validation Accuracy: {best_model_name}")
    print(f"Best Final Validation Accuracy: {best_val_accuracy:.4f}")
    if best_model is not None:
        print(f"\nProceeding with the best model: {best_model_name}")

        print(f"Plotting training history for {best_model_name}...")
        plot_training_history(best_history)

        try:
            path = os.path.join(output_dir, "pose_model.keras")
            best_model.save(path)
            print(f"\nBest model succesvol opgeslagen als {path}")
        except Exception as e:
            print(f"\nFOUT bij opslaan van het beste model: {e}")

    else:
        print("\nNo models were successfully trained.")


    print("\nScript voltooid.")

    
        

    