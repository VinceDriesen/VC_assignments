import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models, Input
import numpy as np

def build_transfer_learning_model(input_shape, num_classes, data_augmentation=None):
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = True  # Freeze base model

    inputs = Input(shape=input_shape)

    x = data_augmentation(inputs) if data_augmentation else inputs
    x = base_model(x, training=True)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='sigmoid')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

def recurrent_prediction_loop(model, initial_input, steps=3):
    """
    Voert het model meerdere keren uit waarbij de output van de vorige stap de input is van de volgende.
    Alleen bedoeld voor experimentele demonstratie.
    """
    current_input = initial_input

    print("Initiële input shape:", current_input.shape)
    for i in range(steps):
        prediction = model.predict(current_input)
        print(f"Stap {i+1} output (softmax):", prediction[0])
        
        # Vorm softmax-output om naar inputvorm (werkt niet zomaar!)
        # Hier gebruiken we een workaround: vul de waarden in een afbeeldingsvorm
        # Dit is slechts een demonstratie — in echte gevallen moet outputshape = inputshape zijn
        new_input = np.tile(prediction.reshape(1, 1, 1, -1), (1, *current_input.shape[1:-1], current_input.shape[-1] // prediction.shape[-1]))
        current_input = new_input.astype(np.float32)

    return current_input

# Voorbeeldgebruik
if __name__ == '__main__':
    input_shape = (224, 224, 3)
    num_classes = 10

    model = build_transfer_learning_model(input_shape, num_classes)

    # Simuleer één afbeelding als startinput (random data)
    dummy_input = np.random.rand(1, *input_shape).astype(np.float32)

    recurrent_prediction_loop(model, dummy_input, steps=5)
