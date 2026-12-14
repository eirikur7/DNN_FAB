"""
Build a neural network from a set of hyperparameters.
"""

import tensorflow as tf


def build_model(hyperparameters, n_inputs, n_outputs, loss):
    model = tf.keras.Sequential()
    model.add(tf.keras.Input(shape=(n_inputs,)))

    # Hidden layers: every neuron takes all values from the layer before it.
    # Dropout randomly switches off some neurons during training, so the network
    # cannot rely on a few of them and learns patterns that generalise better.
    for units in hyperparameters["layers"]:
        model.add(tf.keras.layers.Dense(units, activation=hyperparameters["activation"]))
        if hyperparameters["dropout"] > 0:
            model.add(tf.keras.layers.Dropout(hyperparameters["dropout"]))

    # Output layer: one neuron per output column, with no activation so any value can come out
    model.add(tf.keras.layers.Dense(n_outputs))

    # The optimiser is the method that adjusts the weights during training. Adam is the common default.
    optimizer = tf.keras.optimizers.Adam(learning_rate=hyperparameters["learning_rate"])
    model.compile(optimizer=optimizer, loss=loss)
    return model
