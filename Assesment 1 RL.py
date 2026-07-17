import tensorflow as tf
import numpy as np

# Input numbers
x = np.array([0,1,2,3,4,5,6,7,8,9], dtype=float)

# Labels (0 = Even, 1 = Odd)
y = np.array([0,1,0,1,0,1,0,1,0,1], dtype=float)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(8, activation='relu', input_shape=[1]),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.fit(x, y, epochs=300, verbose=0)

print("Prediction for 12:", model.predict(np.array([12]), verbose=0))
print("Prediction for 15:", model.predict(np.array([15]), verbose=0))
