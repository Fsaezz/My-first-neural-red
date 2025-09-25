import tensorflow as tf
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

celcius = np.array([-40,-10,0,8,15,22,38], dtype=float)
fahrenheit = np.array([-40,14,32,46,59,72,100], dtype=float)

# capa = tf.keras.layers.Dense(units=1, input_shape=[1])
oculta1 = tf.keras.layers.Dense(units=3, input_shape=[1])
oculta2 = tf.keras.layers.Dense(units=3)
salida = tf.keras.layers.Dense(units=1)
modelo = tf.keras.Sequential([oculta1, oculta2, salida])

modelo.compile(
    optimizer=tf.keras.optimizers.Adam(0.1),
    loss='mean_squared_error'
)

print("Comenzando entrenamiento...")
historial = modelo.fit(celcius,fahrenheit, epochs=1000, verbose=False)

print("Modelo entrenado")

import matplotlib.pyplot as plt
plt.xlabel("Epoch")
plt.ylabel("magnitud de perdida")
plt.plot(historial.history['loss'])

plt.savefig("loss.png")   # queda en la misma carpeta del script
plt.show()                # abre la ventana del gráfico 

print("Hagamos una predicción")
resultado = modelo.predict(np.array([[100.0]]), verbose=0)
print(f"el resultado es {resultado} fahrenheit!")

print("Variables del modelo")