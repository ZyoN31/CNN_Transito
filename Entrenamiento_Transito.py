import os
from random import shuffle
import sys

# --- Configuracion para usar la GPU ---
_nvidia_root = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    ".venv3-11-6", "lib", "python3.11", "site-packages", "nvidia",
)
if os.path.isdir(_nvidia_root) and not os.environ.get("_TF_CUDA_READY"):
    _lib_paths = []
    for _sub in os.listdir(_nvidia_root):
        _lib = os.path.join(_nvidia_root, _sub, "lib")
        if os.path.isdir(_lib):
            _lib_paths.append(_lib)
    if _lib_paths:
        os.environ["LD_LIBRARY_PATH"] = ":".join(_lib_paths) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        os.environ.pop("CUDA_PATH", None)
        os.environ["_TF_CUDA_READY"] = "1"
        os.execv(sys.executable, [sys.executable] + sys.argv)

import tensorflow

# Habilitar crecimiento de memoria de la GPU
_gpus = tensorflow.config.list_physical_devices("GPU")
for _gpu in _gpus:
    tensorflow.config.experimental.set_memory_growth(_gpu, True)
print(f"GPUs detectadas: {len(_gpus)}" if _gpus else "No se detecto GPU, entrenando en CPU.")

from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import optimizers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Activation
import matplotlib.pyplot as plt


# Early stopping callback
early_stop = tensorflow.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)

# Rutas de entrenamiento y validacion
data_train = "Dataset_Transito/entrenar"
data_validation = "Dataset_Transito/validar"
os.makedirs("Model", exist_ok=True)

# Hiperparametros para la RNC
epochs = 30
batch_size = 8
height, width = 200, 200

# Tamano de kernel para las capas convolucionales
kernel_1 = 32
kernel_2 = 64
kernel_3 = 128

kernel_1_size = (3, 3)
kernel_2_size = (3, 3)
kernel_3_size = (3, 3)
size_pooling = (3, 3)

# Preprocesamiento (sin horizontal_flip para no invertir el texto de las señales)
training = ImageDataGenerator(
    rescale=1/255,
    zoom_range=0.2,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    brightness_range=[0.8, 1.2]
)
validation = ImageDataGenerator(rescale=1/255)

images_train = training.flow_from_directory(
    data_train,
    target_size=(height, width),
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=True
)
images_validation = validation.flow_from_directory(
    data_validation,
    target_size=(height, width),
    batch_size=batch_size,
    class_mode="categorical"
)

print("Indices de clases:", images_train.class_indices)

# Definir la arquitectura de la RNC
RNC = Sequential()
# Primera capa convolucional
RNC.add(Conv2D(kernel_1, kernel_size=kernel_1_size, padding="same", input_shape=(height, width, 3), activation="relu"))
# Reduccion del mapa de caracteristicas
RNC.add(MaxPooling2D(pool_size=size_pooling))

# Segunda capa convolucional
RNC.add(Conv2D(kernel_2, kernel_size=kernel_2_size, padding="same", activation="relu"))
# Reduccion del mapa de caracteristicas
RNC.add(MaxPooling2D(pool_size=size_pooling))

# Tercera capa convolucional
RNC.add(Conv2D(kernel_3, kernel_size=kernel_3_size, padding="same", activation="relu"))
# Reduccion del mapa de caracteristicas
RNC.add(MaxPooling2D(pool_size=size_pooling))

# FASE DE CLASIFICACION, conexion al Perceptron multicapa
RNC.add(Flatten())
# Primera capa oculta
RNC.add(Dense(255, activation="relu"))
RNC.add(Dropout(0.3))
# Segunda capa oculta
RNC.add(Dense(255, activation="relu"))

# Capa de salida
RNC.add(Dense(images_train.num_classes, activation="softmax"))
RNC.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["acc", "mse"])

# Entrenamiento de la RNC
historic = RNC.fit(images_train, validation_data=images_validation, epochs=epochs, callbacks=[early_stop], verbose=1)

# Guardar el modelo y los pesos generados
RNC.save("Model/modeloRNC_transito.h5")
RNC.save_weights("Model/pesosRNC_transito.weights.h5")

# Graficas de evolucion por epocas
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(historic.history["loss"], label="Error de entrenamiento")
axes[0].plot(historic.history["val_loss"], label="Error de validacion")
axes[0].set_xlabel("Epocas")
axes[0].set_ylabel("Perdida (loss)")
axes[0].set_title("Evolucion del error en el entrenamiento")
axes[0].legend()

axes[1].plot(historic.history["acc"], label="Precision de entrenamiento")
axes[1].plot(historic.history["val_acc"], label="Precision de validacion")
axes[1].set_xlabel("Epocas")
axes[1].set_ylabel("Precision (acc)")
axes[1].set_title("Evolucion de la precision en el entrenamiento")
axes[1].legend()

plt.tight_layout()
plt.savefig("Model/grafica_entrenamiento.png")
plt.show()
