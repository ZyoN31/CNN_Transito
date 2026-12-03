import os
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

from tensorflow.keras.utils import load_img, img_to_array
from tensorflow.keras.models import load_model
import numpy as np

# Imagen a clasificar (por argumento en terminal o ruta por defecto)
#classify_img = sys.argv[1] if len(sys.argv) > 1 else "Dataset_Transito/prueba/alto/alto_test_09.jpeg"
#classify_img = sys.argv[1] if len(sys.argv) > 1 else "Dataset_Transito/prueba/ceda/cedaelpaso.jpeg"
#classify_img = sys.argv[1] if len(sys.argv) > 1 else "Dataset_Transito/prueba/limite/istockphoto-1131889493-2048x2048.jpg"
classify_img = sys.argv[1] if len(sys.argv) > 1 else "images2.jpeg"

# Cargar el modelo RNC y sus pesos
model = "Model/modeloRNC_transito.h5"
weight = "Model/pesosRNC_transito.weights.h5"

RNC = load_model(model)
RNC.load_weights(weight)

# Cargar imagen a evaluar y normalizar igual que rescale=1/255
image = load_img(classify_img, target_size=(200, 200), color_mode="rgb")
image = img_to_array(image) / 255.0
lote = np.expand_dims(image, axis=0)

# Clasificar con RNC
class_rnc = RNC.predict(lote)

# Recuperar la clase con mayor probabilidad
class_max = np.argmax(class_rnc[0])
confianza = class_rnc[0][class_max]

print("Vector de probabilidades:", class_rnc[0])
print(f"Confianza maxima: {confianza * 100:.2f}%")

if confianza < 0.70:
    print("NO RECONOCIDA: La imagen no pertenece a las clases entrenadas.")
elif class_max == 0:
    print("Señal de ALTO (STOP)")
elif class_max == 1:
    print("Señal de CEDA EL PASO")
else:
    print("Señal de LÍMITE DE VELOCIDAD")
