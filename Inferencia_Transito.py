import os
import random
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

# Cargar el modelo RNC y sus pesos una sola vez
model = "Model/modeloRNC_transito.h5"
weight = "Model/pesosRNC_transito.weights.h5"

RNC = load_model(model)
RNC.load_weights(weight)

UMBRAL = 0.70
EXTENSIONES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

def listar_imagenes(carpeta):
    if not os.path.isdir(carpeta):
        return []
    return sorted([
        os.path.join(carpeta, f)
        for f in os.listdir(carpeta)
        if f.lower().endswith(EXTENSIONES)
    ])

def clasificar_imagen(ruta_img):
    if not os.path.isfile(ruta_img):
        print(f"No se encontro el archivo: {ruta_img}")
        return None, 0.0

    image = load_img(ruta_img, target_size=(200, 200), color_mode="rgb")
    image = img_to_array(image) / 255.0
    lote = np.expand_dims(image, axis=0)

    class_rnc = RNC.predict(lote, verbose=0)
    class_max = int(np.argmax(class_rnc[0]))
    confianza = float(class_rnc[0][class_max])

    print(f"\nImagen: {ruta_img}")
    print("Vector de probabilidades:", np.round(class_rnc[0], 4))
    print(f"Confianza maxima: {confianza * 100:.2f}%")

    if confianza < UMBRAL:
        print("Ni idea hermano de que sea eso (NO RECONOCIDA)")
        return -1, confianza
    elif class_max == 0:
        print("Resultado: Señal de ALTO (STOP)")
    elif class_max == 1:
        print("Resultado: Señal de CEDA EL PASO")
    else:
        print("Resultado: Señal de LÍMITE DE VELOCIDAD")

    return class_max, confianza


def elegir_por_ubicacion():
    print("\nCarpetas disponibles:")
    print("1. Dataset_Transito/prueba/alto")
    print("2. Dataset_Transito/prueba/ceda")
    print("3. Dataset_Transito/prueba/limite")
    print("4. nadaquever")
    print("5. pruebareal")
    print("6. Escribir ruta completa manualmente")

    try:
        sub = int(input("Selecciona carpeta (1-6): "))
    except ValueError:
        print("Opcion invalida.")
        return

    carpetas = {
        1: "Dataset_Transito/prueba/alto",
        2: "Dataset_Transito/prueba/ceda",
        3: "Dataset_Transito/prueba/limite",
        4: "nadaquever",
        5: "pruebareal",
    }

    if sub == 6:
        ruta = input("Ingresa la ruta de la imagen: ").strip().strip('"').strip("'")
        clasificar_imagen(ruta)
    elif sub in carpetas:
        imgs = listar_imagenes(carpetas[sub])
        if not imgs:
            print(f"No hay imagenes en {carpetas[sub]}")
            return
        print(f"\nImagenes en {carpetas[sub]}:")
        for i, path in enumerate(imgs):
            print(f"  [{i}] {os.path.basename(path)}")
        try:
            idx = int(input("Numero de imagen a evaluar: "))
            if 0 <= idx < len(imgs):
                clasificar_imagen(imgs[idx])
            else:
                print("Indice fuera de rango.")
        except ValueError:
            print("Entrada invalida.")
    else:
        print("Opcion invalida.")


# Si se pasa ruta por argumento en terminal, se clasifica directo
if len(sys.argv) > 1:
    clasificar_imagen(sys.argv[1])
    sys.exit(0)

# Menu
while True:
    print("\n----------------------------")
    print(" RNC DE SEÑALES DE TRÁNSITO ")
    print("----------------------------")
    print("1. Evaluar todas las pruebas clasificadas (Dataset_Transito/prueba/)")
    print("2. Aleatoria de carpeta de prueba por señal (alto / ceda / limite)")
    print("3. Aleatoria de 'nadaquever/' (fuera de dominio)")
    print("4. Aleatoria de 'pruebareal/' (fotos reales)")
    print("5. Escoger imagen por ubicacion / carpeta")
    print("0. Salir")

    try:
        opt = int(input("Opcion: "))
    except ValueError:
        print("Ingresa un numero valido.")
        continue

    match opt:
        case 1:
            clases_prueba = [
                (0, "ALTO", "Dataset_Transito/prueba/alto"),
                (1, "CEDA EL PASO", "Dataset_Transito/prueba/ceda"),
                (2, "LÍMITE DE VELOCIDAD", "Dataset_Transito/prueba/limite"),
            ]
            for idx_esperado, nombre, carpeta in clases_prueba:
                imgs = listar_imagenes(carpeta)
                aciertos = 0
                print(f"\n--- Evaluando {nombre} ({len(imgs)} imagenes) ---")
                for img_path in imgs:
                    pred, conf = clasificar_imagen(img_path)
                    if pred == idx_esperado:
                        aciertos += 1
                print(f">> Resumen {nombre}: {aciertos}/{len(imgs)} aciertos (umbral >= {UMBRAL*100:.0f}%)")

        case 2:
            print("\n¿De que señal quieres imagen aleatoria?")
            print("1.- Alto (STOP)")
            print("2.- Ceda el paso")
            print("3.- Limite de velocidad")
            print("4.- Cualquiera de las 3 al azar")
            try:
                sub_s = int(input("Señal: "))
            except ValueError:
                print("Opcion invalida.")
                continue

            match sub_s:
                case 1:
                    imgs = listar_imagenes("Dataset_Transito/prueba/alto")
                case 2:
                    imgs = listar_imagenes("Dataset_Transito/prueba/ceda")
                case 3:
                    imgs = listar_imagenes("Dataset_Transito/prueba/limite")
                case 4:
                    imgs = (
                        listar_imagenes("Dataset_Transito/prueba/alto")
                        + listar_imagenes("Dataset_Transito/prueba/ceda")
                        + listar_imagenes("Dataset_Transito/prueba/limite")
                    )
                case _:
                    print("Opcion invalida.")
                    continue

            if imgs:
                clasificar_imagen(random.choice(imgs))
            else:
                print("No se encontraron imagenes en la carpeta seleccionada.")

        case 3:
            imgs = listar_imagenes("nadaquever")
            if imgs:
                clasificar_imagen(random.choice(imgs))
            else:
                print("No hay imagenes en 'nadaquever/'.")

        case 4:
            imgs = listar_imagenes("pruebareal")
            if imgs:
                clasificar_imagen(random.choice(imgs))
            else:
                print("No hay imagenes en 'pruebareal/'.")

        case 5:
            elegir_por_ubicacion()

        case 0:
            print("Hasta pronto!!!!")
            break

        case _:
            print("Opcion no valida, intenta de nuevo.")
