"""
Módulo 4 — Red neuronal convolucional (CNN) para radiografías de tórax.

QUÉ HACE:
    Clasifica una radiografía de tórax en NORMAL o NEUMONÍA con la CNN propia entrenada
    en Google Colab (notebooks/05_cnn_radiografias.ipynb) sobre PneumoniaMNIST
    (MedMNIST v2, radiografías pediátricas reales de 64 x 64 en escala de grises).

    Función pública para la integración final y la demo:
        predecir_imagen(ruta_o_array) -> {"clase", "prob_neumonia", "origen"}

LIMITACIÓN DE INFRAESTRUCTURA (decisión documentada):
    La conexión del equipo local no permitió instalar PyTorch (~127 MB), así que la CNN
    se entrenó en Google Colab con GPU. Por eso predecir_imagen funciona en dos modos:

    1. CON PyTorch y resultados/cnn_mejor.pt: carga el modelo y predice de verdad
       (origen = "modelo PyTorch local"). Acepta cualquier radiografía: ruta, arreglo
       NumPy o imagen PIL.
    2. SIN PyTorch (o sin el archivo del modelo): busca la imagen POR NOMBRE en
       resultados/cnn_predicciones_demo.json, que contiene las probabilidades que dio el
       MISMO modelo en Colab para las imágenes de data/demo/
       (origen = "predicción precalculada en Colab"). Si la imagen no está en ese
       archivo, lanza un error claro: NUNCA se inventa una predicción.

    Así el resto del sistema (y la demo) funciona en cualquier computadora, y el modo 1
    se activa solo en cuanto alguien instale requirements-cnn.txt.

SINCRONÍA CON EL NOTEBOOK:
    El notebook de Colab es autocontenido y define su propia copia de la arquitectura y
    del preprocesamiento. Deben ser IDÉNTICOS a los de este archivo: si una capa difiere,
    load_state_dict() lanza un error al cargar cnn_mejor.pt (la prueba
    tests/test_cnn.py lo detecta en cuanto PyTorch está instalado).

Uso:
    python src/cnn_radiografia.py          # predice las imágenes de data/demo/
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

# PyTorch es OPCIONAL: si no está instalado, el módulo sigue funcionando en modo 2.
try:
    import torch
    from torch import nn
    from torchvision import transforms

    TORCH_DISPONIBLE = True
except ImportError:  # equipo sin requirements-cnn.txt
    TORCH_DISPONIBLE = False

RAIZ = Path(__file__).resolve().parent.parent
RUTA_DEMO = RAIZ / "data" / "demo"                                  # 3 imágenes de la demo
RUTA_MODELO = RAIZ / "resultados" / "cnn_mejor.pt"                  # pesos entrenados en Colab
RUTA_PREDICCIONES = RAIZ / "resultados" / "cnn_predicciones_demo.json"

TAMANO = 64                          # resolución de PneumoniaMNIST usada
CLASES = ["NORMAL", "NEUMONÍA"]      # índice 0 = NORMAL, 1 = NEUMONÍA
UMBRAL = 0.5                         # NEUMONÍA si prob_neumonia >= 0.5
ORIGEN_LOCAL = "modelo PyTorch local"
ORIGEN_COLAB = "predicción precalculada en Colab"


# --------------------------------------------------------------------------- #
# Arquitectura y preprocesamiento (solo existen si PyTorch está instalado)
# --------------------------------------------------------------------------- #
if TORCH_DISPONIBLE:

    def _bloque_convolucional(entrada: int, salida: int) -> "nn.Sequential":
        """
        Bloque [Conv2d -> BatchNorm -> ReLU -> MaxPool2d].

        - Conv2d 3x3, padding=1: `salida` filtros que recorren la imagen sin cambiar su tamaño.
        - BatchNorm: normaliza las activaciones del lote; estabiliza el entrenamiento.
        - ReLU: no linealidad (sin ella, varias capas equivaldrían a una lineal).
        - MaxPool2d 2x2: conserva el máximo de cada ventana; reduce el tamaño a la mitad
          y da tolerancia a pequeños desplazamientos.
        """
        return nn.Sequential(
            nn.Conv2d(entrada, salida, kernel_size=3, padding=1),
            nn.BatchNorm2d(salida),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

    class RedRadiografia(nn.Module):
        """
        CNN propia para radiografías de 1 x 64 x 64 (idéntica a la del notebook 05).

            Bloque 1: 1 -> 32 filtros    64x64 -> 32x32   (bordes)
            Bloque 2: 32 -> 64 filtros   32x32 -> 16x16   (texturas)
            Bloque 3: 64 -> 128 filtros  16x16 -> 8x8     (patrones de opacidad pulmonar)
            Clasificador: 8192 -> Dropout 0.3 -> 128 -> ReLU -> Dropout 0.3 -> 2
        """

        def __init__(self, dropout: float = 0.3):
            super().__init__()
            self.extractor = nn.Sequential(
                _bloque_convolucional(1, 32),
                _bloque_convolucional(32, 64),
                _bloque_convolucional(64, 128),
            )
            self.clasificador = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(128 * (TAMANO // 8) ** 2, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, 2),
            )

        def forward(self, x):
            return self.clasificador(self.extractor(x))

    def transformaciones(media: float, desv: float):
        """
        Preprocesamiento de EVALUACIÓN (sin data augmentation, que solo se usa al
        entrenar): píxeles 0–255 -> 0–1 y normalización con la media y desviación del
        conjunto de entrenamiento guardadas en cnn_mejor.pt.
        """
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[media], std=[desv]),
        ])

    @lru_cache(maxsize=None)
    def cargar_modelo(ruta=RUTA_MODELO):
        """
        Carga una sola vez el punto de control de Colab:
            {"estado": state_dict, "media": float, "desv": float, "umbral": float, ...}
        weights_only=True solo lee tensores y tipos básicos (no ejecuta código del archivo).
        """
        punto = torch.load(ruta, map_location="cpu", weights_only=True)
        modelo = RedRadiografia()
        modelo.load_state_dict(punto["estado"])  # falla si la arquitectura no coincide
        modelo.eval()  # desactiva Dropout y fija BatchNorm
        return modelo, punto


def contar_parametros(modelo) -> int:
    """Número de parámetros entrenables (pesos y sesgos)."""
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Utilidades de entrada
# --------------------------------------------------------------------------- #
def _a_imagen_pil(ruta_o_array) -> Image.Image:
    """
    Convierte una ruta (str / Path), un arreglo NumPy o una imagen PIL en una imagen PIL
    en escala de grises de 64 x 64, como las del entrenamiento.
    """
    if isinstance(ruta_o_array, (str, Path)):
        imagen = Image.open(ruta_o_array)
    elif isinstance(ruta_o_array, Image.Image):
        imagen = ruta_o_array
    elif isinstance(ruta_o_array, np.ndarray):
        arreglo = ruta_o_array
        if arreglo.ndim == 3:                       # (alto, ancho, canales) -> gris
            arreglo = arreglo[..., :3].mean(axis=2)
        if arreglo.ndim != 2:
            raise ValueError(f"Se esperaba una imagen 2D o 3D; forma recibida {ruta_o_array.shape}.")
        if arreglo.dtype != np.uint8:               # flotantes 0–1 o 0–255 -> uint8
            escala = 255.0 if arreglo.max() <= 1.0 else 1.0
            arreglo = np.clip(arreglo * escala, 0, 255).round().astype(np.uint8)
        imagen = Image.fromarray(arreglo)
    else:
        raise TypeError("predecir_imagen acepta una ruta, un arreglo NumPy o una imagen PIL.")

    imagen = imagen.convert("L")
    if imagen.size != (TAMANO, TAMANO):
        imagen = imagen.resize((TAMANO, TAMANO), Image.BILINEAR)
    return imagen


# --------------------------------------------------------------------------- #
# Modo 2: predicciones precalculadas en Colab
# --------------------------------------------------------------------------- #
def _predecir_precalculada(ruta_o_array, ruta_predicciones: Path, motivo: str) -> dict:
    """
    Busca la imagen POR NOMBRE DE ARCHIVO en el JSON generado en Colab.

    Solo funciona con rutas: un arreglo NumPy no tiene nombre con qué buscarlo, y no
    tendría sentido devolver una probabilidad que el modelo nunca calculó.
    """
    if not isinstance(ruta_o_array, (str, Path)):
        raise RuntimeError(
            f"{motivo} Sin PyTorch solo se pueden consultar las imágenes de demo por su ruta; "
            "instala requirements-cnn.txt para clasificar arreglos o imágenes nuevas."
        )
    ruta_predicciones = Path(ruta_predicciones)
    if not ruta_predicciones.exists():
        raise RuntimeError(f"{motivo} Tampoco existe {ruta_predicciones}; copia ahí el JSON "
                           "que genera el notebook 05 en Colab.")

    with open(ruta_predicciones, encoding="utf-8") as archivo:
        predicciones = json.load(archivo)
    nombre = Path(ruta_o_array).name
    if nombre not in predicciones:
        raise RuntimeError(
            f"{motivo} La imagen '{nombre}' no tiene predicción precalculada en "
            f"{ruta_predicciones.name} (disponibles: {sorted(predicciones)}). "
            "Instala requirements-cnn.txt para clasificar imágenes nuevas."
        )
    registro = predicciones[nombre]
    return {"clase": registro["clase"], "prob_neumonia": float(registro["prob_neumonia"]),
            "origen": ORIGEN_COLAB}


# --------------------------------------------------------------------------- #
# Función pública
# --------------------------------------------------------------------------- #
def predecir_imagen(ruta_o_array, ruta_modelo=RUTA_MODELO,
                    ruta_predicciones=RUTA_PREDICCIONES, usar_torch=None) -> dict:
    """
    Clasifica una radiografía de tórax.

    Devuelve {"clase": "NORMAL" | "NEUMONÍA", "prob_neumonia": float 0–1, "origen": str}.
    `origen` indica si la predicción la calculó el modelo local o si es la precalculada
    en Colab (ver la limitación de infraestructura al inicio del archivo).
    usar_torch=False fuerza el modo precalculado (útil en pruebas).
    """
    if usar_torch is None:
        usar_torch = TORCH_DISPONIBLE

    if usar_torch and Path(ruta_modelo).exists():
        modelo, punto = cargar_modelo(ruta_modelo)
        imagen = _a_imagen_pil(ruta_o_array)
        x = transformaciones(punto["media"], punto["desv"])(imagen).unsqueeze(0)
        with torch.no_grad():
            prob = torch.softmax(modelo(x), dim=1)[0, 1].item()
        clase = CLASES[1] if prob >= punto.get("umbral", UMBRAL) else CLASES[0]
        return {"clase": clase, "prob_neumonia": round(float(prob), 4), "origen": ORIGEN_LOCAL}

    motivo = ("PyTorch no está instalado." if not usar_torch
              else f"No existe el modelo {Path(ruta_modelo).name}.")
    return _predecir_precalculada(ruta_o_array, ruta_predicciones, motivo)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    print(f"PyTorch disponible: {'sí' if TORCH_DISPONIBLE else 'no'}")
    imagenes = sorted(RUTA_DEMO.glob("*.png"))
    if not imagenes:
        print(f"No hay imágenes en {RUTA_DEMO}; copia ahí las del ZIP de Colab.")
        return
    for ruta in imagenes:
        try:
            r = predecir_imagen(ruta)
            print(f"{ruta.name:<22} -> {r['clase']:<9} P(neumonía) = {r['prob_neumonia']:.3f}"
                  f"   [{r['origen']}]")
        except RuntimeError as error:
            print(f"{ruta.name:<22} -> ERROR: {error}")


if __name__ == "__main__":
    main()
