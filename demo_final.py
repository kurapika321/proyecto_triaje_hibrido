"""
Demo final del Sistema Inteligente Híbrido de Triaje Clínico (los 4 módulos integrados).

USO
    1) Demo con 3 pacientes NUEVOS (sano, caso límite, crítico):
           python demo_final.py
       Imprime los 3 reportes y los guarda en resultados/reportes_demo.txt.

    2) Paciente en vivo (por ejemplo, el que pida el docente):
           python demo_final.py --fiebre 38.9 --edad 45 --presion_sistolica 130 \
               --presion_diastolica 85 --bmi 26 --glucosa 110 --tos_seca si \
               --imagen neumonia_clara.png --saturacion alta
       Se deben dar las 7 variables. --imagen y --saturacion son opcionales.
       El reporte se imprime y se guarda en resultados/reporte_en_vivo.txt.

POR QUÉ --imagen SOLO ACEPTA data/demo/:
    En este equipo no hay PyTorch. La CNN se entrenó en Google Colab y aquí solo existen
    sus predicciones PRECALCULADAS para las 3 imágenes de data/demo/ (normal_clara.png,
    neumonia_clara.png, dudosa.png). Si se pide otra imagen, la demo lo AVISA y evalúa al
    paciente con los Módulos 1 a 3, en lugar de fallar o inventar una probabilidad.
    Se puede escribir solo el nombre (dudosa.png) o la ruta completa.
"""

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))

import cnn_radiografia  # noqa: E402
from sistema_integrado import evaluar_paciente_completo, generar_reporte  # noqa: E402

RUTA_DEMO = RAIZ / "data" / "demo"
RUTA_REPORTES = RAIZ / "resultados" / "reportes_demo.txt"
RUTA_EN_VIVO = RAIZ / "resultados" / "reporte_en_vivo.txt"

# Pacientes NUEVOS (no están en el dataset ni en los ejemplos de fusion_hibrida.py).
# Cada uno se empareja con la radiografía que mejor muestra la lógica de integración.
PACIENTES = [
    ("Paciente A · sano", {
        "fiebre": 36.5, "edad": 34, "presion_sistolica": 116, "presion_diastolica": 74,
        "bmi": 22.4, "glucosa": 88, "tos_seca": False,
    }, "normal_clara.png"),
    ("Paciente B · caso límite", {
        "fiebre": 38.2, "edad": 55, "presion_sistolica": 138, "presion_diastolica": 86,
        "bmi": 28.7, "glucosa": 150, "tos_seca": True,
    }, "dudosa.png"),
    ("Paciente C · crítico", {
        "fiebre": 39.8, "edad": 68, "presion_sistolica": 150, "presion_diastolica": 95,
        "bmi": 27.5, "glucosa": 135, "tos_seca": True,
    }, "neumonia_clara.png"),
]

VARIABLES = ["fiebre", "edad", "presion_sistolica", "presion_diastolica", "bmi", "glucosa",
             "tos_seca"]


def resolver_imagen(texto):
    """
    Devuelve (ruta, aviso). Acepta un nombre ('dudosa.png') o una ruta. Si la imagen no se
    puede evaluar en este equipo, devuelve ruta=None y un aviso claro (no lanza error).
    """
    if texto is None:
        return None, None
    ruta = Path(texto)
    if not ruta.exists() and (RUTA_DEMO / ruta.name).exists():
        ruta = RUTA_DEMO / ruta.name           # se dio solo el nombre
    disponibles = sorted(p.name for p in RUTA_DEMO.glob("*.png"))
    en_demo = ruta.exists() and ruta.resolve().parent == RUTA_DEMO.resolve()
    if en_demo or (cnn_radiografia.TORCH_DISPONIBLE and ruta.exists()):
        return ruta, None
    motivo = "no existe" if not ruta.exists() else "no está en data/demo/"
    return None, (f"AVISO: la imagen '{texto}' {motivo}. Sin PyTorch, la CNN solo tiene "
                  f"predicciones precalculadas (Colab) para: {', '.join(disponibles)}. "
                  "Se evalúa al paciente SIN imagen (Módulos 1 a 3).")


def leer_argumentos():
    parser = argparse.ArgumentParser(description="Demo final del triaje clínico híbrido.")
    parser.add_argument("--fiebre", type=float, help="temperatura en °C")
    parser.add_argument("--edad", type=float, help="años")
    parser.add_argument("--presion_sistolica", type=float, help="mmHg")
    parser.add_argument("--presion_diastolica", type=float, help="mmHg")
    parser.add_argument("--bmi", type=float, help="kg/m²")
    parser.add_argument("--glucosa", type=float, help="mg/dL")
    parser.add_argument("--tos_seca", help="si/no, true/false o 1/0")
    parser.add_argument("--imagen", help="nombre o ruta de una imagen de data/demo/")
    parser.add_argument("--saturacion", choices=["baja", "alta"], default="baja",
                        help="saturación del hospital para el agente RL (default: baja)")
    args = parser.parse_args()

    dados = [v for v in VARIABLES if getattr(args, v) is not None]
    if dados and len(dados) < len(VARIABLES):
        faltan = [f"--{v}" for v in VARIABLES if v not in dados]
        parser.error(f"para un paciente en vivo se necesitan las 7 variables; faltan: {faltan}")
    if args.imagen and not dados:
        parser.error("--imagen solo se usa junto con las 7 variables de un paciente en vivo")
    return args, bool(dados)


def tos_a_bool(texto):
    valor = str(texto).strip().lower()
    if valor in {"si", "sí", "true", "1", "s", "yes"}:
        return True
    if valor in {"no", "false", "0", "n"}:
        return False
    raise SystemExit(f"--tos_seca no reconocido: '{texto}'. Usa si/no.")


def main():
    args, en_vivo = leer_argumentos()

    if en_vivo:
        paciente = {v: getattr(args, v) for v in VARIABLES}
        paciente["tos_seca"] = tos_a_bool(args.tos_seca)
        ruta, aviso = resolver_imagen(args.imagen)
        if aviso:
            print(aviso, "\n")
        resultado = evaluar_paciente_completo(paciente, ruta, saturacion=args.saturacion)
        if aviso:
            resultado["imagen"]["aviso"] = aviso
        reporte = generar_reporte(resultado, "Paciente en vivo")
        print(reporte)
        RUTA_EN_VIVO.write_text(reporte + "\n", encoding="utf-8")
        print(f"\nReporte guardado en {RUTA_EN_VIVO.relative_to(RAIZ)}")
        return

    reportes = []
    for nombre, paciente, imagen in PACIENTES:
        resultado = evaluar_paciente_completo(paciente, RUTA_DEMO / imagen,
                                              saturacion=args.saturacion)
        reportes.append(generar_reporte(resultado, nombre))
    texto = "\n\n".join(reportes)
    print(texto)
    RUTA_REPORTES.parent.mkdir(exist_ok=True)
    RUTA_REPORTES.write_text(texto + "\n", encoding="utf-8")
    print(f"\nReportes guardados en {RUTA_REPORTES.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
