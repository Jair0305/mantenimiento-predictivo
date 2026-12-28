"""Lecturas de la máquina: cargarlas, revisarlas y calcular medidas físicas."""

import math
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
ARCHIVO = RAIZ / "datos" / "ai4i2020.csv"

COLUMNAS = {
    "UDI": "lectura",
    "Product ID": "pieza",
    "Type": "tipo",
    "Air temperature [K]": "temp_aire",
    "Process temperature [K]": "temp_proceso",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "desgaste",
    "Machine failure": "falla",
    "TWF": "por_herramienta",
    "HDF": "por_calor",
    "PWF": "por_potencia",
    "OSF": "por_esfuerzo",
    "RNF": "por_azar",
}

SENSORES = ["temp_aire", "temp_proceso", "rpm", "torque", "desgaste"]
FISICAS = ["dif_temp", "potencia", "esfuerzo"]
CALIDAD = {"L": 0, "M": 1, "H": 2}

# La causa de la falla se conoce después de la falla. Si el modelo la viera al
# entrenar haría trampa, así que estas columnas solo sirven para revisar resultados.
CAUSAS = ["por_herramienta", "por_calor", "por_potencia", "por_esfuerzo", "por_azar"]

ENTRADAS_SIMPLES = [*SENSORES, "calidad"]
ENTRADAS = [*ENTRADAS_SIMPLES, *FISICAS]


def cargar(archivo: Path = ARCHIVO) -> pd.DataFrame:
    """Lee el archivo, revisa que esté completo y agrega las medidas físicas."""
    tabla = pd.read_csv(archivo)
    faltan = [c for c in COLUMNAS if c not in tabla.columns]
    if faltan:
        raise ValueError(f"Al archivo le faltan columnas: {', '.join(faltan)}")
    tabla = tabla.rename(columns=COLUMNAS)[list(COLUMNAS.values())]
    revisar(tabla)
    return con_medidas(tabla)


def revisar(tabla: pd.DataFrame) -> None:
    """Detiene el programa si los datos no se pueden usar."""
    problemas = []
    if tabla.isna().any().any():
        problemas.append("hay celdas vacías")
    if not set(tabla["tipo"]) <= set(CALIDAD):
        problemas.append("hay tipos de pieza desconocidos")
    if not set(tabla["falla"]) <= {0, 1}:
        problemas.append("la columna de falla tiene valores distintos de 0 y 1")
    if tabla["pieza"].duplicated().any():
        problemas.append("hay piezas repetidas")
    if (tabla[["rpm", "torque", "desgaste"]] < 0).any().any():
        problemas.append("hay medidas negativas")
    if problemas:
        raise ValueError("Datos con problemas: " + "; ".join(problemas))


def con_medidas(tabla: pd.DataFrame) -> pd.DataFrame:
    """Agrega las medidas físicas que un sensor no da por sí solo.

    dif_temp: grados entre el proceso y el aire. Si es poca, la máquina no se enfría.
    potencia: torque por velocidad de giro, en watts.
    esfuerzo: torque por minutos de desgaste de la herramienta.

    dif_temp se redondea porque la computadora resta 309.4 - 300.8 y da 8.59999. Los datos
    traen 12 fallas por calor que solo existen por eso, y el modelo no debe aprenderlo.
    """
    return tabla.assign(
        calidad=tabla["tipo"].map(CALIDAD),
        dif_temp=(tabla["temp_proceso"] - tabla["temp_aire"]).round(2),
        potencia=tabla["torque"] * tabla["rpm"] * 2 * math.pi / 60,
        esfuerzo=tabla["torque"] * tabla["desgaste"],
    )


def etiquetas_que_no_cuadran(tabla: pd.DataFrame) -> pd.DataFrame:
    """Lecturas donde la falla y su causa se contradicen."""
    tiene_causa = tabla[CAUSAS].any(axis=1)
    return tabla[tiene_causa != (tabla["falla"] == 1)]


def reglas_publicadas(tabla: pd.DataFrame) -> pd.Series:
    """Las tres reglas físicas con las que se generaron estos datos.

    Vienen en la documentación de la UCI. El modelo no las recibe: se usan como
    referencia, para saber qué tan cerca llegó aprendiendo solo de ejemplos.
    """
    limite = tabla["tipo"].map({"L": 11_000, "M": 12_000, "H": 13_000})
    # Sin redondear, como la calculó quien hizo los datos. Así cuadran las 115 fallas por calor.
    calor = (tabla["temp_proceso"] - tabla["temp_aire"] < 8.6) & (tabla["rpm"] < 1380)
    potencia = (tabla["potencia"] < 3500) | (tabla["potencia"] > 9000)
    esfuerzo = tabla["esfuerzo"] > limite
    return calor | potencia | esfuerzo
