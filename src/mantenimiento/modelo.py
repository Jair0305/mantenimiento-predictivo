"""Una versión publicada del modelo: guardarla, cargarla, predecir y explicar."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin

from .datos import RAIZ, SENSORES, con_medidas

CARPETA = RAIZ / "modelos"

# Si más de 5 de cada 100 lecturas recientes salen de lo conocido, toca reentrenar.
LIMITE_FUERA = 0.05

GRUPOS = {
    "Temperatura": ["temp_aire", "temp_proceso"],
    "Carga (torque y velocidad)": ["rpm", "torque"],
    "Desgaste de la herramienta": ["desgaste"],
}
SUGERENCIAS = {
    "Temperatura": "Revisa el enfriamiento de la máquina.",
    "Carga (torque y velocidad)": "Revisa la carga: el torque y la velocidad.",
    "Desgaste de la herramienta": "Revisa la herramienta y cámbiala si hace falta.",
}


@dataclass(frozen=True)
class Modelo:
    """El modelo entrenado junto con su ficha: con qué se entrenó y qué resultados dio."""

    version: str
    ficha: dict
    clasificador: ClassifierMixin

    @property
    def umbral(self) -> float:
        """Riesgo a partir del cual conviene avisar."""
        return self.ficha["umbral"]

    def riesgo(self, lecturas: pd.DataFrame) -> np.ndarray:
        """Probabilidad de falla de cada lectura, de 0 a 1."""
        tabla = con_medidas(lecturas)
        return self.clasificador.predict_proba(tabla[self.ficha["entradas"]])[:, 1]

    def fuera_de_lo_visto(self, lecturas: pd.DataFrame) -> pd.DataFrame:
        """Marca las medidas que se salen de lo que el modelo conoció al entrenar."""
        return fuera_de_rango(con_medidas(lecturas), self.ficha["rangos"])

    def explicar(self, lectura: pd.DataFrame) -> list[dict]:
        """Dice cuánto bajaría el riesgo si cada medida estuviera en su valor normal."""
        normales = self.ficha["normales"]
        versiones = [lectura.assign(**{c: normales[c] for c in cols}) for cols in GRUPOS.values()]
        actual, *cambiados = self.riesgo(pd.concat([lectura, *versiones], ignore_index=True))
        razones = [
            {"medida": nombre, "riesgo_si_fuera_normal": float(r), "baja": float(actual - r)}
            for nombre, r in zip(GRUPOS, cambiados, strict=True)
        ]
        return sorted(razones, key=lambda r: r["baja"], reverse=True)


def rangos(tabla: pd.DataFrame, medidas: list[str]) -> dict[str, list[float]]:
    """Valor mínimo y máximo de cada medida en los datos de entrenamiento."""
    return {m: [float(tabla[m].min()), float(tabla[m].max())] for m in medidas}


def fuera_de_rango(tabla: pd.DataFrame, limites: dict[str, list[float]]) -> pd.DataFrame:
    """Compara cada medida contra el mínimo y el máximo conocidos."""
    return pd.DataFrame({m: ~tabla[m].between(lo, hi) for m, (lo, hi) in limites.items()})


def normales(tabla: pd.DataFrame) -> dict[str, float]:
    """Valor típico (mediana) de cada sensor."""
    return {s: float(tabla[s].median()) for s in SENSORES}


def huella(archivo: Path) -> str:
    """SHA-256 del archivo, para saber si alguien lo cambió."""
    return hashlib.sha256(archivo.read_bytes()).hexdigest()


def guardar(clasificador: ClassifierMixin, ficha: dict, carpeta: Path = CARPETA) -> str:
    """Guarda el modelo como la siguiente versión. No la publica."""
    usadas = [int(p.name[1:]) for p in carpeta.glob("v*") if p.name[1:].isdigit()]
    version = f"v{max(usadas, default=0) + 1}"
    destino = carpeta / version
    destino.mkdir(parents=True)
    joblib.dump(clasificador, destino / "modelo.joblib", compress=3)
    completa = {"version": version, **ficha, "huella": huella(destino / "modelo.joblib")}
    texto = json.dumps(completa, ensure_ascii=False, indent=2)
    (destino / "ficha.json").write_text(texto + "\n", encoding="utf-8", newline="\n")
    return version


def publicar(version: str, carpeta: Path = CARPETA) -> Modelo:
    """Deja esa versión como la que usa la API, si abre bien. Sirve para regresar a una anterior."""
    modelo = cargar_modelo(version, carpeta)
    (carpeta / "actual.txt").write_text(version + "\n", encoding="utf-8", newline="\n")
    return modelo


def cargar_modelo(version: str | None = None, carpeta: Path = CARPETA) -> Modelo:
    """Carga una versión, o la publicada si no se dice cuál."""
    if version is None:
        version = (carpeta / "actual.txt").read_text(encoding="utf-8").strip()
    origen = carpeta / version
    if not (origen / "ficha.json").exists():
        raise ValueError(f"No existe la versión {version}")
    ficha = json.loads((origen / "ficha.json").read_text(encoding="utf-8"))
    # joblib ejecuta código al cargar, así que solo se abre el archivo que se guardó aquí.
    if huella(origen / "modelo.joblib") != ficha["huella"]:
        raise ValueError(f"El archivo del modelo {version} cambió desde que se guardó")
    clasificador = joblib.load(origen / "modelo.joblib")
    return Modelo(version=version, ficha=ficha, clasificador=clasificador)
