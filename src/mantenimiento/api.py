"""API y página: reciben una lectura y dicen si conviene revisar la máquina."""

import json
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from .datos import RAIZ
from .modelo import CARPETA, SUGERENCIAS, cargar_modelo
from .registro import BASE, Registro

KELVIN = 273.15
PAGINA = Path(__file__).parent / "web" / "index.html"
EJEMPLOS = RAIZ / "resultados" / "ejemplos.json"

NOMBRES = {
    "temp_aire": "temperatura del aire",
    "temp_proceso": "temperatura del proceso",
    "rpm": "velocidad",
    "torque": "torque",
    "desgaste": "desgaste de la herramienta",
    "dif_temp": "diferencia entre las dos temperaturas",
    "potencia": "potencia",
    "esfuerzo": "torque para ese desgaste",
}


class Lectura(BaseModel):
    """Lo que mandan los sensores de una máquina."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    tipo: Literal["L", "M", "H"] = Field(description="Calidad de la pieza: baja, media o alta")
    temp_aire_c: float = Field(ge=-30, le=80, description="Temperatura del aire en °C")
    temp_proceso_c: float = Field(ge=-30, le=300, description="Temperatura del proceso en °C")
    rpm: float = Field(gt=0, le=20_000, description="Velocidad de giro")
    torque: float = Field(ge=0, le=1_000, description="Torque en Nm")
    desgaste: float = Field(ge=0, le=10_000, description="Minutos de uso de la herramienta")

    def tabla(self) -> pd.DataFrame:
        """La lectura como la conoce el modelo, que se entrenó en kelvin."""
        return pd.DataFrame(
            [
                {
                    "tipo": self.tipo,
                    "temp_aire": round(self.temp_aire_c + KELVIN, 2),
                    "temp_proceso": round(self.temp_proceso_c + KELVIN, 2),
                    "rpm": self.rpm,
                    "torque": self.torque,
                    "desgaste": self.desgaste,
                }
            ]
        )


class Razon(BaseModel):
    """Riesgo que habría si esa medida estuviera en su valor normal."""

    medida: str
    riesgo_si_fuera_normal: float
    baja: float


class Resultado(BaseModel):
    """Respuesta para una lectura."""

    id: int | None
    version: str
    riesgo: float
    umbral: float
    aviso: bool
    razones: list[Razon]
    sugerencia: str | None
    fuera_de_lo_visto: list[str]


class Revision(BaseModel):
    """Lo que encontró la persona que fue a ver la máquina."""

    fallo: bool


def crear_app(modelos: Path = CARPETA, base: Path = BASE) -> FastAPI:
    """Arma la aplicación con el modelo publicado."""
    modelo = cargar_modelo(carpeta=modelos)
    registro = Registro(base)
    app = FastAPI(title="Aviso de fallas en máquinas", version=modelo.version)

    @app.get("/", include_in_schema=False)
    def pagina() -> FileResponse:
        return FileResponse(PAGINA)

    @app.get("/salud")
    def salud() -> dict:
        """Dice si la API está lista y con qué versión del modelo."""
        return {"estado": "ok", "version": modelo.version}

    @app.get("/modelo")
    def ficha() -> dict:
        """Con qué se entrenó el modelo publicado y qué resultados dio en su prueba."""
        return modelo.ficha

    @app.get("/ejemplos")
    def ejemplos() -> list[dict]:
        """Lecturas reales que el modelo no vio al entrenar."""
        return json.loads(EJEMPLOS.read_text(encoding="utf-8"))

    @app.post("/prediccion")
    def prediccion(lectura: Lectura, guardar: bool = True) -> Resultado:
        """Calcula el riesgo. Con guardar=false no deja registro."""
        tabla = lectura.tabla()
        riesgo = float(modelo.riesgo(tabla)[0])
        aviso = riesgo >= modelo.umbral
        razones = modelo.explicar(tabla)
        marcas = modelo.fuera_de_lo_visto(tabla).iloc[0]
        fuera = [NOMBRES[m] for m, sale in marcas.items() if sale]
        numero = None
        if guardar:
            numero = registro.anotar(
                modelo.version, tabla.to_dict("records")[0], riesgo, aviso, bool(fuera)
            )
        return Resultado(
            id=numero,
            version=modelo.version,
            riesgo=riesgo,
            umbral=modelo.umbral,
            aviso=aviso,
            razones=razones,
            sugerencia=SUGERENCIAS[razones[0]["medida"]] if aviso else None,
            fuera_de_lo_visto=fuera,
        )

    @app.post("/lecturas/{numero}/revision")
    def revision(numero: int, resultado: Revision) -> dict:
        """Guarda si la máquina sí tenía falla. El siguiente entrenamiento aprende de esto."""
        if not registro.revisar(numero, resultado.fallo):
            raise HTTPException(404, "No existe esa lectura")
        return registro.resumen(modelo.version)

    @app.get("/vigilancia")
    def vigilancia() -> dict:
        """Cómo van las últimas 200 lecturas y si ya toca reentrenar."""
        return registro.resumen(modelo.version)

    return app
