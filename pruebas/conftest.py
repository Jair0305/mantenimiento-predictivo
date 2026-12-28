"""Lo que comparten las pruebas: los datos, el modelo publicado y una API con base vacía."""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mantenimiento.api import EJEMPLOS, crear_app
from mantenimiento.datos import cargar
from mantenimiento.entrenar import separar
from mantenimiento.modelo import Modelo, cargar_modelo
from mantenimiento.registro import Registro


@pytest.fixture(scope="session")
def tabla() -> pd.DataFrame:
    return cargar()


@pytest.fixture(scope="session")
def partes(tabla: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return separar(tabla)


@pytest.fixture(scope="session")
def modelo() -> Modelo:
    return cargar_modelo()


@pytest.fixture
def registro(tmp_path) -> Registro:
    return Registro(tmp_path / "lecturas.db")


@pytest.fixture
def api(tmp_path) -> TestClient:
    return TestClient(crear_app(base=tmp_path / "lecturas.db"))


@pytest.fixture(scope="session")
def guardados() -> list[dict]:
    """Los ejemplos de la página, tal como los dejó el entrenamiento."""
    return json.loads(EJEMPLOS.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def ejemplos(guardados: list[dict]) -> dict[str, dict]:
    """Los mismos, por nombre y solo con lo que recibe la API."""
    extra = ("nombre", "lectura", "fallo")
    return {e["nombre"]: {k: v for k, v in e.items() if k not in extra} for e in guardados}
