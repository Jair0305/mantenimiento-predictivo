"""La prueba está bien apartada, el costo se suma bien y las revisiones se reparten bien."""

import numpy as np
import pandas as pd
import pytest

from mantenimiento.datos import SENSORES
from mantenimiento.entrenar import confianza, medir, repartir_revisadas


def test_ninguna_lectura_de_prueba_se_estudia(partes):
    entreno, prueba = partes
    assert len(prueba) == 2000
    assert not set(entreno["lectura"]) & set(prueba["lectura"])
    assert entreno["falla"].mean() == pytest.approx(prueba["falla"].mean(), abs=0.001)


def test_costo_contado_a_mano():
    falla = pd.Series([1, 1, 1, 0, 0, 0, 0, 0])
    riesgo = np.array([0.9, 0.1, 0.05, 0.3, 0.09, 0.0, 0.0, 0.0])
    m = medir(falla, riesgo)
    assert (m["avisadas"], m["sin_avisar"], m["avisos_de_mas"]) == (2, 1, 1)
    # Dos revisiones que sirvieron, una de más y una falla que cuesta diez.
    assert m["costo"] == 13


def test_confianza_compara_lo_dicho_con_lo_que_paso():
    salida = confianza(pd.Series([0, 0, 1, 1]), np.array([0.0, 0.005, 0.8, 0.7]))
    assert salida == [
        {"lecturas": 2, "riesgo_que_dijo": 0.003, "parte_que_fallo": 0.0},
        {"lecturas": 2, "riesgo_que_dijo": 0.75, "parte_que_fallo": 1.0},
    ]


NUEVA = {
    "tipo": "L",
    "temp_aire": 310.0,
    "temp_proceso": 318.0,
    "rpm": 1300.0,
    "torque": 50.0,
    "desgaste": 120.0,
}


def anotar(registro, medidas: dict, fallo: bool | None) -> None:
    numero = registro.anotar("v1", medidas, riesgo=0.5, aviso=True, fuera=False)
    if fallo is not None:
        registro.revisar(numero, fallo)


def test_lo_revisado_se_reparte_entre_entrenar_y_probar(partes, registro):
    _, prueba = partes
    for i in range(10):
        anotar(registro, NUEVA | {"desgaste": float(i)}, fallo=i % 2 == 0)
    anotar(registro, NUEVA, fallo=None)  # nadie la ha revisado

    entrenar, probar = repartir_revisadas(prueba, registro)

    assert list(entrenar["id"]) == [1, 2, 3, 4, 6, 7, 8, 9]
    assert list(probar["id"]) == [5, 10]
    assert list(probar["falla"]) == [1, 0]
    assert (entrenar["dif_temp"] == 8.0).all()


def test_una_lectura_de_la_prueba_no_se_puede_estudiar(partes, registro):
    _, prueba = partes
    repetida = prueba.iloc[[0]][["tipo", *SENSORES]].to_dict("records")[0]
    anotar(registro, repetida, fallo=True)
    entrenar, probar = repartir_revisadas(prueba, registro)
    assert entrenar.empty
    assert probar.empty


def test_sin_revisiones_no_cambia_nada(partes, registro):
    entreno, prueba = partes
    entrenar, probar = repartir_revisadas(prueba, registro)
    assert probar.empty
    pd.testing.assert_frame_equal(pd.concat([entreno, entrenar]), entreno)
