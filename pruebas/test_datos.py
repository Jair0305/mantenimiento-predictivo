"""Los datos llegan completos y ninguna respuesta se cuela en las entradas del modelo."""

import pandas as pd
import pytest

from mantenimiento.datos import (
    ARCHIVO,
    CAUSAS,
    ENTRADAS,
    cargar,
    con_medidas,
    etiquetas_que_no_cuadran,
    reglas_publicadas,
    revisar,
)


def test_estan_todas_las_lecturas(tabla):
    assert len(tabla) == 10_000
    assert tabla["falla"].sum() == 339


def test_el_modelo_no_recibe_la_respuesta():
    assert not set(ENTRADAS) & {"falla", *CAUSAS, "lectura", "pieza"}


@pytest.mark.parametrize(
    ("columna", "valor", "problema"),
    [
        ("torque", None, "celdas vacías"),
        ("torque", -1.0, "medidas negativas"),
        ("tipo", "X", "tipos de pieza desconocidos"),
        ("falla", 2, "distintos de 0 y 1"),
        ("pieza", "M14860", "piezas repetidas"),
    ],
)
def test_no_acepta_datos_con_problemas(tabla, columna, valor, problema):
    mala = tabla.head(5).copy()
    mala.loc[mala.index[3], columna] = valor
    with pytest.raises(ValueError, match=problema):
        revisar(mala)


def test_avisa_si_falta_una_columna(tmp_path):
    archivo = tmp_path / "incompleto.csv"
    pd.read_csv(ARCHIVO, nrows=5).drop(columns="Torque [Nm]").to_csv(archivo, index=False)
    with pytest.raises(ValueError, match=r"Torque \[Nm\]"):
        cargar(archivo)


def test_medidas_fisicas_a_mano():
    lectura = pd.DataFrame(
        [
            {
                "tipo": "M",
                "temp_aire": 300.8,
                "temp_proceso": 309.4,
                "rpm": 1500,
                "torque": 40.0,
                "desgaste": 100,
            }
        ]
    )
    m = con_medidas(lectura).iloc[0]
    assert m["calidad"] == 1
    assert m["dif_temp"] == 8.6
    assert m["potencia"] == pytest.approx(6283.2, abs=0.1)
    assert m["esfuerzo"] == 4000


def test_etiquetas_que_se_contradicen(tabla):
    malas = etiquetas_que_no_cuadran(tabla)
    assert len(malas) == 27
    assert malas["falla"].sum() == 9


def test_las_reglas_publicadas_reproducen_sus_causas(tabla):
    fisicas = tabla[["por_calor", "por_potencia", "por_esfuerzo"]].any(axis=1)
    assert (reglas_publicadas(tabla) == fisicas).all()
