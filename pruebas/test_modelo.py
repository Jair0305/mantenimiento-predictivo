"""El modelo publicado da los resultados que dice su ficha y no se deja cambiar por fuera."""

import shutil

import pytest

from mantenimiento.datos import ARCHIVO, SENSORES
from mantenimiento.entrenar import medir
from mantenimiento.modelo import CARPETA, cargar_modelo, guardar, huella, publicar
from mantenimiento.vigilar import PRIMEROS, primer_aviso


def test_repite_los_resultados_de_su_ficha(modelo, partes):
    _, prueba = partes
    assert medir(prueba["falla"], modelo.riesgo(prueba), modelo.umbral) == modelo.ficha["prueba"]


def test_la_ficha_es_de_estos_datos(modelo):
    assert modelo.ficha["datos"]["huella"] == huella(ARCHIVO)


def test_explica_una_falla_por_calor(modelo, tabla):
    lectura = tabla[tabla["lectura"] == 4088][["tipo", *SENSORES]]
    primera, *otras = modelo.explicar(lectura)
    assert primera["medida"] == "Temperatura"
    assert primera["riesgo_si_fuera_normal"] < modelo.umbral
    assert all(primera["baja"] >= otra["baja"] for otra in otras)


def test_marca_lo_que_nunca_vio(modelo, tabla):
    lectura = tabla.head(1)[["tipo", *SENSORES]]
    assert not modelo.fuera_de_lo_visto(lectura).iloc[0].any()
    caliente = modelo.fuera_de_lo_visto(lectura.assign(temp_aire=320.0)).iloc[0]
    assert caliente["temp_aire"]
    assert not caliente["torque"]


@pytest.fixture
def copia(tmp_path):
    return shutil.copytree(CARPETA, tmp_path / "modelos")


def test_cada_modelo_guardado_es_una_version_nueva(copia, modelo):
    ficha = {k: v for k, v in modelo.ficha.items() if k not in ("version", "huella")}
    nueva = guardar(modelo.clasificador, ficha, copia)
    assert nueva != modelo.version
    assert cargar_modelo(carpeta=copia).version == modelo.version  # guardar no publica

    publicar(nueva, copia)
    assert cargar_modelo(carpeta=copia).version == nueva

    publicar(modelo.version, copia)  # y se puede regresar
    assert cargar_modelo(carpeta=copia).version == modelo.version


def test_no_publica_una_version_que_no_existe(copia):
    with pytest.raises(ValueError, match="No existe la versión v99"):
        publicar("v99", copia)


def test_no_abre_un_modelo_cambiado(copia, modelo):
    archivo = copia / modelo.version / "modelo.joblib"
    archivo.write_bytes(archivo.read_bytes() + b"x")
    for abrir in (cargar_modelo, publicar):
        with pytest.raises(ValueError, match="cambió desde que se guardó"):
            abrir(modelo.version, copia)


def test_la_vigilancia_avisa_antes_del_calor(tabla):
    """La ola de fallas por calor empieza después de la lectura 4,000."""
    assert PRIMEROS < primer_aviso(tabla) < 4000
