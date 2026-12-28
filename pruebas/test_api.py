"""La API calcula, guarda, recibe revisiones y rechaza lo que no tiene sentido."""

import pytest


def test_abre_la_pagina(api):
    respuesta = api.get("/")
    assert respuesta.status_code == 200
    assert "Aviso de fallas en máquinas" in respuesta.text


def test_salud_y_ficha(api, modelo):
    assert api.get("/salud").json() == {"estado": "ok", "version": modelo.version}
    assert api.get("/modelo").json()["prueba"] == modelo.ficha["prueba"]


def test_avisa_de_una_falla_por_calor(api, ejemplos):
    r = api.post("/prediccion", json=ejemplos["Calor"]).json()
    assert r["aviso"] is True
    assert r["riesgo"] >= r["umbral"]
    assert r["razones"][0]["medida"] == "Temperatura"
    assert r["sugerencia"] == "Revisa el enfriamiento de la máquina."
    assert r["fuera_de_lo_visto"] == []
    assert r["id"] == 1


def test_no_avisa_de_una_maquina_normal(api, ejemplos):
    r = api.post("/prediccion", json=ejemplos["Normal"]).json()
    assert r["aviso"] is False
    assert r["sugerencia"] is None


def test_calcula_lo_mismo_que_con_los_datos_originales(api, guardados, ejemplos, modelo, tabla):
    """Pasar de grados centígrados a kelvin no cambia el resultado."""
    for e in guardados:
        r = api.post("/prediccion", json=ejemplos[e["nombre"]]).json()
        directo = modelo.riesgo(tabla[tabla["lectura"] == e["lectura"]])[0]
        assert r["riesgo"] == pytest.approx(directo)


def test_puede_calcular_sin_guardar(api, ejemplos):
    r = api.post("/prediccion?guardar=false", json=ejemplos["Calor"]).json()
    assert r["id"] is None
    assert api.get("/vigilancia").json()["lecturas"] == 0


@pytest.mark.parametrize(
    "cambio",
    [
        {"tipo": "X"},
        {"torque": -5},
        {"rpm": 0},
        {"temp_aire_c": 300},
        {"desgaste": "mucho"},
        {"otra_cosa": 1},
    ],
)
def test_rechaza_lecturas_imposibles(api, ejemplos, cambio):
    respuesta = api.post("/prediccion", json=ejemplos["Normal"] | cambio)
    assert respuesta.status_code == 422
    assert api.get("/vigilancia").json()["lecturas"] == 0


def test_rechaza_una_lectura_incompleta(api, ejemplos):
    incompleta = {k: v for k, v in ejemplos["Normal"].items() if k != "torque"}
    assert api.post("/prediccion", json=incompleta).status_code == 422


def test_guarda_lo_que_encontraron(api, ejemplos):
    numero = api.post("/prediccion", json=ejemplos["Calor"]).json()["id"]
    r = api.post(f"/lecturas/{numero}/revision", json={"fallo": True}).json()
    assert (r["lecturas"], r["avisos"], r["revisadas"], r["con_falla"]) == (1, 1, 1, 1)


def test_se_puede_corregir_una_revision(api, ejemplos):
    numero = api.post("/prediccion", json=ejemplos["Calor"]).json()["id"]
    api.post(f"/lecturas/{numero}/revision", json={"fallo": True})
    r = api.post(f"/lecturas/{numero}/revision", json={"fallo": False}).json()
    assert (r["lecturas"], r["revisadas"], r["con_falla"]) == (1, 1, 0)


def test_no_revisa_una_lectura_que_no_existe(api):
    respuesta = api.post("/lecturas/99/revision", json={"fallo": True})
    assert respuesta.status_code == 404


def test_pide_reentrenar_cuando_cambian_las_condiciones(api, ejemplos):
    normal = ejemplos["Normal"]
    for _ in range(19):
        api.post("/prediccion", json=normal)
    api.post("/prediccion", json=normal | {"temp_aire_c": 40})
    assert api.get("/vigilancia").json()["reentrenar"] is False  # 1 de 20 es justo 5 %

    r = api.post("/prediccion", json=normal | {"temp_aire_c": 40}).json()
    assert r["fuera_de_lo_visto"][0] == "temperatura del aire"
    assert api.get("/vigilancia").json()["reentrenar"] is True


def test_una_version_nueva_empieza_sin_pendientes(registro):
    for _ in range(30):
        registro.anotar("v1", {}, riesgo=0.0, aviso=False, fuera=True)
    assert registro.resumen("v1")["reentrenar"] is True
    assert registro.resumen("v2")["reentrenar"] is False
    assert registro.resumen("v2")["lecturas"] == 30
