"""Compara modelos, prueba el elegido y lo guarda como una versión nueva.

python -m mantenimiento.entrenar
"""

import json
from datetime import date

import mlflow
import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.base import ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .datos import (
    ARCHIVO,
    CAUSAS,
    ENTRADAS,
    ENTRADAS_SIMPLES,
    FISICAS,
    RAIZ,
    SENSORES,
    cargar,
    con_medidas,
    etiquetas_que_no_cuadran,
    reglas_publicadas,
)
from .modelo import Modelo, cargar_modelo, guardar, huella, normales, publicar, rangos
from .registro import BASE, Registro

SEMILLA = 7
RESULTADOS = RAIZ / "resultados"

# Supuesto: una falla sin aviso cuesta lo mismo que 10 revisiones. Entonces conviene
# revisar cuando el riesgo llega a 1 en 10. En una planta, este número lo da mantenimiento.
COSTO_FALLA = 10
UMBRAL = 1 / COSTO_FALLA


def logistica(semilla: int = SEMILLA) -> ClassifierMixin:
    """Modelo sencillo de referencia: suma las medidas, cada una con su peso."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=semilla))


def bosque(semilla: int = SEMILLA) -> ClassifierMixin:
    """100 árboles de decisión que votan. Cada uno ve una parte distinta de los datos."""
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=semilla)


def corregido(semilla: int = SEMILLA) -> ClassifierMixin:
    """El bosque, con su porcentaje ajustado a lo que de verdad pasó.

    El bosque solo exagera: de cada 100 máquinas a las que les da entre 10 y 30 % de
    riesgo, fallan unas 6. La corrección se aprende con los datos de entrenamiento.
    """
    return CalibratedClassifierCV(bosque(semilla), method="isotonic", cv=5, ensemble=False)


CANDIDATOS = {
    "Regresión logística, solo sensores": (logistica, ENTRADAS_SIMPLES),
    "Bosque, solo sensores": (bosque, ENTRADAS_SIMPLES),
    "Bosque, con medidas físicas": (bosque, ENTRADAS),
    "Bosque corregido, con medidas físicas": (corregido, ENTRADAS),
}


def separar(tabla: pd.DataFrame, semilla: int = SEMILLA) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aparta 2 de cada 10 lecturas para la prueba, con la misma proporción de fallas."""
    entreno, prueba = train_test_split(
        tabla, test_size=0.2, stratify=tabla["falla"], random_state=semilla
    )
    return entreno, prueba


def repartir_revisadas(
    prueba: pd.DataFrame, registro: Registro
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reparte lo que la gente ya revisó: una de cada cinco para probar, el resto para entrenar.

    Si la planta cambió, la prueba de siempre no lo nota, así que también tiene que crecer.
    El número de la lectura decide de qué lado queda y ya no cambia. Las que son iguales a
    una de la prueba no entran: si el modelo las estudiara, su calificación no valdría.
    """
    nuevas = pd.DataFrame(registro.revisadas())
    if nuevas.empty:
        return prueba.head(0), prueba.head(0)
    llave = ["tipo", *SENSORES]
    de_prueba = set(prueba[llave].itertuples(index=False, name=None))
    repetida = [fila in de_prueba for fila in nuevas[llave].itertuples(index=False, name=None)]
    nuevas = con_medidas(nuevas[~np.array(repetida)])
    para_probar = nuevas["id"] % 5 == 0
    return nuevas[~para_probar], nuevas[para_probar]


def medir(falla: pd.Series, riesgo: np.ndarray, umbral: float = UMBRAL) -> dict:
    """Cuenta aciertos y errores, y los suma en una sola moneda: revisiones."""
    avisa = np.asarray(riesgo) >= umbral
    hubo = falla.to_numpy() == 1
    avisadas = int((avisa & hubo).sum())
    de_mas = int((avisa & ~hubo).sum())
    sin_avisar = int((~avisa & hubo).sum())
    return {
        "lecturas": len(hubo),
        "fallas": int(hubo.sum()),
        "avisadas": avisadas,
        "sin_avisar": sin_avisar,
        "avisos_de_mas": de_mas,
        "costo": avisadas + de_mas + sin_avisar * COSTO_FALLA,
        "exactitud": round(float((avisa == hubo).mean()), 4),
        "area_precision_exhaustividad": round(float(average_precision_score(hubo, riesgo)), 3),
    }


def riesgo_cruzado(entreno: pd.DataFrame, nombre: str) -> np.ndarray:
    """Riesgo que un candidato le da a cada lectura sin haberla estudiado.

    Es la validación cruzada: parte el entrenamiento en cinco, entrena con cuatro y
    calcula con la que falta, hasta pasar por todas. La prueba no se toca.
    """
    crear, entradas = CANDIDATOS[nombre]
    partes = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    return cross_val_predict(
        crear(), entreno[entradas], entreno["falla"], cv=partes, method="predict_proba"
    )[:, 1]


def confianza(falla: pd.Series, riesgo: np.ndarray) -> list[dict]:
    """Compara el riesgo que dijo el modelo con lo que de verdad pasó."""
    tabla = pd.DataFrame({"riesgo": riesgo, "falla": falla.to_numpy()})
    tabla["grupo"] = pd.cut(tabla["riesgo"], [0, 0.01, 0.1, 0.3, 0.6, 0.9, 1], include_lowest=True)
    return [
        {
            "lecturas": len(g),
            "riesgo_que_dijo": round(float(g["riesgo"].mean()), 3),
            "parte_que_fallo": round(float(g["falla"].mean()), 3),
        }
        for _, g in tabla.groupby("grupo", observed=True)
    ]


def por_causa(prueba: pd.DataFrame, riesgo: np.ndarray) -> dict[str, dict[str, int]]:
    """De cada causa de falla, cuántas hubo y cuántas se avisaron."""
    fallas = prueba.assign(avisa=riesgo >= UMBRAL).query("falla == 1")
    grupos = {c: fallas[fallas[c] == 1] for c in CAUSAS}
    grupos["sin_causa_registrada"] = fallas[~fallas[CAUSAS].any(axis=1)]
    return {c: {"fallas": len(g), "avisadas": int(g["avisa"].sum())} for c, g in grupos.items()}


def repetir(tabla: pd.DataFrame, nombre: str, veces: int = 8) -> list[dict]:
    """Repite la prueba con otros repartos, para saber cuánto fue suerte."""
    crear, entradas = CANDIDATOS[nombre]
    salidas = []
    for semilla in range(veces):
        entreno, prueba = separar(tabla, semilla)
        modelo = crear(semilla).fit(entreno[entradas], entreno["falla"])
        salidas.append(medir(prueba["falla"], modelo.predict_proba(prueba[entradas])[:, 1]))
    return salidas


def ejemplos(prueba: pd.DataFrame, riesgo: np.ndarray) -> list[dict]:
    """Lecturas reales de la prueba para enseñar en la página, incluida una que no vio."""
    tabla = prueba.assign(riesgo=riesgo, avisa=riesgo >= UMBRAL).sort_values("lectura")
    una_causa = tabla[CAUSAS].sum(axis=1) == 1
    buscar = {
        "Normal": tabla[(tabla["falla"] == 0) & (tabla["riesgo"] < 0.01)],
        "Calor": tabla[una_causa & (tabla["por_calor"] == 1) & tabla["avisa"]],
        "Carga anormal": tabla[una_causa & (tabla["por_potencia"] == 1) & tabla["avisa"]],
        "Herramienta gastada": tabla[una_causa & (tabla["por_esfuerzo"] == 1) & tabla["avisa"]],
        "Falla que no vio": tabla[(tabla["por_herramienta"] == 1) & ~tabla["avisa"]],
    }
    salidas = []
    for nombre, filas in buscar.items():
        if filas.empty:
            continue
        f = filas.iloc[0]
        salidas.append(
            {
                "nombre": nombre,
                "lectura": int(f["lectura"]),
                "fallo": bool(f["falla"]),
                "tipo": f["tipo"],
                "temp_aire_c": round(float(f["temp_aire"]) - 273.15, 2),
                "temp_proceso_c": round(float(f["temp_proceso"]) - 273.15, 2),
                "rpm": int(f["rpm"]),
                "torque": float(f["torque"]),
                "desgaste": int(f["desgaste"]),
            }
        )
    return salidas


def anotar(nombre: str, cruzada: dict, prueba: dict) -> None:
    """Deja el experimento en MLflow: con qué se hizo y qué salió."""
    with mlflow.start_run(run_name=nombre):
        mlflow.log_params(
            {
                "entradas": len(CANDIDATOS[nombre][1]),
                "semilla": SEMILLA,
                "costo_falla": COSTO_FALLA,
            }
        )
        mlflow.log_metrics({f"cruzada_{k}": float(v) for k, v in cruzada.items()})
        mlflow.log_metrics({f"prueba_{k}": float(v) for k, v in prueba.items()})


def costo(modelo: Modelo, prueba: pd.DataFrame) -> int:
    """Cuánto cuesta usar esa versión en la prueba, contado en revisiones."""
    return medir(prueba["falla"], modelo.riesgo(prueba), modelo.umbral)["costo"]


def escribir(nombre: str, contenido: object) -> None:
    """Guarda un resultado en la carpeta resultados."""
    RESULTADOS.mkdir(exist_ok=True)
    texto = json.dumps(contenido, ensure_ascii=False, indent=2)
    (RESULTADOS / nombre).write_text(texto + "\n", encoding="utf-8", newline="\n")


def entrenar() -> None:
    """Todo el proceso, de los datos a la versión publicada."""
    tabla = cargar()
    entreno, prueba = separar(tabla)
    nuevas, nuevas_prueba = repartir_revisadas(prueba, Registro(BASE))
    entreno = pd.concat([entreno, nuevas], ignore_index=True)

    # Se elige el que menos cuesta en la validación cruzada.
    riesgos = {nombre: riesgo_cruzado(entreno, nombre) for nombre in CANDIDATOS}
    cruzada = {nombre: medir(entreno["falla"], r) for nombre, r in riesgos.items()}
    elegido = min(cruzada, key=lambda nombre: cruzada[nombre]["costo"])
    entradas = CANDIDATOS[elegido][1]

    # La prueba se usa hasta el final. Los demás se miden solo para poder compararlos.
    resumen = {"Nunca avisar": medir(prueba["falla"], np.zeros(len(prueba)))}
    entrenados = {}
    for nombre, (crear, sus_entradas) in CANDIDATOS.items():
        entrenados[nombre] = crear().fit(entreno[sus_entradas], entreno["falla"])
        riesgo = entrenados[nombre].predict_proba(prueba[sus_entradas])[:, 1]
        resumen[nombre] = medir(prueba["falla"], riesgo)
        anotar(nombre, cruzada[nombre], resumen[nombre])
    reglas = reglas_publicadas(prueba).to_numpy().astype(float)
    resumen["Reglas con las que se hicieron los datos"] = medir(prueba["falla"], reglas)

    riesgo = entrenados[elegido].predict_proba(prueba[entradas])[:, 1]
    r = resumen[elegido]
    ficha = {
        "fecha": date.today().isoformat(),
        "datos": {
            "archivo": ARCHIVO.name,
            "huella": huella(ARCHIVO),
            "lecturas": len(tabla),
            "fallas": int(tabla["falla"].sum()),
            "etiquetas_que_no_cuadran": len(etiquetas_que_no_cuadran(tabla)),
            "revisadas_para_entrenar": len(nuevas),
            "revisadas_para_probar": len(nuevas_prueba),
        },
        "modelo": elegido,
        "entradas": entradas,
        "semilla": SEMILLA,
        "costo_falla": COSTO_FALLA,
        "umbral": UMBRAL,
        "normales": normales(entreno),
        "rangos": rangos(entreno, [*SENSORES, *FISICAS]),
        "prueba": r,
    }
    version = guardar(entrenados[elegido], ficha)
    print(f"{version}: {elegido}")
    print(
        f"Avisó de {r['avisadas']} de {r['fallas']} fallas, "
        f"con {r['avisos_de_mas']} avisos de más en {len(prueba):,} lecturas."
    )

    try:
        actual = cargar_modelo()
    except FileNotFoundError:
        actual = None
    if actual is not None:
        completa = pd.concat([prueba, nuevas_prueba], ignore_index=True)
        nuevo, viejo = costo(cargar_modelo(version), completa), costo(actual, completa)
        print(f"Costo: {version}, {nuevo} revisiones. {actual.version}, la publicada, {viejo}.")
        if len(nuevas_prueba):
            print(f"Ya cuenta {len(nuevas_prueba)} lecturas que revisó la gente.")
        if nuevo > viejo:
            print(f"Se queda publicada {actual.version}.")
            return

    escribir("comparacion.json", {"validacion_cruzada": cruzada, "prueba": resumen})
    escribir("confianza.json", confianza(entreno["falla"], riesgos[elegido]))
    escribir("por_causa.json", por_causa(prueba, riesgo))
    escribir("ejemplos.json", ejemplos(prueba, riesgo))
    escribir("repartos.json", repetir(tabla, elegido))
    publicar(version)
    print(f"Publicada: {version}")


def principal() -> None:
    """Prepara MLflow y entrena usando cuatro núcleos."""
    mlflow.set_tracking_uri(f"sqlite:///{(RAIZ / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("mantenimiento-predictivo")
    with parallel_config(backend="threading", n_jobs=4):
        entrenar()


if __name__ == "__main__":
    principal()
