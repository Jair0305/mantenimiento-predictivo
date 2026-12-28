"""Qué le pasa al modelo cuando cambian las condiciones de la planta.

Recorre los datos en el orden en que se tomaron, en tramos de 1,000 lecturas. Compara un
modelo que se entrenó una sola vez con otro que se vuelve a entrenar en cada tramo.

python -m mantenimiento.vigilar
"""

import pandas as pd
from joblib import parallel_config

from .datos import ENTRADAS, FISICAS, RAIZ, SENSORES, cargar
from .entrenar import RESULTADOS, corregido, escribir, medir
from .modelo import LIMITE_FUERA, fuera_de_rango, rangos

TRAMO = 1000
PRIMEROS = 3000

MEDIDAS = [*SENSORES, *FISICAS]


def parte_fuera(conocido: pd.DataFrame, nuevo: pd.DataFrame) -> float:
    """Qué parte de las lecturas nuevas se sale de lo que hubo en el entrenamiento."""
    fuera = fuera_de_rango(nuevo, rangos(conocido, MEDIDAS))
    return round(float(fuera.any(axis=1).mean()), 3)


def vida(tabla: pd.DataFrame) -> list[dict]:
    """Resultados de los dos modelos en cada tramo."""
    tabla = tabla.sort_values("lectura")
    primeros = tabla.iloc[:PRIMEROS]
    viejo = corregido().fit(primeros[ENTRADAS], primeros["falla"])
    salidas = []
    for inicio in range(PRIMEROS, len(tabla), TRAMO):
        conocido, tramo = tabla.iloc[:inicio], tabla.iloc[inicio : inicio + TRAMO]
        nuevo = corregido().fit(conocido[ENTRADAS], conocido["falla"])
        a = medir(tramo["falla"], viejo.predict_proba(tramo[ENTRADAS])[:, 1])
        b = medir(tramo["falla"], nuevo.predict_proba(tramo[ENTRADAS])[:, 1])
        salidas.append(
            {
                "desde": inicio + 1,
                "hasta": inicio + len(tramo),
                "fallas": a["fallas"],
                "por_calor": int(tramo["por_calor"].sum()),
                "viejo": {"avisadas": a["avisadas"], "avisos_de_mas": a["avisos_de_mas"]},
                "reentrenado": {"avisadas": b["avisadas"], "avisos_de_mas": b["avisos_de_mas"]},
                "fuera_viejo": parte_fuera(primeros, tramo),
                "fuera_reentrenado": parte_fuera(conocido, tramo),
            }
        )
    return salidas


def primer_aviso(tabla: pd.DataFrame, ventana: int = 200) -> int:
    """Primera lectura en la que la vigilancia pide reentrenar al modelo viejo."""
    tabla = tabla.sort_values("lectura")
    limites = rangos(tabla.iloc[:PRIMEROS], MEDIDAS)
    fuera = fuera_de_rango(tabla.iloc[PRIMEROS:], limites).any(axis=1)
    pasa = fuera.rolling(ventana).mean() > LIMITE_FUERA
    return int(tabla.loc[pasa.idxmax(), "lectura"])


def graficar(tramos: list[dict]) -> None:
    """Dos gráficas con el mismo eje: fallas avisadas y lecturas fuera de lo conocido."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tinta, gris, linea = "#191919", "#666666", "#e4e4e4"
    azul, naranja = "#257de0", "#f47230"
    x = list(range(len(tramos)))
    viejo = [100 * t["viejo"]["avisadas"] / t["fallas"] for t in tramos]
    nuevo = [100 * t["reentrenado"]["avisadas"] / t["fallas"] for t in tramos]
    fuera = [100 * t["fuera_viejo"] for t in tramos]

    plt.rcParams.update({"font.size": 11, "text.color": tinta, "axes.labelcolor": gris})
    figura, (arriba, abajo) = plt.subplots(
        2, 1, figsize=(9, 6.4), sharex=True, height_ratios=[3, 2], layout="constrained"
    )
    punto = {"linewidth": 2, "marker": "o", "markersize": 10, "markeredgewidth": 2}
    arriba.plot(x, viejo, color=naranja, markeredgecolor="white", **punto)
    arriba.plot(x, nuevo, color=azul, markeredgecolor="white", **punto)
    arriba.set_title("Fallas avisadas, de cada 100", loc="left", fontsize=12)
    peor = min(range(len(viejo)), key=viejo.__getitem__)
    sobre_blanco = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}
    arriba.annotate(
        f"Se reentrena en cada tramo: {nuevo[peor]:.0f}",
        (peor, nuevo[peor]),
        (12, 4),
        textcoords="offset points",
        ha="left",
        color=tinta,
        bbox=sobre_blanco,
    )
    arriba.annotate(
        f"Entrenado una sola vez: {viejo[peor]:.0f}",
        (peor, viejo[peor]),
        (12, -4),
        textcoords="offset points",
        ha="left",
        color=tinta,
        bbox=sobre_blanco,
    )

    abajo.bar(x, fuera, color="#9c9c9c", width=0.55)
    for i, valor in enumerate(fuera):
        abajo.annotate(
            f"{valor:.0f}",
            (i, valor),
            (0, 3),
            textcoords="offset points",
            ha="center",
            color=gris,
            fontsize=10,
        )
    abajo.set_title(
        "Lecturas que el modelo entrenado una sola vez no conocía, de cada 100",
        loc="left",
        fontsize=12,
    )
    abajo.set_xticks(x, [f"{t['desde']:,} a\n{t['hasta']:,}" for t in tramos])
    abajo.set_xlabel("Lecturas, en el orden en que se tomaron")
    for eje in (arriba, abajo):
        eje.set_ylim(0, 112)
        eje.set_yticks([0, 50, 100])
        eje.grid(axis="y", color=linea, linewidth=1)
        eje.set_axisbelow(True)
        eje.tick_params(length=0, colors=gris)
        eje.spines[:].set_visible(False)
    figura.savefig(RESULTADOS / "vida.png", dpi=160, facecolor="white")
    plt.close(figura)


def principal() -> None:
    """Corre la comparación, guarda los números y dibuja la gráfica."""
    tabla = cargar()
    with parallel_config(backend="threading", n_jobs=4):
        tramos = vida(tabla)
    aviso = primer_aviso(tabla)
    escribir("vida.json", {"primer_aviso": aviso, "tramos": tramos})
    graficar(tramos)
    for t in tramos:
        print(
            f"{t['desde']:>6,} a {t['hasta']:>6,}: {t['fallas']:>3} fallas | "
            f"viejo {t['viejo']['avisadas']:>3} | "
            f"reentrenado {t['reentrenado']['avisadas']:>3} | "
            f"fuera de lo conocido {100 * t['fuera_viejo']:.0f} %"
        )
    print(f"La vigilancia pide reentrenar desde la lectura {aviso:,}.")
    print(f"Gráfica: {(RESULTADOS / 'vida.png').relative_to(RAIZ)}")


if __name__ == "__main__":
    principal()
