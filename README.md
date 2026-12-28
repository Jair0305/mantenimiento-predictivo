# Aviso de fallas en máquinas

Recibe lo que miden los sensores de una máquina y dice si conviene revisarla: qué tan alto es el
riesgo, qué medida lo sube y por dónde empezar.

![La página con una falla por calor](resultados/pagina.png)

Es un proyecto personal para llevar un modelo completo, desde los datos hasta la vigilancia. Usa
datos públicos y **simulados**, no de una fábrica real. [English summary](#english-summary).

## Resultados

En 2,000 lecturas que el modelo no conocía hubo 68 fallas.

| | Fallas avisadas | Avisos de más | Costo |
|---|--:|--:|--:|
| Nunca avisar | 0 | 0 | 680 |
| Regresión logística, solo sensores | 47 | 111 | 368 |
| Bosque aleatorio, solo sensores | 57 | 86 | 253 |
| Bosque aleatorio, con medidas físicas | 60 | 39 | 179 |
| **El publicado: el mismo bosque, con el riesgo corregido** | **58** | **8** | **166** |
| Referencia: las reglas con las que se fabricaron los datos | 57 | 0 | 167 |

El costo cuenta revisiones. Supuse que una falla sin aviso cuesta lo mismo que 10 revisiones, así
que conviene avisar desde 10 % de riesgo. En una planta ese número lo da mantenimiento.

- **La exactitud engaña.** Nunca avisar acierta en 96.6 % de las lecturas y no sirve de nada.
- **La referencia** son las reglas físicas que usó el autor de los datos. El modelo no las recibe.
  Llegar al mismo costo quiere decir que las aprendió de los ejemplos.
- **Depende un poco de la suerte.** Con otros 8 repartos de los datos avisó de entre 54 y 61 fallas,
  con entre 4 y 24 avisos de más.
- **Lo que no ve.** Avisó de todas las fallas por calor, potencia y esfuerzo, pero solo de 2 de las
  10 por herramienta gastada. Esas ocurren al azar después de 198 minutos de uso, cuando el riesgo
  es de 5 %. Ahí funciona mejor una regla: cambiar la herramienta antes de 198 minutos.

## Cómo funciona

1. [`datos.py`](src/mantenimiento/datos.py) revisa el archivo y calcula tres medidas físicas:
   diferencia de temperatura, potencia y esfuerzo.
2. [`entrenar.py`](src/mantenimiento/entrenar.py) compara cuatro modelos con validación cruzada,
   elige el de menor costo y lo prueba con lecturas apartadas. Cada intento queda en MLflow.
3. [`modelo.py`](src/mantenimiento/modelo.py) guarda cada versión con su ficha: con qué datos se
   entrenó, qué resultados dio y una huella para saber si alguien cambió el archivo.
4. [`api.py`](src/mantenimiento/api.py) contesta con el riesgo, las razones y si la lectura tiene
   valores que el modelo nunca vio.
5. En la página, quien revisa la máquina anota si tenía falla. Cuatro de cada cinco anotaciones
   sirven para el siguiente entrenamiento y la otra para probarlo.
6. Una versión nueva solo se publica si no cuesta más que la actual. Se puede regresar a cualquiera.

## Qué pasa si no se vuelve a entrenar

![Fallas avisadas por tramo](resultados/vida.png)

Entre las lecturas 4,001 y 5,000 subió la temperatura y hubo 134 fallas. El modelo que se entrenó
una sola vez avisó de 27. El que se volvió a entrenar, de 127. En los demás tramos salen parecidos.

La vigilancia lo pide desde la lectura 3,242, cuando más de 5 % de las últimas 200 ya tenían valores
que el modelo no conocía.

## Cómo usarlo

En Windows, doble clic en `abrir.bat`. En cualquier sistema, con Python 3.12 o más nuevo:

```
python -m venv .venv
.venv\Scripts\activate                    # en Linux o Mac: source .venv/bin/activate
pip install -e ".[entrenar,pruebas]"
python -m mantenimiento                   # abre http://127.0.0.1:8765
```

| Comando | Qué hace |
|---|---|
| `python -m mantenimiento.entrenar` | Entrena una versión nueva y la publica si no es peor |
| `python -m mantenimiento.vigilar` | Repite la comparación de la gráfica |
| `python -m mantenimiento.publicar v1` | Regresa a una versión anterior |
| `mlflow ui --backend-store-uri sqlite:///mlflow.db` | Muestra todos los intentos |
| `pytest` | Corre las pruebas |

Con Docker: `docker build -t mantenimiento .` y `docker run -p 8765:8765 mantenimiento`.

La API se prueba en `http://127.0.0.1:8765/docs`, o así:

```
curl -X POST http://127.0.0.1:8765/prediccion -H "Content-Type: application/json" \
  -d '{"tipo":"L","temp_aire_c":28.75,"temp_proceso_c":37.25,"rpm":1376,"torque":54.9,"desgaste":126}'
```

## Límites

- Los datos son simulados. En una planta habría que entrenarlo con sus propias lecturas, y los
  resultados serían otros.
- Califica cada lectura por separado. Dice si esas condiciones son de falla, no cuánto tiempo falta.
  Para eso hace falta la historia de cada máquina.
- El riesgo es aproximado. Abajo de 10 % coincide con lo que pasó. En medio hay pocos casos y se
  equivoca más: donde dijo 46 %, falló 30 %.
- La API no tiene usuarios ni contraseñas. Es para correrla en tu computadora.

## Datos y licencia

Los datos son [AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset),
de Stephan Matzka (UCI, CC BY 4.0). En [`datos/LEEME.md`](datos/LEEME.md) está qué significa cada
columna y los errores que encontré. El código es MIT.

## English summary

A machine-failure warning service built on the public, synthetic AI4I 2020 dataset. A calibrated
random forest catches 58 of 68 failures in a 2,000-reading holdout with 8 false alarms (85 % recall,
88 % precision). It matches the rules the data was generated with, which it never sees.

The repository covers data checks, physics-based features, cost-based model selection with
cross-validation, MLflow tracking, versioned models with rollback, a FastAPI service with a web
page, technician feedback that feeds the next training, out-of-range monitoring, tests, Docker and
CI. It is a personal project and has not been validated on real plant data.
