# De dónde salen los datos

`ai4i2020.csv` es [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset),
de Stephan Matzka, publicado en el UCI Machine Learning Repository.
DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C). Licencia
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Está igual que como se descargó.

Son 10,000 lecturas de una fresadora (una máquina que corta metal). **Son simuladas**: su autor
las generó con reglas físicas para parecerse a datos reales, porque los de una fábrica casi nunca
se publican.

| Columna | En el código | Qué es |
|---|---|---|
| Type | `tipo` | Calidad de la pieza: L baja, M media, H alta |
| Air temperature [K] | `temp_aire` | Temperatura del aire, en kelvin |
| Process temperature [K] | `temp_proceso` | Temperatura del proceso, en kelvin |
| Rotational speed [rpm] | `rpm` | Vueltas por minuto |
| Torque [Nm] | `torque` | Fuerza de giro |
| Tool wear [min] | `desgaste` | Minutos de uso de la herramienta |
| Machine failure | `falla` | 1 si la máquina falló |
| TWF, HDF, PWF, OSF, RNF | `por_...` | Causa de la falla: herramienta gastada, calor, potencia, esfuerzo o azar |

## Detalles que encontré al revisarlos

- 27 lecturas se contradicen: 9 fallaron sin que diga la causa y 18 tienen causa «azar» pero dicen
  que no hubo falla. No las corregí. El modelo aprende con la columna `falla` tal como viene.
- 12 de las 115 fallas por calor existen por un error de redondeo. La regla dice «menos de 8.6
  grados de diferencia» y esas lecturas tienen exactamente 8.6, pero la computadora resta
  309.4 − 300.8 y le da 8.59999. Por eso el modelo recibe la diferencia ya redondeada.
- Las columnas de causa se conocen después de la falla. Si el modelo las recibiera haría trampa,
  así que solo sirven para revisar resultados.