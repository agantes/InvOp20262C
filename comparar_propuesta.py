from functools import partial

import pandas as pd

from modelo.algoritmos import (
    BONOS_ADIT,
    BONOS_MULT,
    VARIANTES,
    algoritmo_propuesta,
    bonos_desvio,
)
from modelo.evaluacion import MUESTRAS_TP, evaluar_tp, tabla_comparacion, tabla_resumen

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

COLUMNAS = [
    "muestra",
    "metodo",
    "media_puntaje",
    "mujeres",
    "interior",
    "no_clase_alta",
    "cumple_cupos",
    "suma_rankings",
    "ultimo_puesto",
]

# 1) DWY vs las 4 variantes con los bonus por defecto
resultados_dwy = evaluar_tp()
resumen = [tabla_resumen(resultados_dwy, "DWY")[COLUMNAS]]
comparacion = [tabla_comparacion(resultados_dwy).assign(metodo="DWY")]
for variante in VARIANTES:
    resultados = evaluar_tp(partial(algoritmo_propuesta, variante=variante))
    tabla = tabla_resumen(resultados, variante)
    resumen.append(tabla[tabla["metodo"] == variante][COLUMNAS])
    comparacion.append(tabla_comparacion(resultados).assign(metodo=variante))

print("Selecciones: trivial, DWY y variantes con bonus")
print(pd.concat(resumen).sort_values("muestra", kind="stable").to_string(index=False))
print("\nComparación contra el top-50")
print(
    pd.concat(comparacion)[
        ["muestra", "metodo", "difieren", "desplazados_del_top", "costo_merito"]
    ]
    .sort_values("muestra", kind="stable")
    .to_string(index=False)
)

# Bonus de la variante desvio_p1, por muestra (en desvíos)
print("\nBonus calculados para desvio_p1 (en desvíos del puntaje)")
print(
    pd.DataFrame(
        {nombre: bonos_desvio(generador()) for nombre, generador in MUESTRAS_TP.items()}
    )
    .T.round(3)
    .to_string()
)

# 2) Sensibilidad: mismos bonus escalados por un factor
filas = []
for variante in VARIANTES:
    if variante == "desvio_p1":
        continue  # sus bonus salen de los datos, no se escalan
    base = BONOS_MULT if variante == "mult_p2" else BONOS_ADIT
    for factor in (1, 2, 5, 10):
        bonos = {grupo: valor * factor for grupo, valor in base.items()}
        resultados = evaluar_tp(
            partial(algoritmo_propuesta, variante=variante, bonos=bonos)
        )
        for nombre, res in resultados.items():
            filas.append(
                {
                    "variante": variante,
                    "factor": factor,
                    "muestra": nombre,
                    **res["comparacion"],
                    "mujeres": res["stats_admitidos"]["mujeres"],
                    "interior": res["stats_admitidos"]["interior"],
                    "no_clase_alta": res["stats_admitidos"]["no_clase_alta"],
                }
            )

print("\nSensibilidad al tamaño del bonus")
print(pd.DataFrame(filas).to_string(index=False))
