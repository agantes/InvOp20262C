import numpy as np
import pandas as pd
from collections.abc import Callable
from math import ceil
from typing import Any

from modelo.algoritmos import algoritmo_dwy, algoritmo_propio, correr_modelos
from modelo.modelos import modelo, N, m, r, q
from modelo.utilidades.muestras import (
    generar_genero_rezagado,
    generar_heterogenea,
    generar_homogenea,
)

# Contrato de un algoritmo de selección: (muestra) -> (admitidos, espera, alternativas).
# El algoritmo principal es el del paper (DWY); la propuesta alternativa que venga
# después debe cumplir el mismo contrato para reusar esta evaluación completa.

# Muestras fijas del TP: mismas notas, distinta correlación nota-característica.
MUESTRAS_TP: dict[str, Callable[[], pd.DataFrame]] = {
    "homogenea": generar_homogenea,
    "heterogenea": generar_heterogenea,
    "genero_rezagado": generar_genero_rezagado,
}

# Mínimos enteros de equidad sobre los N admitidos (mismo cálculo que algoritmos.py).
MIN_MUJERES: int = ceil((m / 100) * N)
MIN_INTERIOR: int = ceil((r / 100) * N)
MIN_NO_CLASE_ALTA: int = ceil((q / 100) * N)


def ordenar_muestra(muestra: pd.DataFrame, semilla: int = 42) -> pd.DataFrame:
    """Muestra ordenada igual que los modelos: puntaje, categorías, desempate."""
    # Se reusa la clase modelo para garantizar el mismo ranking que usan los modelos.
    return modelo(1, muestra, semilla=semilla).muestra


def seleccion_trivial(
    muestra: pd.DataFrame, n: int = N, semilla: int = 42
) -> pd.DataFrame:
    """Benchmark trivial: los primeros n del ranking, sin equidad ni algoritmo."""
    return ordenar_muestra(muestra, semilla).head(n)


def estadisticas_seleccion(
    seleccion: pd.DataFrame, ordenada: pd.DataFrame
) -> dict[str, Any]:
    """Mérito, equidad y rankings de una selección (filas de la muestra)."""
    # Puesto 1..|K| de cada participante en el ranking común a los tres modelos.
    puesto = {int(p): k + 1 for k, p in enumerate(ordenada["participante"])}
    puestos = [puesto[int(p)] for p in seleccion["participante"]]

    # Composición de equidad y faltantes contra los mínimos del TP.
    mujeres = int((seleccion["es_hombre"].to_numpy() == 0).sum())
    interior = int((seleccion["es_capital"].to_numpy() == 0).sum())
    no_clase_alta = int((seleccion["es_quintil_superior"].to_numpy() == 0).sum())
    fila: dict[str, Any] = {
        "n": len(seleccion),
        "media_puntaje": round(float(seleccion["puntaje"].to_numpy().mean()), 2),
        "suma_puntajes": round(float(seleccion["puntaje"].to_numpy().sum()), 2),
        "mujeres": mujeres,
        "interior": interior,
        "no_clase_alta": no_clase_alta,
        "faltan_mujeres": max(0, MIN_MUJERES - mujeres),
        "faltan_interior": max(0, MIN_INTERIOR - interior),
        "faltan_no_clase_alta": max(0, MIN_NO_CLASE_ALTA - no_clase_alta),
        "suma_rankings": int(sum(puestos)),
        "ultimo_puesto": int(max(puestos)),
    }
    fila["cumple_cupos"] = (
        fila["faltan_mujeres"] == 0
        and fila["faltan_interior"] == 0
        and fila["faltan_no_clase_alta"] == 0
    )
    # Cupos exactos: los que quedan justos en su mínimo (restricciones activas).
    fila["cupos_exactos"] = ", ".join(
        nombre
        for nombre, conteo, minimo in (
            ("mujeres", mujeres, MIN_MUJERES),
            ("interior", interior, MIN_INTERIOR),
            ("no_clase_alta", no_clase_alta, MIN_NO_CLASE_ALTA),
        )
        if conteo == minimo
    )
    return fila


def comparar_con_trivial(
    admitidos: pd.DataFrame, trivial: pd.DataFrame
) -> dict[str, Any]:
    """Diferencias entre la selección del algoritmo y el benchmark trivial."""
    # Por participante: cuántos del top-50 quedaron afuera y cuánto mérito se cedió.
    sel = {int(p) for p in admitidos["participante"]}
    top = {int(p) for p in trivial["participante"]}
    return {
        "difieren": len(sel ^ top),
        "desplazados_del_top": len(top - sel),
        "costo_merito": round(
            float(trivial["puntaje"].to_numpy().mean())
            - float(admitidos["puntaje"].to_numpy().mean()),
            2,
        ),
    }


def estadisticas_corridas(
    corridas: dict[tuple[int, int], tuple[modelo, set[int], float]],
    ordenada: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Tabla de objetivos por corrida, frecuencias y diagnósticos de robustez."""
    # Tabla tidy: una fila por (tipo, corrida) con su valor objetivo.
    tabla = pd.DataFrame(
        [
            {"tipo": tipo, "corrida": it, "objetivo": round(obj, 4), "n": len(S)}
            for (tipo, it), (_, S, obj) in sorted(corridas.items())
        ]
    )

    # Frecuencia de aparición por puesto del ranking a lo largo de las corridas.
    apariciones = np.zeros(len(ordenada), dtype=int)
    for _, S, _ in corridas.values():
        for i in S:
            apariciones[i - 1] += 1
    frecuencia = pd.DataFrame(
        {
            "participante": ordenada["participante"].to_numpy(),
            "puesto": np.arange(1, len(ordenada) + 1),
            "puntaje": ordenada["puntaje"].to_numpy(),
        }
    )
    frecuencia["apariciones"] = apariciones

    # Diagnósticos del Paso 1: intersección, coincidencia de los run 1 y aparecidos.
    s11 = corridas[(1, 1)][1]
    s21 = corridas[(2, 1)][1]
    s31 = corridas[(3, 1)][1]
    # Empates de valor entre corridas de un mismo modelo con conjuntos distintos.
    empates: dict[int, int] = {}
    for tipo in sorted({t for t, _ in corridas}):
        serie = [(S, obj) for (t, _), (_, S, obj) in corridas.items() if t == tipo]
        empates[tipo] = sum(
            1
            for a in range(len(serie))
            for b in range(a + 1, len(serie))
            if abs(serie[a][1] - serie[b][1]) < 1e-6 and serie[a][0] != serie[b][0]
        )
    diagnosticos: dict[str, Any] = {
        "inter_p1": len(s11 & s21 & s31),
        "run1_coincide": s11 == s21 == s31,
        "aparecidos": len(set().union(*(S for _, S, _ in corridas.values()))),
        "empates_valor": empates,
    }
    return tabla, frecuencia, diagnosticos


def evaluar_muestra(
    muestra: pd.DataFrame,
    algoritmo: Callable[
        [pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame, list[pd.DataFrame]]
    ] = algoritmo_dwy,
) -> dict[str, Any]:
    """Evalúa un algoritmo de selección sobre una muestra, contra el benchmark."""
    resultado: dict[str, Any] = {"muestra": muestra}
    ordenada = ordenar_muestra(muestra)
    resultado["ordenada"] = ordenada

    # Benchmark: el top-N del ranking, ciego a la equidad.
    trivial = ordenada.head(N)
    resultado["trivial"] = trivial
    resultado["stats_trivial"] = estadisticas_seleccion(trivial, ordenada)

    # Algoritmo principal: admite, arma la lista de espera y posibles empates del P4.
    admitidos, espera, alternativas = algoritmo(muestra)
    resultado["admitidos"] = admitidos
    resultado["espera"] = espera
    resultado["alternativas"] = alternativas
    resultado["stats_admitidos"] = estadisticas_seleccion(admitidos, ordenada)
    resultado["comparacion"] = comparar_con_trivial(admitidos, trivial)

    # Las 9 corridas del Paso 1: deterministas, idénticas a las que usó el algoritmo.
    corridas = correr_modelos(muestra)
    tabla_corridas, frecuencia, diagnosticos = estadisticas_corridas(corridas, ordenada)
    resultado["corridas"] = {k: (S, obj) for k, (_, S, obj) in corridas.items()}
    resultado["tabla_corridas"] = tabla_corridas
    resultado["frecuencia"] = frecuencia

    # Lista de espera: cuántos salieron de las corridas vs relleno por puntaje crudo.
    puesto_a_participante = {
        k + 1: int(p) for k, p in enumerate(ordenada["participante"])
    }
    aparecidos = {puesto_a_participante[i] for _, S, _ in corridas.values() for i in S}
    de_corridas = sum(1 for p in espera["participante"] if int(p) in aparecidos)
    resultado["stats_espera"] = {
        "n": len(espera),
        "media_puntaje": (
            round(float(espera["puntaje"].to_numpy().mean()), 2) if len(espera) else 0.0
        ),
        "mujeres": int((espera["es_hombre"].to_numpy() == 0).sum()),
        "interior": int((espera["es_capital"].to_numpy() == 0).sum()),
        "no_clase_alta": int((espera["es_quintil_superior"].to_numpy() == 0).sum()),
        "de_corridas": de_corridas,
        "relleno": len(espera) - de_corridas,
    }

    # Robustez de los admitidos: frecuencia mínima y núcleo en todas las corridas.
    freq = {
        int(p): int(a)
        for p, a in zip(frecuencia["participante"], frecuencia["apariciones"])
    }
    freqs_admitidos = [freq[int(p)] for p in admitidos["participante"]]
    resultado["robustez"] = {
        **diagnosticos,
        "freq_min_admitidos": min(freqs_admitidos),
        "nucleo_todas_corridas": sum(1 for f in freqs_admitidos if f == len(corridas)),
        "admitidos_sin_aparicion": sum(1 for f in freqs_admitidos if f == 0),
    }
    return resultado


def evaluar_tp(
    algoritmo: Callable[
        [pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame, list[pd.DataFrame]]
    ] = algoritmo_dwy,
) -> dict[str, dict[str, Any]]:
    """Función principal: aplica el algoritmo a las tres muestras del TP."""
    return {
        nombre: evaluar_muestra(generador(), algoritmo)
        for nombre, generador in MUESTRAS_TP.items()
    }


def tabla_resumen(
    resultados: dict[str, dict[str, Any]], nombre_algoritmo: str = "DWY"
) -> pd.DataFrame:
    """Resumen tidy: mérito y equidad del algoritmo vs trivial, por muestra."""
    filas: list[dict[str, Any]] = []
    for nombre, res in resultados.items():
        for metodo, stats in (
            ("trivial (top-50)", res["stats_trivial"]),
            (nombre_algoritmo, res["stats_admitidos"]),
        ):
            filas.append({"muestra": nombre, "metodo": metodo, **stats})
    return pd.DataFrame(filas)


def tabla_comparacion(resultados: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Comparación contra el trivial, robustez y espera: una fila por muestra."""
    filas: list[dict[str, Any]] = []
    for nombre, res in resultados.items():
        empates: dict[int, int] = res["robustez"]["empates_valor"]
        filas.append(
            {
                "muestra": nombre,
                **res["comparacion"],
                "inter_p1": res["robustez"]["inter_p1"],
                "run1_coincide": res["robustez"]["run1_coincide"],
                "freq_min_admitidos": res["robustez"]["freq_min_admitidos"],
                "nucleo_todas_corridas": res["robustez"]["nucleo_todas_corridas"],
                "empates_valor_m1": empates.get(1, 0),
                "empates_valor_m2": empates.get(2, 0),
                "empates_valor_m3": empates.get(3, 0),
                "espera_media": res["stats_espera"]["media_puntaje"],
                "espera_de_corridas": res["stats_espera"]["de_corridas"],
                "espera_relleno": res["stats_espera"]["relleno"],
                "alternativas_p4": len(res["alternativas"]),
            }
        )
    return pd.DataFrame(filas)


def tabla_comparacion_propuestas(
    resultados_dwy: dict[str, dict[str, Any]],
    resultados_propio: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """DWY vs propuesta propia: solape, mérito y equidad de las dos listas."""
    filas: list[dict[str, Any]] = []
    for nombre, res_d in resultados_dwy.items():
        res_p = resultados_propio[nombre]
        sel_d = {int(p) for p in res_d["admitidos"]["participante"]}
        sel_p = {int(p) for p in res_p["admitidos"]["participante"]}
        sd = res_d["stats_admitidos"]
        sp = res_p["stats_admitidos"]
        filas.append(
            {
                "muestra": nombre,
                "difieren": len(sel_d ^ sel_p),
                "jaccard": round(len(sel_d & sel_p) / len(sel_d | sel_p), 3),
                "media_dwy": sd["media_puntaje"],
                "media_propio": sp["media_puntaje"],
                "mujeres_dwy": sd["mujeres"],
                "mujeres_propio": sp["mujeres"],
                "interior_dwy": sd["interior"],
                "interior_propio": sp["interior"],
                "no_clase_dwy": sd["no_clase_alta"],
                "no_clase_propio": sp["no_clase_alta"],
                "suma_rankings_dwy": sd["suma_rankings"],
                "suma_rankings_propio": sp["suma_rankings"],
                "cupos_propio": sp["cumple_cupos"],
                "sin_aparicion_propio": res_p["robustez"]["admitidos_sin_aparicion"],
                "espera_media_dwy": res_d["stats_espera"]["media_puntaje"],
                "espera_media_propio": res_p["stats_espera"]["media_puntaje"],
                "alternativas_p4_propio": len(res_p["alternativas"]),
            }
        )
    return pd.DataFrame(filas)


if __name__ == "__main__":
    # Estadísticas del algoritmo principal sobre las tres muestras del TP.
    resultados = evaluar_tp()
    print(
        f"Mínimos exigidos: {MIN_MUJERES} mujeres / {MIN_INTERIOR} interior / "
        f"{MIN_NO_CLASE_ALTA} no clase alta\n"
    )
    print("Selecciones: trivial (top-50) vs algoritmo del paper (DWY)")
    print(tabla_resumen(resultados, "DWY").to_string(index=False))
    print(
        "\nComparación contra el top-50, robustez de las 9 corridas y lista de espera"
    )
    print(tabla_comparacion(resultados).to_string(index=False))

    # Propuesta propia (modelo 4 de bonos por déficit, λ=1) contra el DWY.
    resultados_propio = evaluar_tp(algoritmo=algoritmo_propio)
    print("\nSelecciones: trivial (top-50) vs propuesta propia (modelo 4, λ=1)")
    print(tabla_resumen(resultados_propio, "propio").to_string(index=False))
    print("\nComparación de propuestas: DWY vs propio")
    print(
        tabla_comparacion_propuestas(resultados, resultados_propio).to_string(
            index=False
        )
    )
