import pandas as pd
from collections.abc import Callable
from math import ceil
from typing import Any

import pyscipopt as sc

from modelo.algoritmos import PESOS_CORRIDA, algoritmo_dwy, correr_modelos
from modelo.modelos import modelo, N, m, r, q
from modelo.utilidades.muestras import (
    generar_genero_rezagado,
    generar_heterogenea,
    generar_homogenea,
    generar_notas_juntas,
)

# Contrato de los algoritmos evaluados: (muestra) -> (admitidos, alternativas)

# Muestras fijas del TP (las tres primeras comparten notas)
MUESTRAS: dict[str, Callable[[], pd.DataFrame]] = {
    "homogenea": generar_homogenea,
    "heterogenea": generar_heterogenea,
    "genero_rezagado": generar_genero_rezagado,
    "notas_juntas": generar_notas_juntas,
}

# Mínimos enteros de equidad sobre los N admitidos (mismo cálculo que algoritmos.py)
MIN_MUJERES: int = ceil((m / 100) * N)
MIN_INTERIOR: int = ceil((r / 100) * N)
MIN_NO_CLASE_ALTA: int = ceil((q / 100) * N)


def ordenar_muestra(muestra: pd.DataFrame, semilla: int = 42) -> pd.DataFrame:
    """Muestra ordenada igual que los modelos: puntaje, categorías, desempate."""
    # Reuso de la clase modelo para el mismo ranking de los modelos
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
    # Puesto 1..|K| en el ranking común a los tres modelos
    puesto = {int(p): k + 1 for k, p in enumerate(ordenada["participante"])}
    puestos = [puesto[int(p)] for p in seleccion["participante"]]

    # Composición de equidad y faltantes contra los mínimos del TP
    mujeres = int((seleccion["es_hombre"].to_numpy() == 0).sum())
    interior = int((seleccion["es_capital"].to_numpy() == 0).sum())
    no_clase_alta = int((seleccion["es_quintil_superior"].to_numpy() == 0).sum())
    fila: dict[str, Any] = {
        "n": len(seleccion),
        "media_puntaje": round(float(seleccion["puntaje"].to_numpy().mean()), 2),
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
    # Cupos que quedan justos en su mínimo (restricciones activas)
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
    # Cuántos del top-50 quedaron afuera y cuánto mérito se cedió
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


def estadisticas_paso1(
    corridas: dict[tuple[int, int], tuple[modelo, set[int], float]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Primera selección: objetivos por corrida y diagnósticos."""
    # Una fila por (tipo, corrida) con su valor objetivo
    tabla = pd.DataFrame(
        [
            {"tipo": tipo, "corrida": it, "objetivo": round(obj, 4), "n": len(S)}
            for (tipo, it), (_, S, obj) in sorted(corridas.items())
        ]
    )

    # Intersección y coincidencia de los run 1 de los tres modelos
    s11 = corridas[(1, 1)][1]
    s21 = corridas[(2, 1)][1]
    s31 = corridas[(3, 1)][1]
    # Empates de valor entre corridas de un mismo modelo con conjuntos distintos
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
        "empates_valor": empates,
    }
    return tabla, diagnosticos


def estadisticas_paso3(
    corridas: dict[tuple[int, int], tuple[modelo, set[int], float]],
    ordenada: pd.DataFrame,
    admitidos: pd.DataFrame,
) -> dict[str, Any]:
    """Segunda selección: corridas y si la lista final sale de la primera de ellas."""
    s11 = corridas[(1, 1)][1]
    s21 = corridas[(2, 1)][1]
    s31 = corridas[(3, 1)][1]
    if s11 == s21 == s31:
        # Los tres run 1 coinciden: la primera selección ya completó la lista
        return {
            "rama_corta": True,
            "n_nuevo": 0,
            "tabla": None,
            "empates_run1": 0,
            "final_es_run1": True,
        }
    admitidos_p1 = s11 & s21 & s31

    # Puntaje nuevo: el original por el peso de sus apariciones
    puntajes = ordenada["puntaje"].to_numpy()
    nuevos: dict[int, float] = {}
    for i in range(1, len(puntajes) + 1):
        if i in admitidos_p1:
            continue
        w = sum(
            PESOS_CORRIDA[it - 1] for (_, it), (_, S, _) in corridas.items() if i in S
        )
        nuevos[i] = w * float(puntajes[i - 1])

    # Cupos de la segunda selección: mínimos menos lo que la intersección cubre
    seleccionados = [i - 1 for i in admitidos_p1]
    p1 = ordenada.iloc[seleccionados]
    n_nuevo = N - len(admitidos_p1)
    m_nuevo = 100 * max(0, MIN_MUJERES - int((p1["es_hombre"] == 0).sum())) / n_nuevo
    r_nuevo = 100 * max(0, MIN_INTERIOR - int((p1["es_capital"] == 0).sum())) / n_nuevo
    q_nuevo = (
        100
        * max(0, MIN_NO_CLASE_ALTA - int((p1["es_quintil_superior"] == 0).sum()))
        / n_nuevo
    )

    # Pool: la muestra sin la intersección, reordenada por puntaje nuevo
    pool = ordenada.copy()
    pool["puntaje_original"] = pool["puntaje"]
    pool["puntaje"] = [nuevos.get(i, 0.0) for i in range(1, len(pool) + 1)]
    pool = pool.drop(index=seleccionados).reset_index(drop=True)
    corridas_p3 = correr_modelos(
        pool, tipos=(2,), N=n_nuevo, m=m_nuevo, r=r_nuevo, q=q_nuevo
    )

    # Una fila por corrida: objetivo, tamaño y elegidos en participantes
    pool_ordenada = corridas_p3[(2, 1)][0].muestra
    tabla = pd.DataFrame(
        [
            {
                "corrida": it,
                "objetivo": round(obj, 4),
                "n": len(S),
                "elegidos": sorted(
                    int(pool_ordenada.iloc[i - 1]["participante"]) for i in S
                ),
            }
            for (_, it), (_, S, obj) in sorted(corridas_p3.items())
        ]
    )

    # Empates contra la primera corrida: dispararían el paso 4
    s_opt = corridas_p3[(2, 1)][1]
    v_opt = corridas_p3[(2, 1)][2]
    empates = sum(
        1
        for (_, it), (_, S, obj) in corridas_p3.items()
        if it > 1 and abs(obj - v_opt) < 1e-6 and S != s_opt
    )

    # La lista final contra la intersección más el óptimo de la primera corrida
    inter = {int(ordenada.iloc[i - 1]["participante"]) for i in admitidos_p1}
    run1 = {int(pool_ordenada.iloc[i - 1]["participante"]) for i in s_opt}
    final = {int(p) for p in admitidos["participante"]}
    return {
        "rama_corta": False,
        "n_nuevo": n_nuevo,
        "tabla": tabla,
        "empates_run1": empates,
        "final_es_run1": final == inter | run1,
    }


def evaluar_muestra(
    muestra: pd.DataFrame,
    algoritmo: Callable[
        [pd.DataFrame], tuple[pd.DataFrame, list[pd.DataFrame]]
    ] = algoritmo_dwy,
) -> dict[str, Any]:
    """Evalúa un algoritmo de selección sobre una muestra, contra el benchmark."""
    resultado: dict[str, Any] = {}
    ordenada = ordenar_muestra(muestra)

    # Benchmark trivial: top-N del ranking, ciego a la equidad
    trivial = ordenada.head(N)
    resultado["stats_trivial"] = estadisticas_seleccion(trivial, ordenada)

    # Algoritmo principal: admitidos y posibles empates del P4
    admitidos, alternativas = algoritmo(muestra)
    resultado["admitidos"] = admitidos
    resultado["alternativas"] = alternativas
    resultado["stats_admitidos"] = estadisticas_seleccion(admitidos, ordenada)
    resultado["comparacion"] = comparar_con_trivial(admitidos, trivial)

    # Las 9 corridas del Paso 1: deterministas, idénticas a las que usó el algoritmo
    corridas = correr_modelos(muestra)
    tabla_corridas, diagnosticos = estadisticas_paso1(corridas)
    resultado["tabla_corridas"] = tabla_corridas
    resultado["paso1"] = diagnosticos

    # Segunda selección: réplica del paso 3 del paper sobre el pool
    resultado["paso3"] = estadisticas_paso3(corridas, ordenada, admitidos)
    return resultado


def evaluar_algoritmo(
    algoritmo: Callable[
        [pd.DataFrame], tuple[pd.DataFrame, list[pd.DataFrame]]
    ] = algoritmo_dwy,
) -> dict[str, dict[str, Any]]:
    """Función principal que aplica el algoritmo a cada muestra definida"""
    return {
        nombre: evaluar_muestra(generador(), algoritmo)
        for nombre, generador in MUESTRAS.items()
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
    """Comparación contra el trivial y diagnósticos del Paso 1: una fila por muestra."""
    filas: list[dict[str, Any]] = []
    for nombre, res in resultados.items():
        empates: dict[int, int] = res["paso1"]["empates_valor"]
        filas.append(
            {
                "muestra": nombre,
                **res["comparacion"],
                "inter_p1": res["paso1"]["inter_p1"],
                "run1_coincide": res["paso1"]["run1_coincide"],
                "empates_valor_m1": empates.get(1, 0),
                "empates_valor_m2": empates.get(2, 0),
                "empates_valor_m3": empates.get(3, 0),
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
                "alternativas_p4_propio": len(res_p["alternativas"]),
            }
        )
    return pd.DataFrame(filas)


def equidad_seleccion(seleccion: pd.DataFrame) -> int:
    """Equidad de una selección: cada admitido suma cuántas minorías integra."""
    return int(
        (seleccion["es_hombre"].to_numpy() == 0).sum()
        + (seleccion["es_capital"].to_numpy() == 0).sum()
        + (seleccion["es_quintil_superior"].to_numpy() == 0).sum()
    )


def modelo_equidad(muestra: pd.DataFrame, equidad_min: int = 0) -> modelo:
    """Modelo 1 con un piso de equidad (Σ categorías de los admitidos)"""
    mod = modelo(1, muestra)
    mod.m.hideOutput()
    categorias = mod.muestra["suma_categorias"].to_numpy()
    # Equidad: cada admitido suma cuántas minorías integra (0 a 3)
    mod.m.addCons(
        sc.quicksum(int(categorias[i]) * x for i, x in enumerate(mod.vars))
        >= equidad_min,
        name="Piso Equidad",
    )
    return mod


def resolver_equidad(mod: modelo) -> tuple[set[int], float, int]:
    """Optimiza y devuelve puestos elegidos, puntaje total y equidad"""
    mod.m.optimize()
    if mod.m.getNSols() == 0:
        raise ValueError("Modelo de equidad sin solución para la muestra.")
    # Tolerancia >0.5, SCIP devuelve binarias como 0.9999999999999997
    S = {i + 1 for i, v in enumerate(mod.vars) if mod.m.getVal(v) > 0.5}
    puntajes = mod.muestra["puntaje"].to_numpy(dtype=float)
    categorias = mod.muestra["suma_categorias"].to_numpy()
    total = float(sum(puntajes[i - 1] for i in S))
    equidad = int(sum(categorias[i - 1] for i in S))
    return S, total, equidad


def frontera_equidad(muestra: pd.DataFrame) -> pd.DataFrame:
    """Frontera mérito-equidad: máximo puntaje para cada piso de equidad factible."""
    filas: list[dict[str, Any]] = []
    equidad_min = 0
    while True:
        mod = modelo_equidad(muestra, equidad_min=equidad_min)
        try:
            S, total, equidad = resolver_equidad(mod)
        except ValueError:
            # Piso de equidad infactible: se terminó la frontera
            break
        elegidos = mod.muestra.iloc[[i - 1 for i in S]]
        filas.append(
            {
                "equidad": equidad,
                "media_puntaje": round(total / N, 2),
                "mujeres": int((elegidos["es_hombre"] == 0).sum()),
                "interior": int((elegidos["es_capital"] == 0).sum()),
                "no_clase_alta": int((elegidos["es_quintil_superior"] == 0).sum()),
            }
        )
        # El siguiente punto exige al menos una unidad más de equidad
        equidad_min = equidad + 1
    return pd.DataFrame(filas)


def probar_muestra(muestra: pd.DataFrame) -> None:
    """Recorrido en consola: pool, los 3 modelos, DWY y comparación contra el trivial."""
    ordenada = ordenar_muestra(muestra)

    # Cuántos hay de cada grupo en el pool
    pool = estadisticas_seleccion(muestra, ordenada)
    print(
        f"Mujeres: {pool['mujeres']} | Interior: {pool['interior']} | "
        f"No clase alta: {pool['no_clase_alta']}"
    )

    # Una corrida por modelo: valor óptimo y puestos elegidos
    for (tipo, _), (_, S, obj) in correr_modelos(muestra, corridas=1).items():
        print(f"Modelo {tipo}: optimal, valor = {obj:.4f}")
        print("  rankings elegidos:", sorted(S))

    admitidos, alternativas = algoritmo_dwy(muestra)
    adm = estadisticas_seleccion(admitidos, ordenada)
    print("\nAlgoritmo DWY")
    print(f"Admitidos: {adm['n']} | Alternativas empatadas: {len(alternativas)}")
    print(
        f"Mujeres: {adm['mujeres']} | Interior: {adm['interior']} | "
        f"No clase alta: {adm['no_clase_alta']}"
    )
    print("Participantes admitidos:", sorted(admitidos["participante"].tolist()))

    # Baseline trivial: top-N del ranking, sin DWY
    trivial = ordenada.head(N)
    triv = estadisticas_seleccion(trivial, ordenada)
    comp = comparar_con_trivial(admitidos, trivial)
    print("\nTrivial (primeros 50 del ranking, sin algoritmo)")
    print(
        f"Mujeres: {triv['mujeres']} | Interior: {triv['interior']} | "
        f"No clase alta: {triv['no_clase_alta']}"
    )
    print(
        f"Mínimos exigidos: {MIN_MUJERES} mujeres / {MIN_INTERIOR} interior / "
        f"{MIN_NO_CLASE_ALTA} no clase alta"
    )
    print(f"Media: {triv['media_puntaje']} | Difieren de DWY: {comp['difieren']}")
    print("Participantes admitidos:", sorted(trivial["participante"].tolist()))
