import pandas as pd
import numpy as np
import pyscipopt as sc
from math import ceil
from modelo.modelos import (
    N,
    m,
    modelo,
    q,
    r,
)

# Pesos del paper por corrida
PESOS_CORRIDA = (1.0, 0.6, 0.3)
TOPE_AUMENTO: float = 2.0


def correr_modelos(
    muestra: pd.DataFrame,
    tipos: tuple[int, ...] = (1, 2, 3),
    N: int = N,
    m: float = m,
    r: float = r,
    q: float = q,
    corridas: int = 3,
) -> dict[tuple[int, int], tuple[modelo, set[int], float]]:
    """Corre cada modelo varias veces, acumulando cortes no-good"""
    salida: dict[tuple[int, int], tuple[modelo, set[int], float]] = {}
    for tipo in tipos:
        mod = modelo(tipo, muestra, N=N, m=m, r=r, q=q)
        mod.m.hideOutput()
        for it in range(1, corridas + 1):
            # Capturar solución y objetivo antes de modificar el modelo
            mod.m.optimize()
            # Cupos infactibles para la muestra
            if mod.m.getNSols() == 0:
                raise ValueError(
                    f"Corrida (tipo={tipo}, it={it}) sin solución: la muestra no "
                    f"admite {N} seleccionados con los cupos m={m}, r={r}, q={q}."
                )
            # Tolerancia >0.5, SCIP devuelve binarias como 0.9999999999999997
            S = {i + 1 for i, v in enumerate(mod.vars) if mod.m.getVal(v) > 0.5}
            salida[(tipo, it)] = (mod, S, float(mod.m.getObjVal()))
            if it < corridas:  # no hay ultima prohibición
                # SCIP no permite agregar constraints en etapa resuelta
                mod.m.freeTransform()
                # Excluye la solución optima actual
                mod.m.addCons(
                    sc.quicksum(mod.vars[i - 1] for i in S) <= len(S) - 1,
                    name=f"rest_sol_{tipo}_{it}",
                )
    return salida


def algoritmo_dwy(muestra: pd.DataFrame):
    """
    Se define el algoritmo descripto por el paper
    """
    # Guardo la posición original para devolver las filas de la muestra de entrada
    muestra = muestra.assign(posicion_original=range(len(muestra)))

    # 1er Paso: Primera selección
    # Defino los primeros modelos y realizo las nueve corridas
    corridas_p1 = correr_modelos(muestra)

    # Si las tres soluciones óptimas coinciden, la lista está completa
    if corridas_p1[(1, 1)][1] == corridas_p1[(2, 1)][1] == corridas_p1[(3, 1)][1]:
        admitidos = corridas_p1[(1, 1)][1]
        ordenada = corridas_p1[(1, 1)][0].muestra
        posiciones = [int(ordenada.iloc[i - 1]["posicion_original"]) for i in admitidos]

        return muestra.iloc[posiciones], []

    # Analizo la intersección de las soluciones
    admitidos_p1 = (
        corridas_p1[(1, 1)][1] & corridas_p1[(2, 1)][1] & corridas_p1[(3, 1)][1]
    )

    # 2do Paso: Generar nuevos puntajes sinteticos según corridas
    puntajes = (
        corridas_p1[(1, 1)][0].muestra["puntaje"].to_numpy()
    )  # da igual el (m, i)
    nuevos_puntajes: dict[int, float] = {}
    for i in range(1, len(puntajes) + 1):
        # No reformular a los ya seleccionados
        if i in admitidos_p1:
            continue
        # Suma de los pesos según corrida sin distinguir modelo
        w = sum(
            PESOS_CORRIDA[it - 1]
            for (_, it), (_, S, _) in corridas_p1.items()
            if i in S
        )
        nuevos_puntajes[i] = w * float(puntajes[i - 1])

    # 3er Paso: Segunda selección
    # Determino cuantas personas se necesitan para cumplir los cupos
    ordenada = corridas_p1[(1, 1)][0].muestra  # da igual la tupla de key
    seleccionados = [i - 1 for i in admitidos_p1]
    N_nuevo = N - len(admitidos_p1)
    m_nuevo = (
        100
        * max(
            0,
            ceil((m / 100) * N)
            - int((ordenada["es_hombre"].to_numpy()[seleccionados] == 0).sum()),
        )
        / N_nuevo
    )
    r_nuevo = (
        100
        * max(
            0,
            ceil((r / 100) * N)
            - int((ordenada["es_capital"].to_numpy()[seleccionados] == 0).sum()),
        )
        / N_nuevo
    )
    q_nuevo = (
        100
        * max(
            0,
            ceil((q / 100) * N)
            - int(
                (ordenada["es_quintil_superior"].to_numpy()[seleccionados] == 0).sum()
            ),
        )
        / N_nuevo
    )

    # Los nuevos puntajes reordenan la muestra dentro de la clase modelo
    muestra_nueva = ordenada.copy()
    muestra_nueva["puntaje_original"] = muestra_nueva["puntaje"]
    muestra_nueva["ranking_original"] = range(1, len(muestra_nueva) + 1)
    muestra_nueva["puntaje"] = [
        nuevos_puntajes.get(i, 0.0) for i in range(1, len(muestra_nueva) + 1)
    ]
    # Se sacan los admitidos del Paso 1 antes de reordenar
    muestra_nueva = muestra_nueva.drop(index=seleccionados).reset_index(drop=True)

    # Mismo loop de ejecución que el de corridas con un solo modelo
    corridas_p3 = correr_modelos(
        muestra_nueva, tipos=(2,), N=N_nuevo, m=m_nuevo, r=r_nuevo, q=q_nuevo
    )

    # Corridas que empatan el valor objetivo de la primera
    admitidos_p4: set[int] = set()
    alternativas_p4: list[set[int]] = []
    v_opt = corridas_p3[(2, 1)][2]
    optimas: dict[tuple[int, int], tuple[modelo, set[int], float]] = {
        k: v for k, v in corridas_p3.items() if abs(v[2] - v_opt) < 1e-6
    }
    if len(optimas) == 1:
        # Óptimo único, la lista queda completa
        admitidos_p4 = corridas_p3[(2, 1)][1]
    else:
        # Paso 4: Uso el modelo 1 para desempatar entre las óptimas por max suma de puntajes
        corridas_p4: dict[tuple[int, int], tuple[modelo, set[int], float]] = {}
        for (_, it), (mod, S, _) in optimas.items():
            total = sum(float(mod.muestra.iloc[i - 1]["puntaje_original"]) for i in S)
            corridas_p4[(1, it)] = (mod, S, total)

        # Elijo el mayor total; si hay empate, guardo todas las alternativas
        mejor_it = max(corridas_p4, key=lambda k: corridas_p4[k][2])
        mejor_total = corridas_p4[mejor_it][2]
        admitidos_p4 = corridas_p4[mejor_it][1]
        alternativas_p4 = [
            v[1] for v in corridas_p4.values() if abs(v[2] - mejor_total) < 1e-6
        ]

    # Los puestos del Paso 4 se reconvierten al ranking original por la columna que viaja con la muestra
    mod_p4 = corridas_p3[(2, 1)][0]
    admitidos_p4_ranks: set[int] = set()
    if admitidos_p4:
        admitidos_p4_ranks = {
            int(mod_p4.muestra.iloc[i - 1]["ranking_original"]) for i in admitidos_p4
        }
    alternativas_p4_ranks = [
        {int(mod_p4.muestra.iloc[i - 1]["ranking_original"]) for i in alternativa}
        for alternativa in alternativas_p4
    ]

    # Admitidos finales y devuelvo las filas correspondientes de la muestra original
    admitidos_finales = admitidos_p1 | admitidos_p4_ranks
    posiciones = [
        int(ordenada.iloc[i - 1]["posicion_original"]) for i in admitidos_finales
    ]
    alternativas_rows = [
        muestra.iloc[
            [int(ordenada.iloc[i - 1]["posicion_original"]) for i in alternativa]
        ]
        for alternativa in alternativas_p4_ranks
    ]

    return muestra.iloc[posiciones], alternativas_rows


# --- Propuesta alternativa ---


def calibrar_bonificaciones(
    deficits: tuple[float, float, float],
    puntajes: np.ndarray,
    mascaras: tuple[np.ndarray, np.ndarray, np.ndarray],
    tope: float = TOPE_AUMENTO,
) -> tuple[float, float, float, float]:
    """Bonos proporcionales a los déficits; k agota el tope agregado"""
    d_m, d_r, d_q = deficits
    masc_m, masc_r, masc_q = mascaras
    # Bono agregado por unidad de k: k·(D_m·|M| + D_r·|R| + D_q·|Q|) <= tope·Σp
    bono_unitario = d_m * masc_m.sum() + d_r * masc_r.sum() + d_q * masc_q.sum()
    # Grupo satisfecho (D = 0) o sin miembros en el pool
    if bono_unitario <= 0:
        return 0.0, 0.0, 0.0, 0.0
    # El tope agregado queda binding
    k = tope * float(puntajes.sum()) / float(bono_unitario)
    return k * d_m, k * d_r, k * d_q, k


def algoritmo_propio(
    muestra: pd.DataFrame, boost: float = 1.0, tope: float = TOPE_AUMENTO
):
    """
    DWY con el puntaje del paso 2 bonificado por déficit
    """
    # A boost=0 se recupera el algoritmo original
    if not 0 <= boost <= 1:
        raise ValueError(
            f"boost={boost} fuera de rango: debe estar entre 0 (algoritmo del "
            f"paper) y 1 (techo del bono)."
        )

    # Guardo la posición original para devolver las filas de la muestra de entrada
    muestra = muestra.assign(posicion_original=range(len(muestra)))

    # 1er Paso: Primera selección
    # Defino los primeros modelos y realizo las nueve corridas
    corridas_p1 = correr_modelos(muestra)

    # Si las tres soluciones óptimas coinciden, la lista está completa
    if corridas_p1[(1, 1)][1] == corridas_p1[(2, 1)][1] == corridas_p1[(3, 1)][1]:
        admitidos = corridas_p1[(1, 1)][1]
        ordenada = corridas_p1[(1, 1)][0].muestra
        posiciones = [int(ordenada.iloc[i - 1]["posicion_original"]) for i in admitidos]

        return muestra.iloc[posiciones], []

    # Analizo la intersección de las soluciones
    admitidos_p1 = (
        corridas_p1[(1, 1)][1] & corridas_p1[(2, 1)][1] & corridas_p1[(3, 1)][1]
    )

    # 2do Paso: Generar nuevos puntajes sinteticos según corridas
    puntajes = (
        corridas_p1[(1, 1)][0].muestra["puntaje"].to_numpy()
    )  # da igual el (m, i)
    ordenada = corridas_p1[(1, 1)][0].muestra

    # Cupos enteros menos lo que la intersección ya cubre
    seleccionados = [i - 1 for i in admitidos_p1]
    d_m = max(
        0,
        ceil((m / 100) * N)
        - int((ordenada["es_hombre"].to_numpy()[seleccionados] == 0).sum()),
    )
    d_r = max(
        0,
        ceil((r / 100) * N)
        - int((ordenada["es_capital"].to_numpy()[seleccionados] == 0).sum()),
    )
    d_q = max(
        0,
        ceil((q / 100) * N)
        - int((ordenada["es_quintil_superior"].to_numpy()[seleccionados] == 0).sum()),
    )

    # --- Cambio en comparación con el algoritmo original ---
    # Calibración sobre la muestra sin los admitidos del paso 1
    en_pool = np.ones(len(ordenada), dtype=bool)
    en_pool[seleccionados] = False
    alfa, beta, gamma, _ = calibrar_bonificaciones(
        (d_m, d_r, d_q),
        ordenada["puntaje"].to_numpy(dtype=float)[en_pool],
        (
            (ordenada["es_hombre"].to_numpy() == 0)[en_pool],
            (ordenada["es_capital"].to_numpy() == 0)[en_pool],
            (ordenada["es_quintil_superior"].to_numpy() == 0)[en_pool],
        ),
        tope,
    )
    # Bono aditivo entre grupos
    bonos = (
        alfa * (ordenada["es_hombre"].to_numpy() == 0)
        + beta * (ordenada["es_capital"].to_numpy() == 0)
        + gamma * (ordenada["es_quintil_superior"].to_numpy() == 0)
    )

    nuevos_puntajes: dict[int, float] = {}
    for i in range(1, len(puntajes) + 1):
        # No reformular a los ya seleccionados
        if i in admitidos_p1:
            continue
        # Suma de los pesos según corrida sin distinguir modelo
        w = sum(
            PESOS_CORRIDA[it - 1]
            for (_, it), (_, S, _) in corridas_p1.items()
            if i in S
        )
        # El bono entra antes de la ponderación por w
        nuevos_puntajes[i] = w * (float(puntajes[i - 1]) + boost * float(bonos[i - 1]))

    # --- Volvemos al algoritmo original ---
    # 3er Paso: Segunda selección
    # Cupos del pool según los déficits del paso 1
    N_nuevo = N - len(admitidos_p1)
    m_nuevo = 100 * d_m / N_nuevo
    r_nuevo = 100 * d_r / N_nuevo
    q_nuevo = 100 * d_q / N_nuevo

    # Los nuevos puntajes reordenan la muestra dentro de la clase modelo
    muestra_nueva = ordenada.copy()
    muestra_nueva["puntaje_original"] = muestra_nueva["puntaje"]
    muestra_nueva["ranking_original"] = range(1, len(muestra_nueva) + 1)
    muestra_nueva["puntaje"] = [
        nuevos_puntajes.get(i, 0.0) for i in range(1, len(muestra_nueva) + 1)
    ]
    # Se sacan los admitidos del Paso 1 antes de reordenar
    muestra_nueva = muestra_nueva.drop(index=seleccionados).reset_index(drop=True)

    # Mismo loop de ejecución que el de corridas con un solo modelo
    corridas_p3 = correr_modelos(
        muestra_nueva, tipos=(2,), N=N_nuevo, m=m_nuevo, r=r_nuevo, q=q_nuevo
    )

    # Corridas que empatan el valor objetivo de la primera
    admitidos_p4: set[int] = set()
    alternativas_p4: list[set[int]] = []
    v_opt = corridas_p3[(2, 1)][2]
    optimas: dict[tuple[int, int], tuple[modelo, set[int], float]] = {
        k: v for k, v in corridas_p3.items() if abs(v[2] - v_opt) < 1e-6
    }
    if len(optimas) == 1:
        # Óptimo único, la lista queda completa
        admitidos_p4 = corridas_p3[(2, 1)][1]
    else:
        # Paso 4: Uso el modelo 1 para desempatar entre las óptimas por max suma de puntajes
        corridas_p4: dict[tuple[int, int], tuple[modelo, set[int], float]] = {}
        for (_, it), (mod, S, _) in optimas.items():
            total = sum(float(mod.muestra.iloc[i - 1]["puntaje_original"]) for i in S)
            corridas_p4[(1, it)] = (mod, S, total)

        # Elijo el mayor total; si hay empate, guardo todas las alternativas
        mejor_it = max(corridas_p4, key=lambda k: corridas_p4[k][2])
        mejor_total = corridas_p4[mejor_it][2]
        admitidos_p4 = corridas_p4[mejor_it][1]
        alternativas_p4 = [
            v[1] for v in corridas_p4.values() if abs(v[2] - mejor_total) < 1e-6
        ]

    # Los puestos del Paso 4 se reconvierten al ranking original por la columna que viaja con la muestra
    mod_p4 = corridas_p3[(2, 1)][0]
    admitidos_p4_ranks: set[int] = set()
    if admitidos_p4:
        admitidos_p4_ranks = {
            int(mod_p4.muestra.iloc[i - 1]["ranking_original"]) for i in admitidos_p4
        }
    alternativas_p4_ranks = [
        {int(mod_p4.muestra.iloc[i - 1]["ranking_original"]) for i in alternativa}
        for alternativa in alternativas_p4
    ]

    # Admitidos finales y devuelvo las filas correspondientes de la muestra original
    admitidos_finales = admitidos_p1 | admitidos_p4_ranks
    posiciones = [
        int(ordenada.iloc[i - 1]["posicion_original"]) for i in admitidos_finales
    ]
    alternativas_rows = [
        muestra.iloc[
            [int(ordenada.iloc[i - 1]["posicion_original"]) for i in alternativa]
        ]
        for alternativa in alternativas_p4_ranks
    ]

    return muestra.iloc[posiciones], alternativas_rows
