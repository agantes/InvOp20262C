import pandas as pd
import numpy as np
import pyscipopt as sc
from math import ceil
from modelo.modelos import (
    N,
    TOPE_AUMENTO,
    calibrar_bonificaciones,
    m,
    modelo,
    q,
    r,
)

# Pesos del paper por corrida: 1, 0.6 y 0.3.
PESOS_CORRIDA = (1.0, 0.6, 0.3)


def generar_lista_espera(
    corridas: dict[tuple[int, int], tuple[modelo, set[int], float]],
    admitidos: set[int],
    nuevos_puntajes: dict[int, float],
    puntajes: np.ndarray,
    longitud: int = 20,
) -> set[int]:
    """Puestos del ranking para la lista de espera, sin considerar equidad."""
    aparecidos = set().union(*(S for _, S, _ in corridas.values()))
    candidatos = aparecidos - admitidos
    elegidos = sorted(
        candidatos, key=lambda i: nuevos_puntajes.get(i, 0.0), reverse=True
    )[:longitud]
    if len(elegidos) < longitud:
        sin_aparicion = [
            i
            for i in range(1, len(puntajes) + 1)
            if i not in aparecidos and i not in admitidos
        ]
        sin_aparicion.sort(key=lambda i: float(puntajes[i - 1]), reverse=True)
        elegidos += sin_aparicion[: longitud - len(elegidos)]
    return set(elegidos)


def correr_modelos(
    muestra: pd.DataFrame,
    tipos: tuple[int, ...] = (1, 2, 3),
    N: int = N,
    m: float = m,
    r: float = r,
    q: float = q,
    corridas: int = 3,
) -> dict[tuple[int, int], tuple[modelo, set[int], float]]:
    """Corre cada modelo varias veces, acumulando cortes no-good."""
    salida: dict[tuple[int, int], tuple[modelo, set[int], float]] = {}
    for tipo in tipos:
        mod = modelo(tipo, muestra, N=N, m=m, r=r, q=q)
        mod.m.hideOutput()
        for it in range(1, corridas + 1):
            # Capturar solución y objetivo antes de modificar el modelo
            mod.m.optimize()
            # Sin solución (p. ej. cupos infactibles para la muestra): error explícito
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
    Se define el algoritmo descripto por el paper.
    """
    # Guardo la posición original para devolver las filas de la muestra de entrada.
    muestra = muestra.assign(posicion_original=range(len(muestra)))

    # 1er Paso: Primera selección
    # Defino los primeros modelos y realizo las nueve corridas
    corridas_p1 = correr_modelos(muestra)

    # Si las tres soluciones óptimas coinciden, la lista está completa: paso 5 y retorno
    if corridas_p1[(1, 1)][1] == corridas_p1[(2, 1)][1] == corridas_p1[(3, 1)][1]:
        admitidos = corridas_p1[(1, 1)][1]
        puntajes = corridas_p1[(1, 1)][0].muestra["puntaje"].to_numpy()
        nuevos_puntajes = {
            i: sum(
                PESOS_CORRIDA[it - 1]
                for (_, it), (_, S, _) in corridas_p1.items()
                if i in S
            )
            * float(puntajes[i - 1])
            for i in range(1, len(puntajes) + 1)
            if i not in admitidos
        }
        lista_espera = generar_lista_espera(
            corridas_p1, admitidos, nuevos_puntajes, puntajes, 20
        )
        ordenada = corridas_p1[(1, 1)][0].muestra
        posiciones = [int(ordenada.iloc[i - 1]["posicion_original"]) for i in admitidos]
        posiciones_espera = [
            int(ordenada.iloc[i - 1]["posicion_original"]) for i in lista_espera
        ]

        return muestra.iloc[posiciones], muestra.iloc[posiciones_espera], []

    # Analizo la intersección de las soluciones
    admitidos_p1 = (
        corridas_p1[(1, 1)][1] & corridas_p1[(2, 1)][1] & corridas_p1[(3, 1)][1]
    )

    # 2do Paso: Generar nuevos puntajes sinteticos según corridas
    # Genero los puntajes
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
    ordenada = corridas_p1[(1, 1)][0].muestra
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
    # Los admitidos del Paso 1 ya están registrados: se sacan antes de reordenar
    muestra_nueva = muestra_nueva.drop(index=seleccionados).reset_index(drop=True)

    # Mismo loop de ejecución que el de corridas con un solo modelo
    corridas_p3 = correr_modelos(
        muestra_nueva, tipos=(2,), N=N_nuevo, m=m_nuevo, r=r_nuevo, q=q_nuevo
    )

    # Soluciones óptimas: mismo valor objetivo que la primera corrida
    admitidos_p4: set[int] = set()
    alternativas_p4: list[set[int]] = []
    v_opt = corridas_p3[(2, 1)][2]
    optimas: dict[tuple[int, int], tuple[modelo, set[int], float]] = {
        k: v for k, v in corridas_p3.items() if abs(v[2] - v_opt) < 1e-6
    }
    if len(optimas) == 1:
        # Óptimo único: terminar y pasar a la lista de espera (Paso 5).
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

    # Paso 5: lista de espera sobre el ranking original
    admitidos_finales = admitidos_p1 | admitidos_p4_ranks
    lista_espera = generar_lista_espera(
        corridas_p1, admitidos_finales, nuevos_puntajes, puntajes, 20
    )

    # Devuelvo las filas correspondientes de la muestra original
    posiciones = [
        int(ordenada.iloc[i - 1]["posicion_original"]) for i in admitidos_finales
    ]
    posiciones_espera = [
        int(ordenada.iloc[i - 1]["posicion_original"]) for i in lista_espera
    ]
    alternativas_rows = [
        muestra.iloc[
            [int(ordenada.iloc[i - 1]["posicion_original"]) for i in alternativa]
        ]
        for alternativa in alternativas_p4_ranks
    ]

    return muestra.iloc[posiciones], muestra.iloc[posiciones_espera], alternativas_rows


def algoritmo_propio(
    muestra: pd.DataFrame, lam: float = 1.0, tope: float = TOPE_AUMENTO
):
    """
    Propuesta propia: pasos 1-2 del DWY + modelo 4 de bonos por déficit.
    """
    # Guardo la posición original para devolver las filas de la muestra de entrada.
    muestra = muestra.assign(posicion_original=range(len(muestra)))

    # 1er Paso: Primera selección
    # Defino los primeros modelos y realizo las nueve corridas
    corridas_p1 = correr_modelos(muestra)

    # Si las tres soluciones óptimas coinciden, la lista está completa: paso 5 y retorno
    if corridas_p1[(1, 1)][1] == corridas_p1[(2, 1)][1] == corridas_p1[(3, 1)][1]:
        admitidos = corridas_p1[(1, 1)][1]
        puntajes = corridas_p1[(1, 1)][0].muestra["puntaje"].to_numpy()
        nuevos_puntajes = {
            i: sum(
                PESOS_CORRIDA[it - 1]
                for (_, it), (_, S, _) in corridas_p1.items()
                if i in S
            )
            * float(puntajes[i - 1])
            for i in range(1, len(puntajes) + 1)
            if i not in admitidos
        }
        lista_espera = generar_lista_espera(
            corridas_p1, admitidos, nuevos_puntajes, puntajes, 20
        )
        ordenada = corridas_p1[(1, 1)][0].muestra
        posiciones = [int(ordenada.iloc[i - 1]["posicion_original"]) for i in admitidos]
        posiciones_espera = [
            int(ordenada.iloc[i - 1]["posicion_original"]) for i in lista_espera
        ]

        return muestra.iloc[posiciones], muestra.iloc[posiciones_espera], []

    # Analizo la intersección de las soluciones
    admitidos_p1 = (
        corridas_p1[(1, 1)][1] & corridas_p1[(2, 1)][1] & corridas_p1[(3, 1)][1]
    )

    # 2do Paso: Generar nuevos puntajes sinteticos según corridas
    # Genero los puntajes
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
    ordenada = corridas_p1[(1, 1)][0].muestra
    seleccionados = [i - 1 for i in admitidos_p1]
    N_nuevo = N - len(admitidos_p1)
    # Déficits absolutos de representación (§8.17): cupo entero menos lo que el
    # paso 1 ya cubre; 0 si el grupo ya cumplió su objetivo.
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
    # Porcentajes equivalentes para las restricciones de la clase modelo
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
    # Los admitidos del Paso 1 ya están registrados: se sacan antes de reordenar
    muestra_nueva = muestra_nueva.drop(index=seleccionados).reset_index(drop=True)

    # 4to Paso (punto de inflexión con el DWY): el modelo 4 de bonificaciones
    # por déficit corre siempre como segunda selección; no hay unicidad previa
    # que lo habilite ni desempate por suma de puntajes del modelo 1.
    # Calibración sin variables de selección: α, β, γ proporcionales a los
    # déficits y escala k que agota el tope agregado del 20% (§8.17).
    puntajes_pool = muestra_nueva["puntaje_original"].to_numpy(dtype=float)
    mascaras_pool = (
        (muestra_nueva["es_hombre"].to_numpy() == 0),
        (muestra_nueva["es_capital"].to_numpy() == 0),
        (muestra_nueva["es_quintil_superior"].to_numpy() == 0),
    )
    alfa, beta, gamma, _ = calibrar_bonificaciones(
        (d_m, d_r, d_q), puntajes_pool, mascaras_pool, tope
    )
    mod4 = modelo(
        4,
        muestra_nueva,
        N=N_nuevo,
        m=m_nuevo,
        r=r_nuevo,
        q=q_nuevo,
        bonificaciones=(alfa, beta, gamma),
        lam=lam,
    )
    mod4.m.hideOutput()
    mod4.m.optimize()

    # Sin solución: el pool no cubre los faltantes (no debería ocurrir, el run 1
    # del modelo 2 garantiza un completamiento factible del pool).
    if mod4.m.getNSols() == 0:
        raise ValueError(
            f"Modelo 4 sin solución: el pool no admite {N_nuevo} seleccionados "
            f"con los cupos {d_m}/{d_r}/{d_q}."
        )
    # Tolerancia >0.5, SCIP devuelve binarias como 0.9999999999999997
    admitidos_p4 = {i + 1 for i, v in enumerate(mod4.vars) if mod4.m.getVal(v) > 0.5}
    # Empates del modelo 4: demás soluciones óptimas con igual valor objetivo
    v_opt4 = float(mod4.m.getObjVal())
    alternativas_p4: list[set[int]] = []
    vistos = {frozenset(admitidos_p4)}
    for sol in mod4.m.getSols():
        if abs(mod4.m.getSolObjVal(sol) - v_opt4) > 1e-6:
            continue
        S = frozenset(
            i + 1 for i, v in enumerate(mod4.vars) if mod4.m.getSolVal(sol, v) > 0.5
        )
        if S not in vistos:
            vistos.add(S)
            alternativas_p4.append(set(S))

    # Los puestos del modelo 4 se reconvierten al ranking original
    admitidos_p4_ranks = {
        int(mod4.muestra.iloc[i - 1]["ranking_original"]) for i in admitidos_p4
    }
    alternativas_p4_ranks = [
        {int(mod4.muestra.iloc[i - 1]["ranking_original"]) for i in alternativa}
        for alternativa in alternativas_p4
    ]

    # Paso 5: lista de espera sobre el ranking original
    admitidos_finales = admitidos_p1 | admitidos_p4_ranks
    lista_espera = generar_lista_espera(
        corridas_p1, admitidos_finales, nuevos_puntajes, puntajes, 20
    )

    # Devuelvo las filas correspondientes de la muestra original
    posiciones = [
        int(ordenada.iloc[i - 1]["posicion_original"]) for i in admitidos_finales
    ]
    posiciones_espera = [
        int(ordenada.iloc[i - 1]["posicion_original"]) for i in lista_espera
    ]
    alternativas_rows = [
        muestra.iloc[
            [int(ordenada.iloc[i - 1]["posicion_original"]) for i in alternativa]
        ]
        for alternativa in alternativas_p4_ranks
    ]

    return muestra.iloc[posiciones], muestra.iloc[posiciones_espera], alternativas_rows
