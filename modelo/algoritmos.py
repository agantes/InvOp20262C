import pandas as pd
import numpy as np
import pyscipopt as sc
from collections.abc import Callable
from math import ceil
from modelo.modelos import modelo, N, m, r, q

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


def puntaje_dwy(w: float, puntaje: float, fila: pd.Series) -> float:
    """Nuevo puntaje del Paso 2 del paper: suma de pesos por puntaje."""
    return w * puntaje


def algoritmo_dwy(
    muestra: pd.DataFrame,
    nuevo_puntaje: Callable[[float, float, pd.Series], float] = puntaje_dwy,
):
    """
    Se define el algoritmo descripto por el paper.
    Con nuevo_puntaje se cambia la fórmula del Paso 2 (propuesta alternativa).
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
        ordenada = corridas_p1[(1, 1)][0].muestra
        nuevos_puntajes = {
            i: nuevo_puntaje(
                sum(
                    PESOS_CORRIDA[it - 1]
                    for (_, it), (_, S, _) in corridas_p1.items()
                    if i in S
                ),
                float(puntajes[i - 1]),
                ordenada.iloc[i - 1],
            )
            for i in range(1, len(puntajes) + 1)
            if i not in admitidos
        }
        lista_espera = generar_lista_espera(
            corridas_p1, admitidos, nuevos_puntajes, puntajes, 20
        )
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
    ordenada = corridas_p1[(1, 1)][0].muestra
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
        nuevos_puntajes[i] = nuevo_puntaje(
            w, float(puntajes[i - 1]), ordenada.iloc[i - 1]
        )

    # 3er Paso: Segunda selección
    # Determino cuantas personas se necesitan para cumplir los cupos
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


# Propuesta alternativa: DWY con bonus por equidad.
# Los bonus se suman si la persona está en varios grupos. En el multiplicativo
# son proporciones (0.2 = 20% más) y en los aditivos son desvíos del puntaje.
BONOS_MULT: dict[str, float] = {"mujer": 0.2, "interior": 0.3, "no_clase_alta": 0.3}
BONOS_ADIT: dict[str, float] = {"mujer": 0.1, "interior": 0.15, "no_clase_alta": 0.15}

# Variantes según dónde se aplica el bonus:
# mult_p2: Paso 2, (1 + b) * w * p (antes o después de pesar da lo mismo)
# adit_p2_antes: Paso 2, w * (p + b * sd)
# adit_p2_despues: Paso 2, w * p + b * sd (también suma a los que tienen w = 0)
# adit_p1: antes del Paso 1, p + b * sd (cambia el ranking y las 9 corridas)
# desvio_p1: igual que adit_p1 pero b sale de la diferencia de notas de cada grupo
VARIANTES: tuple[str, ...] = (
    "mult_p2",
    "adit_p2_antes",
    "adit_p2_despues",
    "adit_p1",
    "desvio_p1",
)

# Columna y valor que identifican a cada grupo de equidad
GRUPOS: dict[str, tuple[str, int]] = {
    "mujer": ("es_hombre", 0),
    "interior": ("es_capital", 0),
    "no_clase_alta": ("es_quintil_superior", 0),
}


def bono_fila(fila: pd.Series, bonos: dict[str, float]) -> float:
    """Suma de los bonus de los grupos de equidad a los que pertenece la fila."""
    return sum(
        bonos[grupo] * int(fila[col] == valor) for grupo, (col, valor) in GRUPOS.items()
    )


def bonos_desvio(muestra: pd.DataFrame) -> dict[str, float]:
    """Bonus por grupo: diferencia de notas medias (resto - grupo) en desvíos."""
    sd = float(muestra["puntaje"].std())
    bonos: dict[str, float] = {}
    for grupo, (col, valor) in GRUPOS.items():
        en_grupo = muestra[col] == valor
        diferencia = (
            muestra.loc[~en_grupo, "puntaje"].mean()
            - muestra.loc[en_grupo, "puntaje"].mean()
        )
        # Si el grupo no está en desventaja no se le da bonus
        bonos[grupo] = max(0.0, float(diferencia) / sd)
    return bonos


def algoritmo_propuesta(
    muestra: pd.DataFrame,
    variante: str = "mult_p2",
    bonos: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[pd.DataFrame]]:
    """DWY con bonus por equidad, devuelve lo mismo que algoritmo_dwy."""
    if variante == "desvio_p1":
        bonos = bonos_desvio(muestra)
    elif bonos is None:
        bonos = BONOS_MULT if variante == "mult_p2" else BONOS_ADIT

    if variante == "mult_p2":
        return algoritmo_dwy(
            muestra, lambda w, p, fila: (1 + bono_fila(fila, bonos)) * w * p
        )

    # Aditivos: el bonus se pasa de desvíos a puntos con el desvío general
    sd = float(muestra["puntaje"].std())
    if variante == "adit_p2_antes":
        return algoritmo_dwy(
            muestra, lambda w, p, fila: w * (p + bono_fila(fila, bonos) * sd)
        )
    if variante == "adit_p2_despues":
        return algoritmo_dwy(
            muestra, lambda w, p, fila: w * p + bono_fila(fila, bonos) * sd
        )
    if variante in ("adit_p1", "desvio_p1"):
        # El bonus entra al puntaje antes de rankear: cambia las 9 corridas
        bonificada = muestra.copy()
        bonificada["puntaje"] = [
            p + bono_fila(fila, bonos) * sd
            for p, (_, fila) in zip(muestra["puntaje"], muestra.iterrows())
        ]
        admitidos, espera, alternativas = algoritmo_dwy(bonificada)
        # Se devuelven las filas de la muestra original (puntaje sin bonus)
        return (
            muestra.loc[admitidos.index],
            muestra.loc[espera.index],
            [muestra.loc[a.index] for a in alternativas],
        )
    raise ValueError(f"Variante desconocida: {variante}")
