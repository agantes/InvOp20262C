import pandas as pd
import numpy as np


def generar_muestra_notas(
    n_participantes: int = 100,
    media: float = 75.0,
    desviacion: float = 23.0,
    minimo: float = 1.0,
    maximo: float = 100.0,
    semilla: int | None = None,
) -> pd.DataFrame:
    """Muestra de notas ~N(media, desviacion), recortada al rango permitido"""
    # Semilla fija => reproducible; None => varía en cada ejecución.
    if semilla is not None:
        np.random.seed(semilla)

    notas = np.random.normal(loc=media, scale=desviacion, size=n_participantes)
    notas = np.clip(notas, minimo, maximo).round(2)

    return pd.DataFrame(
        {
            "participante": range(1, n_participantes + 1),
            "puntaje": notas,
        }
    )


def agregar_caracteristicas(
    df: pd.DataFrame,
    prob_hombre: float = 0.60,
    prob_capital: float = 0.45,
    prob_quintil_superior: float = 0.25,
    semilla: int | None = 42,
) -> pd.DataFrame:
    """Agrega es_hombre, es_capital y es_quintil_superior (independientes)"""
    # Sorteos independientes de la nota y entre sí: atributos, no rendimiento.
    if semilla is not None:
        np.random.seed(semilla)

    n = len(df)
    datos = df.copy()

    datos["es_hombre"] = (np.random.random(size=n) < prob_hombre).astype(int)
    datos["es_capital"] = (np.random.random(size=n) < prob_capital).astype(int)
    datos["es_quintil_superior"] = (
        np.random.random(size=n) < prob_quintil_superior
    ).astype(int)

    return datos


# Muestras 1 a 3 del TP, fijas por diseño: n=100, semilla universal 42 y los
# defaults de agregar_caracteristicas. Las tres comparten el vector de notas,
# la única diferencia es la relación nota-característica.

# Parámetros fijos del diseño (espejo de los defaults de agregar_caracteristicas).
SEMILLA_MUESTRAS: int = 42
PROB_HOMBRE: float = 0.60
PROB_CAPITAL: float = 0.45
PROB_QUINTIL_SUPERIOR: float = 0.25


_COLUMNAS_CARACTERISTICAS = ("es_hombre", "es_capital", "es_quintil_superior")


def _uniformes_caracteristicas(n: int, semilla: int) -> dict[str, np.ndarray]:
    """Sortea los mismos uniforms que agregar_caracteristicas para una semilla"""
    # Mismos uniforms que agregar_caracteristicasla. Las tres muestras comparten
    # el mismo sorteo base y solo cambian los umbrales.
    np.random.seed(semilla)
    return {
        "u_hombre": np.random.random(size=n),
        "u_capital": np.random.random(size=n),
        "u_quintil": np.random.random(size=n),
    }


def _asignar_correlacionada(
    puntajes: np.ndarray,
    uniforms: dict[str, np.ndarray],
    fuerza: float,
    invertir: tuple[bool, bool, bool],
    prob_hombre: float,
    prob_capital: float,
    prob_quintil_superior: float,
) -> dict[str, np.ndarray]:
    """Asigna cada característica con probabilidad de favorecido según el percentil"""
    # Percentil de ranking: r=0 es la nota más baja, r=1 la más alta; los
    # empates se ordenan por posición de aparición (sort estable).
    n = len(puntajes)
    r = np.argsort(np.argsort(puntajes, kind="stable")) / max(n - 1, 1)

    def prob_favorecido(p_base: float, inv: bool) -> np.ndarray:
        # fuerza=0 -> probabilidad base (idéntico a la homogénea);
        # fuerza=1 -> lineal en el percentil, según el sentido de invertir.
        lado = 1.0 - r if inv else r
        return (1.0 - fuerza) * p_base + fuerza * lado

    # Cada característica se sortea contra su probabilidad por percentil.
    sorteos = {
        "es_hombre": (uniforms["u_hombre"] < prob_favorecido(prob_hombre, invertir[0])),
        "es_capital": (
            uniforms["u_capital"] < prob_favorecido(prob_capital, invertir[1])
        ),
        "es_quintil_superior": (
            uniforms["u_quintil"] < prob_favorecido(prob_quintil_superior, invertir[2])
        ),
    }
    return {nombre: valores.astype(int) for nombre, valores in sorteos.items()}


def _armar_muestra(
    notas: pd.DataFrame,
    cols: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Ensambla la muestra: participante, puntaje y las tres características"""
    datos = notas.copy()
    datos["es_hombre"] = cols["es_hombre"]
    datos["es_capital"] = cols["es_capital"]
    datos["es_quintil_superior"] = cols["es_quintil_superior"]
    return datos


def generar_homogenea() -> pd.DataFrame:
    """Muestra 1 (fija): características independientes del puntaje"""
    # Mismas notas que las muestras 2 y 3: las tres comparan sobre lo mismo.
    notas = generar_muestra_notas(semilla=SEMILLA_MUESTRAS)

    # Asignación "como está" (agregar_caracteristicas con los parámetros fijos).
    return agregar_caracteristicas(
        notas,
        prob_hombre=PROB_HOMBRE,
        prob_capital=PROB_CAPITAL,
        prob_quintil_superior=PROB_QUINTIL_SUPERIOR,
        semilla=SEMILLA_MUESTRAS,
    )


def generar_heterogenea() -> pd.DataFrame:
    """Muestra 2 (fija): la equidad cae en las notas bajas"""
    # Mismas notas que la muestra 1: solo cambia la asignación.
    notas = generar_muestra_notas(semilla=SEMILLA_MUESTRAS)

    # Favorecidos (hombre, capital, quintil superior) hacia las notas altas.
    cols = _asignar_correlacionada(
        notas["puntaje"].to_numpy(),
        _uniformes_caracteristicas(len(notas), SEMILLA_MUESTRAS),
        fuerza=1.0,
        invertir=(False, False, False),
        prob_hombre=PROB_HOMBRE,
        prob_capital=PROB_CAPITAL,
        prob_quintil_superior=PROB_QUINTIL_SUPERIOR,
    )
    return _armar_muestra(notas, cols)


def generar_genero_rezagado() -> pd.DataFrame:
    """Muestra 3 (fija): interior y no clase alta arriba; las mujeres abajo"""
    # Mismas notas que la muestra 1: solo cambia la asignación.
    notas = generar_muestra_notas(semilla=SEMILLA_MUESTRAS)

    # Género como la muestra 2; capital y quintil espejados (equidad arriba
    cols = _asignar_correlacionada(
        notas["puntaje"].to_numpy(),
        _uniformes_caracteristicas(len(notas), SEMILLA_MUESTRAS),
        fuerza=1.0,
        invertir=(False, True, True),
        prob_hombre=PROB_HOMBRE,
        prob_capital=PROB_CAPITAL,
        prob_quintil_superior=PROB_QUINTIL_SUPERIOR,
    )
    return _armar_muestra(notas, cols)


def generar_notas_juntas() -> pd.DataFrame:
    """Muestra 4 (fija): como la homogénea pero con notas muy juntas (desvío 3)"""
    # Misma semilla: mismo orden de notas y mismas características que la
    # muestra 1; solo se comprime la escala (muchos postulantes parecidos).
    notas = generar_muestra_notas(media=80.0, desviacion=3.0, semilla=SEMILLA_MUESTRAS)
    return agregar_caracteristicas(
        notas,
        prob_hombre=PROB_HOMBRE,
        prob_capital=PROB_CAPITAL,
        prob_quintil_superior=PROB_QUINTIL_SUPERIOR,
        semilla=SEMILLA_MUESTRAS,
    )


if __name__ == "__main__":
    # Muestras 1 a 3 del TP, fijas (semilla 42), mismas notas, distinta correlación
    homogenea = generar_homogenea()
    heterogenea = generar_heterogenea()
    genero_rezagado = generar_genero_rezagado()

    print(homogenea.head())
    print("\nEstadísticas descriptivas de la nota:")
    print(homogenea["puntaje"].describe())
    print("\nProporciones de las características binarias:")
    print(homogenea[list(_COLUMNAS_CARACTERISTICAS)].mean())
    print(
        "\nMismo vector de puntajes en las tres:",
        homogenea["puntaje"].equals(heterogenea["puntaje"])
        and homogenea["puntaje"].equals(genero_rezagado["puntaje"]),
    )
    for nombre, df in [
        ("muestra 1 (homogénea)", homogenea),
        ("muestra 2 (heterogénea)", heterogenea),
        ("muestra 3 (género rezagado)", genero_rezagado),
    ]:
        # Brecha de nota favorecido - equidad por característica (dirección)
        brechas = {
            col: round(
                float(df.loc[df[col] == 1, "puntaje"].mean())
                - float(df.loc[df[col] == 0, "puntaje"].mean()),
                2,
            )
            for col in _COLUMNAS_CARACTERISTICAS
        }
        # Tamaños de los conjuntos de equidad frente a los mínimos 15/30/40
        equidad = {
            "mujeres": int((df["es_hombre"].to_numpy() == 0).sum()),
            "interior": int((df["es_capital"].to_numpy() == 0).sum()),
            "no clase alta": int((df["es_quintil_superior"].to_numpy() == 0).sum()),
        }
        print(f"{nombre}: brecha favorecido-equidad {brechas}; equidad {equidad}")
