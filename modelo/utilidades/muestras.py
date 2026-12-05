import matplotlib

matplotlib.use("Agg")  # backend sin interfaz, seguro para entornos headless

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


def generar_muestra_notas(
    n_participantes: int = 100,
    media: float = 70.0,
    desviacion: float = 10.0,
    minimo: float = 1.0,
    maximo: float = 100.0,
    semilla: int | None = None,
) -> pd.DataFrame:
    """Genera una muestra de notas con distribución normal para ``n_participantes``.

    Las notas se simulan a partir de una distribución normal (Gaussiana) y se
    recortan al rango ``[minimo, maximo]`` para respetar la escala de calificación.

    Args:
        n_participantes: Cantidad de participantes en la muestra.
        media: Media (esperanza) de la distribución normal.
        desviacion: Desviación estándar de la distribución normal.
        minimo: Nota mínima posible (por defecto 1).
        maximo: Nota máxima posible (por defecto 100).
        semilla: Semilla para reproducibilidad. Si es ``None``, el resultado
            varía en cada ejecución.

    Returns:
        DataFrame con las columnas ``participante`` y ``puntaje``.
    """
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
    prob_capital: float = 0.70,
    prob_quintil_superior: float = 0.55,
    semilla: int | None = 42,
) -> pd.DataFrame:
    """Agrega características binarias a una muestra de participantes.

    Cada participante recibe tres clasificaciones binarias (1 = sí, 0 = no),
    asignadas de forma aleatoria e independiente:

    - ``es_hombre``: pertenece o no al grupo hombre.
    - ``es_capital``: es o no de capital (frente a interior).
    - ``es_quintil_superior``: pertenece o no al quintil superior (20%).

    Las asignaciones son independientes de la nota y entre sí, por lo que
    modelan atributos demográficos/socioeconómicos, no rendimiento académico.

    Args:
        df: DataFrame con la muestra (debe contener la columna ``participante``).
        prob_hombre: Probabilidad de que un participante sea hombre.
        prob_capital: Probabilidad de que un participante sea de capital.
        prob_quintil_superior: Probabilidad de pertenecer al quintil superior.
        semilla: Semilla para reproducibilidad. Si es ``None``, varía.

    Returns:
        Copia del DataFrame original con las tres columnas binarias agregadas.
    """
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


def visualizar_muestra(
    df: pd.DataFrame,
    por: str | None = None,
    ruta: str | None = None,
    mostrar: bool = True,
) -> None:
    """Grafica la distribución de notas, opcionalmente segmentada por una característica.

    Genera un histograma (con curva de densidad KDE) de la columna ``puntaje``.
    Si se indica ``por``, las barras se colorean según esa columna binaria
    (por ejemplo, ``"es_hombre"`` para comparar hombres vs. no hombres).

    Args:
        df: DataFrame con al menos la columna ``puntaje``.
        por: Nombre de una columna binaria para segmentar (``hue``). Si es
            ``None``, se grafica la distribución global.
        ruta: Ruta de archivo de salida (ej. ``"fig.png"``). Si es ``None``,
            no se guarda.
        mostrar: Si es ``True``, llama a ``plt.show()``.
    """
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(10, 6))
    lim_inf = float(np.floor(df["puntaje"].min()))
    lim_sup = float(np.ceil(df["puntaje"].max())) + 1
    bins = np.arange(lim_inf, lim_sup + 1, 1)  # ancho de bin = 1
    sns.histplot(
        data=df,
        x="puntaje",
        hue=por,
        bins=bins,
        kde=True,
        element="step",
        stat="density",
        common_norm=False,
        alpha=0.5,
    )

    titulo = "Distribución de notas"
    if por is not None:
        titulo += f" por {por}"
    plt.title(titulo)
    plt.xlabel("Nota")
    plt.ylabel("Densidad")

    if ruta is not None:
        plt.savefig(ruta, dpi=120, bbox_inches="tight")
    # ``plt.show`` solo tiene sentido en un backend interactivo; en backends
    # no interactivos (p. ej. Agg) no hace nada y emite un warning.
    if mostrar and matplotlib.get_backend() not in ("Agg", "agg"):
        plt.show()
    plt.close()


def visualizar_todas_poblaciones(
    df: pd.DataFrame,
    columnas: list[str] | None = None,
    ruta: str | None = None,
    mostrar: bool = True,
) -> None:
    """Grafica la distribución de notas segmentada por cada característica binaria.

    Genera un panel por cada característica, mostrando el histograma de ``puntaje``
    para cada uno de sus dos grupos (0 = "No", 1 = "Sí"). De este modo se
    comparan visualmente todas las subpoblaciones de la muestra a la vez.

    Args:
        df: DataFrame con la columna ``puntaje`` y las columnas binarias.
        columnas: Lista de columnas binarias a graficar. Si es ``None``, se
            usan las tres características por defecto del módulo.
        ruta: Ruta de archivo de salida. Si es ``None``, no se guarda.
        mostrar: Si es ``True`` y el backend es interactivo, llama a ``plt.show()``.
    """
    if columnas is None:
        columnas = ["es_hombre", "es_capital", "es_quintil_superior"]

    sns.set_theme(style="whitegrid")

    datos = df.melt(
        id_vars=["puntaje"],
        value_vars=columnas,
        var_name="caracteristica",
        value_name="grupo",
    )
    datos["grupo"] = datos["grupo"].map({0: "No", 1: "Sí"})

    lim_inf = float(np.floor(df["puntaje"].min()))
    lim_sup = float(np.ceil(df["puntaje"].max())) + 1
    bins = np.arange(lim_inf, lim_sup + 1, 1)  # ancho de bin = 1

    g = sns.displot(
        data=datos,
        x="puntaje",
        hue="grupo",
        col="caracteristica",
        kind="hist",
        bins=bins,
        kde=True,
        stat="density",
        common_norm=False,
        height=4,
        facet_kws={"sharey": False},
    )
    g.set_axis_labels("Nota", "Densidad")
    g.fig.suptitle("Distribución de notas por subpoblación", y=1.03)

    if ruta is not None:
        g.fig.savefig(ruta, dpi=120, bbox_inches="tight")
    if mostrar and matplotlib.get_backend() not in ("Agg", "agg"):
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    muestra = generar_muestra_notas(semilla=42)
    muestra = agregar_caracteristicas(muestra, semilla=42)

    print(muestra.head())
    print("\nEstadísticas descriptivas de la nota:")
    print(muestra["puntaje"].describe())
    print("\nProporciones de las características binarias:")
    print(muestra[["es_hombre", "es_capital", "es_quintil_superior"]].mean())

    ruta_demo = "imagenes/muestra_notas.png"
    visualizar_muestra(muestra, por="es_hombre", ruta=ruta_demo)
    print(f"\nHistograma guardado en '{ruta_demo}'")

    ruta_todas = "imagenes/muestra_todas_poblaciones.png"
    visualizar_todas_poblaciones(muestra, ruta=ruta_todas)
    print(f"Panel de todas las subpoblaciones guardado en '{ruta_todas}'")
