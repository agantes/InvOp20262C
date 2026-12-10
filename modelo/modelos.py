import pyscipopt as sc
import pandas as pd
import numpy as np

# Parámetros (misma notación que el paper de Durán y Wolf-Yadlin, 2011)
#   N        : cantidad de admitidos a seleccionar
#   m, r, q  : porcentajes mínimos de mujeres (conjunto M), de interior/regiones
#              (conjunto R) y de no clase alta/quintiles bajos (conjunto Q)
#   K        : conjunto de postulantes; |K| sale del tamaño de la muestra
# Porcentajes 30/60/80: los que usa el paper en 2007 y 2009 (en 2008 fueron 30/55/70).
N: int = 50  # cantidad de admitidos
m: int = 30  # % mínimo de mujeres
r: int = 60  # % mínimo de interior (regiones)
q: int = 80  # % mínimo de no clase alta (quintiles bajos)

# Tope agregado del modelo 4 (propuesta propia, §8.17 del seguimiento): el
# aumento total de puntajes por bonificaciones no supera el 20% del agregado.
TOPE_AUMENTO: float = 0.2


# Se define en formato clase por el único cambio según f objetivo
class modelo:
    def __init__(
        self,
        tipo: int,
        muestra: pd.DataFrame,
        semilla: int = 42,
        N: int = N,
        m: float = m,
        r: float = r,
        q: float = q,
        bonificaciones: tuple[float, float, float] = (0.0, 0.0, 0.0),
        lam: float = 1.0,
    ):
        """
        Se define el modelo, las vars y restricciones correspondientes.
        """
        # Modelo y vars booleanas
        self.m = sc.Model()
        n_K: int = len(muestra)  # |K|: cantidad de postulantes
        self.vars = [self.m.addVar(name=f"x_{i + 1}", vtype="B") for i in range(n_K)]

        # Orden por puntaje descendiente y categorias + mecanismo de desempate aleatorio
        df = muestra.copy()
        df["suma_categorias"] = (
            (df["es_hombre"] == 0).astype(int)
            + (df["es_capital"] == 0).astype(int)
            + (df["es_quintil_superior"] == 0).astype(int)
        )
        rng = np.random.default_rng(semilla)
        df["desempate_aleatorio"] = rng.random(len(df))
        self.muestra = df.sort_values(
            by=["puntaje", "suma_categorias", "desempate_aleatorio"],
            ascending=[False, False, True],
        ).reset_index(drop=True)

        # Puntajes y mascaras
        puntajes: np.ndarray = self.muestra["puntaje"].to_numpy()
        masc_M: np.ndarray = (self.muestra["es_hombre"] == 0).to_numpy()
        masc_R: np.ndarray = (self.muestra["es_capital"] == 0).to_numpy()
        masc_Q: np.ndarray = (self.muestra["es_quintil_superior"] == 0).to_numpy()

        # Aplicamos restricciones
        self.m.addCons(
            sc.quicksum(self.vars[i] for i in range(n_K)) == N, name="Cupo Selección"
        )
        self.m.addCons(
            sc.quicksum(self.vars[i] for i in range(n_K) if masc_M[i]) >= (m / 100) * N,
            name="Cupo Femenino",
        )
        self.m.addCons(
            sc.quicksum(self.vars[i] for i in range(n_K) if masc_R[i]) >= (r / 100) * N,
            name="Cupo Regional",
        )
        self.m.addCons(
            sc.quicksum(self.vars[i] for i in range(n_K) if masc_Q[i]) >= (q / 100) * N,
            name="Cupo Económico",
        )

        # Función objetivo según el modelo
        if tipo == 1:
            # Maximización del puntaje
            self.m.setObjective(
                sc.quicksum(self.vars[i] * puntajes[i] for i in range(n_K)),
                sense="maximize",
            )
        elif tipo == 2:
            # Minimización del ranking
            self.m.setObjective(
                sc.quicksum(self.vars[i] * (i + 1) for i in range(n_K)),
                sense="minimize",
            )
        elif tipo == 3:
            # Definición de y (variable de epígrafe: y >= ranking del último elegido)
            self.y = self.m.addVar(name="y", vtype="C", lb=0)

            # Corte epígrafe: i*x_i <= y  para todo i (y queda = puesto del último)
            for i in range(n_K):
                self.m.addCons(
                    self.vars[i] * (i + 1) <= self.y, name=f"epigrafe_{i + 1}"
                )

            # Mejor ranking para ultimo seleccionado + desempate lexicografiado
            self.m.setObjective(
                self.y
                + (0.0002) * sc.quicksum(self.vars[i] * (i + 1) for i in range(n_K)),
                sense="minimize",
            )
        elif tipo == 4:
            # Modelo propio (§8.17): max Σ x_i·(puntaje original + λ·bono por déficit)
            # Sobre el pool del algoritmo propio viaja puntaje_original; una
            # llamada suelta sin esa columna usa puntaje.
            columna = (
                "puntaje_original"
                if "puntaje_original" in self.muestra.columns
                else "puntaje"
            )
            base = self.muestra[columna].to_numpy(dtype=float)
            alfa, beta, gamma = bonificaciones
            # Bono aditivo por grupo con déficit: pertenece a varios, acumula
            ajustado = base + lam * (alfa * masc_M + beta * masc_R + gamma * masc_Q)
            self.m.setObjective(
                sc.quicksum(self.vars[i] * ajustado[i] for i in range(n_K)),
                sense="maximize",
            )


def calibrar_bonificaciones(
    deficits: tuple[float, float, float],
    puntajes: np.ndarray,
    mascaras: tuple[np.ndarray, np.ndarray, np.ndarray],
    tope: float = TOPE_AUMENTO,
) -> tuple[float, float, float, float]:
    """Bonos proporcionales a los déficits; k agota el tope agregado."""
    d_m, d_r, d_q = deficits
    masc_m, masc_r, masc_q = mascaras
    # Bono agregado por unidad de k: k·(D_m·|M| + D_r·|R| + D_q·|Q|) <= tope·Σp
    bono_unitario = d_m * masc_m.sum() + d_r * masc_r.sum() + d_q * masc_q.sum()
    # Grupo satisfecho (D = 0) o sin miembros en el pool: sin bono, sin ratios
    if bono_unitario <= 0:
        return 0.0, 0.0, 0.0, 0.0
    # Escala común máxima: el tope del 20% sobre el agregado queda binding
    k = tope * float(puntajes.sum()) / float(bono_unitario)
    return k * d_m, k * d_r, k * d_q, k
