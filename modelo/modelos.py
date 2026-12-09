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
