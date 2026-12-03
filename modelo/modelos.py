import pyscipopt as sc
import pandas as pd
import numpy as np

# Variables generales y de restricción
K: int = 50  # cantidad a seleccionar (admitidos)
N: int = 100 # tamaño de la muestra (short list / preseleccionados)
M: int = 30  # numerador representación femenina
R: int = 55  # numerador representación regional
Q: int = 70  # numerador representación quintiles menores

# Se define en formato clase por el único cambio según f objetivo
class modelo:
    def __init__(self, tipo: int, muestra: pd.DataFrame, semilla: int = 42):
        '''
        Se define el modelo, las vars y restricciones correspondientes.
        '''
        # Modelo y vars booleanas
        self.m = sc.Model()
        self.vars = [
            self.m.addVar(name=f'x_{i+1}', vtype='B') for i in range(N)
        ]

        # Orden por puntaje descendiente y categorias + mecanismo de desempate aleatorio
        df = muestra.copy()
        df['suma_categorias'] = (
            (df['es_hombre'] == 0).astype(int)
            + (df['es_capital'] == 0).astype(int)
            + (df['es_quintil_superior'] == 0).astype(int)
        )
        rng = np.random.default_rng(semilla)
        df['desempate_aleatorio'] = rng.random(len(df))
        self.muestra = df.sort_values(
            by=['puntaje', 'suma_categorias', 'desempate_aleatorio'], ascending=[False, False, True]
        ).reset_index(drop=True)

        # Puntajes y mascaras
        puntajes: np.ndarray = self.muestra['puntaje'].to_numpy()
        masc_M: np.ndarray = (self.muestra['es_hombre'] == 0).to_numpy()
        masc_R: np.ndarray = (self.muestra['es_capital'] == 0).to_numpy()
        masc_Q: np.ndarray = (self.muestra['es_quintil_superior'] == 0).to_numpy()

        # Aplicamos restricciones
        self.m.addCons(
            sc.quicksum(self.vars[i] for i in range(N)) == K,
            name='Cupo Selección'
        )
        self.m.addCons(
            sc.quicksum(self.vars[i] for i in range(N) if masc_M[i]) >= (M/100)*K,
            name='Cupo Femenino'
        )
        self.m.addCons(
            sc.quicksum(self.vars[i] for i in range(N) if masc_R[i]) >= (R/100)*K,
            name='Cupo Regional'
        )
        self.m.addCons(
            sc.quicksum(self.vars[i] for i in range(N) if masc_Q[i]) >= (Q/100)*K,
            name='Cupo Económico'
        )

        # Función objetivo según el modelo
        if tipo == 1:
            # Maximización del puntaje
            self.m.setObjective(
                sc.quicksum(self.vars[i]*puntajes[i] for i in range(N)),
                sense='maximize'
            )
        elif tipo == 2:
            # Minimización del ranking
            self.m.setObjective(
                sc.quicksum(self.vars[i]*(i+1) for i in range(N)),
                sense='minimize'
            )
        elif tipo == 3:
            # Definición de y (variable de epígrafe: y >= ranking del último elegido)
            self.y = self.m.addVar(name='y', vtype='C', lb=0)

            # Corte epígrafe: i*x_i <= y  para todo i (y queda = puesto del último)
            for i in range(N):
                self.m.addCons(
                    self.vars[i] * (i+1) <= self.y,
                    name=f'epigrafe_{i+1}'
                )

            # Mejor ranking para ultimo seleccionado + desempate lexicografiado
            self.m.setObjective(
                self.y + (0.0002) * sc.quicksum(self.vars[i] * (i+1) for i in range(N)),
                sense='minimize'
            )
