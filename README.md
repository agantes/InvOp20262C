# InvOp20262C: Tp Aplicación

Trabajo Práctico de Aplicación de **Investigación Operativa** (2° cuatrimestre 2026).
Modelo de programación lineal/mixta resuelto con SCIP, más los documentos LaTeX del
informe escrito y la presentación.

Documento interno para uso y referencia rápida del proyecto.

## Estructura del proyecto

```
InvOp20262C/
├── env.yaml                  # Entorno conda (PySCIPOpt + pandas/numpy/matplotlib/seaborn)
├── README.md                 # Este archivo
├── .gitignore
├── data/                     # Datos de entrada (CSV de instancias, etc.)
├── imagenes/                 # Figuras generadas (PNG)
├── LaTeX/                    # Documentos LaTeX del informe y la presentación
│   ├── escrito/              # Informe del Tp (proyecto con TexMaker)
│   └── presentacion/         # Presentación/defensa (proyecto con TexMaker)
└── modelo/                   # Modelo de programación lineal y sus activos
    ├── modelos.py            # Clase `modelo`: los 3 modelos (tipos 1, 2, 3)
    └── utilidades/           # Helpers (generación de muestras, etc.)
        └── muestras.py       # Generador de muestras + visualizaciones
```

## Uso de las carpetas `data/` e `imagenes/`

Ambas carpetas **se mantienen en el repo** (vía un archivo `.gitkeep`) pero su
**contenido está ignorado** por git. En `.gitignore`:

```
data/*          # ignora todo lo que haya adentro de data/
!data/.gitkeep  # ...excepto el .gitkeep, que sí se versiona
imagenes/*
!imagenes/.gitkeep
```

Esto permite que la estructura de carpetas suba a GitHub sin arrastrar los archivos
generados (CSVs de datos, figuras PNG, etc.).

- **`data/`**: colocar aquí los datos/instancias de entrada del modelo.
- **`imagenes/`**: aquí se guardan los PNG que produce `utilidades/muestras.py`
  (los histogramas de notas por subpoblación).

## Entorno (conda)

El entorno se define en [`env.yaml`](env.yaml) con versiones fijadas
(verificadas en conda-forge):

| Paquete      | Versión  | Uso                                      |
|--------------|----------|------------------------------------------|
| `pyscipopt`  | 6.2.1    | Solver SCIP (programación lineal/mixta)   |
| `pandas`     | 3.1.2    | Datos de entrada y resultados            |
| `numpy`      | 2.5.5    | Álgebra numérica                         |
| `matplotlib` | 3.11.2   | Gráficos base                            |
| `seaborn`    | 0.13.2   | Visualización de alto nivel              |

### Crear y activar (paso manual, desde bash)

```bash
conda env create -f env.yaml
conda activate invop20262c
```

### Actualizar el entorno

```bash
conda env update -f env.yaml
```

## Cómo correr el modelo

Desde la raíz del repo (`InvOp20262C/`), con el entorno activo:

```python
# 1) Generar una muestra (notas + características binarias)
from modelo.utilidades.muestras import generar_muestra_notas, agregar_caracteristicas
muestra = agregar_caracteristicas(generar_muestra_notas(semilla=42), semilla=42)

# 2) Resolver cada modelo (tipo 1 = max puntaje, 2 = min suma rankings, 3 = min ranking último)
from modelo.modelos import modelo
m = modelo(tipo=1, muestra=muestra)
m.m.optimize()                 # corre SCIP
print(m.m.getStatus())        # estado de la solución
print(m.m.getObjVal())        # valor del objetivo
```

Notas:
- La muestra se ordena internamente por puntaje (descendente) y se aplica el
  desempate por cantidad de criterios de equidad y luego aleatorio con semilla.
- `modelos.py` construye el modelo en el `__init__`; para resolver hay que llamar
  a `m.m.optimize()` (el objeto `m.m` es el `Model` de PySCIPOpt).
