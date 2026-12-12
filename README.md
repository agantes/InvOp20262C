# InvOp20262C: Tp Aplicación

Trabajo Práctico de Aplicación de **Investigación Operativa** (2° cuatrimestre 2026).
Modelo de programación lineal/mixta resuelto con SCIP, más los documentos LaTeX del
informe escrito y la presentación.

Documento interno para uso y referencia rápida del proyecto.

## Estructura del proyecto

```
InvOp20262C/
├── env.yaml                  # Entorno conda (PySCIPOpt + datos/viz + Jupyter)
├── README.md                 # Este archivo
├── .gitignore
├── pyrightconfig.json        # Diagnóstico de tipos (excluye .ipynb)
├── analisis_corridas.ipynb   # Análisis y evidencias de las corridas del algoritmo
├── data/                     # Datos de entrada (CSV de instancias, etc.)
├── imagenes/                 # Figuras generadas (PNG)
├── LaTeX/                    # Documentos LaTeX del informe y la presentación
│   ├── escrito/              # Informe del Tp (proyecto con TexMaker)
│   └── presentacion/         # Presentación/defensa (proyecto con TexMaker)
└── modelo/                   # Modelo de programación lineal y sus activos
    ├── modelos.py            # Clase `modelo`: los 3 modelos del paper (tipos 1-3)
    ├── algoritmos.py         # 9 corridas + DWY (Pasos 1 a 4) + propuesta propia (bonos)
    ├── evaluacion.py         # Evaluación: DWY y propio vs trivial + comparación
    └── utilidades/           # Helpers (generación de muestras, etc.)
        └── muestras.py       # Las 4 muestras fijas del TP (semilla 42)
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
| `ipykernel`  | 7.4.0    | Kernel de Jupyter con este env           |
| `nbformat`   | 5.11.1   | Lectura/escritura de notebooks           |
| `nbclient`   | 0.11.0   | Ejecución headless del notebook          |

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

## Cómo evaluar el algoritmo sobre las muestras

```python
# Desde la raíz, con el entorno activo: DWY + benchmark trivial + 9 corridas por muestra
from modelo.evaluacion import evaluar_algoritmo, tabla_resumen, tabla_comparacion

resultados = evaluar_algoritmo()     # una entrada por muestra del TP
print(tabla_resumen(resultados))     # mérito y equidad: trivial vs algoritmo
print(tabla_comparacion(resultados))  # diferencias y diagnósticos del Paso 1
```

- `evaluar_algoritmo(algoritmo=...)` acepta cualquier algoritmo con el contrato
  del DWY
  (`(muestra) -> (admitidos, alternativas)`): la propuesta alternativa
  (`algoritmo_propio`, DWY con el puntaje del paso 2 bonificado por déficit) se
  evalúa con la misma harness.
- Comparación de propuestas: dos llamadas a `evaluar_algoritmo` (DWY y propio) y
  `tabla_comparacion_propuestas(dwy, propio)` para el solape, mérito y equidad
  de las dos listas.
- El resultado por muestra separa las dos selecciones: las 9 corridas del paso 1
  (`tabla_corridas`, `paso1`) y el bloque `paso3` con las
  corridas del modelo 2 sobre el pool (réplica del paso 3 del paper; el paso 4
  no se reporta, nunca se disparó), donde `final_es_run1` verifica que la
  lista final sale de la primera de ellas.
- Chequeo rápido en consola de una muestra suelta:
  `from modelo.evaluacion import probar_muestra; probar_muestra(muestra)`
  imprime la composición del pool, los 3 modelos con sus rankings elegidos, el
  DWY completo y el trivial con la comparación.
- El Paso 5 del paper (lista de espera de 20) no forma parte del pipeline: por
  decisión del equipo, ambos algoritmos devuelven sólo admitidos y alternativas.
- Variantes del propio: `algoritmo_propio(muestra, boost=..., tope=...)`
  (`tope`, default 2.0, fija la escala del techo del bono; `boost` ∈ [0, 1]
  modera: 0 = paper exacto, 1 = techo). Con la harness completa:
  `evaluar_algoritmo(algoritmo=partial(algoritmo_propio, boost=0.5))`.
- `analisis_corridas.ipynb` registra las evidencias de las corridas (tablas,
  chequeos de invariantes y figuras); para correrlo fuera del IDE:
  `conda activate invop20262c && jupyter lab` (el kernel python3 del env ya está
  registrado).
