from modelo.utilidades.muestras import generar_muestra_notas, agregar_caracteristicas
from modelo.modelos import modelo
from modelo.algoritmos import algoritmo_dwy

muestra = agregar_caracteristicas(generar_muestra_notas(semilla=42), semilla=42)

# Cuántos hay de cada grupo en el pool (para entender si el modelo puede ser factible)
print(
    "Mujeres:",
    (muestra.es_hombre == 0).sum(),
    "| Interior:",
    (muestra.es_capital == 0).sum(),
    "| No clase alta:",
    (muestra.es_quintil_superior == 0).sum(),
)

for tipo in (1, 2, 3):
    m = modelo(tipo=tipo, muestra=muestra)
    m.m.hideOutput()  # que SCIP no imprima su log
    m.m.optimize()
    estado = m.m.getStatus()
    if estado != "optimal":
        print(
            f"Modelo {tipo}: {estado} (no hay forma de cumplir los cupos con esta muestra)"
        )
        continue
    elegidos = [i + 1 for i, x in enumerate(m.vars) if m.m.getVal(x) > 0.5]
    print(f"Modelo {tipo}: {estado}, valor = {m.m.getObjVal():.4f}")
    print("  rankings elegidos:", elegidos)

admitidos, espera, alternativas = algoritmo_dwy(muestra)
print("\nAlgoritmo DWY")
print(
    "Admitidos:",
    len(admitidos),
    "| Lista de espera:",
    len(espera),
    "| Alternativas empatadas:",
    len(alternativas),
)
print(
    "Mujeres:",
    (admitidos.es_hombre == 0).sum(),
    "| Interior:",
    (admitidos.es_capital == 0).sum(),
    "| No clase alta:",
    (admitidos.es_quintil_superior == 0).sum(),
)
print("Participantes admitidos:", sorted(admitidos.participante.tolist()))

# Baseline trivial: primeros 50 del ranking (mismo orden que los modelos), sin DWY
ranking_trivial = modelo(tipo=1, muestra=muestra).muestra
admitidos_trivial = ranking_trivial.head(50)
print("\nTrivial (primeros 50 del ranking, sin algoritmo)")
print(
    "Mujeres:",
    (admitidos_trivial.es_hombre == 0).sum(),
    "| Interior:",
    (admitidos_trivial.es_capital == 0).sum(),
    "| No clase alta:",
    (admitidos_trivial.es_quintil_superior == 0).sum(),
)
print("Mínimos exigidos: 15 mujeres / 30 interior / 40 no clase alta")
print(
    f"Suma de puntajes: {admitidos_trivial.puntaje.sum():.2f} "
    f"| Media: {admitidos_trivial.puntaje.mean():.2f}"
)
print(
    "Difieren de DWY:",
    len(set(admitidos_trivial.participante) ^ set(admitidos.participante)),
)
print("Participantes admitidos:", sorted(admitidos_trivial.participante.tolist()))
