from modelo.utilidades.muestras import generar_muestra_notas, agregar_caracteristicas
from modelo.modelos import modelo
from modelo.algoritmos import algoritmo_dwy

muestra = agregar_caracteristicas(generar_muestra_notas(semilla=42), semilla=42)

# Cuántos hay de cada grupo en el pool (para entender si el modelo puede ser factible)
print("Mujeres:", (muestra.es_hombre == 0).sum(),
      "| Interior:", (muestra.es_capital == 0).sum(),
      "| No clase alta:", (muestra.es_quintil_superior == 0).sum())

for tipo in (1, 2, 3):
    m = modelo(tipo=tipo, muestra=muestra)
    m.m.hideOutput()          # que SCIP no imprima su log
    m.m.optimize()
    estado = m.m.getStatus()
    if estado != "optimal":
        print(f"Modelo {tipo}: {estado} (no hay forma de cumplir los cupos con esta muestra)")
        continue
    elegidos = [i + 1 for i, x in enumerate(m.vars) if m.m.getVal(x) > 0.5]
    print(f"Modelo {tipo}: {estado}, valor = {m.m.getObjVal():.4f}")
    print("  rankings elegidos:", elegidos)

admitidos, espera, alternativas = algoritmo_dwy(muestra)
print("\nAlgoritmo DWY")
print("Admitidos:", len(admitidos), "| Lista de espera:", len(espera), "| Alternativas empatadas:", len(alternativas))
print("Mujeres:", (admitidos.es_hombre == 0).sum(),
      "| Interior:", (admitidos.es_capital == 0).sum(),
      "| No clase alta:", (admitidos.es_quintil_superior == 0).sum())
print("Participantes admitidos:", sorted(admitidos.participante.tolist()))
