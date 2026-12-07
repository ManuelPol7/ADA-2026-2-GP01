"""busqueda_local.py — Pieza 2: búsqueda local por coordenadas (§2.3) y recocido simulado.

Búsqueda local (Algoritmo 2.3.1): para cada categoría se fijan las demás y se prueban
sus K opciones; se conserva la mejor. Una pasada recorre las m categorías y evalúa
m·K configuraciones. Termina tras una pasada sin mejora o tras I pasadas.
Desempate: si la opción vigente empata con la mejor, no se mueve; si no, gana la de
menor índice entre las mejores.

Recocido simulado (Definición 2.3.1): la mutación cambia UNA coordenada a otro valor,
sorteado. Acepta toda mejora y un empeoramiento Δ < 0 con probabilidad exp(Δ/τ),
τ_k = τ0·(τf/τ0)^(k/E) (enfriamiento geométrico en las E evaluaciones). Paro: E
evaluaciones. Devuelve la mejor configuración vista. El objetivo es el número de
instancias resueltas, así que τ se expresa en instancias.

Voraz por partición (Teorema 2.3.1): desde ninguna opción elegida, recorre las
categorías y en cada una toma la opción con mayor ganancia marginal.
"""

import math
import random
import time


def busqueda_local(modelo, inicial, max_pasadas=None, instancias=None, regla1=True):
    """Descenso por coordenadas. Con `regla1`, al final de cada pasada se prueba además un
    índice nuevo en cualquier ranura y se acepta el cambio que más suba la precisión."""
    actual = list(inicial[: modelo.m])
    valor = modelo.aciertos(tuple(actual), instancias)
    evaluaciones, pasadas, traza, cambios_regla1 = 1, 0, [], []
    while max_pasadas is None or pasadas < max_pasadas:
        mejoro = False
        for j in range(modelo.m):
            valores = []
            for d in range(len(modelo.cubre[j])):
                prueba = actual[:]
                prueba[j] = d
                valores.append(modelo.aciertos(tuple(prueba), instancias))
                evaluaciones += 1
            mejor = max(valores)
            if mejor > valor:
                actual[j] = valores.index(mejor)
                valor, mejoro = mejor, True
            traza.append({"pasada": pasadas, "categoria": j, "valores": valores,
                          "elegida": actual[j], "valor": valor})

        # Regla 1: terminada la pasada, se prueba un índice nuevo en cualquier ranura.
        if regla1:
            valor_pasada, mejor_cambio, mejor_valor, probados = valor, None, valor, 0
            for j in range(modelo.m):
                for d in range(len(modelo.cubre[j])):
                    if d == actual[j]:
                        continue
                    prueba = actual[:]
                    prueba[j] = d
                    v = modelo.aciertos(tuple(prueba), instancias)
                    evaluaciones += 1
                    probados += 1
                    if v > mejor_valor:          # solo mejora estricta; empate → el primero
                        mejor_cambio, mejor_valor = (j, d), v
            registro = {"pasada": pasadas, "probados": probados, "valor_pasada": valor_pasada,
                        "aceptado": mejor_cambio is not None}
            if mejor_cambio is not None:
                j, d = mejor_cambio
                registro.update({"ranura": j, "de": actual[j], "a": d, "valor": mejor_valor})
                actual[j], valor, mejoro = d, mejor_valor, True
            registro["config"] = tuple(actual)
            cambios_regla1.append(registro)

        pasadas += 1
        if not mejoro:
            break
    return {"config": tuple(actual), "aciertos": valor, "evaluaciones": evaluaciones,
            "pasadas": pasadas, "convergio": not mejoro, "traza": traza,
            "regla1": cambios_regla1}


def recocido(modelo, inicial, evaluaciones=400, tau0=2.0, tauf=0.05, semilla=0,
             instancias=None, guardar_traza=False):
    rng = random.Random(semilla)
    actual = tuple(inicial[: modelo.m])
    valor = modelo.aciertos(actual, instancias)
    mejor, mejor_valor = actual, valor
    aceptadas, primera_mejor, traza = 0, 0, []
    for k in range(evaluaciones):
        tau = tau0 * (tauf / tau0) ** (k / evaluaciones)
        j = rng.randrange(modelo.m)
        d = rng.choice([x for x in range(len(modelo.cubre[j])) if x != actual[j]])
        candidata = actual[:j] + (d,) + actual[j + 1:]
        v = modelo.aciertos(candidata, instancias)
        delta = v - valor
        acepta = delta >= 0 or rng.random() < math.exp(delta / tau)
        if guardar_traza:
            traza.append({"paso": k + 1, "tau": round(tau, 4), "candidata": candidata,
                          "valor": v, "delta": delta, "acepta": acepta})
        if acepta:
            actual, valor = candidata, v
            aceptadas += 1
            if valor > mejor_valor:
                mejor, mejor_valor, primera_mejor = actual, valor, k + 1
    return {"config": mejor, "aciertos": mejor_valor, "final": actual,
            "evaluaciones": evaluaciones + 1, "aceptadas": aceptadas,
            "paso_mejor": primera_mejor, "traza": traza}


def voraz_particion(modelo, instancias=None):
    """Una pasada voraz desde ninguna opción elegida (matroide de partición)."""
    elegida = [None] * modelo.m
    evaluaciones = 0
    for j in range(modelo.m):
        valores = []
        for d in range(len(modelo.cubre[j])):
            elegida[j] = d
            valores.append(modelo.aciertos(tuple(elegida), instancias))
            evaluaciones += 1
        elegida[j] = valores.index(max(valores))
    return {"config": tuple(elegida), "aciertos": modelo.aciertos(tuple(elegida), instancias),
            "evaluaciones": evaluaciones}


def cronometrar(funcion, repeticiones=20, lote=1):
    """Segundos por llamada: mínimo de `repeticiones` mediciones de `lote` llamadas seguidas.

    Es la convención de `timeit`: el mínimo es la medición menos contaminada por otros
    procesos, y el lote lleva las llamadas muy cortas por encima de la resolución del reloj.
    """
    tiempos = []
    for _ in range(repeticiones):
        inicio = time.perf_counter()
        for _ in range(lote):
            funcion()
        tiempos.append((time.perf_counter() - inicio) / lote)
    return min(tiempos)
