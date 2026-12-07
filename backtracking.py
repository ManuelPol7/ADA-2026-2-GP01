"""backtracking.py — Referencia exacta (Entrega 1) sobre el modelo de reglas.

Asigna las categorías una a una. En cada nodo, la cota superior cuenta las
instancias que todavía pueden resolverse: i es posible si toda regla de R_i ya está
satisfecha por lo asignado o la puede satisfacer alguna opción de una categoría sin
asignar. Si la cota no supera al mejor conocido, se poda.

Peor caso: Θ(n · ∏ k_j) (Informe, Entrega 1, §4.1). La temperatura, si el modelo la
tiene, es la última categoría: solo quita reglas, así que antes de asignarla la
cota supone que no quita ninguna.
"""

import numpy as np


def backtracking(modelo, con_temperatura=False, regla1=True):
    """Devuelve dict con la configuración óptima, sus aciertos y los nodos visitados.

    Desempate: entre óptimos empatados queda el primero en orden lexicográfico
    (solo se reemplaza al mejor con una mejora estricta).
    Con `regla1`, sobre la mejor del árbol se prueba cambiar el índice de una ranura
    (temperatura incluida) y se acepta el cambio que suba la precisión, hasta que ninguno suba.
    """
    m = modelo.m
    dims = modelo.dimensiones(con_temperatura)
    R = modelo._R
    # suf[j] = todo lo que pueden aportar las categorías j..m-1
    suf = [0] * (m + 1)
    for j in range(m - 1, -1, -1):
        u = 0
        for x in modelo.cubre[j]:
            u |= x
        suf[j] = suf[j + 1] | u

    mejor = {"aciertos": -1, "config": None}
    cuenta = {"nodos": 0, "hojas": 0, "podas": 0}
    actual = [0] * len(dims)

    def cota(s, j):
        alcanzable = np.uint64(s | suf[min(j, m)])
        return int(((R & ~alcanzable) == 0).sum())

    def visitar(j, s):
        cuenta["nodos"] += 1
        if j == len(dims):
            cuenta["hojas"] += 1
            v = modelo.aciertos(tuple(actual))
            if v > mejor["aciertos"]:
                mejor["aciertos"], mejor["config"] = v, tuple(actual)
            return
        if cota(s, j) <= mejor["aciertos"]:
            cuenta["podas"] += 1
            return
        for d in range(dims[j]):
            actual[j] = d
            visitar(j + 1, s | modelo.cubre[j][d] if j < m else s)

    visitar(0, 0)
    config_arbol, aciertos_arbol = mejor["config"], mejor["aciertos"]

    # Regla 1: cambiar el índice de una sola ranura (temperatura incluida) sobre la mejor
    # del árbol; se acepta el cambio que más suba la precisión y se repite.
    probados, mejoras = 0, []
    while regla1:
        base = list(mejor["config"])
        mejor_cambio, mejor_valor = None, mejor["aciertos"]
        for j in range(len(dims)):
            for d in range(dims[j]):
                if d == base[j]:
                    continue
                prueba = base[:]
                prueba[j] = d
                v = modelo.aciertos(tuple(prueba))
                probados += 1
                if v > mejor_valor:              # solo mejora estricta; empate → el primero
                    mejor_cambio, mejor_valor = (j, d), v
        if mejor_cambio is None:
            break
        j, d = mejor_cambio
        base[j] = d
        mejoras.append({"ranura": j, "de": mejor["config"][j], "a": d, "config": tuple(base),
                        "aciertos_antes": mejor["aciertos"], "aciertos": mejor_valor})
        mejor["aciertos"], mejor["config"] = mejor_valor, tuple(base)

    return {**mejor, **cuenta, "espacio": int(np.prod(dims)),
            "config_arbol": config_arbol, "aciertos_arbol": aciertos_arbol,
            "regla1": {"probados": probados, "mejoras": mejoras}}
