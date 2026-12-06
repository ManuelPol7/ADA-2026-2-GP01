"""reparto.py — Pieza 3: reparto uniforme del presupuesto (§2.4) y la variante UCB1.

Oráculo ruidoso (Definición 2.4.1): consultar c devuelve 1 con probabilidad p_c. En
el modelo de reglas, p_c = Acc(c): la consulta toma una instancia de búsqueda al azar
y responde si c la resuelve.

Reparto uniforme (Algoritmo 2.4.1): m = ⌊B/|C|⌋ consultas a cada configuración,
ĉ = argmax p̂_c. Cómputo O(B + |C|).

UCB1 (Definición 2.4.2, Auer, Cesa-Bianchi y Fischer, 2002): una consulta inicial a
cada configuración; después, en cada paso, la de mayor índice p̂_c + √(2 ln t / n_c),
recalculando los |C| índices: O(B·|C|). Al agotar B se recomienda ĉ = argmax p̂_c
(misma regla de salida que el uniforme; también se informa la más consultada).

Desempate en todos los argmax: el menor índice. Las versiones `*_lote` corren R
repeticiones a la vez (una fila por repetición) con exactamente la misma regla y el
mismo orden de sorteos que la versión directa cuando R = 1 (lo comprueban los tests).
"""

import math

import numpy as np


# ── versiones directas (las que se cronometran) ─────────────────────
def reparto_uniforme(p, B, rng):
    C = len(p)
    m = B // C
    exitos = [0] * C
    for c in range(C):                      # |C|·m ≤ B consultas
        for _ in range(m):
            exitos[c] += rng.random() < p[c]
    estim = [e / m for e in exitos] if m else [0.0] * C
    elegida = max(range(C), key=lambda c: (estim[c], -c))
    return {"elegida": elegida, "consultas": C * m, "m": m, "estimaciones": estim}


def ucb1(p, B, rng):
    C = len(p)
    if B < C:
        raise ValueError("UCB1 necesita B ≥ |C| para la consulta inicial")
    n = [0] * C
    exitos = [0] * C
    for c in range(C):
        exitos[c] += rng.random() < p[c]
        n[c] = 1
    for t in range(C, B):                   # t consultas hechas antes de este paso
        log_t = math.log(t)
        mejor, mejor_ind = 0, -1.0
        for c in range(C):                  # recalcular los |C| índices: O(|C|)
            ind = exitos[c] / n[c] + math.sqrt(2 * log_t / n[c])
            if ind > mejor_ind:
                mejor, mejor_ind = c, ind
        exitos[mejor] += rng.random() < p[mejor]
        n[mejor] += 1
    estim = [exitos[c] / n[c] for c in range(C)]
    elegida = max(range(C), key=lambda c: (estim[c], -c))
    mas_consultada = max(range(C), key=lambda c: (n[c], -c))
    return {"elegida": elegida, "mas_consultada": mas_consultada, "consultas": B,
            "asignacion": n, "estimaciones": estim}


# ── versiones por lotes (para ≥ 100 repeticiones) ───────────────────
def _argmax_primero(x):
    return np.argmax(x, axis=1)


def reparto_uniforme_lote(p, B, rngs):
    p = np.asarray(p)
    C, m = len(p), B // len(p)
    sorteos = np.stack([g.random(C * m).reshape(C, m) for g in rngs])
    estim = (sorteos < p[None, :, None]).mean(axis=2)
    return _argmax_primero(estim)


def ucb1_lote(p, B, rngs):
    p = np.asarray(p)
    C, R = len(p), len(rngs)
    exitos = np.stack([g.random(C) for g in rngs]) < p[None, :]
    exitos = exitos.astype(float)
    n = np.ones((R, C))
    filas = np.arange(R)
    for t in range(C, B):
        indice = exitos / n + np.sqrt(2 * math.log(t) / n)
        c = _argmax_primero(indice)
        u = np.array([g.random() for g in rngs])
        exitos[filas, c] += u < p[c]
        n[filas, c] += 1
    estim = exitos / n
    return _argmax_primero(estim), _argmax_primero(n)


def sequential_halving_lote(p, B, rngs):
    """Sequential Halving de Karnin et al. (2013), solo como referencia en la gráfica."""
    p = np.asarray(p)
    C, R = len(p), len(rngs)
    L = math.ceil(math.log2(C))
    vivas = np.tile(np.arange(C), (R, 1))
    for _ in range(L):
        k = vivas.shape[1]
        if k == 1:
            break
        t = max(1, B // (k * L))
        sorteos = np.stack([g.random(k * t).reshape(k, t) for g in rngs])
        estim = (sorteos < p[vivas][:, :, None]).mean(axis=2)
        orden = np.lexsort((vivas, -estim), axis=1)  # empate → menor índice
        vivas = np.take_along_axis(vivas, orden[:, : math.ceil(k / 2)], axis=1)
    return vivas[:, 0]


def cota_uniforme(p, B):
    """Proposición 2.4.1: Pr[ĉ ∉ óptimos] ≤ Σ_{Δc>0} exp(−m Δc²), m = ⌊B/|C|⌋."""
    p = np.asarray(p, dtype=float)
    m = B // len(p)
    delta = p.max() - p
    return float(np.exp(-m * delta[delta > 0] ** 2).sum())
