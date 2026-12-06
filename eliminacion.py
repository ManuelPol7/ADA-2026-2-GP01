"""eliminacion.py — Pieza 1: eliminación sucesiva (§2.2) con la variante de temperatura.

Algoritmo 2.2.1. Ronda r = 0, 1, ...: cada sobreviviente se evalúa con
n_r = min(n0·2^r, n) instancias distintas (las n_r primeras del orden fijo de la
solución base) y se conserva la mejor mitad, |C_{r+1}| = ⌊|C_r|/2⌋, hasta que queda
una. Una consulta es (configuración, instancia): la ronda r cuesta |C_r|·n_r.

Desempate (declarado): más aciertos sobre las n_r instancias; si empatan, la de
menor índice en el orden lexicográfico del espacio (orden de `oraculo.espacio`).
El consumo de las Tablas 2.1 y 2.2 no depende del desempate.
"""

import math
import time

import numpy as np

from reparto import cota_uniforme  # Proposición 2.4.1, reexportada para la Pieza 1


def plan_consumo(tam, n0=1, n=100):
    """Filas (r, |C_r|, n_r nominal, n_r usado, consultas) mientras |C_r| > 1."""
    filas, c, r = [], tam, 0
    while c > 1:
        nominal = n0 * 2 ** r
        usado = min(nominal, n)
        filas.append({"ronda": r, "C_r": c, "n_nominal": nominal, "n_usado": usado,
                      "consultas": c * usado})
        c //= 2
        r += 1
    return filas


def rondas(tam):
    """R = número de rondas evaluadas = ⌊log2 |C|⌋."""
    return int(math.floor(math.log2(tam))) if tam > 1 else 0


def factible(tam, n0, n):
    """Condición de factibilidad n0·2^(R−1) ≤ n (sin ella hace falta el tope)."""
    return n0 * 2 ** (rondas(tam) - 1) <= n


def cota_sin_tope(tam, n0=1):
    return tam * n0 * rondas(tam)


def eliminacion_sucesiva(modelo, configs, n0=1, n=None):
    """Corre la eliminación sobre `configs` (matriz de índices) y devuelve traza y ganadora."""
    n = modelo.n if n is None else n
    vivas = np.arange(len(configs))          # índices en `configs` (orden lexicográfico)
    traza, total, r = [], 0, 0
    inicio = time.perf_counter()
    while len(vivas) > 1:
        nominal = n0 * 2 ** r
        nr = min(nominal, n)
        aciertos = modelo.resueltas(configs[vivas], nr).sum(axis=1)
        consultas = len(vivas) * nr
        total += consultas
        orden = np.lexsort((vivas, -aciertos))   # más aciertos; empate → menor índice
        pasan = vivas[orden[: len(vivas) // 2]]
        traza.append({
            "ronda": r, "C_r": int(len(vivas)), "n_nominal": nominal, "n_usado": nr,
            "consultas": int(consultas), "acumulado": int(total),
            "mejor_aciertos": int(aciertos.max()),
            "corte_aciertos": int(aciertos[orden[len(vivas) // 2 - 1]]),
            "sobreviven": int(len(pasan)),
        })
        vivas = np.sort(pasan)
        r += 1
    segundos = time.perf_counter() - inicio
    ganadora = configs[vivas[0]]
    return {"ganadora": tuple(int(x) for x in ganadora), "consultas": int(total),
            "rondas": r, "traza": traza, "segundos": segundos}


def cota_karnin(p, B):
    """Karnin, Koren y Somekh (2013), Teorema 4.1, para Sequential Halving con presupuesto B:

        Pr[error] ≤ 3·log2|C| · exp(−B / (8 · H2 · log2|C|)),  H2 = max_i i / Δ_(i)²,

    con los brazos ordenados por p decreciente (los óptimos empatados cuentan como acierto
    y se excluyen de H2).
    """
    p = np.sort(np.asarray(p, dtype=float))[::-1]
    delta = p[0] - p
    i = np.arange(1, len(p) + 1)
    pos = delta > 0
    H2 = float((i[pos] / delta[pos] ** 2).max())
    L = math.log2(len(p))
    return float(3 * L * math.exp(-B / (8 * H2 * L))), H2
