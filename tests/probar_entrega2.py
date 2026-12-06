"""Pruebas de los módulos de la Segunda Entrega (sin GPU, sin el modelo de lenguaje).

    python tests/probar_entrega2.py

Comprueban los casos de control (Tablas 2.1 y 2.2), el backtracking contra la
enumeración exhaustiva, el contraejemplo, la cota del Teorema 2.3.1, que las
versiones por lotes de la Pieza 3 coinciden con las directas, y que el modelo de
reglas lee el catálogo real de oraculo.py.
"""

import pathlib
import random
import sys

RAIZ = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import numpy as np  # noqa: E402

from backtracking import backtracking  # noqa: E402
from busqueda_local import busqueda_local, recocido, voraz_particion  # noqa: E402
from eliminacion import (cota_sin_tope, eliminacion_sucesiva, factible, plan_consumo,  # noqa: E402
                         rondas)
from modelo_reglas import (K, LIMPIA, RANURAS, TEMPERATURAS, contraejemplo,  # noqa: E402
                           modelo_aleatorio, modelo_repositorio)
from reparto import (reparto_uniforme, reparto_uniforme_lote, ucb1, ucb1_lote)  # noqa: E402

PRUEBAS = []


def prueba(f):
    PRUEBAS.append(f)
    return f


@prueba
def catalogo_del_repositorio():
    assert RANURAS == ["rol", "estrategia", "formato", "estilo", "cierre"]
    assert all(K[r] == 8 for r in RANURAS)
    assert TEMPERATURAS == [0.0, 0.3, 0.7]
    M = modelo_repositorio()
    assert M.n == 100 and M.tamano_espacio(False) == 32768 and M.tamano_espacio(True) == 98304


@prueba
def tablas_de_control():
    assert [f["consultas"] for f in plan_consumo(32768)] == [32768] * 7 + [
        25600, 12800, 6400, 3200, 1600, 800, 400, 200]
    assert sum(f["consultas"] for f in plan_consumo(32768)) == 280_376
    assert sum(f["consultas"] for f in plan_consumo(98304)) == 841_428
    assert rondas(32768) == 15 and rondas(98304) == 16
    assert not factible(32768, 1, 100) and not factible(98304, 1, 100)
    assert cota_sin_tope(32768) == 491_520 and cota_sin_tope(98304) == 1_572_864
    M = modelo_repositorio()
    for con_t, total in [(False, 280_376), (True, 841_428)]:
        r = eliminacion_sucesiva(M, M.espacio(con_t))
        assert r["consultas"] == total
        assert r["traza"][-1]["C_r"] in (2, 3)


@prueba
def backtracking_es_exacto():
    for s in range(5):
        A = modelo_aleatorio(3, 4, 30, 16, (2, 5), una_regla=False, semilla=s)
        mejor = max(A.aciertos(tuple(c)) for c in A.espacio())
        assert backtracking(A)["aciertos"] == mejor
    M = modelo_repositorio()
    acc = M.resueltas(M.espacio(False)).sum(axis=1)
    bt = backtracking(M)
    assert bt["aciertos"] == acc.max()
    assert bt["config"] == tuple(LIMPIA[r] for r in RANURAS)


@prueba
def teorema_231_mitad_del_optimo():
    for s in range(10):
        A = modelo_aleatorio(4, 4, 40, 20, (2, 5), semilla=s)
        opt = backtracking(A)["aciertos"]
        assert voraz_particion(A)["aciertos"] >= opt / 2
        ini = tuple(random.Random(s).randrange(4) for _ in range(4))
        assert busqueda_local(A, ini)["aciertos"] >= opt / 2


@prueba
def contraejemplo_local_y_recocido():
    for q in [2, 5, 20]:
        C = contraejemplo(q)
        assert backtracking(C)["aciertos"] == q
        ls = busqueda_local(C, (0, 0))
        assert ls["aciertos"] == 1 and ls["config"] == (0, 0)
        assert recocido(C, (0, 0), 100, semilla=2026)["aciertos"] == q


@prueba
def recocido_muta_una_coordenada():
    M = modelo_repositorio()
    r = recocido(M, (6, 0, 6, 1, 3), 50, semilla=1, guardar_traza=True)
    previa = (6, 0, 6, 1, 3)
    for paso in r["traza"]:
        assert sum(a != b for a, b in zip(previa, paso["candidata"])) == 1
        if paso["acepta"]:
            previa = paso["candidata"]


@prueba
def lotes_igual_a_directos():
    M = modelo_repositorio()
    sub = np.array([(5, 2, 0, e, c) for e in range(8) for c in range(8)])
    p = M.acc_lote(sub)
    for s in range(5):
        for B in [64, 300, 1000]:
            a = ucb1(list(p), B, np.random.default_rng(s))
            b, b_mas = ucb1_lote(p, B, [np.random.default_rng(s)])
            assert a["elegida"] == b[0] and a["mas_consultada"] == b_mas[0]
            assert sum(a["asignacion"]) == B
            u = reparto_uniforme(list(p), B, np.random.default_rng(s))
            assert u["elegida"] == reparto_uniforme_lote(p, B, [np.random.default_rng(s)])[0]
            assert u["consultas"] == len(p) * (B // len(p)) <= B


if __name__ == "__main__":
    fallas = 0
    for f in PRUEBAS:
        try:
            f()
            print(f"ok     {f.__name__}")
        except AssertionError as e:
            fallas += 1
            print(f"FALLA  {f.__name__}: {e!r}")
    print(f"\n{len(PRUEBAS) - fallas}/{len(PRUEBAS)} pruebas pasaron")
    sys.exit(1 if fallas else 0)
