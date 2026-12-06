"""casos_control.py — Casos de control y experimentos de la Segunda Entrega (Grupo 1).

    python casos_control.py todo              # todos, en orden
    python casos_control.py tabla21           # Pieza 1: Tabla 2.1 (280 376 consultas)
    python casos_control.py tabla22           # Pieza 1 + temperatura: Tabla 2.2 (841 428)
    python casos_control.py eliminacion_tiempos
    python casos_control.py teorema231        # Pieza 2: |R_i| = 1 contra backtracking
    python casos_control.py contraejemplo     # Pieza 2: (A1, B1) para varios q
    python casos_control.py busqueda_tiempos
    python casos_control.py bandidos          # Pieza 3: uniforme vs UCB1, ≥ 100 semillas
    python casos_control.py reparto_tiempos
    python casos_control.py modelo            # describe el modelo de reglas usado

Cada caso escribe `salidas/<caso>.json` (parámetros, semillas, traza, resultado,
tiempo y entorno) y, si corresponde, `salidas/<caso>.png`. Sale con código 1 si un
caso de control no da el número del documento. No usa GPU ni el modelo de lenguaje:
todo corre sobre el modelo de reglas de `modelo_reglas.py`.
"""

import datetime
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np

from backtracking import backtracking
from busqueda_local import busqueda_local, cronometrar, recocido, voraz_particion
from eliminacion import (cota_karnin, cota_sin_tope, eliminacion_sucesiva, factible,
                         plan_consumo, rondas)
from modelo_reglas import (LIMPIA, RANURAS, SEMILLA_BUSQUEDA, ModeloReglas, contraejemplo,
                           modelo_aleatorio, modelo_repositorio, nombre_config)
from reparto import (cota_uniforme, reparto_uniforme, reparto_uniforme_lote,
                     sequential_halving_lote, ucb1, ucb1_lote)

SALIDAS = Path(__file__).resolve().parent / "salidas"
SEMILLA = 2026

# Valores de control del documento de la segunda entrega.
TABLA_21 = [32768] * 7 + [25600, 12800, 6400, 3200, 1600, 800, 400, 200]
TABLA_22 = [98304] * 7 + [76800, 38400, 19200, 9600, 4800, 2400, 1200, 600, 300]
TOTAL_21, TOTAL_22 = 280_376, 841_428

# Punto inicial de la solución base (celda "Común a los cuatro algoritmos").
_rng = random.Random(f"{SEMILLA_BUSQUEDA}-inicial")
INICIAL = tuple(_rng.choice(range(8)) for _ in RANURAS)

# Subconjunto declarado para la Pieza 3: la configuración limpia con estilo y cierre libres.
SUBCONJUNTO = [(LIMPIA["rol"], LIMPIA["estrategia"], LIMPIA["formato"], e, c)
               for e in range(8) for c in range(8)]

AZUL, NARANJA, AQUA, TINTA, GRIS = "#257de0", "#f47230", "#00b894", "#666666", "#c9c9c9"
FALLOS = []


# ── utilidades ──────────────────────────────────────────────────────
def entorno():
    import matplotlib
    return {"python": platform.python_version(), "numpy": np.__version__,
            "matplotlib": matplotlib.__version__, "plataforma": platform.platform()}


def guardar(caso, datos, segundos):
    SALIDAS.mkdir(exist_ok=True)
    datos = {"caso": caso, "comando": f"python casos_control.py {caso}",
             "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
             "segundos": round(segundos, 4), **datos, "entorno": entorno()}
    ruta = SALIDAS / f"{caso}.json"
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=1, default=_json), encoding="utf-8")
    print(f"  → {ruta.relative_to(ruta.parent.parent)}")


def _json(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def verificar(condicion, mensaje):
    print(("  OK   " if condicion else "  FALLA ") + mensaje)
    if not condicion:
        FALLOS.append(mensaje)


def ajuste_origen(x, y):
    """y ≈ a·x por mínimos cuadrados, con R²."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    a = float(x @ y / (x @ x))
    r2 = 1 - float(((y - a * x) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return a, r2


def ajuste_afin(x, y):
    """y ≈ α + β·x (costo fijo por evaluación más la parte que crece), con R²."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    beta, alfa = np.polyfit(x, y, 1)
    r2 = 1 - float(((y - alfa - beta * x) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return float(alfa), float(beta), r2


def ajuste_relativo(columnas, y):
    """y ≈ Σ_k a_k·columnas[k], minimizando el error relativo (pesos 1/y). Devuelve (a, R²)."""
    X = np.column_stack([np.asarray(c, float) for c in columnas])
    y = np.asarray(y, float)
    a, *_ = np.linalg.lstsq(X / y[:, None], np.ones_like(y), rcond=None)
    pred = X @ a
    r2 = 1 - float(((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return [float(v) for v in a], r2


def error_relativo_max(teoria, medido):
    t, m = np.asarray(teoria, float), np.asarray(medido, float)
    return float(np.max(np.abs(m - t) / m))


def figura(paneles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ejes = plt.subplots(1, paneles, figsize=(6.2 * paneles, 4.2))
    ejes = np.atleast_1d(ejes)
    for ax in ejes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRIS)
        ax.tick_params(colors=TINTA)
        ax.grid(axis="y", color="#eeeeee")
        ax.set_axisbelow(True)
    return plt, fig, ejes


def cerrar(plt, fig, ejes, caso):
    for ax in ejes:
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(SALIDAS / f"{caso}.png", dpi=150)
    plt.close(fig)
    print(f"  → salidas/{caso}.png")


# ── Pieza 1 ─────────────────────────────────────────────────────────
def _tabla(caso, con_temperatura, esperado, total_esperado):
    inicio = time.perf_counter()
    M = modelo_repositorio()
    C = M.espacio(con_temperatura)
    tam = len(C)
    r = eliminacion_sucesiva(M, C, n0=1, n=M.n)
    exacto = backtracking(M, con_temperatura)
    plan = plan_consumo(tam, 1, M.n)

    print(f"{caso}: |C| = {tam}, R = {rondas(tam)}, factible sin tope: {factible(tam, 1, M.n)}")
    print(f"  {'r':>3} {'|C_r|':>7} {'nominal':>8} {'usado':>6} {'consultas':>10} {'acumulado':>10}")
    for f in r["traza"]:
        print(f"  {f['ronda']:3} {f['C_r']:7} {f['n_nominal']:8} {f['n_usado']:6} "
              f"{f['consultas']:10} {f['acumulado']:10}")
    verificar([f["consultas"] for f in r["traza"]] == esperado, "consultas por ronda = tabla del documento")
    verificar(r["consultas"] == total_esperado, f"total {r['consultas']} = {total_esperado}")
    verificar(sum(f["consultas"] for f in plan) == total_esperado, "fórmula con tope = total")

    # Comparación con el reparto uniforme para el mismo B (cotas de Karnin y Prop. 2.4.1).
    p = M.acc_lote(C)
    karnin, H2 = cota_karnin(p, r["consultas"])
    uniforme = cota_uniforme(p, r["consultas"])
    sub = M.acc_lote(np.array(SUBCONJUNTO))
    cotas_sub = []
    for B in [2 ** k for k in range(10, 18)]:
        cotas_sub.append({"B": B, "karnin": cota_karnin(sub, B)[0], "uniforme": cota_uniforme(sub, B)})

    datos = {
        "parametros": {"n0": 1, "n": M.n, "tam_C": tam, "con_temperatura": con_temperatura,
                       "desempate": "más aciertos; empate → menor índice lexicográfico",
                       "orden_instancias": f"shuffle de busqueda con semilla {SEMILLA_BUSQUEDA}"},
        "R": rondas(tam), "factible_sin_tope": factible(tam, 1, M.n),
        "traza": r["traza"],
        "resultado": {
            "consultas": r["consultas"], "esperado": total_esperado,
            "control_ok": r["consultas"] == total_esperado,
            "cota_sin_tope": cota_sin_tope(tam), "exhaustiva": tam * M.n,
            "ganadora": nombre_config(M, r["ganadora"]),
            "aciertos_ganadora": M.aciertos(r["ganadora"]),
            "optimo_backtracking": nombre_config(M, exacto["config"]),
            "aciertos_optimo": exacto["aciertos"],
            "nodos_backtracking": exacto["nodos"],
            "segundos_eliminacion": r["segundos"],
        },
        "comparacion_mismo_B": {
            "B": r["consultas"], "m_uniforme": r["consultas"] // tam,
            "cota_karnin": karnin, "H2": H2, "cota_uniforme": uniforme,
            "subconjunto_64": cotas_sub,
        },
    }
    print(f"  ganadora {datos['resultado']['ganadora']} con {datos['resultado']['aciertos_ganadora']}/100;"
          f" óptimo (backtracking) {exacto['aciertos']}/100")
    print(f"  mismo B = {r['consultas']}: cota Karnin {karnin:.3g}, cota uniforme {uniforme:.3g}")
    guardar(caso, datos, time.perf_counter() - inicio)


def tabla21():
    _tabla("tabla21", False, TABLA_21, TOTAL_21)


def tabla22():
    _tabla("tabla22", True, TABLA_22, TOTAL_22)


def eliminacion_tiempos():
    inicio = time.perf_counter()
    M = modelo_repositorio()
    todo = M.espacio(True)
    rng = np.random.default_rng(SEMILLA)
    filas = []
    for tam in [1024, 2048, 4096, 8192, 16384, 32768, 98304]:
        C = todo if tam == len(todo) else todo[np.sort(rng.choice(len(todo), tam, replace=False))]
        r = eliminacion_sucesiva(M, C)
        seg = cronometrar(lambda: eliminacion_sucesiva(M, C), 7)
        teoria = sum(f["consultas"] for f in plan_consumo(tam, 1, M.n))
        filas.append({"C": tam, "consultas": r["consultas"], "teoria_con_tope": teoria,
                      "cota_sin_tope": cota_sin_tope(tam), "segundos": seg})
        verificar(r["consultas"] == teoria, f"|C|={tam}: consultas medidas = fórmula con tope ({teoria})")
    # t = α·R(|C|) + β·Q(|C|): α es el costo fijo de numpy por ronda, β el de cada consulta.
    (alfa, beta), r2 = ajuste_relativo([[rondas(f["C"]) for f in filas], [f["consultas"] for f in filas]],
                                       [f["segundos"] for f in filas])
    for f in filas:
        f["R"] = rondas(f["C"])
        f["ajuste"] = alfa * f["R"] + beta * f["consultas"]
    err = error_relativo_max([f["ajuste"] for f in filas], [f["segundos"] for f in filas])
    print(f"  tiempo ≈ {alfa:.2e}·R + {beta:.3e}·Q(|C|) s, R² = {r2:.4f}, error relativo máx. {err:.1%}")

    plt, fig, (ax1, ax2) = figura(2)
    x = [f["C"] for f in filas]
    ax1.plot(x, [f["cota_sin_tope"] for f in filas], ls=":", color=TINTA, lw=1.5,
             label="cota sin tope |C|·n0·log2|C|")
    ax1.plot(x, [f["teoria_con_tope"] for f in filas], ls="--", color=TINTA, lw=1.5,
             label="teoría con tope Σ|C_r|·min(2^r, 100)")
    ax1.plot(x, [f["consultas"] for f in filas], "o", color=AZUL, ms=8, label="medido")
    ax1.set(title="Eliminación sucesiva: consultas", xlabel="|C| (configuraciones, escala log)",
            ylabel="consultas (escala log)", xscale="log", yscale="log")
    ax2.plot(x, [f["ajuste"] for f in filas], ls="--", color=TINTA, lw=1.5,
             label=f"teoría α·R + β·Q(|C|), R² = {r2:.3f}")
    ax2.plot(x, [f["segundos"] for f in filas], "o", color=AZUL, ms=8, label="medido (mínimo de 7)")
    ax2.set(title="Eliminación sucesiva: tiempo", xlabel="|C| (configuraciones, escala log)",
            ylabel="segundos (escala log)", xscale="log", yscale="log")
    for ax in (ax1, ax2):
        ax.set_xticks(x, [str(v) for v in x], fontsize=8)
        ax.minorticks_off()
    cerrar(plt, fig, (ax1, ax2), "eliminacion_tiempos")
    guardar("eliminacion_tiempos", {"parametros": {"n0": 1, "n": 100, "semilla_subconjuntos": SEMILLA,
                                                    "repeticiones": 7},
                                     "filas": filas, "ajuste": {"alfa": alfa, "beta": beta, "r2": r2,
                                                               "error_relativo_max": err}},
            time.perf_counter() - inicio)


# ── Pieza 2 ─────────────────────────────────────────────────────────
def _una_regla(M):
    """El modelo del repositorio con cada instancia reducida a su primera regla."""
    instancias = [r & -r for r in M.instancias]
    return ModeloReglas(M.cubre, instancias, reglas=M.reglas, categorias=M.categorias)


def teorema231():
    inicio = time.perf_counter()
    casos = []
    tamanos = [(3, 4), (4, 4), (5, 4), (4, 6), (5, 6), (5, 8), (6, 8)]
    for m, k in tamanos:
        for s in range(20):
            casos.append((f"sintetico m={m} K={k}", m, k, s,
                          modelo_aleatorio(m, k, 40, 24, (2, 5), semilla=s)))
    casos.append(("repositorio |R_i|=1", 5, 8, 0, _una_regla(modelo_repositorio())))

    filas = []
    for nombre, m, k, s, A in casos:
        t0 = time.perf_counter()
        bt = backtracking(A)
        t_bt = time.perf_counter() - t0
        rng = random.Random(f"{SEMILLA}-{nombre}-{s}")
        ini = tuple(rng.randrange(k) for _ in range(m))
        g = voraz_particion(A)
        ls = busqueda_local(A, ini)
        rs = recocido(A, ini, evaluaciones=20 * m * k, tau0=2.0, tauf=0.05, semilla=SEMILLA + s)
        opt = bt["aciertos"]
        filas.append({"caso": nombre, "m": m, "K": k, "semilla": s, "n": A.n,
                      "optimo": opt, "voraz": g["aciertos"], "busqueda_local": ls["aciertos"],
                      "recocido": rs["aciertos"], "inicial": ini,
                      "razon_voraz": g["aciertos"] / opt, "razon_local": ls["aciertos"] / opt,
                      "razon_recocido": rs["aciertos"] / opt,
                      "nodos_bt": bt["nodos"], "espacio": bt["espacio"], "segundos_bt": t_bt,
                      "evaluaciones_local": ls["evaluaciones"], "evaluaciones_recocido": rs["evaluaciones"]})

    resumen = {}
    for nombre in dict.fromkeys(f["caso"] for f in filas):
        g = [f for f in filas if f["caso"] == nombre]
        resumen[nombre] = {
            "instancias": len(g), "espacio": g[0]["espacio"],
            "min_razon_voraz": min(f["razon_voraz"] for f in g),
            "min_razon_local": min(f["razon_local"] for f in g),
            "min_razon_recocido": min(f["razon_recocido"] for f in g),
            "media_razon_local": sum(f["razon_local"] for f in g) / len(g),
            "media_razon_recocido": sum(f["razon_recocido"] for f in g) / len(g),
            "nodos_bt_medio": sum(f["nodos_bt"] for f in g) / len(g),
            "segundos_bt_medio": sum(f["segundos_bt"] for f in g) / len(g),
        }
        r = resumen[nombre]
        print(f"  {nombre:24} |C|={r['espacio']:7}  voraz ≥ {r['min_razon_voraz']:.3f}  "
              f"local ≥ {r['min_razon_local']:.3f}  recocido ≥ {r['min_razon_recocido']:.3f}  "
              f"BT {r['nodos_bt_medio']:.0f} nodos, {r['segundos_bt_medio'] * 1000:.1f} ms")
    verificar(all(f["razon_voraz"] >= 0.5 for f in filas), "voraz ≥ OPT/2 en todas (Teorema 2.3.1)")
    verificar(all(f["razon_local"] >= 0.5 for f in filas), "búsqueda local ≥ OPT/2 en todas")
    guardar("teorema231", {"parametros": {"n": 40, "reglas": 24, "cobertura_por_opcion": [2, 5],
                                          "semillas": list(range(20)), "evaluaciones_recocido": "20·m·K",
                                          "tau0": 2.0, "tauf": 0.05},
                           "resumen": resumen, "filas": filas}, time.perf_counter() - inicio)


def contraejemplo_caso():
    inicio = time.perf_counter()
    filas = []
    for q in [2, 3, 5, 10, 20, 50, 100]:
        C = contraejemplo(q)
        ls = busqueda_local(C, (0, 0))
        rs = recocido(C, (0, 0), evaluaciones=100, tau0=2.0, tauf=0.05, semilla=SEMILLA,
                      guardar_traza=True)
        exito = [recocido(C, (0, 0), 100, 2.0, 0.05, semilla=s)["aciertos"] == q for s in range(100)]
        bt = backtracking(C)
        filas.append({"q": q, "optimo": bt["aciertos"], "optimo_config": "(A2, B2)",
                      "local_valor": ls["aciertos"], "local_config": ls["config"],
                      "local_traza": ls["traza"], "local_evaluaciones": ls["evaluaciones"],
                      "recocido_valor": rs["aciertos"], "recocido_config": rs["config"],
                      "recocido_paso_mejor": rs["paso_mejor"], "recocido_traza": rs["traza"][:12],
                      "recocido_exito_100_semillas": sum(exito) / 100})
        print(f"  q={q:3}: búsqueda local se detiene en {ls['aciertos']} {ls['config']}; recocido "
              f"llega a {rs['aciertos']} {rs['config']} en el paso {rs['paso_mejor']} "
              f"({sum(exito)}/100 semillas); óptimo {bt['aciertos']}")
        verificar(ls["aciertos"] == 1 and ls["config"] == (0, 0), f"q={q}: local se queda en (A1,B1) = 1")
        verificar(rs["aciertos"] == q, f"q={q}: recocido alcanza q")
    guardar("contraejemplo", {"parametros": {"inicial": "(A1, B1)", "evaluaciones_recocido": 100,
                                             "tau0": 2.0, "tauf": 0.05, "semilla": SEMILLA},
                              "filas": filas}, time.perf_counter() - inicio)


def busqueda_tiempos():
    inicio = time.perf_counter()
    M = modelo_repositorio()
    E_RS = 400
    filas = []
    for n in [20, 40, 60, 80, 100]:
        inst = M.instancias[:n]
        ell = sum(bin(r).count("1") for r in inst)          # Σ|R_i| = n·ℓ̄
        t_ls = cronometrar(lambda: busqueda_local(M, INICIAL, max_pasadas=1, instancias=inst), 15, lote=50)
        t_rs = cronometrar(lambda: recocido(M, INICIAL, E_RS, semilla=SEMILLA, instancias=inst), 15, lote=5)
        ev_ls = 1 + M.m * 8
        filas.append({"n": n, "suma_reglas": ell, "eval_local_por_pasada": ev_ls,
                      "eval_recocido": E_RS + 1, "ops_local": ev_ls * n, "ops_recocido": (E_RS + 1) * n,
                      "segundos_local": t_ls, "segundos_recocido": t_rs})
    # T = evaluaciones · (c0 + c1·n): a evaluaciones fijas, afín en n.
    al_ls, b_ls, r2_ls = ajuste_afin([f["n"] for f in filas], [f["segundos_local"] for f in filas])
    al_rs, b_rs, r2_rs = ajuste_afin([f["n"] for f in filas], [f["segundos_recocido"] for f in filas])
    for f in filas:
        f["ajuste_local"] = al_ls + b_ls * f["n"]
        f["ajuste_recocido"] = al_rs + b_rs * f["n"]
    print(f"  local (1 pasada, 41 evaluaciones): t ≈ {al_ls:.2e} + {b_ls:.2e}·n, R² = {r2_ls:.4f}")
    print(f"  recocido (E={E_RS}): t ≈ {al_rs:.2e} + {b_rs:.2e}·n, R² = {r2_rs:.4f}")

    # Calidad en el espacio del repositorio, contra el exacto.
    bt = backtracking(M)
    ls = busqueda_local(M, INICIAL)
    rs = recocido(M, INICIAL, E_RS, semilla=SEMILLA)
    calidad = {"inicial": nombre_config(M, INICIAL), "aciertos_inicial": M.aciertos(INICIAL),
               "optimo": bt["aciertos"], "optimo_config": nombre_config(M, bt["config"]),
               "local": ls["aciertos"], "local_config": nombre_config(M, ls["config"]),
               "local_pasadas": ls["pasadas"], "local_evaluaciones": ls["evaluaciones"],
               "local_traza": ls["traza"],
               "recocido": rs["aciertos"], "recocido_config": nombre_config(M, rs["config"]),
               "recocido_evaluaciones": rs["evaluaciones"]}
    print(f"  repositorio desde {INICIAL}: local {ls['aciertos']} en {ls['pasadas']} pasadas, "
          f"recocido {rs['aciertos']}, óptimo {bt['aciertos']}")

    plt, fig, (ax1, ax2) = figura(2)
    x = [f["n"] for f in filas]
    for ax, clave, r2, color, titulo, teo in [
            (ax1, "local", r2_ls, AZUL, "Búsqueda local: una pasada (1 + m·K = 41 evaluaciones)",
             "(1+mK)·(c0 + c1·n)"),
            (ax2, "recocido", r2_rs, NARANJA, f"Recocido simulado: E = {E_RS} evaluaciones",
             "(E+1)·(c0 + c1·n)")]:
        ax.plot(x, [f[f"ajuste_{clave}"] for f in filas], ls="--", color=TINTA, lw=1.5,
                label=f"teoría {teo}, R² = {r2:.3f}")
        ax.plot(x, [f[f"segundos_{clave}"] for f in filas], "o", color=color, ms=8, label="medido (mínimo de 15 lotes)")
        ax.set(title=titulo, xlabel="n (instancias de búsqueda)", ylabel="segundos")
        ax.set_ylim(bottom=0)
    cerrar(plt, fig, (ax1, ax2), "busqueda_tiempos")
    guardar("busqueda_tiempos", {"parametros": {"m": M.m, "K": 8, "I_cronometro": 1,
                                                "E_recocido": E_RS, "tau0": 2.0, "tauf": 0.05,
                                                "semilla": SEMILLA, "inicial": INICIAL},
                                 "filas": filas,
                                 "ajuste": {"local": {"alfa": al_ls, "beta": b_ls, "r2": r2_ls},
                                            "recocido": {"alfa": al_rs, "beta": b_rs, "r2": r2_rs}},
                                 "calidad_repositorio": calidad}, time.perf_counter() - inicio)


# ── Pieza 3 ─────────────────────────────────────────────────────────
def bandidos():
    inicio = time.perf_counter()
    M = modelo_repositorio()
    p = M.acc_lote(np.array(SUBCONJUNTO))
    optimos = set(np.flatnonzero(p == p.max()))
    REPS = 200
    filas = []
    for B in [64 * 2 ** k for k in range(10)]:          # 64 … 32 768
        rngs = lambda: [np.random.default_rng([SEMILLA, B, k]) for k in range(REPS)]
        uni = reparto_uniforme_lote(p, B, rngs())
        ucb, ucb_mas = ucb1_lote(p, B, rngs())
        sh = sequential_halving_lote(p, B, rngs())
        fila = {"B": B, "m_uniforme": B // len(p), "cota_uniforme": cota_uniforme(p, B),
                "cota_karnin": cota_karnin(p, B)[0]}
        for nombre, elegidas in [("uniforme", uni), ("ucb1", ucb), ("ucb1_mas_consultada", ucb_mas),
                                 ("sequential_halving", sh)]:
            fila[f"frec_optimo_{nombre}"] = float(np.mean([e in optimos for e in elegidas]))
            fila[f"arrepentimiento_{nombre}"] = float(np.mean(p.max() - p[elegidas]))
        fila["cota_inferior_uniforme"] = max(0.0, 1 - fila["cota_uniforme"])
        filas.append(fila)
        print(f"  B={B:6}: óptimo uniforme {fila['frec_optimo_uniforme']:.3f}  UCB1 "
              f"{fila['frec_optimo_ucb1']:.3f}  SH {fila['frec_optimo_sequential_halving']:.3f}  "
              f"cota uniforme ≥ {fila['cota_inferior_uniforme']:.3f}  arrep. "
              f"{fila['arrepentimiento_uniforme']:.4f} / {fila['arrepentimiento_ucb1']:.4f}")
    verificar(all(f["frec_optimo_uniforme"] >= f["cota_inferior_uniforme"] - 0.05 for f in filas),
              "la frecuencia observada del uniforme respeta la cota (con margen de muestreo)")

    plt, fig, (ax1, ax2) = figura(2)
    x = [f["B"] for f in filas]
    ax1.plot(x, [f["cota_inferior_uniforme"] for f in filas], ls="--", color=TINTA, lw=1.5,
             label="cota uniforme: 1 − Σ exp(−mΔ²)")
    for clave, color, etiqueta in [("uniforme", AZUL, "reparto uniforme"), ("ucb1", NARANJA, "UCB1"),
                                   ("sequential_halving", AQUA, "Sequential Halving (ref.)")]:
        ax1.plot(x, [f[f"frec_optimo_{clave}"] for f in filas], "o-", color=color, lw=2, ms=7, label=etiqueta)
        ax2.plot(x, [f[f"arrepentimiento_{clave}"] for f in filas], "o-", color=color, lw=2, ms=7,
                 label=etiqueta)
    ax1.set(title=f"Frecuencia de elegir c* ({REPS} semillas, |C| = 64)", xlabel="B (consultas)",
            ylabel="frecuencia", xscale="log", ylim=(0, 1.02))
    ax2.set(title="Arrepentimiento simple promedio  p* − p_ĉ", xlabel="B (consultas)",
            ylabel="arrepentimiento", xscale="log")
    ax2.set_ylim(bottom=0)
    for ax in (ax1, ax2):
        ax.set_xticks(x[::2], [str(v) for v in x[::2]])
        ax.minorticks_off()
    cerrar(plt, fig, (ax1, ax2), "bandidos")
    guardar("bandidos", {"parametros": {"subconjunto": "LIMPIA en rol, estrategia y formato; estilo y "
                                                       "cierre libres (8 × 8 = 64), temperatura 0.0",
                                        "configs": SUBCONJUNTO, "p": p, "optimos": sorted(optimos),
                                        "repeticiones": REPS, "semillas": f"[{SEMILLA}, B, k], k < {REPS}",
                                        "salida_ucb1": "argmax p̂ (también se informa la más consultada)"},
                         "filas": filas}, time.perf_counter() - inicio)


def reparto_tiempos():
    inicio = time.perf_counter()
    M = modelo_repositorio()
    todo = M.espacio(False)
    rng = np.random.default_rng(SEMILLA)
    p_todo = M.acc_lote(todo[rng.choice(len(todo), 256, replace=False)])

    def medir(C, B):
        p = list(p_todo[:C])
        t_u = cronometrar(lambda: reparto_uniforme(p, B, np.random.default_rng(SEMILLA)), 5)
        t_c = cronometrar(lambda: ucb1(p, B, np.random.default_rng(SEMILLA)), 3)
        return {"C": C, "B": B, "segundos_uniforme": t_u, "segundos_ucb1": t_c,
                "teoria_uniforme": B + C, "teoria_ucb1": B * C}

    por_B = [medir(64, B) for B in [1024, 2048, 4096, 8192, 16384]]
    por_C = [medir(C, 4096) for C in [16, 32, 64, 128, 256]]
    ajustes = {}
    for serie, filas in [("por_B", por_B), ("por_C", por_C)]:
        for metodo in ["uniforme", "ucb1"]:
            a, r2 = ajuste_origen([f[f"teoria_{metodo}"] for f in filas],
                                  [f[f"segundos_{metodo}"] for f in filas])
            for f in filas:
                f[f"ajuste_{metodo}"] = a * f[f"teoria_{metodo}"]
            err = error_relativo_max([f[f"ajuste_{metodo}"] for f in filas],
                                     [f[f"segundos_{metodo}"] for f in filas])
            ajustes[f"{serie}_{metodo}"] = {"a": a, "r2": r2, "error_relativo_max": err}
            print(f"  {serie:5} {metodo:8}: t ≈ {a:.2e}·{'(B+|C|)' if metodo == 'uniforme' else 'B·|C|'}, "
                  f"R² = {r2:.4f}, error relativo máx. {err:.1%}")

    plt, fig, (ax1, ax2) = figura(2)
    for ax, filas, clave, titulo in [(ax1, por_B, "B", "|C| = 64, B variable"),
                                     (ax2, por_C, "C", "B = 4096, |C| variable")]:
        x = [f[clave] for f in filas]
        for metodo, color, etiqueta, teo in [("uniforme", AZUL, "reparto uniforme", "a·(B+|C|)"),
                                              ("ucb1", NARANJA, "UCB1 directo", "a·B·|C|")]:
            ax.plot(x, [f[f"ajuste_{metodo}"] for f in filas], ls="--", color=TINTA, lw=1.2)
            ax.plot(x, [f[f"segundos_{metodo}"] for f in filas], "o", color=color, ms=8,
                    label=f"{etiqueta} (teoría {teo}, línea gris)")
        ax.set(title=titulo, xlabel="B (consultas)" if clave == "B" else "|C| (configuraciones)",
               ylabel="segundos (escala log)", yscale="log", xscale="log")
        ax.set_xticks(x, [str(v) for v in x])
        ax.minorticks_off()
    cerrar(plt, fig, (ax1, ax2), "reparto_tiempos")
    guardar("reparto_tiempos", {"parametros": {"semilla": SEMILLA, "repeticiones": {"uniforme": 5, "ucb1": 3},
                                               "configs": "256 sorteadas de las 32 768, p = Acc"},
                                "por_B": por_B, "por_C": por_C, "ajustes": ajustes,
                                "espacio_completo": {"C": 32768, "uniforme": "O(B + 32768)",
                                                     "ucb1": "O(B · 32768), exige B ≥ 32768"}},
            time.perf_counter() - inicio)


def modelo():
    inicio = time.perf_counter()
    M = modelo_repositorio()
    p0 = M.acc_lote(M.espacio(False))
    p3 = M.acc_lote(M.espacio(True))
    bt = backtracking(M)
    print(f"  {M.num_reglas()} reglas, {M.n} instancias, Acc* = {p0.max():.2f} en "
          f"{nombre_config(M, bt['config'])}, Acc media = {p0.mean():.3f}")
    guardar("modelo", {"descripcion": M.descripcion,
                       "resultado": {"reglas": M.num_reglas(), "instancias": M.n,
                                     "acc_optima_32768": float(p0.max()),
                                     "optimos_32768": int((p0 == p0.max()).sum()),
                                     "acc_media_32768": float(p0.mean()),
                                     "acc_optima_98304": float(p3.max()),
                                     "acc_media_98304": float(p3.mean()),
                                     "config_optima": nombre_config(M, bt["config"]),
                                     "acc_inicial_base": M.acc(INICIAL)}},
            time.perf_counter() - inicio)


CASOS = {"modelo": modelo, "tabla21": tabla21, "tabla22": tabla22,
         "eliminacion_tiempos": eliminacion_tiempos, "teorema231": teorema231,
         "contraejemplo": contraejemplo_caso, "busqueda_tiempos": busqueda_tiempos,
         "bandidos": bandidos, "reparto_tiempos": reparto_tiempos}


def main(argv):
    if len(argv) != 1 or argv[0] not in [*CASOS, "todo"]:
        print(__doc__)
        return 2
    for nombre in (CASOS if argv[0] == "todo" else [argv[0]]):
        print(f"\n== {nombre}")
        CASOS[nombre]()
    if FALLOS:
        print(f"\n{len(FALLOS)} comprobaciones fallaron:", *FALLOS, sep="\n  ")
        return 1
    print("\nTodas las comprobaciones pasaron.")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
