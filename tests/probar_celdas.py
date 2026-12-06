"""Corre las celdas 4.0 a 5 de proyecto_oraculo.ipynb en un equipo sin GPU.

    python tests/probar_celdas.py            # no deja archivos
    python tests/probar_celdas.py CARPETA    # guarda ahí gráficas, registro y JSON

Necesita matplotlib. El modelo es el `OraculoSimulado` de la celda 4.2: las
precisiones que se ven acá son inventadas, no resultados del proyecto.

Lee las celdas del propio notebook, así lo probado es lo que se lleva a Colab.
`torch`, `tqdm` y los verificadores de open-instruct se sustituyen por módulos
mínimos: alcanzan para importar `oraculo.py`, no para generar texto.
"""

import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import types

RAIZ = pathlib.Path(__file__).resolve().parent.parent
PRIMERA, ULTIMA = "c40-code", "LVd8SCdVhp-Q"
ALGORITMOS = {"descenso", "halving", "ucb1", "recocido"}


def simular_dependencias():
    def modulo(nombre, **attrs):
        m = types.ModuleType(nombre)
        m.__dict__.update(attrs)
        sys.modules[nombre] = m
        return m

    cuda = types.SimpleNamespace(get_device_name=lambda i: "sin GPU")
    modulo("torch", no_grad=lambda: (lambda f: f), manual_seed=lambda s: None, cuda=cuda)
    modulo("tqdm")
    modulo("tqdm.auto", tqdm=None)
    registro = modulo("open_instruct.IFEvalG.instructions_registry", INSTRUCTION_DICT={})
    modulo("open_instruct")
    modulo("open_instruct.IFEvalG", instructions_registry=registro)
    modulo("google")
    modulo("google.colab", files=types.SimpleNamespace(download=lambda ruta: None))


def probar_oraculo_real(ns, oraculo):
    """El envoltorio sobre el `Oraculo` de verdad; solo se falsea la generación."""
    generadas = []

    def generar(prompts, temperatura, desc=""):
        generadas.extend(prompts)
        yield range(len(prompts)), ["texto"] * len(prompts)

    tok = types.SimpleNamespace(pad_token="x", eos_token="x", chat_template="")
    modelo = types.SimpleNamespace(red=None, tok=tok, nombre="falso")
    real = oraculo.Oraculo(modelo, ns["INSTANCIAS"], cache="cache_prueba.json")
    real._generar = generar
    real._verificar = lambda x, resp: (0, x["ids"][-1]) if x["id"] % 4 else (1, None)

    lote = ns["INSTANCIAS"]
    config = ns["config_al_azar"](ns["random"].Random(0))
    o = ns["OraculoPresupuestado"](real, "real", 100, "real.jsonl")
    o.evaluar(config, lote[:60])
    m = o.evaluar({**config, "temperatura": 0}, lote)
    assert o.usadas == o.generadas == len(generadas) == len(real.cache) == 100
    assert m.aciertos == sum(x["id"] % 4 == 0 for x in lote)
    assert ns["lanza"](ns["PresupuestoAgotado"], o.evaluar, {**config, "temperatura": 0.3}, lote[:1])
    assert len(generadas) == 100

    # El cronometraje genera todo de nuevo sin tocar el caché de los algoritmos.
    ns["sin_cache"](real).evaluar(config, lote[:10], semilla=1)
    assert len(generadas) == 110 and len(real.cache) == 100
    del generadas[100:]

    # Otra sesión recupera el caché de disco: cobra igual, no genera nada.
    otro = oraculo.Oraculo(modelo, lote, cache="cache_prueba.json")
    o2 = ns["OraculoPresupuestado"](otro, "real", 100, "real.jsonl")
    assert o2.evaluar(config, lote).puntaje == m.puntaje
    assert (o2.usadas, o2.generadas) == (100, 0)


def oraculo_de_prueba(ns, validacion, semilla=0):
    """El simulador de la celda 4.2 con lo que el notebook usa del `Oraculo` real."""
    o = ns["OraculoSimulado"](semilla)
    o.nombre_modelo, o.max_new_tokens = "simulado", 384
    o.validar = lambda config, n=None, semilla=1: o.evaluar(config, validacion[:n], semilla)
    return o


def revisar_corridas(ns):
    """Contabilidad de los cuatro algoritmos, recontada desde el registro en disco."""
    B, total = ns["B"], len(ns["INSTANCIAS"])
    assert set(ns["CORRIDAS"]) == ALGORITMOS
    for nombre, r in ns["CORRIDAS"].items():
        filas = ns["leer_registro"](ns["RUTA_REGISTRO"], r["corrida"])
        assert all(f["tipo"] == "evaluacion" for f in filas), "pidió algo que no cabía"
        pares = set()
        for f in filas:
            pares |= {(ns["firma"](f["config"]), i) for i in f["instancias"]}
            assert f["usadas"] == len(pares) <= B, nombre
        assert r["consultas"] == len(pares)
        assert filas[0]["costo"] == filas[0]["usadas"] == filas[0]["n"], "no arrancó en cero"
        fases = [f["fase"] for f in filas]
        assert fases == sorted(fases), "la confirmación va después de la búsqueda"
        mejor = max((f["precision"], f["parcial"]) for f in filas if f["n"] == total)
        assert r["n"] == total and (r["precision"], r["parcial"]) == mejor


def probar_aviso_de_tiempo(ns, codigo):
    """La celda 4.3 con un reloj falso que avanza lo mismo por cada respuesta."""
    clase, reloj_real = ns["OraculoSimulado"], ns["time"]
    responder, ahora = clase._responder, [0.0]
    ns["time"] = types.SimpleNamespace(perf_counter=lambda: ahora[0])
    try:
        for segundos, esperado in ((0.1, "Cabe en el límite"), (1.0, "Con B = "), (9.0, "ni con B = 1000")):
            def lento(self, *args):
                ahora[0] += segundos
                return responder(self, *args)

            clase._responder = lento
            salida = io.StringIO()
            with contextlib.redirect_stdout(salida):
                exec(compile(codigo["c43-code"], "c43-code", "exec"), ns)
            assert esperado in salida.getvalue(), salida.getvalue()
            # A costo fijo por instancia, la proyección es consultas × segundos.
            consultas = sum(v * n for ll in ns["plan_llamadas"](ns["B"]).values() for v, n in ll)
            assert abs(ns["HORAS_TOTAL"] - consultas * segundos / 3600) < 1e-6
            print(f"ok  aviso con {segundos} s por instancia:", salida.getvalue().splitlines()[-1])
    finally:
        clase._responder, ns["time"] = responder, reloj_real


def probar_otros_presupuestos(ns, codigo):
    """Los algoritmos respetan B con otros valores y con otros simuladores."""
    for B in (1000, 1730, 2500, 4000, 6000):
        for semilla in range(4):
            ns["B"] = B
            ns["oraculo"] = oraculo_de_prueba(ns, [], semilla)
            ns["CORRIDAS"].clear()
            with contextlib.redirect_stdout(io.StringIO()):
                for id_ in ("c44-code", "c45-code", "c46-code", "c47-code"):
                    exec(compile(codigo[id_], id_, "exec"), ns)
            revisar_corridas(ns)
        gasto = {k: r["consultas"] for k, r in ns["CORRIDAS"].items()}
        print(f"ok  B={B}, 4 simuladores; consultas del último: {gasto}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(RAIZ))
    simular_dependencias()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot

    matplotlib.pyplot.show = lambda: None
    import oraculo

    nb = json.loads((RAIZ / "proyecto_oraculo.ipynb").read_text(encoding="utf-8"))
    datos = json.loads((RAIZ / "datos_visibles.json").read_text(encoding="utf-8"))
    celdas = [(c["metadata"].get("id"), "".join(c["source"]))
              for c in nb["cells"] if c["cell_type"] == "code"]
    codigo = dict(celdas)
    ids = [id_ for id_, _ in celdas]
    ids = ids[ids.index(PRIMERA):ids.index(ULTIMA) + 1]

    # Lo que dejan definido las celdas 2 y 3.
    validacion = [x for x in datos if x["split"] == "validacion"]
    ns = {"__name__": "__main__", "espacio": oraculo.espacio, "CATALOGO": oraculo.CATALOGO,
          "busqueda": [x for x in datos if x["split"] == "busqueda"], "validacion": validacion}

    # Las celdas escriben en la carpeta actual: por defecto, una temporal.
    with tempfile.TemporaryDirectory() as temporal:
        salida = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else temporal).resolve()
        salida.mkdir(parents=True, exist_ok=True)
        with contextlib.chdir(salida):
            for id_ in ids:
                print(f"--- {id_}")
                exec(compile(codigo[id_], id_, "exec"), ns)
                if id_ == "c42-code":
                    assert not os.path.exists(ns["RUTA_REGISTRO"]), "usen una carpeta vacía"
                    ns["oraculo"] = oraculo_de_prueba(ns, validacion)
            print("--- contabilidad")
            revisar_corridas(ns)
            c = ns["COMPLEJIDAD"]
            assert c["consultas_pasada_descenso"] == c["teoria_descenso"]
            assert c["halving_pedidas"] == c["teoria_pedidas"]
            assert c["halving_pagadas"] == c["teoria_pagadas"]
            with open("resumen_busqueda.json", encoding="utf-8") as f:
                resumen = json.load(f)
            assert (resumen["grupo"], resumen["semana"]) == ("G01", 16)
            assert all(r["validacion"]["n"] == 87 for r in resumen["algoritmos"].values())
            print("ok  corridas, complejidad y archivos de entrega")

        with tempfile.TemporaryDirectory() as otra, contextlib.chdir(otra):
            probar_aviso_de_tiempo(ns, codigo)
            probar_otros_presupuestos(ns, codigo)
            probar_oraculo_real(ns, oraculo)
            print("ok  probar_oraculo_real")
    print("\nTODO PASÓ")


if __name__ == "__main__":
    main()
