"""Corre evaluacion_privada.ipynb en un equipo sin GPU.

    python tests/probar_evaluacion.py

Usa la clase `Oraculo` real (caché, claves, trazas) y solo falsea la generación y la
verificación, que responden como el `OraculoSimulado` del notebook de búsqueda.
Las precisiones son inventadas.
"""

import contextlib
import copy
import io
import json
import sys
import tempfile
import types

from probar_celdas import RAIZ, simular_dependencias

CELDAS = ["ev-config", "ev-validar", "ev-modelo", "ev-evaluar", "ev-resultado"]
ENTREGA = {"grupo": "G01", "semana": 16, "config": {
    "rol": 1, "estrategia": 2, "formato": 3, "estilo": 4, "cierre": 3, "temperatura": 0.0}}


def leer_celdas(nombre):
    nb = json.loads((RAIZ / nombre).read_text(encoding="utf-8"))
    return {c["metadata"]["id"]: "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}


def escribir(ruta, contenido):
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(contenido, f)


class Verificador:
    """Solo exige que los kwargs sean razonables; quien decide es el simulador."""

    def __init__(self, iid):
        pass

    def build_description(self, **kw):
        if "invalido" in kw:
            raise TypeError("kwarg desconocido")


def preparar(oraculo, ayudas, datos):
    """Deja el modelo simulado en lugar del real. Devuelve la lista de prompts generados."""
    busqueda = leer_celdas("proyecto_oraculo.ipynb")
    ns = {"busqueda": [x for x in datos if x["split"] == "busqueda"]}
    with contextlib.redirect_stdout(io.StringIO()):
        for id_ in ("c40-code", "c41-code", "c42-code"):
            exec(compile(busqueda[id_], id_, "exec"), ns)
    simulador, generados = ns["OraculoSimulado"](), []

    def generar(self, prompts, temperatura, desc=""):
        generados.extend(prompts)
        yield range(len(prompts)), ["texto simulado"] * len(prompts)

    oraculo.Oraculo._generar = generar
    oraculo.Oraculo._verificar = lambda self, x, _: simulador._responder(ENTREGA["config"], x, 1)
    tok = types.SimpleNamespace(pad_token="x", eos_token="x", chat_template="")
    ayudas.cargar_modelo = lambda alias: types.SimpleNamespace(red=None, tok=tok, nombre=alias)
    oraculo._REG.INSTRUCTION_DICT.update({iid: Verificador for x in datos for iid in x["ids"]})
    return simulador, generados


def correr(codigo, celdas=CELDAS, **cambios):
    """Ejecuta las celdas; `cambios` es lo que se editaría en la celda 0."""
    ns, salida = {}, io.StringIO()
    with contextlib.redirect_stdout(salida):
        for id_ in celdas:
            exec(compile(codigo[id_], id_, "exec"), ns)
            if id_ == "ev-config":
                assert set(cambios) <= set(ns)
                ns.update(cambios)
    return ns, salida.getvalue()


def prueba_separado_de_la_busqueda(codigo):
    texto = "\n".join(codigo.values())
    for prohibido in ("dividir", "validar(", "CORRIDAS", "espacio(", "LIMPIA", "curva("):
        assert prohibido not in texto, prohibido
    assert texto.count("oraculo.evaluar(") == 1


def prueba_flujo_completo(codigo, datos, simulador, generados):
    """Los valores por defecto funcionan y el JSON cuadra con un recuento propio."""
    escribir("entrega.json", ENTREGA)
    escribir("datos_visibles.json", datos)
    antes = open("entrega.json").read()
    _, salida = correr(codigo)
    assert "incluye instancias usadas en la búsqueda" in salida
    assert open("entrega.json").read() == antes
    with open("resultado_privado.json", encoding="utf-8") as f:
        res = json.load(f)

    esperado = {x["id"]: simulador._responder(ENTREGA["config"], x, 1) for x in datos}
    assert len(generados) == res["n"] == res["generadas"] == len(datos) == 450
    assert res["aciertos"] == sum(ok for ok, _ in esperado.values())
    assert res["precision"] == res["aciertos"] / 450
    assert res["ic95"][0] < res["precision"] < res["ic95"][1]
    assert {i["id"]: (int(i["cumple"]), i["violo"]) for i in res["instancias"]} == esperado
    for campo in ("fallos_por_familia", "fallos_por_restriccion"):
        assert sum(res[campo].values()) == 450 - res["aciertos"]
    assert (res["grupo"], res["semana"], res["config"]) == ("G01", 16, ENTREGA["config"])

    generados.clear()  # repetir tras un corte no genera nada y da lo mismo
    ns, _ = correr(codigo)
    assert not generados and ns["resultado"]["instancias"] == res["instancias"]


def prueba_datos_privados(codigo, datos, generados):
    """Solo los campos del contrato, y con ids que ya existían en otro archivo."""
    privados = [{k: x[k] for k in ("id", "prompt", "ids", "kwargs")} for x in datos[:30]]
    for x in privados:
        x["prompt"] = "OTRA PETICIÓN. " + x["prompt"]
    escribir("privados.json", privados)
    generados.clear()
    ns, salida = correr(codigo, RUTA_DATOS="privados.json")
    assert len(generados) == ns["resultado"]["n"] == 30, "reusó respuestas de otro archivo"
    assert all("OTRA PETICIÓN" in p for p in generados)
    assert "30 instancias no traen `restriccion`" in salida
    assert "usadas en la búsqueda" not in salida


def rechaza(codigo, fragmento, **cambios):
    try:
        correr(codigo, ["ev-config", "ev-validar"], **cambios)
    except (ValueError, FileNotFoundError) as e:
        assert fragmento in str(e), f"{fragmento!r} no está en: {e}"
        return
    raise AssertionError(f"aceptó un archivo inválido; se esperaba {fragmento!r}")


def prueba_entregas_invalidas(codigo):
    def con(**config):
        return {**ENTREGA, "config": {**ENTREGA["config"], **config}}

    sin_cierre = {k: v for k, v in ENTREGA["config"].items() if k != "cierre"}
    casos = [
        ([], "exactamente las claves"), ({**ENTREGA, "extra": 1}, "exactamente las claves"),
        ({**ENTREGA, "grupo": " "}, "grupo"), ({**ENTREGA, "semana": "16"}, "semana"),
        ({**ENTREGA, "semana": 0}, "semana"), ({**ENTREGA, "config": sin_cierre}, "config"),
        (con(rol=8), "rol"), (con(rol=-1), "rol"), (con(estilo=1.0), "estilo"),
        (con(formato=True), "formato"), (con(cierre="3"), "cierre"),
        (con(temperatura=0.5), "temperatura"), (con(temperatura=False), "temperatura"),
    ]
    for malo, fragmento in casos:
        escribir("mala.json", malo)
        rechaza(codigo, fragmento, RUTA_ENTREGA="mala.json")
    rechaza(codigo, "no está", RUTA_ENTREGA="no_existe.json")

    escribir("entera.json", con(temperatura=0))  # 0 es válido y equivale a 0.0
    ns, _ = correr(codigo, ["ev-config", "ev-validar"], RUTA_ENTREGA="entera.json")
    assert isinstance(ns["CONFIG"]["temperatura"], float)


def prueba_datos_invalidos(codigo, datos):
    def con(**campos):
        malos = copy.deepcopy(datos[:3])
        malos[1].update(campos)
        return malos

    casos = [
        ([], "lista no vacía"), ({"a": 1}, "lista no vacía"), (["x"], "no es un objeto"),
        (con(id=datos[0]["id"]), "id repetido"), (con(id=str(datos[0]["id"])), "id repetido"),
        (con(prompt=""), "prompt"), (con(restriccion=5), "restriccion"),
        (con(ids=[]), "ids"), (con(ids="a:b"), "ids"), (con(kwargs=[]), "kwargs"),
        (con(kwargs=None), "kwargs"), (con(ids=["nueva:x"], kwargs=[{}]), "no hay verificador"),
        (con(ids=datos[0]["ids"][:1], kwargs=[{"invalido": 1}]), "rechaza sus kwargs"),
    ]
    for malo, fragmento in casos:
        escribir("malos.json", malo)
        rechaza(codigo, fragmento, RUTA_DATOS="malos.json")

    escribir("nuevos.json", con(ids=["nueva:x"], kwargs=[{}]))
    correr(codigo, RUTA_DATOS="nuevos.json", REGISTROS_EXTRA=[{"nueva:x": Verificador}])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(RAIZ))
    simular_dependencias()
    import oraculo
    import ayudas

    datos = json.loads((RAIZ / "datos_visibles.json").read_text(encoding="utf-8"))
    codigo = leer_celdas("evaluacion_privada.ipynb")
    simulador, generados = preparar(oraculo, ayudas, datos)
    with tempfile.TemporaryDirectory() as carpeta, contextlib.chdir(carpeta):
        for prueba, args in [
            (prueba_separado_de_la_busqueda, ()),
            (prueba_flujo_completo, (datos, simulador, generados)),
            (prueba_datos_privados, (datos, generados)),
            (prueba_entregas_invalidas, ()),
            (prueba_datos_invalidos, (datos,)),
        ]:
            prueba(codigo, *args)
            print("ok ", prueba.__name__)
    print("\nTODO PASÓ")


if __name__ == "__main__":
    main()
