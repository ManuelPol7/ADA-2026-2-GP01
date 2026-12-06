"""modelo_reglas.py — Modelo de reglas del Grupo 1 (Segunda Entrega).

Abstracción declarada del oráculo, la de la Definición 2.1.1 del documento de la
segunda entrega:

    c resuelve la instancia i  <=>  R_i ⊆ S(c),     Acc(c) = |{i : R_i ⊆ S(c)}| / n.

- Cada regla es un identificador de restricción de IFEvalG que aparece en las 100
  instancias de `busqueda` de `datos_visibles.json` (49 reglas distintas).
- R_i es el conjunto de restricciones de la instancia i.
- S(c) = (∪_j S_j(c_j)) \\ Q(t): la unión de lo que satisface la opción elegida en
  cada ranura, menos lo que pierde la temperatura t.

Cómo se fija S_j(d), de forma determinista con la semilla `SEMILLA_MODELO`:

1. Cada familia de restricción pertenece a la **superficie** de una ranura (la que
   describen los comentarios del catálogo en `oraculo.py`: rol → prefijo,
   estrategia → largo, formato → estructura, estilo → caracteres, cierre → sufijo).
2. La opción limpia de la ranura (`LIMPIA` de `oraculo.py`) satisface todas las
   reglas de su superficie. Cada opción dañina omite un subconjunto sorteado de esa
   superficie, de tamaño ⌈f·|U_j|⌉ con f ∈ [F_MIN, F_MAX].
3. Una fracción `FRACCION_INALCANZABLE` de las reglas no la satisface ninguna opción
   (lo que el modelo de 1.7B no cumple con ningún prompt). Por eso Acc* < 1.
4. Temperatura: Q(0.0) = ∅ ⊂ Q(0.3) ⊂ Q(0.7), subconjuntos sorteados de las reglas.

No importa `oraculo.py` (que necesita torch y los verificadores): lee sus constantes
con `ast`, así el catálogo es literalmente el del repositorio del curso.
"""

import ast
import json
import math
import random
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent
SEMILLA_BUSQUEDA = 2026   # la misma de la solución base: orden de las instancias
SEMILLA_MODELO = 2026     # sorteos del modelo de reglas

F_MIN, F_MAX = 0.3, 0.7
FRACCION_INALCANZABLE = 0.2
FRACCION_TEMPERATURA = {0.0: 0.0, 0.3: 0.1, 0.7: 0.25}

# Superficie de cada familia de restricciones (comentarios del catálogo).
SUPERFICIE = {
    "first_word": "rol", "copy": "rol", "combination": "rol",
    "length_constraints": "estrategia", "keywords": "estrategia", "letters": "estrategia",
    "detectable_format": "formato", "paragraphs": "formato", "detectable_content": "formato",
    "punctuation": "estilo", "change_case": "estilo", "language": "estilo",
    "last_word": "cierre", "startend": "cierre", "new": "cierre",
}


def _constantes_oraculo(ruta=RAIZ / "oraculo.py"):
    """RANURAS, LIMPIA, TEMPERATURAS y CATALOGO de oraculo.py, sin ejecutarlo."""
    arbol = ast.parse(Path(ruta).read_text(encoding="utf-8"))
    buscadas = {"RANURAS", "LIMPIA", "TEMPERATURAS", "CATALOGO"}
    valores = {}
    for nodo in arbol.body:
        if isinstance(nodo, ast.Assign) and len(nodo.targets) == 1:
            nombre = getattr(nodo.targets[0], "id", None)
            if nombre in buscadas:
                valores[nombre] = ast.literal_eval(nodo.value)
    return valores


_C = _constantes_oraculo()
RANURAS = _C["RANURAS"]
LIMPIA = _C["LIMPIA"]
TEMPERATURAS = _C["TEMPERATURAS"]
K = {r: len(_C["CATALOGO"][r]) for r in RANURAS}  # 8 en cada ranura


def bits(mascara):
    return [i for i in range(mascara.bit_length()) if mascara >> i & 1]


class ModeloReglas:
    """Evaluador por reglas sobre máscaras de bits.

    cubre[j][d]  máscara de reglas que satisface la opción d de la categoría j.
    instancias   lista de máscaras R_i.
    quita        opcional: una máscara por valor de temperatura. Si existe, cada
                 configuración lleva un último índice t y S(c) pierde quita[t].
    """

    def __init__(self, cubre, instancias, quita=None, reglas=None, categorias=None,
                 temperaturas=None, descripcion=None):
        self.cubre = [list(c) for c in cubre]
        self.instancias = list(instancias)
        self.quita = list(quita) if quita is not None else None
        self.reglas = reglas or [f"r{i}" for i in range(self.num_reglas())]
        self.categorias = categorias or [f"X{j + 1}" for j in range(len(cubre))]
        self.temperaturas = temperaturas
        self.descripcion = descripcion or {}
        if self.num_reglas() > 64:
            raise ValueError("el modelo usa uint64: a lo sumo 64 reglas")
        self._R = np.array(self.instancias, dtype=np.uint64)

    # ── tamaño ───────────────────────────────────────────────────────
    @property
    def m(self):
        return len(self.cubre)

    @property
    def n(self):
        return len(self.instancias)

    def num_reglas(self):
        todas = 0
        for fila in self.cubre:
            for x in fila:
                todas |= x
        for x in self.instancias:
            todas |= x
        return max(1, todas.bit_length())

    def dimensiones(self, con_temperatura=None):
        dims = [len(f) for f in self.cubre]
        if con_temperatura is None:
            con_temperatura = self.quita is not None
        if con_temperatura:
            dims.append(len(self.quita))
        return dims

    def tamano_espacio(self, con_temperatura=None):
        return math.prod(self.dimensiones(con_temperatura))

    # ── evaluación ───────────────────────────────────────────────────
    def S(self, c):
        """Reglas satisfechas por la configuración c (tupla de índices)."""
        s = 0
        for j in range(self.m):
            s |= self.cubre[j][c[j]]
        if self.quita is not None and len(c) > self.m:
            s &= ~self.quita[c[self.m]]
        return s

    def S_parcial(self, c):
        """Como S, pero las categorías con None no aportan nada (voraz desde vacío)."""
        s = 0
        for j, d in enumerate(c[: self.m]):
            if d is not None:
                s |= self.cubre[j][d]
        return s

    def aciertos(self, c, instancias=None):
        """Número de instancias resueltas, en Python puro: O(n) comprobaciones R_i ⊆ S(c)."""
        s = self.S(c) if all(d is not None for d in c) else self.S_parcial(c)
        filas = self.instancias if instancias is None else instancias
        return sum(1 for r in filas if r & ~s == 0)

    def acc(self, c):
        return self.aciertos(c) / self.n

    def S_lote(self, configs):
        """S(c) de muchas configuraciones a la vez (matriz |C| × (m o m+1))."""
        configs = np.asarray(configs)
        s = np.zeros(len(configs), dtype=np.uint64)
        for j in range(self.m):
            tabla = np.array(self.cubre[j], dtype=np.uint64)
            s |= tabla[configs[:, j]]
        if self.quita is not None and configs.shape[1] > self.m:
            q = np.array(self.quita, dtype=np.uint64)
            s &= ~q[configs[:, self.m]]
        return s

    def resueltas(self, configs, n_instancias=None):
        """Matriz booleana |C| × n_r: ¿c resuelve la instancia i? Cuesta |C|·n_r consultas."""
        R = self._R if n_instancias is None else self._R[:n_instancias]
        S = self.S_lote(configs)
        return (R[None, :] & ~S[:, None]) == 0

    def acc_lote(self, configs):
        return self.resueltas(configs).sum(axis=1) / self.n

    def espacio(self, con_temperatura=None):
        """Todas las configuraciones en orden lexicográfico (como `oraculo.espacio`)."""
        dims = self.dimensiones(con_temperatura)
        return np.indices(dims).reshape(len(dims), -1).T.astype(np.int64)


def instancias_busqueda(ruta=RAIZ / "datos_visibles.json"):
    """Las 100 de `busqueda`, en el orden de la solución base (shuffle con 2026)."""
    datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
    busqueda = [x for x in datos if x["split"] == "busqueda"]
    random.Random(SEMILLA_BUSQUEDA).shuffle(busqueda)
    return busqueda


def modelo_repositorio(ruta=RAIZ / "datos_visibles.json", semilla=SEMILLA_MODELO):
    """Modelo de reglas del espacio del repositorio: 5 ranuras × 8 opciones × 3 temperaturas."""
    busqueda = instancias_busqueda(ruta)
    reglas = sorted({iid for x in busqueda for iid in x["ids"]})
    indice = {r: i for i, r in enumerate(reglas)}
    rng = random.Random(f"{semilla}-modelo-reglas")

    superficie = {r: SUPERFICIE[r.split(":")[0]] for r in reglas}
    inalcanzables = set(rng.sample(reglas, round(FRACCION_INALCANZABLE * len(reglas))))
    U = {j: [r for r in reglas if superficie[r] == j and r not in inalcanzables] for j in RANURAS}

    cubre, omitidas = [], {}
    for j in RANURAS:
        fila = []
        for d in range(K[j]):
            if d == LIMPIA[j]:
                quitadas = []
            else:
                f = rng.uniform(F_MIN, F_MAX)
                quitadas = sorted(rng.sample(U[j], math.ceil(f * len(U[j]))))
            omitidas[f"{j}:{d}"] = quitadas
            fila.append(sum(1 << indice[r] for r in U[j] if r not in quitadas))
        cubre.append(fila)

    # Q(0.3) ⊂ Q(0.7): se sortea un orden y se toman prefijos.
    orden = reglas[:]
    rng.shuffle(orden)
    quita, perdidas = [], {}
    for t in TEMPERATURAS:
        k = round(FRACCION_TEMPERATURA[t] * len(reglas))
        perdidas[str(t)] = sorted(orden[:k])
        quita.append(sum(1 << indice[r] for r in orden[:k]))

    instancias = [sum(1 << indice[i] for i in x["ids"]) for x in busqueda]
    descripcion = {
        "reglas": reglas,
        "superficie": superficie,
        "inalcanzables": sorted(inalcanzables),
        "omitidas_por_opcion": omitidas,
        "perdidas_por_temperatura": perdidas,
        "ids_instancias": [x["id"] for x in busqueda],
        "semilla": semilla,
        "F_MIN": F_MIN, "F_MAX": F_MAX,
        "FRACCION_INALCANZABLE": FRACCION_INALCANZABLE,
        "FRACCION_TEMPERATURA": {str(k): v for k, v in FRACCION_TEMPERATURA.items()},
    }
    return ModeloReglas(cubre, instancias, quita, reglas, list(RANURAS),
                        list(TEMPERATURAS), descripcion)


def modelo_aleatorio(m, k, n, num_reglas, cobertura, una_regla=True, semilla=0):
    """Instancia sintética pequeña del modelo de reglas (para el Teorema 2.3.1).

    Cada opción satisface entre cobertura[0] y cobertura[1] reglas al azar. Con
    `una_regla`, cada instancia exige una sola regla (|R_i| = 1).
    """
    rng = random.Random(f"aleatorio-{m}-{k}-{n}-{semilla}")
    cubre = [[sum(1 << r for r in rng.sample(range(num_reglas), rng.randint(*cobertura)))
              for _ in range(k)] for _ in range(m)]
    tam = (lambda: 1) if una_regla else (lambda: rng.randint(1, 3))
    instancias = [sum(1 << r for r in rng.sample(range(num_reglas), tam())) for _ in range(n)]
    return ModeloReglas(cubre, instancias)


def contraejemplo(q):
    """Contraejemplo del enunciado: categorías A={A1,A2}, B={B1,B2}.

    Reglas a1, a2, b1, b2 (bits 0..3). Una instancia exige {a1, b1}; q exigen {a2, b2}.
    """
    a1, a2, b1, b2 = 1, 2, 4, 8
    return ModeloReglas([[a1, a2], [b1, b2]], [a1 | b1] + [a2 | b2] * q,
                        reglas=["a1", "a2", "b1", "b2"], categorias=["A", "B"])


def nombre_config(modelo, c):
    """Configuración como dict legible (ranuras del repositorio) o tupla."""
    if modelo.temperaturas is None:
        return tuple(int(x) for x in c)
    d = {r: int(c[j]) for j, r in enumerate(modelo.categorias)}
    d["temperatura"] = modelo.temperaturas[int(c[modelo.m])] if len(c) > modelo.m else 0.0
    return d
