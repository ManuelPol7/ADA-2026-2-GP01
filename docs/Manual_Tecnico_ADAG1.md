# Manual Técnico — Proyecto Oráculo

Análisis y Diseño de Algoritmos · Universidad de Caldas · 2026-2<br>
Grupo **G01** · Manuel Alejandro Portilla López · Semana 16

<div class="caja" markdown="1">

**Alcance y lenguaje.** Este manual describe cómo reproducir la búsqueda, qué produce cada archivo y cómo se evalúa la entrega sin volver a buscar. En todo el documento, "configuración ganadora" significa **la mejor configuración encontrada bajo presupuesto $B = 4000$ consultas**. No es la configuración óptima del espacio de $98\,304$ configuraciones: el Informe Teórico (§3) prueba que la optimización exacta es NP-difícil. La ganadora es `{rol: 6, estrategia: 2, formato: 3, estilo: 7, cierre: 3, temperatura: 0.7}`, devuelta por Successive Halving (corrida `6ddfbef6`).

</div>

[TOC]

## 1. Arquitectura

| Archivo | Rol | Qué entra | Qué sale |
|---|---|---|---|
| `oraculo.py` | Caja negra de evaluación: `CATALOGO` (5 ranuras × 8 opciones), `TEMPERATURAS`, `espacio()`, `armar()` y la clase `Oraculo` con `evaluar()`, `validar()` y caché en disco | modelo, instancias, configuración | `Resultado(precision, trazas, n)` |
| `ayudas.py` | Utilidades: `cargar_modelo`, `cargar_datos`, `dividir`, `ver_prompt`, `curva`, `entrega` | rutas, configuración | modelo cargado, particiones, `entrega.json` |
| `proyecto_oraculo.ipynb` | **Búsqueda**: parámetros (4.0), presupuesto estricto y registro (4.1), 8 pruebas con oráculo simulado (4.2), cronometraje (4.3), los 4 algoritmos (4.4–4.7), comparación (4.8), complejidad (4.9), fallos (4.10), validación (4.11) y entrega (5) | `datos_visibles.json` | `registro_candidatas.jsonl`, figuras, `resumen_busqueda.json`, `entrega.json`, `oraculo_cache.json` |
| `evaluacion_privada.ipynb` | **Evaluación** independiente: valida y lee `entrega.json`, evalúa esa configuración tal cual sobre un archivo de datos, **sin buscar** | `entrega.json`, archivo de datos | `resultado_privado.json`, `cache_privado_<sha12>.json` |
| `tests/` | Pruebas unitarias sin GPU (`probar_celdas.py`, `probar_evaluacion.py`) que verifican el control estricto de $B$ y la validación de formatos | — | — |
| `docs/` | Fuentes `.md` de la documentación. Los PDF compilados, `Informe_Teorico_ADAG1.pdf` y `Manual_Tecnico_ADAG1.pdf`, están en la raíz del repositorio | — | — |

**Flujo de datos.**

```
datos_visibles.json ──dividir()──► búsqueda S (100, barajada con semilla 2026)
                                   validación V (87)
                                                      │
   proyecto_oraculo.ipynb:  descenso | halving | ucb1 | recocido
        │  cada uno con su OraculoPresupuestado (tope estricto B = 4000)
        │      └─► Oraculo.evaluar() ──► caché compartida (oraculo_cache.json)
        │      └─► registro_candidatas.jsonl (una línea por evaluación, rechazo o decisión)
        ▼
   confirmación n = 100 de 6 finalistas → ganador = máx (precisión, parcial) → validar(87)
        ▼
   ayudas.entrega() → entrega.json   +   resumen_busqueda.json   +   figuras
        ▼
   evaluacion_privada.ipynb: valida entrega.json → evalúa sin cambios → resultado_privado.json
```

**Contabilidad de $B$ (celda 4.1).** Cada algoritmo accede al oráculo **sólo** a través de un `OraculoPresupuestado(oraculo, algoritmo, B, ruta, semilla)` propio:

- Una *consulta* es un par (configuración normalizada, id de instancia). Se cobra la **primera vez que ese algoritmo lo pide**, esté o no en la caché compartida. Así ningún algoritmo aprovecha gratis lo que pagaron los anteriores. Volver a pedir un par ya pagado no cuesta nada.
- Si una evaluación pide más pares nuevos de los que quedan, se lanza `PresupuestoAgotado` **antes de generar** y se anota una fila `agotado` en el registro. El cobro ocurre antes de generar, así que una caída de la GPU a mitad de lote no deja consultas sin contar.
- `RESERVA = FINALISTAS·(100 − N0) = 6·60 = 360` consultas se apartan para confirmar finalistas con $n=100$.
- `usadas` (consultas cobradas, $\le B$) y `generadas` (respuestas que la GPU realmente produjo) se reportan por separado.
- El argumento `presupuesto=32_000_000` del constructor de `Oraculo` **no es $B$**. Es un límite de memoria de cada lote (lote × largo², por la atención del *prefill*), y su valor por defecto es `PRESUPUESTO_ATENCION = 8_000_000`.

Las pruebas de la celda 4.2 verifican estas reglas sin GPU: repetidos gratis, corte estricto, caché compartida, estrés con 2000 pedidos, fallo a mitad, entradas inválidas, desempate y registro.

## 2. Entorno: versiones exactas

Versiones registradas por la propia corrida en `"entorno"` de `resumen_busqueda.json`. La función `entorno()` de la celda 5 las lee de los paquetes realmente instalados:

| Componente | Versión exacta |
|---|---|
| Python | 3.12.10 |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| torch | 2.11.0+cu128 |
| transformers | 5.26.0 |
| accelerate | 1.16.0 |
| bitsandbytes | 0.50.2 |
| numpy | 2.5.5 |
| matplotlib | 3.11.2 |
| nltk | 3.10.4 |
| spacy | 3.8.18 |
| emoji | 2.16.0 |
| langdetect | 1.0.9 |
| immutabledict | 4.3.1 |
| open-instruct (verificadores IFEval) | `https://github.com/allenai/open-instruct.git` |

**Parámetros fijos de la corrida:** modelo `Qwen/Qwen3-1.7B` (alias `"qwen17b"`), `max_new_tokens = 384`, `SEMILLA_MODELO = 1`, `SEMILLA_BUSQUEDA = 2026`, $B = 4000$, `lote=16`.

## 3. Guía de ejecución

### 3.1 Local (Windows/Linux con GPU NVIDIA)

```bash
# 1) Entorno aislado con la versión exacta de Python
py -3.12 -m venv .venv            # Linux: python3.12 -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate

# 2) Dependencias con las versiones registradas
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.26.0 accelerate==1.16.0 bitsandbytes==0.50.2 \
            numpy==2.5.5 matplotlib==3.11.2 nltk==3.10.4 spacy==3.8.18 \
            emoji==2.16.0 langdetect==1.0.9 immutabledict==4.3.1 tqdm jupyter
python -m spacy download en_core_web_sm

# 3) Verificadores, junto al notebook
git clone https://github.com/allenai/open-instruct.git

# 4) Windows: modo UTF-8 obligatorio (la celda 2 se detiene si falta)
setx PYTHONUTF8 1                 # luego reiniciar VS Code/Jupyter
```

5. **No** ejecutar la celda 1 del notebook: descarga `oraculo.py`, `ayudas.py` y `datos_visibles.json` del repositorio del curso y sobrescribiría los locales. Los datos de NLTK (`punkt`, `punkt_tab`, `averaged_perceptron_tagger`, `averaged_perceptron_tagger_eng`) se instalan en `~/nltk_data` como hace esa celda.
6. Ejecutar desde la celda 2 en orden. La celda 2 agrega `./open-instruct` a `sys.path`, así que no hace falta editar `RUTA_VERIFICADORES`. Con `oraculo_cache.json` presente, las respuestas ya generadas se recuperan: se vuelven a **cobrar** a cada algoritmo pero no se regeneran, y la corrida reproduce las cifras sin usar la GPU para ellas.
7. La celda 4.3 cronometra y proyecta las horas de la búsqueda (`LIMITE_HORAS = 3.0`). Si no cabe, sugiere un $B$ menor que se cambia en la celda 4.0. El aviso es orientativo. En la corrida registrada, que fue local y sin límite de sesión, la proyección dio 11.1 h frente a 3.0 h y se mantuvo $B = 4000$ a propósito. Los cuatro algoritmos tardaron 45 685 s ≈ 12.7 h (§4.2).

### 3.2 Google Colab

1. Abrir `proyecto_oraculo.ipynb` y elegir *Entorno de ejecución → GPU T4*.
2. Ejecutar la celda 1 (instala dependencias, clona `open-instruct` en `/content/open-instruct`, descarga `oraculo.py`, `ayudas.py`, `datos_visibles.json` y los datos de NLTK) y **reiniciar la sesión**. Para reproducir exactamente, fijar las versiones de §2.
3. Opcional: descomentar el montaje de Drive en la celda 3. Así `oraculo_cache.json` y `registro_candidatas.jsonl` (en `MyDrive/oraculo/`) sobreviven a una desconexión.
4. Ejecutar desde la celda 2. La celda 5 descarga `entrega.json`, `resumen_busqueda.json` y el registro con `files.download`.

**Advertencia de reproducibilidad.** La T4 de Colab y la RTX 5060 local pueden diferir en el último bit con la misma semilla, lo que puede cambiar respuestas con temperatura 0.7. Las cifras de este manual corresponden a la ejecución **local** registrada. La caché sólo se reutiliza si coinciden el nombre del modelo y la semilla (§4.4).

### 3.3 Evaluación de la entrega (sin volver a buscar)

1. Celda 0 de `evaluacion_privada.ipynb`: `RUTA_ENTREGA = "entrega.json"` (no se modifica), `RUTA_DATOS` (**cambiar por el archivo privado**; por defecto `datos_visibles.json`), `MODELO = "qwen17b"`, `RUTA_CACHE = "cache_privado.json"`, `RUTA_RESULTADO = "resultado_privado.json"`, `REGISTROS_EXTRA = []` y `SEMILLA = 1`.
2. Celda 1: instalación sin comandos `!`, que corre igual en Colab y en Windows. Después se reinicia la sesión.
3. Celda 2: valida `entrega.json` (`errores_entrega`) y el archivo de datos (`errores_datos`, que construye cada verificador con sus `kwargs`), y calcula el SHA-256 de los datos. Si el archivo trae instancias con `split = "busqueda"`, avisa que el resultado no mide generalización.
4. Celdas 3–5: carga el modelo, crea `Oraculo(..., cache=cache_privado_<sha12>.json, lote=16, presupuesto=32_000_000)`, evalúa la configuración **sin modificarla** y escribe `resultado_privado.json`. No contiene ninguna celda de búsqueda.

## 4. Esquemas de archivos

### 4.1 `entrega.json` (entregable calificado)

Lo escribe `ayudas.entrega(grupo, config, semana)` con `json.dump(..., indent=1)`. Tiene **exactamente tres claves**, y `errores_entrega` del notebook de evaluación aplica estas reglas:

| Clave | Tipo | Restricción | Valor entregado |
|---|---|---|---|
| `grupo` | string | texto no vacío | `"G01"` |
| `config` | objeto | exactamente `rol, estrategia, formato, estilo, cierre, temperatura` | — |
| `config.rol` | entero | $0\le\cdot\le7$ (índice en `CATALOGO["rol"]`) | 6 |
| `config.estrategia` | entero | $0\le\cdot\le7$ | 2 |
| `config.formato` | entero | $0\le\cdot\le7$ | 3 |
| `config.estilo` | entero | $0\le\cdot\le7$ | 7 |
| `config.cierre` | entero | $0\le\cdot\le7$ | 3 |
| `config.temperatura` | número (no booleano) | $\in\{0.0, 0.3, 0.7\}$ (`TEMPERATURAS`) | 0.7 |
| `semana` | entero | $\ge 1$ | 16 |

```json
{
 "grupo": "G01",
 "config": {"rol": 6, "estrategia": 2, "formato": 3, "estilo": 7, "cierre": 3, "temperatura": 0.7},
 "semana": 16
}
```

**Trazabilidad.** `GRUPO = "G01"` y `SEMANA = 16` están en la celda 4.0. La celda 5 llama `entrega(grupo=GRUPO, config=mejor[1], semana=SEMANA)` y luego **comprueba con `assert`** que el archivo en disco es igual a `{"grupo": GRUPO, "config": CORRIDAS[GANADOR]["config"], "semana": SEMANA}`. Con ello `entrega.json` coincide con `grupo`, `config` y `semana` de `resumen_busqueda.json` y con `algoritmos.halving.config`. Ningún campo se edita a mano, y la corrida `6ddfbef6` del registro documenta la búsqueda que la produjo.

### 4.2 `resumen_busqueda.json` (resultado de la búsqueda)

Lo escribe la celda 5 como `{**entrega, ganador, modelo, max_new_tokens, B, semilla_modelo, semilla_busqueda, parametros, algoritmos, fallos_por_familia, complejidad, entorno}`.

| Ruta | Tipo | Significado | Valor |
|---|---|---|---|
| `grupo`, `config`, `semana` | — | idénticos a `entrega.json` | `"G01"`, halving, 16 |
| `ganador` | string | algoritmo con máximo (precisión, parcial) en $n=100$ | `"halving"` |
| `modelo` | string | nombre del checkpoint (entra en la clave de caché) | `"Qwen/Qwen3-1.7B"` |
| `max_new_tokens` | int | límite de generación | 384 |
| `B` | int | presupuesto de **cada** algoritmo | 4000 |
| `semilla_modelo`, `semilla_busqueda` | int | semilla de generación y de sorteos propios | 1, 2026 |
| `parametros.N0` | int | instancias por candidata en descenso y recocido | 40 |
| `parametros.FINALISTAS` | int | candidatas confirmadas con $n=100$ | 6 |
| `parametros.RONDAS_SH` | int[] | tamaños de ronda de Successive Halving | [4, 8, 16, 32, 64, 100] |
| `parametros.C_UCB`, `TANDA_UCB` | float, int | constante de exploración y tamaño de tirada | 0.3, 10 |
| `parametros.TAU_INICIAL`, `TAU_FINAL` | float | temperatura de recocido | 0.05, 0.005 |
| `parametros.PROB_DOBLE` | float | prob. de mutar dos coordenadas | 0.3 |
| `parametros.config_inicial` | objeto | punto de partida sorteado (`INICIAL`) | (6,0,6,1,3,0.0) |
| `algoritmos.<alg>` | objeto | `descenso`, `halving`, `ucb1`, `recocido` | ver abajo |
| `fallos_por_familia.<alg>` | objeto str→int | fallos de la ganadora de cada algoritmo por familia de la primera restricción violada ($n=100$); suma $=100-$aciertos | — |
| `complejidad` | objeto | mediciones de la celda 4.9 | ver abajo |
| `entorno` | objeto str→str | versiones exactas (§2) | — |

**Campos de `algoritmos.<alg>`** (función `ejecutar` de la celda "Común" y celda 4.11):

| Campo | Tipo | Significado |
|---|---|---|
| `corrida` | string (8 hex) | identificador de la ejecución; enlaza con el `.jsonl` |
| `B` | int | presupuesto asignado |
| `config` | objeto | mejor configuración medida con $n=100$ |
| `precision_busqueda`, `n_busqueda` | float, int | última medición de esa configuración en fase `busqueda` |
| `precision`, `aciertos`, `n` | float, int, int | medición sobre las 100 instancias de búsqueda |
| `parcial` | float | fracción media de restricciones cumplidas antes del primer fallo |
| `candidatas` | int | configuraciones distintas evaluadas |
| `consultas` | int | consultas cobradas (`usadas`, $\le B$) |
| `generadas` | int | respuestas que la GPU realmente generó |
| `segundos` | float | tiempo de pared |
| `notas` | objeto | `pasadas_completas`/`convergio` (descenso), `candidatas_iniciales`/`rondas` (halving), `pasadas`/`c`/`tanda` (ucb1), `pasos`/`aceptadas` (recocido) |
| `validacion.{precision, aciertos, n}` | float, int, int | `oraculo.validar` sobre las 87 de validación |
| `validacion.ic95` | [float, float] | intervalo de Wilson al 95 % |
| `validacion.generadas` | int | generaciones nuevas en validación (0 si ya estaba en caché) |

**Campos de `complejidad`:** `n` = [10, 25, 50, 75, 100]; `consultas_pasada_descenso` y `teoria_descenso` ($38n$); `C` = [16…256], `n0` = 2; `halving_pedidas`/`teoria_pedidas` ($Cn_0\log_2C$); `halving_pagadas`/`teoria_pagadas` ($Cn_0(\log_2C+1)/2$); `segundos_evaluacion` (media de 2 repeticiones, sin caché); `ajuste_a`, `ajuste_b`, `r2` (ajuste $t=a+bn$).

**Valores registrados por algoritmo:**

| | Descenso | **Halving** | UCB1 | Recocido |
|---|---|---|---|---|
| corrida | 09156284 | 6ddfbef6 | c5852a38 | c198a8a4 |
| config | (6,0,2,6,3,0.0) | **(6,2,3,7,3,0.7)** | (6,0,6,1,3,0.0) | (6,0,6,1,3,0.0) |
| precisión $n=100$ | 0.15 | **0.19** | 0.15 | 0.15 |
| validación $n=87$ [IC95] | 0.172 [0.107, 0.265] | **0.207 [0.135, 0.304]** | 0.172 [0.107, 0.265] | 0.172 [0.107, 0.265] |
| candidatas / consultas / generadas | 52 / 2440 / 2240 | 256 / 3360 / 2520 | 36 / 3520 / 2460 | 91 / 4000 / 3852 |
| segundos | 9 640.1 | 10 217.4 | 12 725.0 | 13 102.7 |

### 4.3 `registro_candidatas.jsonl` (registro de evaluaciones)

Formato *JSON Lines*: un objeto por línea, escrito por `OraculoPresupuestado._anotar` en modo *append* apenas termina cada evaluación. El archivo **sólo crece** y acumula todas las ejecuciones: la primera línea pertenece a una corrida de prueba anterior (`corrida "c5049797"`, `B: 1000`). Las cuatro corridas reportadas se aíslan con su `corrida` (`leer_registro(ruta, corrida)`). Hay tres tipos de fila.

**Campos comunes a toda fila:**

| Campo | Tipo | Significado |
|---|---|---|
| `tipo` | string | `"evaluacion"`, `"agotado"` o `"decision"` |
| `corrida` | string (8 hex) | ejecución (`uuid4().hex[:8]`) |
| `algoritmo` | string | `descenso`, `halving`, `ucb1`, `recocido` |
| `B` | int | presupuesto de esa ejecución |
| `semilla` | int | semilla del modelo |
| `paso` | int | número de pedido al oráculo dentro de la corrida |

**`tipo = "evaluacion"`** (claves reales de la primera línea del archivo):

| Campo | Tipo | Significado | Ejemplo (línea 1) |
|---|---|---|---|
| `fase` | string | `"busqueda"` o `"confirmacion"` | `"busqueda"` |
| `config` | objeto | configuración normalizada (6 claves) | (6,0,6,1,3,0.0) |
| `n` | int | instancias evaluadas | 25 |
| `aciertos` | int | instancias que cumplieron todo | 3 |
| `precision` | float | aciertos / n | 0.12 |
| `parcial` | float | cumplimiento parcial medio | 0.34 |
| `violaciones` | objeto str→int | restricción (`familia:id`) → veces que fue la primera en fallar | `{"last_word:last_word_sent": 3, …}` |
| `costo` | int | consultas cobradas por esta evaluación | 25 |
| `generadas` | int | respuestas generadas por la GPU en esta evaluación | 25 |
| `usadas` | int | consultas acumuladas cobradas a $B$ | 25 |
| `segundos` | float | duración de la evaluación | 67.021 |
| `instancias` | lista | ids de las instancias evaluadas, en orden | (25 ids) |

**`tipo = "agotado"`** (pedido rechazado sin generar): `fase`, `config`, `n`, `costo` (lo que habría costado) y `usadas`.
**`tipo = "decision"`**: `decision` ∈ {`elegida`, `descartada`, `pasa`, `eliminada`, `aceptada`, `rechazada`}, referida al `paso` de la evaluación decidida.

Con este registro se reconstruyen las curvas de la Figura 1 del informe (`usadas` contra la mejor `precision` con $n\ge40$) y se acreditan **todas** las configuraciones ensayadas y lo que el algoritmo decidió con cada una, no sólo la mejor acumulada.

### 4.4 `oraculo_cache.json` y cachés de evaluación

| Archivo | Contenido |
|---|---|
| `oraculo_cache.json` (+ `.bak`) | objeto `{clave: [r, violo, salida]}`: `r` ∈ {0,1}, `violo` = id de la primera restricción violada (si falló), `salida` = texto generado |
| `cache_privado_<sha12>.json` | mismo formato, para la evaluación; el sufijo son los 12 primeros hex del SHA-256 del archivo de datos |

La clave es `"<modelo>|<md5(json.dumps(config, sort_keys=True))[:8]>|<id instancia>|<semilla>"`. La caché se vuelca a disco por lotes (como mínimo cada `PERIODO_GUARDADO = 60` s). Tras cada algoritmo, `ejecutar` copia el archivo a `.bak`, porque una reescritura cortada lo dejaría ilegible. **Recuperación del entorno:** restaurar `oraculo_cache.json` (o su `.bak`) y re-ejecutar. Las respuestas cacheadas no se regeneran.

### 4.5 Contrato de datos (`datos_visibles.json` y archivo privado)

Lista de objetos instancia. `errores_datos` exige al archivo privado el mismo esquema:

| Campo | Tipo | Regla | Uso |
|---|---|---|---|
| `id` | int o string | único (se compara como texto) | clave de caché |
| `prompt` | string | no vacío | petición (va entre `estilo` y `cierre`) |
| `restriccion` | string, `null` o ausente | restricciones separadas por tabulador | relleno de `{restricciones}` en el `cierre` |
| `ids` | string[] | lista no vacía; cada id con verificador en IFEvalG o `REGISTROS_EXTRA` | restricciones a verificar |
| `kwargs` | objeto[] | un objeto por elemento de `ids`; el verificador debe aceptarlo | argumentos del verificador |
| `split` | string | sólo en visibles: `busqueda`, `validacion`, `descartada` | particiones (`dividir`) |

### 4.6 `resultado_privado.json` (salida de la evaluación)

Claves: `grupo`, `semana`, `config` (de `entrega.json`); `modelo`, `semilla`, `max_new_tokens`; `datos.ruta`, `datos.sha256`; `n`, `aciertos`, `precision`, `ic95` (Wilson); `fallos_por_familia` y `fallos_por_restriccion` (`"familia:restricción"` → conteo); `instancias` (lista de `{id, cumple, violo}`); `generadas`, `segundos` y `entorno`. Resultado registrado: **108/450 = 0.240, IC95 [0.203, 0.282]**, ejecutado con `RUTA_DATOS = "datos_visibles.json"`. Como esos datos incluyen la partición de búsqueda, este valor comprueba el pipeline y no mide generalización.

## 5. Algoritmos implementados (resumen operativo)

Todos comparten el contador estricto, la caché y el mismo cierre. `confirmar` lleva a $n=100$ a las 6 mejores candidatas con $n\ge N_0$ según `puntaje = (precisión, parcial)`, y la ganadora se valida con las 87 instancias.

| Algoritmo | Parámetros | Criterio de parada | Garantía (ver Informe §4) |
|---|---|---|---|
| Descenso de coordenadas (4.4) | `INICIAL`, $N_0=40$, 6 coordenadas (incluye temperatura) | pasada completa sin mejora estricta (**convergencia a óptimo local de la muestra**) o $B-\text{RESERVA}$ agotado | óptimo local en vecindad de Hamming 1; convergió en 2 pasadas |
| Successive Halving (4.5) | 256 candidatas sorteadas de `espacio(TEMPERATURAS)`, rondas [4…100] | última ronda (es la confirmación) | costo $Cn_0(\log_2C+1)/2$ con reutilización |
| UCB1 por ranura (4.6) | $c=0.3$, tirada de 10 instancias nuevas, 5 ranuras × 2 pasadas | presupuesto de cada etapa | por etapa, con recompensas independientes |
| Recocido simulado (4.7) | $\theta$: 0.05→0.005 según $B$ gastado, `PROB_DOBLE`=0.3, $N_0=40$ | $B-\text{RESERVA}$ agotado o `max_pasos` | ninguna con $B$ finito |

## 6. Limitaciones

- **Optimalidad.** La configuración entregada es la mejor *encontrada* bajo $B$. Ningún algoritmo exploró más de 256 de las 98 304 configuraciones.
- **Significancia.** 19/100 frente a 15/100 no es una diferencia significativa ($z = 0.75$). La ventaja de Halving se debe al criterio fijado, no a un resultado estadístico.
- **Interacción entre ranuras.** Mejorar una superficie (caracteres) empeora la vecina (estructura). Los métodos por ranura o de radio 1 la aprovechan mal.
- **Evaluación privada.** La ejecución registrada usó los datos visibles. Para medir generalización hay que apuntar `RUTA_DATOS` al archivo privado.

## 7. Correspondencia con las observaciones de la revisión

| Obs. | Atendida en |
|---|---|
| 1–2 (formalización en dos partes: catálogo implícito, evaluador, asignación, ruido, información desconocida, tamaño y costo) | Informe §2.1–2.2 |
| 3–5 (reducción explícita desde Cobertura Máxima, doble implicación, tamaño y costo; definición correcta de NP-difícil) | Informe §3 |
| 6 (una sola pasada, sólo el mejor acumulado) | Descenso hasta convergencia (`convergio: true`, 2 pasadas); registro de todas las evaluaciones (§4.3) |
| 7 (sin contador de $B$; confusión con `presupuesto` de memoria) | §1 *Contabilidad de B*; `consultas ≤ 4000` en §4.2 |
| 8 (README y flujo reproducible) | §1 arquitectura, §3 ejecución local, Colab y evaluación |
| 9 (versiones y recuperación del entorno) | §2 versiones exactas; §4.4 recuperación con la caché |
| 10, 12 (arquitectura resumida; "óptima" frente a "mejor encontrada") | §1; lenguaje "mejor configuración encontrada bajo presupuesto B" en todo el manual; §6 |
| 11, 15 (esquema de `entrega.json`, contrato de datos privados, notebook separado) | §4.1, §4.5, §3.3 |
| 13–14 (metadatos G07/semana 3 frente a la entrega; búsqueda que justifique los valores) | §4.1 *Trazabilidad*: G01/semana 16 fijados en la celda 4.0 y verificados con `assert` |
| 16–17 (registro de candidatas y mediciones propias) | §4.3 `registro_candidatas.jsonl`; §4.2 valores registrados |
| 18 (análisis de fallos propios) | Informe §6.1: fallos por familia y trazas de la celda 4.10 |
| 19 (validación realizada y documentada) | §4.2 `validacion` con IC de Wilson; Informe §6.2 |

## 8. Segunda Entrega: módulos y formatos nuevos

Esta sección solo documenta lo que la Segunda Entrega agrega. Las secciones 1 a 7 (solución base) no cambian, y la base sigue corriendo como antes. Los módulos nuevos **no** importan `oraculo.py` (que necesita torch y los verificadores): leen sus constantes con `ast`, así que corren en cualquier equipo con Python 3.12, sin GPU.

### 8.1 Módulos nuevos

| Archivo | Rol | Funciones principales |
|---|---|---|
| `modelo_reglas.py` | Modelo de reglas $R_i\subseteq S(c)$ sobre máscaras de bits (Informe §8.2) | `ModeloReglas` (`S`, `aciertos`, `acc`, `resueltas`, `espacio`), `modelo_repositorio()`, `modelo_aleatorio()`, `contraejemplo(q)` |
| `backtracking.py` | Referencia exacta con poda por cota superior | `backtracking(modelo, con_temperatura)` |
| `eliminacion.py` | Pieza 1: eliminación sucesiva con tope $n_r=\min(n_02^r,n)$ y variante de temperatura | `eliminacion_sucesiva`, `plan_consumo`, `rondas`, `factible`, `cota_sin_tope`, `cota_karnin` |
| `busqueda_local.py` | Pieza 2: búsqueda local por coordenadas, recocido simulado (mutación de una coordenada) y voraz por partición | `busqueda_local`, `recocido`, `voraz_particion`, `cronometrar` |
| `reparto.py` | Pieza 3: reparto uniforme y UCB1 directos (los que se cronometran) y por lotes (las 200 repeticiones) | `reparto_uniforme`, `ucb1`, `*_lote`, `sequential_halving_lote`, `cota_uniforme` |
| `casos_control.py` | Línea de comandos que corre cada caso, verifica el control y guarda la evidencia | `python casos_control.py <caso>` |
| `tests/probar_entrega2.py` | Pruebas: tablas de control, backtracking contra la enumeración exhaustiva, contraejemplo, cota de 1/2, mutación de una coordenada y equivalencia entre la versión por lotes y la directa | `python tests/probar_entrega2.py` |
| `requirements.txt` | Dependencias locales con versión exacta: numpy 2.5.5, matplotlib 3.11.2, markdown 3.11.4 | `pip install -r requirements.txt` |

### 8.2 Formatos de entrada que agrega la variante

- **Instancias.** Las 100 de `split = "busqueda"` de `datos_visibles.json`, en el orden de la solución base (`random.Random(2026).shuffle`). De cada una se usa solo `ids`, la lista de restricciones, que pasa a ser $R_i$. Medir con $n_r$ instancias es usar las $n_r$ primeras de ese orden.
- **Configuración.** Es una tupla de índices `(rol, estrategia, formato, estilo, cierre)` con valores de 0 a 7. Con la variante de temperatura se agrega un sexto índice, `t ∈ {0, 1, 2}`, para `TEMPERATURAS = [0.0, 0.3, 0.7]`. `ModeloReglas.espacio()` las enumera en el mismo orden lexicográfico que `oraculo.espacio()` (32 768 o 98 304). En los JSON de salida aparecen como el diccionario de `entrega.json` (`nombre_config`).
- **Semillas.** Se usa 2026 para el modelo de reglas, el orden de las instancias y los sorteos de los casos. El punto inicial es el de la solución base, `random.Random("2026-inicial")`, es decir `(6,0,6,1,3)`. Las repeticiones de la Pieza 3 usan `np.random.default_rng([2026, B, k])`.

### 8.3 Casos de control y salidas

| Comando | Salidas | Control que verifica |
|---|---|---|
| `python casos_control.py modelo` | `salidas/modelo.json` | Descripción del modelo de reglas y Acc* |
| `python casos_control.py tabla21` | `salidas/tabla21.json` | Consultas por ronda de la Tabla 2.1; total 280 376 |
| `python casos_control.py tabla22` | `salidas/tabla22.json` | Tabla 2.2; total 841 428 |
| `python casos_control.py eliminacion_tiempos` | `.json` y `.png` | Consultas = fórmula con tope en 7 tamaños |
| `python casos_control.py teorema231` | `salidas/teorema231.json` | Voraz y búsqueda local ≥ OPT/2 contra backtracking |
| `python casos_control.py contraejemplo` | `salidas/contraejemplo.json` | Búsqueda local = 1 y recocido = q, para q de 2 a 100 |
| `python casos_control.py busqueda_tiempos` | `.json` y `.png` | Tiempo en 5 valores de n |
| `python casos_control.py bandidos` | `.json` y `.png` | Uniforme vs. UCB1, 10 presupuestos × 200 semillas, cota uniforme |
| `python casos_control.py reparto_tiempos` | `.json` y `.png` | Tiempo en 5 valores de B y 5 de \|C\| |
| `python casos_control.py todo` | Todo lo anterior | Sale con código 1 si alguna comprobación falla |

**Campos comunes de `salidas/<caso>.json`.**

| Campo | Contenido |
|---|---|
| `caso`, `comando` | Nombre del caso y comando que lo reproduce |
| `fecha`, `segundos` | Momento de la corrida y su duración total |
| `parametros` | $n_0$, $n$, tamaños, semillas, desempate, $\tau_0$, $\tau_f$, $E$, subconjunto, repeticiones… |
| `traza` / `filas` | Decisiones paso a paso (ver abajo) |
| `resultado` / `resumen` | Valores que se comparan con el control |
| `entorno` | Versiones de Python, numpy y matplotlib, y la plataforma |

**Trazas por caso.**

- `tabla21`, `tabla22`: `traza[r]` = {`ronda`, `C_r`, `n_nominal`, `n_usado`, `consultas`, `acumulado`, `mejor_aciertos`, `corte_aciertos`, `sobreviven`}. `resultado` trae `consultas`, `esperado`, `control_ok`, `cota_sin_tope`, `exhaustiva`, la ganadora, el óptimo del backtracking y sus nodos. `comparacion_mismo_B` trae las cotas de Karnin y del reparto uniforme.
- `contraejemplo`: por cada `q`, `local_traza` (los valores de las $K$ opciones de cada categoría y la elegida) y `recocido_traza` (los primeros 12 pasos: `tau`, `candidata`, `valor`, `delta`, `acepta`), además de `recocido_exito_100_semillas`.
- `teorema231`: una fila por instancia, con el óptimo, el valor del voraz, de la búsqueda local y del recocido, sus razones, la configuración inicial, los nodos del backtracking y las evaluaciones.
- `bandidos`: `parametros.p` son las 64 probabilidades $p_c=\mathrm{Acc}(c)$ del subconjunto declarado. Cada fila trae la frecuencia de óptimo y el arrepentimiento simple de cada método, y las dos cotas.
- `*_tiempos`: cada fila trae el tamaño, el conteo teórico, los segundos medidos (mínimo de varias repeticiones) y el ajuste. El campo `ajuste` o `ajustes` trae los coeficientes, $R^2$ y el error relativo máximo.

`salidas/registro_todo.txt` guarda la salida de consola de `python casos_control.py todo`. Los tiempos cambian de una máquina a otra; los conteos, trazas y frecuencias no, porque dependen solo de las semillas.

### 8.4 Limitaciones de los módulos nuevos

- Miden el **modelo de reglas**, no el modelo de lenguaje. Las configuraciones que encuentran no reemplazan a `entrega.json`, que sigue saliendo de la solución base.
- `ModeloReglas` usa `uint64`, así que admite como máximo 64 reglas. El repositorio tiene 49.
- `ucb1` directo cuesta $O(B\lvert C\rvert)$: con las 32 768 configuraciones no es práctico. Por eso la gráfica usa el subconjunto declarado de 64.
