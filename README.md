# Proyecto Oráculo (G01)

Proyecto semestral 2026-2 de Análisis y Diseño de Algoritmos. Buscamos la configuración de prompt que más restricciones verificables le hace cumplir a un modelo de lenguaje, con un presupuesto estricto de consultas.

Una configuración elige una de 8 opciones en cada una de 5 ranuras, más una de 3 temperaturas: 8⁵ · 3 = **98 304** combinaciones. Una instancia vale 1 solo si la respuesta cumple **todas** sus restricciones.

El planteamiento, `oraculo.py`, `ayudas.py` y `datos_visibles.json` son del [repositorio del curso](https://github.com/DanielMelo404/Proyecto-Oraculo-AyD) y están sin modificar.

| Notebook | Colab |
|---|---|
| Proyecto (`proyecto_oraculo.ipynb`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1xuV1hACFirTdxL8O_nWV4zqjGIcqDC5X?usp=sharing) |
| Evaluación privada (`evaluacion_privada.ipynb`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1DPF_ESfH8Dwfg2OhUsZRGxXdHjpXSxou?usp=sharing) |

## Estado

| Parte | Estado |
|---|---|
| Solución base (Entrega 1): búsqueda y evaluación | Completa y corrida con el modelo real. `entrega.json` y `resumen_busqueda.json` son de la semana 16. No se modificó en la Entrega 2 |
| Segunda Entrega: los tres algoritmos que faltan, con su variante | Completa. Los casos de control pasan (ver [Segunda Entrega](#segunda-entrega-casos-de-control)) |
| Informe y manual (PDF) | Actualizados con la Segunda Entrega: Informe §8 y Manual §8 |

## Archivos

| Archivo | Qué es |
|---|---|
| `proyecto_oraculo.ipynb` | Búsqueda: cuatro algoritmos, comparación, complejidad, fallos, validación y exportación |
| `evaluacion_privada.ipynb` | Evalúa `entrega.json` sobre un archivo de prueba, sin buscar |
| `entrega.json` | La configuración que se entrega |
| `oraculo.py` | Arma el prompt, genera, verifica y guarda en caché (del curso) |
| `ayudas.py` | Carga del modelo y los datos, y escritura de `entrega.json` (del curso) |
| `datos_visibles.json` | 450 instancias: 100 de búsqueda, 87 de validación, 263 descartadas (del curso) |
| `tests/probar_celdas.py` | Ejecuta las celdas 4.0 a 5 de la búsqueda sin GPU |
| `tests/probar_evaluacion.py` | Ejecuta `evaluacion_privada.ipynb` sin GPU |
| `modelo_reglas.py` | Entrega 2: modelo de reglas $R_i \subseteq S(c)$ sobre el catálogo y las 100 instancias de búsqueda |
| `backtracking.py` | Entrega 2: referencia exacta con poda por cota superior |
| `eliminacion.py` | Entrega 2, pieza 1: eliminación sucesiva + temperatura |
| `busqueda_local.py` | Entrega 2, pieza 2: búsqueda local por coordenadas + recocido simulado |
| `reparto.py` | Entrega 2, pieza 3: reparto uniforme + UCB1 |
| `casos_control.py` | Corre cada caso de control y guarda la evidencia en `salidas/` |
| `tests/probar_entrega2.py` | Pruebas de los módulos de la Entrega 2 |
| `requirements.txt` | Dependencias locales (casos de control, pruebas y PDF) |
| `Informe_Teorico_ADAG1.pdf` | Formalización y análisis teórico |
| `Manual_Tecnico_ADAG1.pdf` | Manual técnico |

```
proyecto_oraculo.ipynb                                   evaluacion_privada.ipynb
  algoritmo → OraculoPresupuestado → Oraculo → modelo      validar archivos → Oraculo → modelo
                     │                                              ▲            │
                     ▼                                              │            ▼
        registro_candidatas.jsonl                                   │   resultado_privado.json
                                                                    │
        resumen_busqueda.json    entrega.json ──────────────────────┘
```

## Flujo reproducible

### 1. Buscar (Colab, GPU T4)

1. Abrir `proyecto_oraculo.ipynb` en Colab y elegir **T4 GPU** en *Entorno de ejecución ▸ Cambiar tipo de entorno de ejecución*.
2. Correr la celda 1 y **reiniciar la sesión**.
3. Correr la celda 2. En la 3, activar las dos líneas de Drive y la de `Oraculo` con ruta de Drive, para que el caché sobreviva a una desconexión.
4. Correr de la 4.0 a la 4.3 y leer la proyección de tiempo. Si no cabe, bajar `B` en la 4.0 y repetir desde ahí. No usar "Ejecutar todo": se salta esa decisión.
5. Correr de la 4.4 a la 5 y guardar el notebook **con sus salidas**.

| Archivo que produce | Contenido |
|---|---|
| `entrega.json` | Grupo, configuración ganadora y semana |
| `resumen_busqueda.json` | Modelo, `B`, semillas, parámetros, resultados por algoritmo, complejidad y versiones |
| `registro_candidatas.jsonl` | Una línea por evaluación o decisión: config, instancias, aciertos, costo y acumulado |
| `comparacion_algoritmos.png`, `complejidad.png` | Gráficas de las celdas 4.8 y 4.9 |

### 2. Evaluar (Colab, GPU T4)

1. Abrir `evaluacion_privada.ipynb` en Colab con T4.
2. Subir `entrega.json` y el archivo de prueba. No llamar a este último `datos_visibles.json`: la instalación descarga uno con ese nombre y lo reemplazaría.
3. En la celda 0, poner la ruta en `RUTA_DATOS` y revisar que `MODELO` sea el de la búsqueda. `entrega.json` no guarda el modelo; está en `resumen_busqueda.json`.
4. Correr la celda 1, **reiniciar la sesión**, correr la 0 y luego de la 2 a la 5.

El resultado queda en `resultado_privado.json`.

### Si algo falla

| Problema | Qué hacer |
|---|---|
| `cargar_modelo` falla justo después de instalar | Reiniciar la sesión y seguir sin repetir la celda 1 |
| "No hay GPU" | Elegir T4, y repetir la instalación porque el entorno es nuevo |
| Se desconectó Colab | Instalar de nuevo, reiniciar y repetir las celdas en orden. Lo que esté en el caché de Drive no se vuelve a generar y la búsqueda repite el mismo camino |
| El caché de la búsqueda quedó ilegible tras un corte | Reemplazarlo por la copia `.bak` que se guarda al terminar cada algoritmo |
| Sin memoria en la GPU | Bajar `lote` o `presupuesto` al crear `Oraculo`. Son límites de memoria, no el presupuesto `B` |

## Algoritmos y presupuesto

Una **consulta** es un par (configuración, instancia). Cada algoritmo dispone de `B = 4000` y empieza en cero. Cada par se cobra la primera vez que ese algoritmo lo pide, aunque otro ya lo haya dejado en caché. Si una evaluación no cabe en lo que queda, se rechaza antes de generar.

| Algoritmo | Variante (sección 4.5 del enunciado) | Consultas |
|---|---|---|
| Descenso de coordenadas iterativo | Temperatura como sexta coordenada | Hasta n₀ + 37·n₀ por pasada, con n₀ = 40 |
| Successive Halving | 256 candidatas del espacio con temperatura | 3360 |
| UCB1 por ranura | Asignación adaptativa, `c` configurable | Acotadas por `B` |
| Recocido simulado | Metaheurística | Acotadas por `B` |

- Los empates en precisión se resuelven por la fracción de restricciones cumplidas antes del primer fallo.
- La ganadora siempre está medida sobre las 100 instancias de búsqueda, dentro de `B`. La validación se cuenta aparte y no decide cuál se entrega.
- Ninguno garantiza el óptimo global. El descenso puede terminar en un óptimo local de su muestra, y Successive Halving solo encuentra lo que entró en el sorteo. UCB1 se usa con `c = 0.3`, no √2, así que su garantía clásica no aplica.

## Esquema de `entrega.json`

```json
{
 "grupo": "G01",
 "config": {"rol": 0, "estrategia": 0, "formato": 0, "estilo": 0, "cierre": 0, "temperatura": 0.0},
 "semana": 16
}
```

Los índices del ejemplo son ilustrativos. No se admiten claves de más ni de menos.

| Campo | Tipo | Valores |
|---|---|---|
| `grupo` | texto | No vacío |
| `semana` | entero | ≥ 1 |
| `config.rol`, `.estrategia`, `.formato`, `.estilo`, `.cierre` | entero | 0 a 7, índice en `CATALOGO` |
| `config.temperatura` | número | 0.0, 0.3 o 0.7 |

## Contrato de `evaluacion_privada.ipynb`

### Entrada

`entrega.json` con el esquema anterior, y un archivo de prueba: una lista JSON no vacía de instancias.

| Campo | Obligatorio | Contenido |
|---|---|---|
| `id` | sí | Único en el archivo. Se compara como texto: `1` y `"1"` chocan |
| `prompt` | sí | La petición completa, texto no vacío |
| `ids` | sí | Lista no vacía de restricciones, p. ej. `["punctuation:no_comma"]` |
| `kwargs` | sí | Un objeto por cada elemento de `ids`, en el mismo orden |
| `restriccion` | no | Texto de las restricciones, separadas por tabulador. Si falta, la opción de `cierre` que las repite queda vacía |

Los demás campos se ignoran, salvo que `split: "busqueda"` produce una advertencia. Se evalúan **todas** las instancias del archivo. Por eso el valor por defecto, `datos_visibles.json`, solo sirve para comprobar que el notebook funciona.

Si una restricción no está en IFEvalG, su verificador se agrega en `REGISTROS_EXTRA`. Cualquier incumplimiento detiene el notebook antes de cargar el modelo, con la lista de problemas.

### Salida: `resultado_privado.json`

| Campo | Contenido |
|---|---|
| `grupo`, `semana`, `config` | Lo leído de `entrega.json` |
| `modelo`, `semilla`, `max_new_tokens` | Condiciones de generación |
| `datos` | Ruta y SHA-256 del archivo de prueba |
| `n`, `aciertos`, `precision`, `ic95` | Resultado e intervalo de Wilson del 95 % |
| `fallos_por_familia`, `fallos_por_restriccion` | Conteo de la **primera** restricción fallida de cada instancia |
| `instancias` | `id`, `cumple` y `violo` de cada una |
| `generadas`, `segundos` | Respuestas generadas en esta ejecución y su duración |
| `entorno` | Versiones usadas |

Los textos generados quedan en `cache_privado_<huella>.json`. La huella sale del archivo de prueba, porque el caché identifica las respuestas por `id` y dos archivos con los mismos ids se mezclarían.

## Entorno

**Colab.** La instalación del curso no fija versiones (solo exige `bitsandbytes>=0.46.1`), así que cambian con la fecha. Cada ejecución guarda las exactas en el campo `entorno` de `resumen_busqueda.json` y `resultado_privado.json`: Python, GPU, commit de open-instruct, torch, transformers, accelerate, bitsandbytes, numpy, matplotlib, nltk, spacy, emoji, langdetect e immutabledict.

Para repetir una corrida con las mismas versiones, se toman de ese campo y se instalan antes de reiniciar:

```
!pip install -q transformers==<versión> accelerate==<versión> bitsandbytes==<versión>
!git -C open-instruct checkout <commit>
```

**Pruebas locales.** Python 3.12.10, matplotlib 3.11.2 y numpy 2.5.5 en Windows 11. No necesitan GPU ni torch.

| Parámetro | Valor |
|---|---|
| Modelo | `qwen17b` → `Qwen/Qwen3-1.7B`, fp16 |
| `max_new_tokens` | 384 |
| `lote`, `presupuesto` | 16 y 32 000 000 |
| Semilla del modelo | 1 |
| Semilla de los sorteos | 2026 |

Con temperatura mayor que 0 la respuesta depende también de cómo se agrupan los lotes. Repetir desde un caché vacío puede cambiar algunas.

## Pruebas

```
pip install -r requirements.txt
python tests/probar_celdas.py
PYTHONUTF8=1 python tests/probar_evaluacion.py   # en Windows exige el modo UTF-8
python tests/probar_entrega2.py
```

Las dos primeras ejecutan las celdas de los propios notebooks con un modelo simulado. Comprueban la contabilidad de `B`, el registro, el consumo teórico, la validación de archivos y el aislamiento del caché. **Las precisiones que imprimen son inventadas**, y no prueban la instalación, el modelo ni los verificadores reales. La tercera comprueba los controles de la Segunda Entrega.

## Segunda Entrega: casos de control

El equipo tiene un solo integrante. La Tabla 1.1 no trae una fila para ese caso, así que se entrega el alcance base del Grupo 1 (el de la fila de dos personas): los tres algoritmos que faltan, cada uno con exactamente una variante. La variante sobre el backtracking (§2.5) es solo para equipos de tres y no aplica. La solución base de arriba no cambió y sigue corriendo.

| Algoritmo | Variante | Módulo |
|---|---|---|
| Eliminación sucesiva | Temperatura 0.0/0.3/0.7 (98 304 configuraciones) | `eliminacion.py` |
| Búsqueda local por coordenadas | Recocido simulado (la mutación cambia una coordenada) | `busqueda_local.py` |
| Reparto uniforme del presupuesto | UCB1 | `reparto.py` |

Todo corre sobre el **modelo de reglas** $R_i \subseteq S(c)$ (`modelo_reglas.py`, Informe §8.2): el catálogo real de `oraculo.py` y las 100 instancias de búsqueda, sin GPU y sin el modelo de lenguaje. Con Python 3.12 y `pip install -r requirements.txt`:

| Caso de control | Comando | Resultado esperado |
|---|---|---|
| Tabla 2.1: eliminación sucesiva, \|C\| = 32 768 | `python casos_control.py tabla21` | 280 376 consultas en 15 rondas |
| Tabla 2.2: temperatura, \|C\| = 98 304 | `python casos_control.py tabla22` | 841 428 consultas en 16 rondas |
| Teorema 2.3.1 (\|R_i\| = 1) contra backtracking | `python casos_control.py teorema231` | Voraz y búsqueda local ≥ OPT/2 |
| Contraejemplo (A1, B1), q = 2 … 100 | `python casos_control.py contraejemplo` | Búsqueda local = 1; recocido = q |
| Uniforme vs. UCB1, 10 valores de B × 200 semillas | `python casos_control.py bandidos` | Gráfica y tabla contra la cota uniforme |
| Tiempo contra la función deducida (≥ 5 tamaños) | `python casos_control.py eliminacion_tiempos` / `busqueda_tiempos` / `reparto_tiempos` | Gráficas con su ajuste |
| Descripción del modelo de reglas | `python casos_control.py modelo` | Acc* = 0.67 en `LIMPIA` |
| **Todos** | `python casos_control.py todo` | Unos 25 s; sale con código 1 si algún control falla |

Cada caso guarda `salidas/<caso>.json`, con parámetros, semillas, traza de decisiones, resultado, tiempo y entorno, y las gráficas `salidas/<caso>.png`. `salidas/registro_todo.txt` es la salida de consola de la última corrida completa. Los formatos están en el Manual §8.
