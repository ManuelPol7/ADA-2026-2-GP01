# Informe Teórico — Proyecto Oráculo

Análisis y Diseño de Algoritmos · Universidad de Caldas · 2026-2<br>
Grupo **G01** · Manuel Alejandro Portilla López · Semana 16

<div class="caja" markdown="1">

**Resumen.** Se formaliza la selección de configuraciones de *prompt* en dos partes: (I) un problema de **decisión exacto** con catálogo implícito y evaluador representado por reglas, que se prueba **NP-completo** mediante una reducción explícita en tiempo polinomial desde Cobertura Máxima (la versión con evaluador general es NP-difícil); y (II) un problema de **optimización con ruido bajo presupuesto** $B = 4000$ consultas. Se deduce $T(n)$ para Backtracking (peor caso) y para los cuatro algoritmos implementados —Descenso de coordenadas, Successive Halving, UCB1 por ranura y Recocido simulado— y cada fórmula se contrasta con las cifras registradas en `resumen_busqueda.json`. La **mejor configuración encontrada bajo presupuesto $B$** fue la de Successive Halving, `{rol: 6, estrategia: 2, formato: 3, estilo: 7, cierre: 3, temperatura: 0.7}`, con 19/100 aciertos en búsqueda y 18/87 en validación (IC Wilson 95 % $[13.5\%, 30.4\%]$). No se afirma que sea óptima: el espacio tiene 98 304 configuraciones y se pagaron 3 360 consultas.

**Segunda Entrega (§8).** Se agregan los tres algoritmos que faltan, cada uno con una variante: eliminación sucesiva con temperatura, búsqueda local por coordenadas con recocido simulado, y reparto uniforme con UCB1. Se miden sobre un modelo de reglas $R_i\subseteq S(c)$ derivado del catálogo y de las 100 instancias de búsqueda. Los casos de control dan exactamente 280 376 y 841 428 consultas (Tablas 2.1 y 2.2). En el contraejemplo $(A_1,B_1)$ la búsqueda local se queda en 1 y el recocido alcanza $q$. UCB1 identifica el óptimo con más frecuencia que el reparto uniforme en 200 semillas, y su garantía (arrepentimiento acumulado) no es una probabilidad de identificación. Cada pieza trae su $T$ deducido y su medición en al menos cinco tamaños.

</div>

[TOC]

## 1. Contexto y notación

El sistema arma un *prompt* concatenando cinco **ranuras** (`rol`, `estrategia`, `formato`, `estilo` antes de la petición y `cierre` después) y elige una **temperatura** de decodificación. Cada ranura tiene $k = 8$ opciones (índices $0,\dots,7$) y la temperatura toma valores en $\mathcal T = \{0.0,\,0.3,\,0.7\}$. Una petición $x$ (instancia) trae una o más restricciones verificables tipo IFEval (familias `keywords`, `copy`, `detectable_format`, …). El modelo es `Qwen/Qwen3-1.7B` con `max_new_tokens = 384` y semilla 1. El verificador es **todo-o-nada**: la instancia se acierta sólo si la respuesta cumple todas sus restricciones.

| Símbolo | Significado | Valor en el proyecto |
|---|---|---|
| $m$ | número de ranuras | 5 (+ temperatura) |
| $k_j$ | opciones de la ranura $j$ | 8 para toda ranura; 3 para la temperatura |
| $\mathcal A$ | espacio de configuraciones $D_1\times\dots\times D_m\times\mathcal T$ | $8^5\cdot 3 = 98\,304$ |
| $a=(a_1,\dots,a_m,\tau)$ | **asignación** (configuración): índice elegido en cada ranura y temperatura | p. ej. `(6,2,3,7,3,0.7)` |
| $S$, $V$ | particiones de búsqueda y validación (disjuntas) | $\lvert S\rvert = 100$, $\lvert V\rvert = 87$ |
| $n$ | instancias usadas para evaluar una configuración | $N_0 = 40$ en exploración, 100 en confirmación |
| $B$ | presupuesto de consultas (pares configuración–instancia cobrados) | 4000 |
| $K$ | vecinos a distancia de Hamming 1: $\sum_j (k_j-1)$ | $5\cdot 7 + 2 = 37$ |

**Unidad de costo.** Una *consulta* es un par $(a, x)$: armar el prompt, generar con el modelo y verificar. Cada algoritmo tiene su propio contador (`OraculoPresupuestado`). Un par se cobra la **primera vez que ese algoritmo lo pide**, aunque la respuesta ya esté en la caché compartida; volver a pedirlo es gratis. Así ningún algoritmo aprovecha lo que pagaron los anteriores. Una petición que excede lo que queda de $B$ se rechaza **antes** de generar (`PresupuestoAgotado`). `consultas` cuenta lo cobrado y `generadas` lo que la GPU realmente generó. El tiempo real se relaciona con las consultas mediante el ajuste medido (Sección 4.6): $t(n) \approx -1.82 + 3.91\,n$ segundos ($R^2 = 0.929$).

## 2. Formalización

### 2.1 Parte I — Problema de decisión exacto con catálogo implícito

**Catálogo implícito.** El catálogo no se entrega como lista de las $\prod_j k_j$ configuraciones, sino por sus dimensiones: la entrada contiene $m$ y $k_1,\dots,k_m$ (más el texto de cada opción). Su tamaño es $O(m\log k + \sum_j \lvert\text{texto}_j\rvert)$, mientras que el espacio que describe tiene $\prod_j k_j$ elementos: **exponencial en el tamaño de la entrada**. Ésta es la diferencia con un problema de selección sobre una lista explícita $C$, que es lineal en $\lvert C\rvert$.

**Evaluador y representación.** Para que el problema sea un objeto matemático (y no "lo que haga el modelo"), se fija la temperatura en 0 (decodificación *greedy*, determinista) y se abstrae el par modelo+verificador como una función
$$v:\ \mathcal A \times I \to \{0,1\},\qquad v(a,x)=1 \iff \text{la respuesta a } \mathrm{prompt}(a,x) \text{ cumple todas las restricciones de } x.$$

Se consideran dos representaciones de $v$, de la más concreta a la más general:

1. **Representación por reglas** (familia $\mathcal F_{\text{reglas}}$). Cada instancia $x_i$ trae un conjunto finito de reglas $L_i \subseteq \{(j,d) : 1\le j\le m,\ d\in D_j\}$ y
$$v(a,x_i) = 1 \iff \exists (j,d)\in L_i:\ a_j = d .$$
Modela el fenómeno observado en el proyecto: una restricción se cumple si **alguna** opción de alguna ranura la "fuerza" (p. ej. el `cierre` 3 repite las restricciones verbatim; un `estilo` concreto evita fallos de `punctuation`). Evaluar $v$ cuesta $O(\lvert L_i\rvert)$.
2. **Representación general** (familia $\mathcal F_{\text{gen}}$). $v(\cdot, x_i)$ se da como un circuito booleano (o programa con tiempo polinomial acotado) sobre la codificación *one-hot* de $a$. Toda regla de $\mathcal F_{\text{reglas}}$ es un circuito OR de tamaño $O(\lvert L_i\rvert)$, de modo que $\mathcal F_{\text{reglas}} \subseteq \mathcal F_{\text{gen}}$ y **la dificultad de la familia por reglas se generaliza** a la general.

<div class="caja" markdown="1">

**PROMPT-EXACTO.**
*Entrada:* $m$; $k_1,\dots,k_m$; instancias $I=\{x_1,\dots,x_n\}$ con su evaluador $v$ (reglas $L_i$ o circuitos); umbral $t\in\{0,\dots,n\}$.
*Pregunta:* ¿existe una asignación $a\in D_1\times\dots\times D_m$ tal que $\displaystyle\sum_{i=1}^{n} v(a,x_i)\ \ge\ t$?

</div>

**Tamaño de la entrada.** $N = \Theta\!\left(m\log k + \sum_i \lvert L_i\rvert\right)$ en la representación por reglas (o la suma de tamaños de circuitos en la general). El valor $n$ (número de instancias) y $\lvert\mathcal A\rvert = \prod_j k_j$ **no** son lo mismo que el tamaño: $\lvert \mathcal A \rvert$ puede ser $2^{\Theta(N)}$.

**Pertenencia a NP.** Un certificado es la asignación $a$ (tamaño $O(m\log k)$). Verificarlo cuesta $O(\sum_i \lvert L_i\rvert)$ en la representación por reglas (o la suma de tamaños de los circuitos), lo cual es polinomial. Luego PROMPT-EXACTO $\in$ NP.

### 2.2 Parte II — Optimización con ruido bajo presupuesto $B = 4000$

En el sistema real la temperatura puede ser positiva, el conjunto de evaluación es una muestra y la precisión verdadera es desconocida.

- **Información conocida:** $\mathcal A$ (98 304 configuraciones), las instancias visibles $S$ (100) y $V$ (87), el texto de cada opción, el presupuesto $B$.
- **Información desconocida:** la precisión verdadera $p(a) = \Pr_{x\sim\mathcal D}[v_\tau(a,x)=1]$ sobre la distribución $\mathcal D$ de peticiones (en particular sobre el *test* privado); qué opción es la "limpia" en cada ranura; la estructura de interacción entre ranuras.
- **Oráculo ruidoso:** una consulta $(a,x)$ devuelve $Y = v_\tau(a,x;s)\in\{0,1\}$, donde para $\tau>0$ la generación es aleatoria y se fija con la semilla $s=1$.
- **Estimador:** con $n$ instancias, $\hat p_n(a)=\frac1n\sum_{i=1}^n Y_i$, de varianza $p(a)(1-p(a))/n$.

<div class="caja" markdown="1">

**PROMPT-RUIDO-B.** Diseñar un algoritmo $\mathsf{Alg}$ que, consultando el oráculo a lo sumo $B$ veces (contando sólo consultas no cacheadas), devuelva $\hat a\in\mathcal A$ maximizando $p(\hat a)$:
$$\max_{\mathsf{Alg}}\ \mathbb E\big[p(\hat a)\big]\quad \text{s.a.}\quad Q(\mathsf{Alg}) = \#\{(a,x)\ \text{consultados por primera vez}\} \le B = 4000 .$$
Salida: $\hat a$, la **mejor configuración encontrada bajo presupuesto $B$**, y su estimación $\hat p_{100}(\hat a)$ en búsqueda y $\hat p_{87}(\hat a)$ en validación.

</div>

**Fuentes de ruido.** (i) *Muestreo de instancias:* con $p=0.15$, la desviación estándar de $\hat p_n$ es $0.056$ para $n=40$ y $0.036$ para $n=100$, así que diferencias de 3–5 puntos no se resuelven en una sola evaluación. (ii) *Estocasticidad de la generación* para $\tau>0$: la semilla la vuelve reproducible pero el valor obtenido es una muestra. (iii) *Maldición del ganador:* el máximo de muchos estimadores ruidosos está sesgado hacia arriba; por eso toda finalista se re-mide con $n=100$ y luego en $V$.

**Tamaño y costo de evaluación.** Evaluar una configuración sobre $n$ instancias cuesta $n$ consultas y $t(n)\approx -1.82+3.91n$ segundos. Agotar $B$ cuesta del orden de $3.91\cdot 4000\approx 4.3$ h de GPU. Una evaluación exhaustiva con $n=100$ costaría $98\,304\cdot 100 = 9\,830\,400$ consultas $= 2458\,B$.

## 3. NP-dificultad: reducción $\text{COBERTURA-MÁXIMA}\le_p \text{PROMPT-EXACTO}$

**Definición.** Un problema de decisión $L$ es **NP-difícil** si para **todo** $L'\in\text{NP}$ existe una reducción de Karp $L'\le_p L$, es decir, una función $f$ computable en tiempo polinomial tal que $w\in L' \iff f(w)\in L$. Si además $L\in\text{NP}$, $L$ es NP-completo. Como $\le_p$ es transitiva, basta reducir **desde** un problema NP-difícil conocido. "No conocer un algoritmo polinomial" no es la definición. NP-dificultad tampoco demuestra por sí sola tiempo exponencial: significa que un algoritmo polinomial para $L$ implicaría P = NP.

**Problema de partida.** *COBERTURA-MÁXIMA (versión de decisión).* Entrada: un universo finito $U=\{u_1,\dots,u_n\}$, una colección $\mathcal S=\{S_1,\dots,S_q\}$ con $S_r\subseteq U$, un entero $\kappa\ge1$ y un umbral $t$. Pregunta: ¿existen $\kappa$ subconjuntos de $\mathcal S$ cuya unión tenga al menos $t$ elementos? Es NP-completo, porque contiene a COBERTURA DE CONJUNTOS como el caso $t=\lvert U\rvert$ (Garey y Johnson, 1979; Feige, 1998).

### 3.1 Construcción de la instancia del oráculo

Dada $\langle U,\mathcal S,\kappa,t\rangle$, se construye $f(\langle U,\mathcal S,\kappa,t\rangle)=\langle m,(k_j),I,\{L_u\},t\rangle$ de PROMPT-EXACTO (§2.1) así:

1. **Ranuras.** $m=\kappa$ ranuras $R_1,\dots,R_\kappa$, cada una con $k_j=q$ opciones. La opción $r$ de cualquier ranura representa "elegir el subconjunto $S_r$". Una asignación $a=(a_1,\dots,a_\kappa)$ equivale a elegir los subconjuntos $S_{a_1},\dots,S_{a_\kappa}$.
2. **Instancias ↔ elementos del universo.** Una instancia $x_u$ por cada elemento $u\in U$. Hay $n=\lvert U\rvert$ instancias: las reglas de formato que hay que cumplir son los elementos que hay que cubrir.
3. **Reglas.** Cada opción "satisface" las reglas del subconjunto que representa:
$$L_u=\{(j,r)\ :\ 1\le j\le\kappa,\ u\in S_r\},\qquad v(a,x_u)=1\iff \exists (j,r)\in L_u:\ a_j=r .$$
4. **Umbral.** El mismo $t$.

**Ejemplo.** $U=\{1,2,3,4\}$, $S_1=\{1,2\}$, $S_2=\{2,3\}$, $S_3=\{4\}$, $\kappa=2$, $t=3$. Se construyen 2 ranuras con 3 opciones y 4 instancias. Las reglas son $L_1=\{(1,1),(2,1)\}$, $L_2=\{(1,1),(2,1),(1,2),(2,2)\}$, $L_3=\{(1,2),(2,2)\}$ y $L_4=\{(1,3),(2,3)\}$. La asignación $a=(1,3)$ acierta $x_1,x_2,x_4$ (3 instancias) y corresponde a $S_1\cup S_3=\{1,2,4\}$, que cubre 3 elementos.

### 3.2 Doble implicación

**Lema.** Para toda asignación $a$, el conjunto de instancias acertadas es exactamente $\{x_u : u\in S_{a_1}\cup\dots\cup S_{a_\kappa}\}$.

*Prueba.* $v(a,x_u)=1 \iff \exists j:\ (j,a_j)\in L_u \iff \exists j:\ u\in S_{a_j} \iff u\in\bigcup_{j=1}^{\kappa}S_{a_j}$, donde la segunda equivalencia es la definición de $L_u$. $\square$

**($\Rightarrow$) Si la instancia de Cobertura Máxima es SÍ, la del oráculo es SÍ.** Sean $S_{r_1},\dots,S_{r_\kappa}$ con $\big\lvert\bigcup_j S_{r_j}\big\rvert\ge t$. Se toma $a=(r_1,\dots,r_\kappa)$. Por el Lema, las instancias acertadas son las de los elementos de $\bigcup_j S_{r_j}$, así que $\sum_{u}v(a,x_u)=\big\lvert\bigcup_j S_{r_j}\big\rvert\ge t$.

**($\Leftarrow$) Si la instancia del oráculo es SÍ, la de Cobertura Máxima es SÍ.** Sea $a$ con $\sum_u v(a,x_u)\ge t$. Por el Lema, $\big\lvert\bigcup_{j}S_{a_j}\big\rvert=\sum_u v(a,x_u)\ge t$. Los índices $a_1,\dots,a_\kappa$ pueden repetirse y elegir así menos de $\kappa$ subconjuntos distintos. En ese caso se completan con subconjuntos cualesquiera no elegidos (existen si $q\ge\kappa$; si $q<\kappa$ se eligen todos). Agregar subconjuntos no reduce la unión, así que se obtienen $\kappa$ subconjuntos (o todos) que cubren al menos $t$ elementos. $\blacksquare$

### 3.3 Tamaño y costo de la transformación

- **Tamaño de la salida.** $\kappa$ ranuras con $q$ opciones cada una ($O(\kappa\log q)$ bits para el catálogo implícito), $n=\lvert U\rvert$ instancias y $\sum_u\lvert L_u\rvert=\kappa\sum_{r=1}^{q}\lvert S_r\rvert$ reglas, más el umbral $t$ ($O(\log n)$ bits). Con $\kappa\le q$ (si $\kappa\ge q$ la respuesta es trivial: se eligen todos), el tamaño es $O\big(q\cdot\sum_r\lvert S_r\rvert\big)$, polinomial en el tamaño de la entrada $N=\Theta(\lvert U\rvert+\sum_r\lvert S_r\rvert)$; en el peor caso $O(N^2)$.
- **Tiempo.** Basta recorrer cada par (subconjunto, elemento) una vez por ranura: $O\big(\kappa\sum_r\lvert S_r\rvert + \lvert U\rvert\big)=O(N^2)$, **polinomial**.
- **Pertenencia a NP** (§2.1): verificar un certificado $a$ cuesta $O(\sum_u\lvert L_u\rvert)$.

> **Teorema.** PROMPT-EXACTO con evaluador por reglas es NP-completo, y con evaluador general es NP-difícil. Como su versión de optimización ("maximizar el número de instancias acertadas") decide PROMPT-EXACTO al comparar el máximo con $t$, **la optimización de configuraciones de prompt es NP-difícil**, y lo sigue siendo bajo un presupuesto de consultas $B$.

## 4. Complejidad temporal: deducción de $T(n)$ y contraste con las mediciones

En lo que sigue $T$ se mide en **consultas** (la operación dominante, $\approx 3.9$–$5.2$ s cada una en la GPU usada). La parte de cómputo propio (comparar, ordenar, índices UCB) es despreciable frente a una generación del modelo.

### 4.1 Backtracking (algoritmo exacto, peor caso)

Se asignan las ranuras una a una. En cada hoja (asignación completa) se evalúa la configuración sobre las $n$ instancias y se compara con el umbral. La poda usa la cota "aciertos actuales + instancias aún no decididas $< t$".

**Recurrencia.** Sea $T(j)$ el costo de completar las ranuras $j,\dots,m$:
$$T(m+1) = c\,n \quad(\text{evaluar una hoja}),\qquad T(j) = k_j\,T(j+1) + O(1).$$

**Desarrollo** (con $k_j = k$):
$$T(1) = k\,T(2)+O(1) = k^2\,T(3) + O(k) + O(1) = \dots = k^{m}\,c\,n + O\!\Big(\sum_{i=0}^{m-1}k^i\Big) = \Theta\big(n\,k^m\big).$$

**Peor caso.** La poda no ayuda cuando toda la información está en la última ranura (todas las reglas usan $R_m$): ninguna asignación parcial se puede descartar, y se visitan las $k^m$ hojas. Con la temperatura como ranura extra, $T_{\text{BT}}(n) = \Theta\big(n\cdot k^{m}\cdot\lvert\mathcal T\rvert\big)$, que en el proyecto vale

$$T_{\text{BT}}(100) = 100\cdot 8^5\cdot 3 = 9\,830\,400 \text{ consultas} = 2457.6\,B \approx 9.83\cdot10^6 \times 3.91\ \text{s} \approx 1.2 \text{ años de GPU}.$$

Es lineal en $n$ pero exponencial en $m$, que es lo que la reducción de la Sección 3 predice para el caso general.

### 4.2 Descenso de coordenadas

**Algoritmo.** Desde $a^{(0)}$ (`config_inicial` = `(6,0,6,1,3,0.0)`), cada pasada recorre las ranuras. En cada ranura evalúa las $k_j-1$ alternativas con las demás ranuras fijas y se queda con la mejor si mejora estrictamente. La configuración final del descenso `(6,0,2,6,3,0.0)` tiene la misma precisión que la inicial (15 %) pero mayor cumplimiento parcial (0.290 frente a 0.277). Esto es así porque las candidatas se comparan por la tupla `puntaje = (precisión, parcial)` en orden lexicográfico, donde `parcial` es la fracción media de restricciones cumplidas antes del primer fallo. La ranura `temperatura` también se recorre. Termina cuando una pasada completa no cambia nada (**convergencia a un óptimo local** respecto a la vecindad de Hamming 1) o cuando se agota $B$.

**Una pasada.** Se evalúa el punto inicial más los $K=\sum_j(k_j-1)=5\cdot7+(3-1)=37$ vecinos, cada uno sobre $n$ instancias:
$$T_{\text{pasada}}(n) = (1 + K)\,n = 38\,n .$$

**$P$ pasadas.** $T_{\text{D}}(n,P) \le n\,(1 + P\,K)$; las configuraciones repetidas salen de la caché. Como los aciertos son enteros en $\{0,\dots,n\}$ y toda pasada que no termina sube estrictamente el par (aciertos, parcial), $P$ está acotado. En el peor caso (sólo por aciertos) $P\le n+1$, lo que da $T_{\text{D}} = O(K n^2)$. Esta cota es polinomial pero no garantiza un óptimo global.

**Contraste con lo medido.**

| $n$ | 10 | 25 | 50 | 75 | 100 |
|---|---|---|---|---|---|
| teoría $38n$ | 380 | 950 | 1900 | 2850 | 3800 |
| medido (simulador, `consultas_pasada_descenso`) | 380 | 950 | 1900 | 2850 | 3800 |

Coincidencia exacta en los cinco puntos (panel izquierdo de la Figura 2). En la corrida real (`09156284`) con $N_0=40$: 2 pasadas completas, `convergio = true`, 52 configuraciones distintas ($\le 1 + 2\cdot 37 = 75$) y
$$Q_{\text{D}} = 52\cdot 40 + \underbrace{6\cdot(100-40)}_{\text{confirmar 6 finalistas}} = 2080 + 360 = 2440 \quad\checkmark$$
que coincide con `consultas = 2440`. Se generaron 2240: las 200 restantes estaban en la caché compartida, pero se cobraron igual, según la regla de §1.

### 4.3 Successive Halving

**Algoritmo.** Se sortean $C$ candidatas del espacio con temperatura (`espacio(TEMPERATURAS)`, 98 304 configuraciones). En la ronda $r=0,\dots,R-1$ cada superviviente se evalúa con $n_r = n_0 2^r$ instancias y pasa la mitad mejor. Las instancias de la ronda $r$ incluyen las de la ronda $r-1$, así que con caché sólo se **pagan** las nuevas.

**Consultas pedidas** (sin reutilizar), con $R=\log_2 C$:
$$T_{\text{ped}}(C) = \sum_{r=0}^{R-1}\frac{C}{2^r}\cdot n_0 2^r = \sum_{r=0}^{R-1} C\,n_0 = C\,n_0\log_2 C .$$

**Consultas pagadas** (reutilizando): la ronda 0 paga $C n_0$ y la ronda $r\ge1$ paga sólo las $n_0 2^{r-1}$ instancias nuevas de cada una de sus $C/2^r$ supervivientes:
$$T_{\text{pag}}(C) = C n_0 + \sum_{r=1}^{R-1}\frac{C}{2^r}\, n_0 2^{r-1} = C n_0 + (R-1)\frac{C n_0}{2} = \frac{C\,n_0\,(\log_2 C + 1)}{2}.$$

Ambas son $\Theta(C\log C)$, y reutilizar ahorra casi la mitad del presupuesto.

**Contraste con lo medido** ($n_0 = 2$, panel central de la Figura 2):

| $C$ | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| teoría $C n_0\log_2 C$ | 128 | 320 | 768 | 1792 | 4096 |
| medido `halving_pedidas` | 128 | 320 | 768 | 1792 | 4096 |
| teoría $C n_0(\log_2 C+1)/2$ | 80 | 192 | 448 | 1024 | 2304 |
| medido `halving_pagadas` | 80 | 192 | 448 | 1024 | 2304 |

**Corrida real** (`6ddfbef6`): $C=256$, rondas $[4,8,16,32,64,100]$ (la última se trunca a $\lvert S\rvert=100$), supervivientes $256\to128\to64\to32\to16\to8$:
$$Q_{\text{SH}} = \underbrace{256\cdot4}_{1024} + \underbrace{128\cdot4 + 64\cdot8 + 32\cdot16 + 16\cdot32}_{4\cdot 512} + \underbrace{8\cdot 36}_{288} = 3360\quad\checkmark$$
Coincide con `consultas = 3360`. Sin reutilizar habrían sido $5\cdot1024 + 8\cdot100 = 5920 > B$, así que **la reutilización es lo que hace viable el algoritmo dentro de $B$**.

### 4.4 UCB1 por ranura

**Algoritmo.** La búsqueda se divide en **etapas**: las 5 ranuras recorridas en orden, 2 pasadas, es decir $E=10$ etapas. La temperatura **no** es una etapa: se mantiene la de la configuración inicial (0.0). En la etapa de la ranura $j$ las demás ranuras quedan fijas y cada una de sus $k_j=8$ opciones es un **brazo**. Primero se tira cada brazo una vez y luego se tira el brazo abierto que maximiza
$$\mathrm{UCB}(d)=\hat p_d + c\sqrt{\frac{\ln N}{n_d}},\qquad c=0.3,$$
donde $n_d$ son las instancias que ya vio el brazo $d$ y $N=\sum_d n_d$. Cada tirada agrega **10 instancias nuevas** al brazo, porque con temperatura 0 repetir una instancia no informa. Un brazo que llega a 100 se cierra. Al terminar la etapa se elige, entre los brazos con $n_d\ge\min(N_0,\max_d n_d)$, el de mejor `puntaje`, y se pasa a la siguiente ranura.

**Costo.** El presupuesto útil $B-\text{RESERVA}=4000-360=3640$ se reparte en partes iguales entre las etapas que faltan, unas $3640/10=364$ consultas por etapa. Cada tirada cuesta 10 consultas y $O(k_j)$ operaciones para calcular los índices. Con $\tau_e\approx 364/10$ tiradas por etapa:
$$T_{\text{UCB}}=\sum_{e=1}^{E}\big(10\,\tau_e\big)+F(100-N_0)\ \le\ B=\Theta(B)\ \text{consultas},\qquad \Theta\!\Big(\frac{B}{10}\,k\Big)\ \text{operaciones}.$$
La garantía de UCB1 (arrepentimiento $O(\sum_d \ln N/\Delta_d)$, Auer et al. 2002) vale **para cada etapa por separado**, con $c=\sqrt2$ y recompensas independientes. Aquí se usa $c=0.3$ y la ranura óptima depende de las demás (las superficies del catálogo se solapan), así que no hay garantía sobre la configuración final.

**Corrida real** (`c5852a38`): 2 pasadas, 36 configuraciones distintas, 3520 consultas ($\le B$), 2460 generadas. La configuración devuelta es **la inicial** `(6,0,6,1,3,0.0)`: ninguna opción alternativa superó a la vigente en su etapa tras confirmar con $n=100$.

### 4.5 Recocido simulado

**Algoritmo.** Desde $a^{(0)}$, cada paso propone un vecino con `mutar`: cambia 1 coordenada (incluida la temperatura) o 2 con probabilidad `PROB_DOBLE = 0.3`. El vecino se evalúa con $N_0=40$ instancias. Con energía $E(a)=\hat p(a)+\text{parcial}(a)/(n+1)$, que preserva el orden de `puntaje`, acepta si $\Delta E\ge0$ y si no con probabilidad $e^{\Delta E/\theta}$. La temperatura de recocido baja geométricamente con la **fracción gastada de $B$**, no con los pasos:
$$\theta=\theta_0\,(\theta_f/\theta_0)^{\,\text{usadas}/\text{útil}},\qquad \theta_0=0.05,\ \theta_f=0.005 .$$
Volver a una configuración ya medida no cuesta ni enfría. Por eso hay un tope `max_pasos` $=10\cdot\text{útil}/N_0=910$.

**Costo.** Con $D$ configuraciones distintas pagadas y $F$ finalistas:
$$T_{\text{RS}} = N_0\,D + F\,(100-N_0) \le B \quad\Longrightarrow\quad D \le \frac{B - F(100-N_0)}{N_0} = \frac{4000 - 360}{40} = 91 .$$

**Corrida real** (`c198a8a4`): 103 pasos y 31 aceptados. Se hicieron 104 evaluaciones (la inicial más 103 propuestas), de las cuales **91 configuraciones distintas** se pagaron; las 13 restantes eran repetidas y salieron gratis:
$$Q_{\text{RS}} = 91\cdot 40 + 6\cdot 60 = 3640 + 360 = 4000 = B\quad\checkmark$$
Es el único algoritmo que **agota** el presupuesto, y lo hace exactamente en la cota deducida. Un paso que pierde un acierto tiene $\Delta E\approx -1/40 = -0.025$, así que se acepta con probabilidad $e^{-0.5}\approx0.61$ al inicio y $e^{-5}\approx0.007$ al final. Devolvió también la configuración inicial.

### 4.6 Tiempo real: de consultas a segundos

El panel derecho de la Figura 2 muestra el tiempo de evaluar una configuración frente a $n$, con el ajuste lineal $t(n) = -1.82 + 3.91\,n$ ($R^2=0.929$):

| $n$ | 10 | 25 | 50 | 75 | 100 |
|---|---|---|---|---|---|
| medido (s) | 17.8 | 117.5 | 226.5 | 230.9 | 414.6 |
| ajuste (s) | 37.3 | 95.9 | 193.6 | 291.4 | 389.1 |

Las desviaciones (50 ≈ 75) se explican por el procesamiento en **lotes ordenados por longitud**: el costo de un lote depende del prompt más largo (la atención del *prefill* crece con el cuadrado de la longitud), no sólo de cuántos hay. Aun así el comportamiento es $\Theta(n)$. Con la pendiente $b=3.91$ s/consulta se predice el tiempo total de cada corrida:

| Algoritmo | generadas | predicho $3.91\cdot g$ (s) | real (s) | s/generación |
|---|---|---|---|---|
| Descenso | 2240 | 8 757 | 9 640.1 | 4.30 |
| Successive Halving | 2520 | 9 851 | 10 217.4 | 4.05 |
| UCB1 por ranura | 2460 | 9 617 | 12 725.0 | 5.17 |
| Recocido simulado | 3852 | 15 058 | 13 102.7 | 3.40 |

El modelo lineal acierta el orden de magnitud (error de −13 % a +32 %). UCB1 es más lento por generación porque sus tandas de 10 dan lotes pequeños, que usan peor la GPU. El recocido es más rápido porque todas sus evaluaciones usan lotes de 40.

### 4.7 Resumen de complejidades

| Algoritmo | $T$ deducido (consultas) | Predicción para la corrida | Medido | Garantía |
|---|---|---|---|---|
| Backtracking | $\Theta(n\,k^m\lvert\mathcal T\rvert)$ | 9 830 400 | — (inviable) | óptimo exacto |
| Descenso | $38n$ por pasada; $O(Kn^2)$ total | $52\cdot40+360=2440$ | 2440 | óptimo local (convergió) |
| Successive Halving | $C n_0(\log_2C+1)/2$ | 3360 | 3360 | mejor de $C$ con alta prob. |
| UCB1 por ranura | $\Theta(B)$ | $\le 4000$ | 3520 | por etapa, si hay independencia |
| Recocido | $N_0 D + F(100-N_0)$ | $D\le 91 \Rightarrow 4000$ | 4000 | asintótica, no con $B$ finito |

## 5. Resultados de la búsqueda

| Algoritmo | Configuración devuelta | $\hat p$ búsqueda ($n$) | $\hat p_{100}$ | parcial | candidatas | consultas |
|---|---|---|---|---|---|---|
| Descenso | (6,0,2,6,3,0.0) | 0.150 (40) | **0.15** (15/100) | 0.290 | 52 | 2440 |
| **Successive Halving** | **(6,2,3,7,3,0.7)** | 0.219 (64) | **0.19** (19/100) | 0.318 | 256 | 3360 |
| UCB1 por ranura | (6,0,6,1,3,0.0) | 0.150 (100) | **0.15** (15/100) | 0.277 | 36 | 3520 |
| Recocido | (6,0,6,1,3,0.0) | 0.150 (40) | **0.15** (15/100) | 0.277 | 91 | 4000 |

<img src="comparacion_algoritmos.png" style="width:93%">
<p class="pie"><b>Figura 1.</b> <code>comparacion_algoritmos.png</code>: mejor precisión hasta ahora (con n ≥ 40) frente a consultas cobradas a B; el punto es la ganadora confirmada con n = 100. En gris, las curvas de los otros algoritmos.</p>

**Análisis de la Figura 1.**

- **Successive Halving** es el único cuya ganadora supera a la configuración inicial. Su curva aparece tarde (≈ 2560 consultas = $1024+3\cdot512$) porque antes de la ronda de 64 ninguna candidata tiene $n\ge40$. Marca 21.9 % (14/64) y, al confirmarse con $n=100$, baja a 19 %: es la **maldición del ganador** en acción (−2.9 puntos).
- **UCB1** muestra un salto temprano a ≈ 18.5 % (la curva sólo usa mediciones con $n\ge40$), pero su ganadora confirmada cae a 15 %. Es el sesgo optimista de seleccionar el máximo de medias con varianza alta.
- **Descenso** y **Recocido** permanecen en 15 % a lo largo de todo el presupuesto. El descenso termina en 2440 consultas porque **convergió** (no por presupuesto), y el recocido agota las 4000.
- Que tres algoritmos terminen en 15/100 indica una **meseta**: con $N_0=40$ la granularidad es 2.5 puntos y el ruido ($\sigma\approx5.6$ puntos) tapa las mejoras de una sola ranura. Halving escapa porque **muestrea 256 puntos dispersos**, incluidos cambios simultáneos en varias ranuras y temperatura 0.7, que la búsqueda local de radio 1–2 no alcanza desde el punto inicial.

**Reparto uniforme frente a reparto adaptativo del presupuesto.** El reparto uniforme da $m$ instancias a cada una de $\lvert C\rvert$ configuraciones, con $B=\lvert C\rvert\cdot m$ y $T(\lvert C\rvert,m)=\Theta(\lvert C\rvert m)$. Con $B=4000$ hay que elegir entre muchas configuraciones mal medidas o pocas bien medidas: $m=4\Rightarrow1000$ configuraciones, $m=40\Rightarrow100$, $m=100\Rightarrow40$. Con $m=4$ y $p=0.15$, la desviación es $\sqrt{0.15\cdot0.85/4}\approx17.9$ puntos y $\Pr[\hat p=0]=0.85^4\approx0.52$: **la mitad de las configuraciones de 15 % aparece con 0 %** por el veredicto todo-o-nada. Los datos de la corrida comparan los dos esquemas con el mismo $B$:

| Esquema | Algoritmo | Configuraciones medidas | Consultas | $\hat p_{100}$ de la ganadora |
|---|---|---|---|---|
| uniforme, $m=N_0=40$ por candidata | Recocido | 91 | 4000 | 15 % |
| uniforme, $m=40$ por candidata | Descenso | 52 | 2440 | 15 % |
| adaptativo (UCB: tiradas de 10 según el índice) | UCB1 | 36 | 3520 | 15 % |
| adaptativo (mitades, $n$ que se duplica) | Successive Halving | **256** | 3360 | **19 %** |

Successive Halving midió **2.8 veces más configuraciones** que el mejor reparto uniforme (256 frente a 91) gastando 16 % menos. Lo logra porque concentra $n=100$ sólo en las 8 finalistas: un esquema uniforme con $m=100$ y el mismo gasto vería apenas $3360/100\approx33$. En la Figura 1 es el único que supera la meseta del 15 %. Con $n=100$ la diferencia no es significativa (§6.2), así que la conclusión empírica es que el reparto adaptativo **exploró más con menos consultas** y encontró la mejor configuración de esta corrida.

<img src="complejidad.png" style="width:100%">
<p class="pie"><b>Figura 2.</b> <code>complejidad.png</code>: (izq.) consultas por pasada del descenso frente a 38n; (centro) consultas pedidas/pagadas de Successive Halving frente a sus fórmulas; (der.) segundos para evaluar una configuración frente a n con ajuste lineal.</p>

**Análisis de la Figura 2.** Los paneles izquierdo y central validan las deducciones de 4.2 y 4.3 punto por punto, sin error, porque se midieron con un simulador que cuenta consultas. El panel central muestra visualmente el ahorro de la caché: la curva "reusando" crece con pendiente $\approx$ la mitad. El panel derecho conecta el modelo de consultas con el tiempo real: la relación es lineal con dispersión moderada ($R^2=0.929$), de modo que minimizar consultas es, en efecto, minimizar tiempo.

## 6. Análisis de errores y generalización

### 6.1 Fallos por familia de restricción (búsqueda, $n=100$)

Se cuenta, por cada instancia fallada, la familia de la **primera** restricción violada. La suma de cada columna es $100-\text{aciertos}$ (85, 81, 85, 85), lo que verifica la consistencia del registro.

| Familia | Descenso | **Halving** | UCB1 | Recocido | Δ Halving − UCB1 |
|---|---|---|---|---|---|
| keywords | 14 | 16 | 16 | 16 | 0 |
| detectable_format | 12 | 14 | 9 | 9 | **+5** |
| copy | 11 | 12 | 12 | 12 | 0 |
| last_word | 10 | 7 | 10 | 10 | **−3** |
| punctuation | 6 | 1 | 7 | 7 | **−6** |
| change_case | 8 | 6 | 5 | 5 | +1 |
| new | 5 | 5 | 5 | 5 | 0 |
| first_word | 4 | 4 | 4 | 4 | 0 |
| paragraphs | 3 | 4 | 3 | 3 | +1 |
| length_constraints | 3 | 3 | 3 | 3 | 0 |
| letters | 2 | 3 | 3 | 3 | 0 |
| language | 2 | 2 | 3 | 3 | −1 |
| startend | 2 | 2 | 3 | 3 | −1 |
| combination | 2 | 2 | 2 | 2 | 0 |
| detectable_content | 1 | 0 | 0 | 0 | 0 |
| **Total fallos** | **85** | **81** | **85** | **85** | **−4** |

**Lectura.**

1. **Fallos estructurales (independientes de la configuración).** `keywords` (14–16) y `copy` (11–12) suman ≈ 1/3 de los fallos en las cuatro configuraciones y casi no cambian. Son restricciones que piden control léxico fino (posición exacta de una palabra, copiar un fragmento literal), y el límite viene de la capacidad del modelo de 1.7B, no del prompt. Ninguna opción del catálogo las corrige.
2. **Lo que gana la ganadora.** Respecto a la configuración inicial `(6,0,6,1,3,0.0)`, la ganadora cambia `estrategia` 0→2, `formato` 6→3, `estilo` 1→7 y temperatura 0.0→0.7, y conserva `rol` 6 y `cierre` 3. La diferencia Halving − UCB1 se concentra en `punctuation` (−6) y `last_word` (−3), lo que es coherente con el cambio de `estilo` (superficie de caracteres) y de `estrategia` (largo). Paga con `detectable_format` (+5), coherente con el cambio de `formato` (superficie de estructura). El saldo neto es −4 fallos.
3. **Interacción entre ranuras.** El mismo cambio que mejora una superficie empeora la vecina. Esto confirma el supuesto de la Sección 4.4 de que las ranuras no son separables, y explica por qué UCB1 por ranura y la búsqueda local no la encontraron. **Línea de mejora:** partir de la ganadora y aplicar descenso sólo sobre `formato` para recuperar los 5 fallos de `detectable_format` sin perder la ganancia en `punctuation`.

**Ejemplos concretos de trazas de fallo** (celda 4.10, ganadora `(6,2,3,7,3,0.7)` sobre las 100 instancias de búsqueda). La celda lista 81 fallos repartidos en 36 restricciones distintas. Las más frecuentes son `last_word:last_word_sent` (6 de las 12 instancias que la piden), `copy:copy` (6 de 6), `change_case:capital_word_frequency` (5 de 10) y `new:copy_span_idx` (5 de 5). Las tres trazas que imprime son:

| Instancia | Restricción violada | Qué pedía | Qué generó el modelo |
|---|---|---|---|
| 480 | `keywords:keyword_specific_position` | incluir *clothes, confidence, loan, worry*; poner *wait* como palabra 18 de la oración 12; excluir *finance, freedom, limit, user* | una lista de viñetas que **anuncia** que cumplirá ("I will provide a response that includes the keywords…") en vez de hacerlo |
| 323 | `keywords:word_once` | al menos 253 palabras; incluir *drink* | repite literalmente la restricción y anuncia que escribirá "una oración en alemán" |
| 657 | `length_constraints:number_paragraphs` | exactamente 1 párrafo (separador `***`); incluir un palíndromo | un párrafo de "plan de respuesta", el separador `***` y otro párrafo: **2 párrafos** |

Las tres muestran el mismo mecanismo: el modelo de 1.7B **describe o planifica** el cumplimiento de las restricciones (que el prompt le recuerda) en lugar de ejecutarlo. Ese texto de planificación consume párrafos y palabras y rompe las restricciones de posición. Esto explica que `copy`, `new` y `keywords` fallen casi siempre que aparecen, cualquiera sea la configuración.

### 6.2 Generalización: búsqueda ($n=100$) frente a validación ($n=87$)

Se usa el intervalo de **Wilson** al 95 % ($z=1.96$), adecuado para proporciones pequeñas y $n$ moderado:
$$\text{IC}_{W} = \frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1+\frac{z^2}{n}} .$$

*Ejemplo* (Halving, validación): $\hat p = 18/87 = 0.2069$, $z^2/n = 0.04416$. Centro $=(0.2069+0.0221)/1.0442 = 0.2193$. Semiancho $=1.96\sqrt{0.001885+0.000127}/1.0442 = 0.0842$. Resultado: $[0.1351, 0.3035]$, que coincide con `validacion.ic95`.

| Algoritmo | Búsqueda $k/100$ | IC Wilson búsqueda | Validación $k/87$ | IC Wilson validación | Brecha val − búsq |
|---|---|---|---|---|---|
| Descenso | 15 → 15.0 % | [9.3, 23.3] % | 15 → 17.2 % | [10.7, 26.5] % | +2.2 |
| **Halving** | 19 → 19.0 % | [12.5, 27.8] % | 18 → 20.7 % | [13.5, 30.4] % | **+1.7** |
| UCB1 | 15 → 15.0 % | [9.3, 23.3] % | 15 → 17.2 % | [10.7, 26.5] % | +2.2 |
| Recocido | 15 → 15.0 % | [9.3, 23.3] % | 15 → 17.2 % | [10.7, 26.5] % | +2.2 |

La validación del recocido registró `generadas = 0`: su configuración coincide con la de UCB1 y salió íntegra de la caché, lo que evidencia que la caché funciona como se describe.

**Conclusiones de generalización.**

- **No hay evidencia de sobreajuste.** La precisión en validación es igual o mayor que en búsqueda para las cuatro configuraciones, y cada par de intervalos se solapa casi por completo. La caída aparece *dentro* de la búsqueda (21.9 % con $n=64$ → 19 % con $n=100$), que es justo lo que la etapa de confirmación debía absorber.
- **Evaluación privada.** El notebook independiente `evaluacion_privada.ipynb` evaluó la configuración de `entrega.json`, sin cambiarla, sobre 450 instancias: 108/450 = 24.0 %, IC Wilson $[20.3, 28.2]$ %. **Salvedad:** la ejecución registrada usó `RUTA_DATOS = "datos_visibles.json"`, que incluye las instancias de búsqueda, y el propio notebook advierte que entonces sirve para comprobar que la evaluación funciona, no como medida de generalización. El dato confirma que el pipeline reproduce la configuración entregada y que el perfil de fallos se mantiene (`keywords` 69, `detectable_format` 48, `copy` 45 encabezan). La evidencia de generalización la aporta la partición de validación, disjunta de la búsqueda.
- **Significancia de la ventaja.** La diferencia Halving vs. resto en búsqueda es 19 vs. 15 de 100, con prueba $z$ de dos proporciones $z=0.75$ ($p\approx0.45$). En validación es 18 vs. 15 de 87. **La ventaja no es estadísticamente significativa al 95 %.** Halving es la *mejor configuración encontrada bajo presupuesto $B$* según el criterio fijado de antemano (mayor $\hat p_{100}$), pero con $n\le100$ no se puede afirmar que sea superior a las demás, y mucho menos óptima en $\mathcal A$.
- **Para distinguir 4 puntos** ($0.15$ vs. $0.19$) con potencia 0.8 y $\alpha=0.05$ harían falta del orden de $n\approx 1400$ instancias por configuración, lo cual está fuera de $B$.

## 7. Conclusiones

1. El problema exacto (Parte I) es NP-completo por reducción polinomial desde Cobertura Máxima, con la doble implicación probada. Backtracking costaría $9.8\times10^6$ consultas ($\approx 2458B$).
2. Las fórmulas de costo deducidas coinciden **exactamente** con lo registrado: $38n$ (descenso), $Cn_0\log_2C$ y $Cn_0(\log_2C+1)/2$ (halving), 2440, 3360 y 4000 consultas en las corridas reales.
3. Bajo $B=4000$, Successive Halving devolvió la mejor configuración encontrada, `(6,2,3,7,3,0.7)`, con 19 % en búsqueda y 20.7 % en validación, sin señales de sobreajuste. La evaluación privada (24.0 % sobre los 450 datos visibles) confirma que el pipeline de evaluación la reproduce. Su ventaja sobre las demás no es significativa con estos tamaños de muestra.
4. Los fallos dominantes (`keywords`, `copy`) no dependen del prompt. La ganancia disponible está en la interacción `estilo`/`formato`, que pide búsqueda conjunta y no por ranura.

## 8. Segunda Entrega: los tres algoritmos que faltan y sus variantes

Este capítulo cubre la Segunda Entrega del Grupo 1. El equipo tiene un solo integrante. La Tabla 1.1 del documento de la entrega no trae una fila para ese caso, así que se entrega el alcance base del Grupo 1, el de la fila de dos personas: los tres algoritmos que faltan, cada uno con exactamente una variante. La variante adicional sobre el backtracking (§2.5) es solo para equipos de tres personas y no se aplica. La formalización (§2), la prueba de NP-completitud por reducción desde Cobertura Máxima (§3) y el backtracking como referencia exacta (§4.1) son los de la Entrega 1. Aquí se citan y no se vuelven a desarrollar. La solución base (`proyecto_oraculo.ipynb`, §4–§6) no se modificó y sigue ejecutándose.

### 8.1 Biyección declarada

| Algoritmo (Entrega 2) | Variante asignada | Módulo | Casos que la sustentan |
|---|---|---|---|
| Eliminación sucesiva (§2.2) | **Temperatura** 0.0 / 0.3 / 0.7: $\lvert C\rvert$ pasa de 32 768 a 98 304 | `eliminacion.py` | Tabla 2.1 (280 376) y Tabla 2.2 (841 428) |
| Búsqueda local por coordenadas (§2.3) | **Recocido simulado** (metaheurística; la mutación cambia una coordenada) | `busqueda_local.py` | Teorema 2.3.1 contra backtracking; contraejemplo $(A_1,B_1)$ |
| Reparto uniforme del presupuesto (§2.4) | **UCB1** (asignación adaptativa) | `reparto.py` | Proposición 2.4.1; uniforme vs. UCB1 con 200 semillas |

Cada algoritmo recibe exactamente una variante y cada variante se usa una vez. El Successive Halving de la solución base (§4.3: 256 candidatas sorteadas y reutilización de consultas) se conserva sin cambios. La eliminación sucesiva de §8.3 es la versión que pide el documento: parte del conjunto **completo**, usa $n_r=\min(n_0 2^r,n)$ y cuenta $\lvert C_r\rvert\cdot n_r$ consultas por ronda.

### 8.2 El modelo de reglas usado en las tres piezas

**Definición (documento de la entrega, Def. 2.1.1).** La configuración $c$ resuelve la instancia $i$ cuando $R_i\subseteq S(c)$, y $\mathrm{Acc}(c)=\frac1n\lvert\{i: R_i\subseteq S(c)\}\rvert$. Las tres piezas se miden sobre el espacio del repositorio (5 ranuras × 8 opciones, más la temperatura) y sobre las $n=100$ instancias de `busqueda` de `datos_visibles.json`, en el orden de la solución base (barajadas con la semilla 2026). Las 87 de validación y las 263 descartadas no se usan.

**Relación con la Entrega 1.** En §2.1 el evaluador por reglas era $v(a,x_i)=1 \iff \exists (j,d)\in L_i: a_j=d$. Con $\lvert R_i\rvert=1$, $R_i=\{\rho\}$, el modelo nuevo da exactamente eso: $\rho\in S(c)\iff\exists j:\rho\in S_j(c_j)$, es decir, $L_i=\{(j,d):\rho\in S_j(d)\}$. Por eso **la reducción de §3 vive en el caso $\lvert R_i\rvert=1$** del modelo nuevo y la NP-dureza se conserva. Con $\lvert R_i\rvert>1$ el evaluador es un AND de ORs, un circuito de tamaño $O(\sum_i\lvert R_i\rvert\cdot mk)$ que está en $\mathcal F_{\text{gen}}$ (§2.1). Esta pieza no agrega una prueba de dureza: el documento pide no rehacerla.

**Abstracción declarada (`modelo_reglas.py`).** El documento no fija $S(c)$, así que se deriva de forma determinista (semilla 2026) del catálogo real de `oraculo.py`, que se lee con `ast`, sin importarlo:

1. Cada **regla** es un identificador de restricción IFEvalG presente en las 100 instancias de búsqueda (49 reglas). $R_i$ es el conjunto de restricciones de la instancia $i$, con $\bar\ell=\frac1n\sum_i\lvert R_i\rvert=2.45$.
2. Cada familia pertenece a la **superficie** de una ranura, según los comentarios del catálogo: `rol` → prefijo (`first_word`, `copy`, `combination`); `estrategia` → largo (`length_constraints`, `keywords`, `letters`); `formato` → estructura (`detectable_format`, `paragraphs`, `detectable_content`); `estilo` → caracteres (`punctuation`, `change_case`, `language`); `cierre` → sufijo (`last_word`, `startend`, `new`).
3. La opción limpia de cada ranura (`LIMPIA` de `oraculo.py`) satisface todas las reglas de su superficie. Cada opción dañina omite un subconjunto sorteado de su superficie, de tamaño $\lceil f\,\lvert U_j\rvert\rceil$ con $f\sim U[0.3,0.7]$.
4. El 20 % de las reglas (10, sorteadas) no la satisface ninguna opción: son las que el modelo de 1.7B no cumple con ningún prompt.
5. **Temperatura:** $S(c,t)=S(c)\setminus Q(t)$, con $Q(0.0)=\varnothing\subset Q(0.3)\subset Q(0.7)$ (10 % y 25 % de las reglas). Es la versión determinista de "a más temperatura, más formato literal se pierde".

El resultado tiene un óptimo único, `LIMPIA` a temperatura 0.0, con $\mathrm{Acc}^*=0.67$. La media del espacio es $0.154$ con $t=0$ y $0.116$ con las tres temperaturas, y la configuración inicial de la solución base, `(6,0,6,1,3)`, vale $0.29$. El detalle completo (superficie de cada regla, reglas omitidas por opción, reglas perdidas por temperatura) está en `salidas/modelo.json`. **Los números de este capítulo son del modelo de reglas, no del modelo de lenguaje.** Se usan porque correr 280 376 consultas a unos 3.9 s cada una (§4.6) tomaría unos 13 días de GPU.

**Unidad de costo.** Una consulta es la evaluación de una configuración sobre una instancia. Comprobar $R_i\subseteq S(c)$ con máscaras de bits cuesta $O(\lceil 49/64\rceil)=O(1)$ en lugar de $O(\ell)$, pero las deducciones conservan el factor $\ell$ del documento.

**Referencia exacta (`backtracking.py`).** Es el backtracking de §4.1 con poda por cota superior. En el nodo de profundidad $j$, la cota cuenta las instancias cuyas reglas están todas satisfechas por lo ya asignado o por alguna opción de una categoría sin asignar. Si la cota no supera al mejor conocido, se poda. El peor caso sigue siendo $\Theta(n\prod_j k_j)$, pero aquí visita 161 nodos para 32 768 configuraciones y 194 para 98 304. Los tests lo contrastan con la enumeración exhaustiva.

### 8.3 Pieza 1: Eliminación sucesiva y variante de temperatura

**Tamaño de la entrada.** El conjunto explícito $C$ ($\lvert C\rvert=32\,768$ sin la variante y $98\,304$ con ella), el número de instancias $n=100$ y el tamaño inicial de muestra $n_0=1$. El parámetro que crece es $\lvert C\rvert$, porque el algoritmo recorre el conjunto explícito y la variante lo triplica.

**Algoritmo 2.2.1.** En la ronda $r$ cada sobreviviente se evalúa con las $n_r=\min(n_0 2^r,n)$ primeras instancias del orden fijo, y pasa la mejor mitad, $\lvert C_{r+1}\rvert=\lfloor\lvert C_r\rvert/2\rfloor$. **Desempate declarado:** más aciertos y, si empatan, menor índice en el orden lexicográfico del espacio (el de `oraculo.espacio`). El consumo no depende del desempate.

**Número de rondas.** Como $\lfloor\lfloor x/2\rfloor/2\rfloor=\lfloor x/4\rfloor$, se tiene $\lvert C_r\rvert=\lfloor\lvert C\rvert/2^r\rfloor$. Hay ronda $r$ mientras $\lvert C_r\rvert\ge2$, es decir, mientras $\lvert C\rvert/2^r\ge2 \iff r\le\log_2\lvert C\rvert-1$. Por tanto
$$R=\lfloor\log_2\lvert C\rvert\rfloor:\qquad R(32\,768)=15,\qquad R(98\,304)=\lfloor16.58\rfloor=16 .$$
La última ronda evaluada tiene $\lvert C_{R-1}\rvert\in\{2,3\}$, y al conservar la mitad queda una sola configuración.

**Factibilidad.** Sin tope, la última ronda pide $n_0 2^{R-1}$ instancias distintas, así que hace falta $n_0 2^{R-1}\le n$. Aquí $2^{14}=16\,384>100$ y $2^{15}>100$: no se cumple en ninguno de los dos espacios. Sea $r_0=\lfloor\log_2(n/n_0)\rfloor+1=7$ la primera ronda en la que $n_0 2^r>n$. Desde $r_0$ se usa $n_r=n$.

**Consumo con tope.**
$$Q(\lvert C\rvert)=\sum_{r=0}^{r_0-1}\lvert C_r\rvert\,n_0 2^r+n\sum_{r=r_0}^{R-1}\lvert C_r\rvert .$$
Para $\lvert C\rvert=2^{15}$, $\lvert C_r\rvert=2^{15-r}$ y cada ronda sin tope cuesta exactamente $2^{15}$:
$$Q(32\,768)=7\cdot32\,768+100\,(2^8+2^7+\dots+2^1)=229\,376+100\cdot510=\mathbf{280\,376}.$$
Para $\lvert C\rvert=3\cdot2^{15}$, $\lvert C_r\rvert=3\cdot2^{15-r}$ con $r\le15$:
$$Q(98\,304)=7\cdot98\,304+100\cdot3\,(2^8+\dots+2^0)=688\,128+300\cdot511=\mathbf{841\,428}.$$

**Cota general.** Como $\sum_{r\ge r_0}\lvert C_r\rvert\le\lvert C\rvert/2^{r_0-1}$ y $n<n_0 2^{r_0}$, se tiene
$$Q\le\lvert C\rvert\,n_0\,r_0+\frac{2n\lvert C\rvert}{2^{r_0}}<\lvert C\rvert\,n_0\,(r_0+2)=O\!\big(\lvert C\rvert\,n_0\log(n/n_0)\big),$$
y sin tope $Q\le\lvert C\rvert\,n_0\,R=O(\lvert C\rvert\log\lvert C\rvert)$. **Con el tope el consumo es lineal en $\lvert C\rvert$**: por eso $841\,428/280\,376=3.001$, mientras que la cota sin tope crece $1\,572\,864/491\,520=3.2$ veces.

**Cómputo.** Cada ronda evalúa $\lvert C_r\rvert n_r$ consultas de costo $O(\ell)$ y ordena $\lvert C_r\rvert$ puntajes. Por tanto
$$T(\lvert C\rvert,n_0,n)=O\!\big(\ell\,Q(\lvert C\rvert)+\textstyle\sum_r\lvert C_r\rvert\log\lvert C_r\rvert\big)=O\!\big(\ell\,\lvert C\rvert\,n_0\log\min(\lvert C\rvert,n/n_0)+\lvert C\rvert\log\lvert C\rvert\big)$$
(el segundo término se vuelve $O(\lvert C\rvert)$ con selección lineal en lugar de ordenamiento). Con la variante de temperatura, la misma fórmula se aplica con $\lvert C\rvert=8^5\cdot3$: el factor 3 multiplica el consumo y agrega una ronda.

**Caso de control (`python casos_control.py tabla21` y `tabla22`).** La traza por ronda coincide fila a fila con las tablas del documento:

| | $\lvert C\rvert$ | $R$ | Consultas medidas | Cota sin tope $\lvert C\rvert n_0R$ | Exhaustiva $\lvert C\rvert n$ | Ganadora (aciertos) | Óptimo (backtracking) |
|---|---|---|---|---|---|---|---|
| Tabla 2.1 | 32 768 | 15 | **280 376** ✓ | 491 520 | 3 276 800 | `(1,2,0,6,3)`: 64/100 | `(5,2,0,6,3)`: 67/100 |
| Tabla 2.2 | 98 304 | 16 | **841 428** ✓ | 1 572 864 | 9 830 400 | `(1,2,0,6,3,0.0)`: 64/100 | `(5,2,0,6,3,0.0)`: 67/100 |

La eliminación gasta el 8.6 % de la evaluación exhaustiva y devuelve una configuración con el 95.5 % del óptimo. **No encuentra el óptimo, y la traza muestra por qué.** La primera instancia del orden fijo contiene una regla inalcanzable, así que en la ronda 0 ($n_0=1$) las 32 768 configuraciones empatan con 0 aciertos. El desempate declarado conserva entonces la mitad de menor índice (`rol` ≤ 3), y `LIMPIA` (`rol` = 5) cae en la primera ronda. Es el costo de $n_0=1$: la primera ronda descarta la mitad del espacio con una sola consulta por configuración. No se cambió el desempate para forzar otro resultado (§5.2 del documento). La variante de temperatura no cambia la ganadora: en el modelo, la temperatura solo quita reglas.

**Garantía citada: Sequential Halving (Karnin, Koren y Somekh, 2013, Teorema 4.1).** Con presupuesto total $B$, $\lceil\log_2\lvert C\rvert\rceil$ rondas y $\lfloor B/(\lvert S_r\rvert\lceil\log_2\lvert C\rvert\rceil)\rfloor$ muestras por sobreviviente,
$$\Pr[\hat c\ne c^*]\le 3\log_2\lvert C\rvert\cdot\exp\!\Big(-\frac{B}{8H_2\log_2\lvert C\rvert}\Big),\qquad H_2=\max_i\frac{i}{\Delta_{(i)}^2},$$
con los brazos ordenados por $\Delta$ creciente. La versión del documento usa muestras de tamaño $n_02^r$ y no reparte $B$ por igual entre rondas, pero tiene la misma estructura: muestrear y quedarse con la mitad. Las instancias se toman sin reemplazo de un orden barajado, y la desigualdad de Hoeffding vale también para muestreo sin reemplazo (Hoeffding, 1963, §6). Por eso el modelo de brazos Bernoulli con $p_c=\mathrm{Acc}(c)$ es el marco en que se comparan las dos cotas.

**Comparación con el reparto uniforme para el mismo $B$.** El uniforme con el mismo $B$ asigna $m=\lfloor B/\lvert C\rvert\rfloor$ a cada configuración, y su cota es la Proposición 2.4.1 (§8.5): $\Pr[\hat c\notin\text{óptimos}]\le\sum_{\Delta_c>0}e^{-m\Delta_c^2}$.

| Conjunto | $B$ | $m$ uniforme | $H_2$ | Cota de Karnin | Cota uniforme |
|---|---|---|---|---|---|
| 32 768 configuraciones | 280 376 | 8 | 82 588 | 43.7 | 4 530 |
| 98 304 configuraciones | 841 428 | 8 | 229 043 | 48.4 | 9 820 |

Con el $B$ de las tablas **las dos cotas son vacías** (mayores que 1). Hay miles de configuraciones a menos de 0.05 del óptimo, y con 8 muestras ninguna desigualdad de concentración las separa. La de Karnin es dos órdenes de magnitud menor, porque depende de $H_2$ y no de la suma sobre las 32 767 subóptimas. En el subconjunto declarado de 64 configuraciones de §8.5:

| $B$ | 1 024 | 4 096 | 8 192 | 16 384 | 32 768 | 65 536 | 131 072 |
|---|---|---|---|---|---|---|---|
| Cota de Karnin | 17.4 | 15.6 | 13.5 | 10.1 | 5.69 | 1.80 | **0.18** |
| Cota uniforme | 23.3 | 3.83 | 1.02 | **0.131** | 0.004 | 0.000 | 0.000 |

En este conjunto la cota uniforme se vuelve informativa antes: hay pocas configuraciones, la brecha mínima $\Delta=0.11$ es grande y la constante 8 con el factor $\log_2\lvert C\rvert$ de Karnin pesan más que su ventaja. La ventaja de la eliminación sucesiva aparece cuando $\lvert C\rvert$ es grande y las brechas son heterogéneas, el régimen de las tablas: allí el uniforme necesita $m\gtrsim\ln\lvert C\rvert/\Delta_{\min}^2$ por configuración, mientras que la eliminación descarta pronto las malas. En la práctica, la gráfica de §8.5 muestra que Sequential Halving supera al uniforme en frecuencia de acierto en todos los $B$ hasta 8 192, aunque su cota sea peor.

**Medición (`python casos_control.py eliminacion_tiempos`).** Siete tamaños: subconjuntos de 1 024 a 32 768 configuraciones sorteados con semilla fija, más el espacio completo de 98 304. En los siete, las consultas medidas coinciden exactamente con $Q(\lvert C\rvert)$. El tiempo se ajusta a $t=\alpha R+\beta Q$, donde $\alpha$ es el costo fijo de numpy por ronda y $\beta$ el de cada consulta: $t\approx1.18\cdot10^{-5}R+1.17\cdot10^{-8}Q$ s, con $R^2=0.954$.

<img src="salidas/eliminacion_tiempos.png" style="width:100%">
<p class="pie"><b>Figura 3.</b> <code>salidas/eliminacion_tiempos.png</code>: (izq.) consultas medidas frente a la fórmula con tope y a la cota sin tope (log-log); (der.) tiempo (mínimo de 7) frente a α·R + β·Q(|C|).</p>

### 8.4 Pieza 2: Búsqueda local por coordenadas y recocido simulado

**Tamaño de la entrada.** $m=5$ categorías, $K=8$ opciones, $n=100$ instancias con $\bar\ell=2.45$ reglas cada una, el tope de pasadas $I$ y, en el recocido, el número de evaluaciones $E$. Se fija $t=0.0$: la temperatura es la variante de la Pieza 1, no de esta.

**Búsqueda local (Algoritmo 2.3.1).** Para cada categoría se fijan las demás y se evalúan sus $K$ opciones. Se conserva la mejor; si la vigente empata con la mejor, no se mueve. Una pasada recorre las $m$ categorías. El proceso termina tras una pasada sin mejora o tras $I$ pasadas. Cada evaluación de $\mathrm{Acc}$ recorre las $n$ instancias y comprueba $\lvert R_i\rvert\le\ell$ reglas:
$$T_{\text{BL}}(m,K,n,\ell,I)=\underbrace{(1+I\,mK)}_{\text{evaluaciones}}\cdot O(n\ell)=O(I\,m\,K\,n\,\ell).$$
Toda pasada que no es la última sube estrictamente los aciertos, que están en $\{0,\dots,n\}$. Por tanto $I\le n+1$ y, sin tope, $T_{\text{BL}}=O(mKn^2\ell)$. En el repositorio, desde la configuración inicial de la solución base `(6,0,6,1,3)` (29/100), converge en **2 pasadas y 81 evaluaciones** $=1+2\cdot40$ al óptimo `(5,2,0,6,3)` con 67/100. En este modelo las superficies no se solapan, de modo que el óptimo coincide con el óptimo por coordenadas.

**Recocido simulado (Def. 2.3.1).** Cada paso elige una categoría al azar y le asigna otra opción, también al azar: la mutación cambia **una** coordenada. Toda mejora se acepta, y un empeoramiento $\Delta<0$ (en instancias) con probabilidad $e^{\Delta/\tau}$. La temperatura baja geométricamente, $\tau_k=\tau_0(\tau_f/\tau_0)^{k/E}$, con $\tau_0=2$ y $\tau_f=0.05$. El paro es tras $E$ evaluaciones, y se devuelve la mejor configuración vista. Cada paso cuesta $O(K)$ para sortear la opción y $O(n\ell)$ para evaluarla:
$$T_{\text{RS}}(E,n,\ell,K)=(E+1)\cdot O(n\ell+K)=O(E\,n\,\ell).$$
Se fijaron $E=400$ en el repositorio, $E=20mK$ en el experimento del teorema y $E=100$ en el contraejemplo, con semilla 2026. **Comparación de $T$:** la búsqueda local gasta $mK=40$ evaluaciones por pasada y se detiene sola. El recocido gasta lo que se le fije: es un presupuesto, no un criterio de convergencia. Con el mismo costo por evaluación, $O(n\ell)$, el cociente de tiempos es el cociente de evaluaciones.

**Teorema 2.3.1 aplicado (`python casos_control.py teorema231`).** Si $\lvert R_i\rvert=1$, $f(X)=\lvert\{i: R_i\subseteq\bigcup_{(j,d)\in X}S_j(d)\}\rvert$ es una función de cobertura y, por tanto, monótona y submodular. "Una opción por categoría" define los independientes de un matroide de partición. Por Fisher, Nemhauser y Wolsey (1978), la pasada voraz desde ninguna opción elegida garantiza $f\ge\mathrm{OPT}/2$. El mismo trabajo da la cota $1/2$ para los óptimos locales del intercambio de un elemento, que son exactamente los puntos donde se detiene la búsqueda por coordenadas. Experimento: instancias sintéticas del modelo de reglas con $\lvert R_i\rvert=1$ (24 reglas, 40 instancias, cada opción cubre de 2 a 5 reglas; 20 semillas por tamaño), más el modelo del repositorio con cada instancia reducida a su primera regla. El óptimo lo da el backtracking.

| Tamaño | $\lvert C\rvert$ | Nodos BT (media) | ms BT | Voraz: mín. $f/\mathrm{OPT}$ | Local: mín. (media) | Recocido: mín. (media) |
|---|---|---|---|---|---|---|
| $m=3,K=4$ | 64 | 67 | 0.2 | 0.923 | 0.840 (0.990) | 0.957 (0.996) |
| $m=4,K=4$ | 256 | 163 | 0.5 | 0.733 | 0.897 (0.985) | 0.960 (0.998) |
| $m=5,K=4$ | 1 024 | 424 | 1.4 | 0.793 | 0.800 (0.961) | 0.968 (0.998) |
| $m=4,K=6$ | 1 296 | 1 008 | 2.9 | 0.813 | 0.862 (0.982) | 0.897 (0.986) |
| $m=5,K=6$ | 7 776 | 3 591 | 10.5 | 0.811 | 0.829 (0.934) | 0.970 (0.996) |
| $m=5,K=8$ | 32 768 | 10 350 | 30 | 0.838 | 0.875 (0.956) | 0.912 (0.978) |
| $m=6,K=8$ | 262 144 | 48 959 | 225 | 0.838 | 0.846 (0.944) | 0.946 (0.985) |
| repositorio, $\lvert R_i\rvert=1$ | 32 768 | 177 | 1.4 | 1.000 | 1.000 | 1.000 |

En las 141 instancias, el voraz y la búsqueda local quedan por encima de $\mathrm{OPT}/2$, como predice el teorema. La peor razón observada es 0.733, holgadamente sobre la cota. El recocido mejora la media en todos los tamaños. El backtracking termina en todos ellos, pero sus nodos crecen con $\prod_j k_j$: es la referencia, no un método para el espacio con temperatura y $n$ grande.

**Contraejemplo (`python casos_control.py contraejemplo`).** Hay dos categorías, $A=\{A_1,A_2\}$ y $B=\{B_1,B_2\}$, y cada opción satisface su propia regla. Una instancia exige $\{a_1,b_1\}$ y otras $q$ exigen $\{a_2,b_2\}$. Desde $(A_1,B_1)$, que vale 1, los dos vecinos $(A_2,B_1)$ y $(A_1,B_2)$ valen 0, así que la búsqueda local no se mueve. El óptimo $(A_2,B_2)$ vale $q$ y exige cambiar las dos coordenadas a la vez.

| $q$ | 2 | 3 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| Búsqueda local se detiene en | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| Recocido alcanza (semilla 2026) | 2 | 3 | 5 | 10 | 20 | 50 | 100 |
| Recocido: semillas que llegan a $q$ (de 100) | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Óptimo (backtracking) | 2 | 3 | 5 | 10 | 20 | 50 | 100 |

La traza guardada muestra el mecanismo. En el paso 1 el recocido acepta $(A_2,B_1)$ con $\Delta=-1$, porque $e^{-1/2}\approx0.61$. En el paso 5 propone $(A_2,B_2)$ desde $(A_1,B_2)$ y la acepta con $\Delta=+q$. La razón de la búsqueda local es $1/q\to0$: **con $\lvert R_i\rvert>1$ la garantía de 1/2 desaparece**, y el recocido la recupera en este caso porque acepta pasar por un valle de profundidad 1.

**Medición (`python casos_control.py busqueda_tiempos`).** Hay cinco tamaños, $n\in\{20,40,60,80,100\}$ (prefijos del orden fijo). La búsqueda local se mide con una pasada (41 evaluaciones) y el recocido con $E=400$. Se reporta el mínimo de 15 lotes. A evaluaciones fijas, la fórmula deducida predice $t=\text{evaluaciones}\cdot(c_0+c_1 n)$, una recta en $n$:

| | Ajuste | $R^2$ |
|---|---|---|
| Búsqueda local (41 evaluaciones) | $t\approx5.25\cdot10^{-5}+4.41\cdot10^{-6}\,n$ s | 0.9985 |
| Recocido ($E+1=401$) | $t\approx1.18\cdot10^{-3}+4.21\cdot10^{-5}\,n$ s | 0.9941 |

El cociente de pendientes, $4.21\cdot10^{-5}/4.41\cdot10^{-6}=9.5$, coincide con el cociente de evaluaciones, $401/41=9.8$, como predicen las dos funciones de eficiencia.

<img src="salidas/busqueda_tiempos.png" style="width:100%">
<p class="pie"><b>Figura 4.</b> <code>salidas/busqueda_tiempos.png</code>: tiempo frente a n para una pasada de la búsqueda local y para el recocido con E = 400, con su recta teórica.</p>

### 8.5 Pieza 3: Reparto uniforme y UCB1

**Tamaño de la entrada.** El conjunto explícito $C$ y el presupuesto $B$. Esta pieza no se analiza con NP-dureza: con $C$ explícito el cómputo es polinomial y el recurso escaso son las consultas. La NP-dureza del Grupo 1 sigue siendo la de §3. El oráculo ruidoso (Def. 2.4.1) es el modelo de reglas con $p_c=\mathrm{Acc}(c)$: cada consulta toma una instancia de búsqueda al azar y responde si $c$ la resuelve.

**Proposición 2.4.1 (deducción).** Sea $c^*$ óptima y $\Delta_c=p_{c^*}-p_c$. Con $m=\lfloor B/\lvert C\rvert\rfloor$ consultas por configuración, $\hat c$ no es óptima solo si alguna $c$ con $\Delta_c>0$ cumple $\hat p_c\ge\hat p_{c^*}$. Fijada $c$,
$$\hat p_c-\hat p_{c^*}=\sum_{k=1}^{m}\frac{X_{c,k}}{m}+\sum_{k=1}^{m}\frac{-X_{c^*,k}}{m},$$
una suma de $2m$ variables independientes, cada una en un intervalo de longitud $1/m$, con media $-\Delta_c$. La desigualdad de Hoeffding (1963, Teorema 2) da
$$\Pr\big[\hat p_c-\hat p_{c^*}\ge0\big]=\Pr\big[(\hat p_c-\hat p_{c^*})+\Delta_c\ge\Delta_c\big]\le\exp\!\Big(-\frac{2\Delta_c^2}{2m\cdot(1/m)^2}\Big)=e^{-m\Delta_c^2}.$$
Por la cota de la unión sobre las $c$ con $\Delta_c>0$,
$$\Pr[\hat c\notin\text{óptimos}]\le\sum_{c:\Delta_c>0}e^{-m\Delta_c^2}.$$
La cota cuenta los empates como error, así que vale para cualquier regla de desempate.

**Funciones de eficiencia.**

- *Reparto uniforme (Alg. 2.4.1):* $\lvert C\rvert m\le B$ consultas de costo $O(1)$, $\lvert C\rvert$ estimaciones y un argmax: $T_U(\lvert C\rvert,B)=O(B+\lvert C\rvert)$.
- *UCB1 directo (Def. 2.4.2):* $\lvert C\rvert$ consultas iniciales (exige $B\ge\lvert C\rvert$). En cada uno de los $B-\lvert C\rvert$ pasos siguientes se recalculan los $\lvert C\rvert$ índices $\hat p_c+\sqrt{2\ln t/n_c}$, porque todos dependen de $t$, y se toma el máximo: $T_{\text{UCB}}(\lvert C\rvert,B)=\lvert C\rvert+(B-\lvert C\rvert)\cdot O(\lvert C\rvert)=O(B\,\lvert C\rvert)$.
- *Tamaño completo:* con $\lvert C\rvert=32\,768$, el uniforme cuesta $O(B+32\,768)$ y UCB1 necesita $B\ge32\,768$ solo para inicializarse; con $B=10^6$ serían $3.3\cdot10^{10}$ cálculos de índice. Por eso la gráfica usa un subconjunto declarado y la deducción de $T$ se hace con el tamaño completo, como permite el documento.

**Por qué la garantía de UCB1 no es una probabilidad de elegir $c^*$ (Auer, Cesa-Bianchi y Fischer, 2002, Teorema 1).** Para recompensas en $[0,1]$, tras $T$ jugadas,
$$\mathbb E[\text{arrepentimiento acumulado}]=\sum_{c:\Delta_c>0}\Delta_c\,\mathbb E[n_c(T)]\le\Big[8\sum_{c:\Delta_c>0}\frac{\ln T}{\Delta_c}\Big]+\Big(1+\frac{\pi^2}{3}\Big)\sum_c\Delta_c .$$
El enunciado acota cuántas veces se consulta, **en promedio**, cada configuración subóptima a lo largo de todo el proceso ($\mathbb E[n_c(T)]\le 8\ln T/\Delta_c^2+1+\pi^2/3$). Mide la pérdida de *haber consultado* malas configuraciones mientras se aprendía. No dice nada de la configuración que se recomienda al agotar $B$, que ni siquiera forma parte del algoritmo analizado. Para convertirlo en una probabilidad de identificación habría que usar Markov sobre $n_c(T)$, y eso solo da un decaimiento polinomial en $T$, no exponencial como el de la Proposición 2.4.1. Bubeck, Munos y Stoltz (2009) muestran que ese compromiso es inevitable: un algoritmo con arrepentimiento acumulado logarítmico no puede tener arrepentimiento simple que decaiga exponencialmente. La garantía clásica de UCB1 es, por tanto, sobre el arrepentimiento acumulado, no sobre $\Pr[\hat c=c^*]$.

**Experimento (`python casos_control.py bandidos`).** El subconjunto declarado son las 64 configuraciones con `rol`, `estrategia` y `formato` limpios y `estilo` × `cierre` libres, a $t=0$. Su $p^*=0.67$ es único (`LIMPIA`), le siguen dos de $0.56$ y una de $0.54$, y la brecha mínima es $\Delta=0.11$. Hay 10 presupuestos, $B=64\cdot2^k$ ($k=0,\dots,9$), y **200 repeticiones** con semillas distintas `[2026, B, k]`. Las dos variantes se comparan sobre el mismo $B$. La salida de UCB1 es $\hat c=\arg\max\hat p_c$, la misma regla que el uniforme; la configuración más consultada da casi lo mismo y queda en el JSON. Sequential Halving se grafica solo como referencia para la Pieza 1.

| $B$ | 128 | 256 | 512 | 1 024 | 2 048 | 4 096 | 8 192 | 16 384 | 32 768 |
|---|---|---|---|---|---|---|---|---|---|
| Uniforme: frecuencia de $c^*$ | 0.000 | 0.035 | 0.090 | 0.265 | 0.400 | 0.700 | 0.935 | 0.995 | 1.000 |
| UCB1: frecuencia de $c^*$ | 0.010 | 0.090 | 0.280 | 0.445 | 0.710 | 0.945 | 1.000 | 1.000 | 1.000 |
| Cota uniforme $1-\sum e^{-m\Delta^2}$ | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.869 | 0.996 |
| Uniforme: arrepentimiento simple | 0.236 | 0.219 | 0.187 | 0.130 | 0.093 | 0.040 | 0.008 | 0.0005 | 0 |
| UCB1: arrepentimiento simple | 0.228 | 0.193 | 0.128 | 0.086 | 0.040 | 0.007 | 0 | 0 | 0 |

**Contraste con la cota.** La frecuencia observada del uniforme nunca queda por debajo de la cota, como debe ser. La cota es muy conservadora: es vacía hasta $B=8\,192$ ($m=128$), donde el uniforme ya acierta el 93.5 %, porque suma 63 términos de Hoeffding y Hoeffding ignora que la varianza de una Bernoulli con $p\approx0.6$ es $0.24$ y no $1/4$ del rango al cuadrado. UCB1 acierta más que el uniforme en todos los $B\ge128$ y llega al 100 % en $B=8\,192$, cuando el uniforme necesita $32\,768$. Esto no se deduce de su teorema: UCB1 concentra las consultas en las configuraciones cercanas al óptimo, que son justamente las que hay que separar. A cambio cuesta $O(B\lvert C\rvert)$ en lugar de $O(B+\lvert C\rvert)$, y no ofrece una cota de identificación como la Proposición 2.4.1.

<img src="salidas/bandidos.png" style="width:100%">
<p class="pie"><b>Figura 5.</b> <code>salidas/bandidos.png</code>: frecuencia de elegir c* (con la cota inferior del uniforme, en gris) y arrepentimiento simple promedio, para 10 valores de B y 200 semillas, |C| = 64.</p>

**Medición (`python casos_control.py reparto_tiempos`).** Las dos implementaciones directas se miden con cinco valores de $B$ ($\lvert C\rvert=64$) y cinco de $\lvert C\rvert$ ($B=4096$; configuraciones sorteadas de las 32 768 con semilla fija). Los ajustes por mínimos cuadrados son:

| | En función de $B$ | En función de $\lvert C\rvert$ |
|---|---|---|
| Uniforme, $a(B+\lvert C\rvert)$ | $a=4.98\cdot10^{-7}$, $R^2=0.998$ | $a=5.20\cdot10^{-7}$, error máx. 9 % |
| UCB1, $a\,B\lvert C\rvert$ | $a=2.68\cdot10^{-7}$, $R^2=0.996$ | $a=2.45\cdot10^{-7}$, $R^2=0.998$ |

Con $B=4096\gg\lvert C\rvert\le256$, el tiempo del uniforme casi no cambia con $\lvert C\rvert$ (2.0 → 2.5 ms), como predice $O(B+\lvert C\rvert)$. Su $R^2$ en esa serie (0.43) es bajo solo porque la variación es mínima; el error relativo máximo es del 9 %. El tiempo de UCB1 crece linealmente en ambos ejes, como predice $O(B\lvert C\rvert)$.

<img src="salidas/reparto_tiempos.png" style="width:100%">
<p class="pie"><b>Figura 6.</b> <code>salidas/reparto_tiempos.png</code>: tiempo del reparto uniforme y de UCB1 (directo) frente a B y a |C|, en escala log, con sus funciones teóricas en gris.</p>

### 8.6 Resumen de la Segunda Entrega

| Pieza | Tamaño | $T$ deducido | Argumento | Control / medición |
|---|---|---|---|---|
| Eliminación sucesiva | $\lvert C\rvert=32\,768$ | $Q=\sum_r\lvert C_r\rvert\min(n_02^r,n)=O(\lvert C\rvert n_0\log(n/n_0))$ | Karnin et al. (2013) vs. Prop. 2.4.1 | 280 376 ✓; $R^2=0.954$ |
| + temperatura | $\lvert C\rvert=98\,304$ | ídem, $R=16$ | ídem | 841 428 ✓ |
| Búsqueda local | $m=5,K=8,n,\ell,I$ | $O(I\,mK\,n\ell)$ | Teorema 2.3.1 (≥ 1/2; peor observado 0.733); contraejemplo: 1 | $R^2=0.9985$ |
| + recocido simulado | $E,n,\ell$ | $O(E\,n\ell)$ | Contraejemplo: alcanza $q$ en 100/100 semillas | $R^2=0.994$ |
| Reparto uniforme | $\lvert C\rvert,B$ | $O(B+\lvert C\rvert)$ | Prop. 2.4.1 (Hoeffding + unión) | $R^2=0.998$ |
| + UCB1 | $\lvert C\rvert,B$ | $O(B\lvert C\rvert)$ | Auer et al. (2002): arrepentimiento acumulado | $R^2\ge0.996$ |

Todo se reproduce con `python casos_control.py todo` (unos 25 s, sin GPU), que termina con código 1 si algún control no da el número del documento. Las salidas, con parámetros, semillas, traza, tiempo y entorno, quedan en `salidas/`, y `python tests/probar_entrega2.py` verifica los controles.

## Referencias

Auer, P., Cesa-Bianchi, N. y Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. *Machine Learning*, 47(2–3), 235–256. · Bubeck, S., Munos, R. y Stoltz, G. (2009). Pure exploration in multi-armed bandits problems. *Algorithmic Learning Theory (ALT)*, 23–37. · Cormen et al., *Introduction to Algorithms*, 4.ª ed., cap. 34. · Feige (1998), *A threshold of ln n for approximating set cover*, JACM. · Fisher, M. L., Nemhauser, G. L. y Wolsey, L. A. (1978). An analysis of approximations for maximizing submodular set functions—II. *Mathematical Programming Study*, 8, 73–87. · Garey y Johnson (1979), *Computers and Intractability*. · Hoeffding, W. (1963). Probability inequalities for sums of bounded random variables. *JASA*, 58(301), 13–30. · Jamieson y Talwalkar (2016), *Non-stochastic best arm identification and hyperparameter optimization*. · Karnin, Z., Koren, T. y Somekh, O. (2013). Almost optimal exploration in multi-armed bandits. *ICML*, 1238–1246. · Kirkpatrick, Gelatt y Vecchi (1983), *Optimization by simulated annealing*. · Wilson (1927), *Probable inference, the law of succession, and statistical inference*. · Zhou et al. (2023), *Instruction-Following Evaluation for Large Language Models* (IFEval).
