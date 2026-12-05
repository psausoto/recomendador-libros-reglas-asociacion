"""Recomendación de libros basada en reglas de asociación.

Proyecto final · Inteligencia Artificial y su Ética · Actividad 25 (Tema 4.5)
Pablo Sau Soto · M90330379 · Maestría en IA, TecNM – Instituto Tecnológico de Hermosillo

Versión script del cuaderno PSS_Proyecto_Act25_Recomendador_Libros.ipynb.
Las figuras se guardan como PNG y se muestran en ventanas (cerrar cada ventana para continuar).
"""


# # Recomendación de libros basada en reglas de asociación
#
# **Proyecto final · Inteligencia Artificial y su Ética · Actividad 25 (Tema 4.5, Minería de datos)**
# Pablo Sau Soto · No. de control M90330379 · Maestría en Inteligencia Artificial, TecNM – Instituto Tecnológico de Hermosillo
#
# **Contexto.** Una librería en línea quiere recomendar libros según lo que el cliente tiene en su carrito.
#
# **Desafío (consigna):**
# 1. *Análisis de compras:* descubrir qué libros se compran juntos.
# 2. *Sistema de recomendación:* sugerir libros a partir del carrito actual.
# 3. *Evaluación:* medir la efectividad de las recomendaciones.
#
# **Enfoques comparados.**
# - Para descubrir los patrones: **Apriori** y **FP-Growth** (Tema 4.5).
# - Para recomendar: **reglas de asociación** frente a una **referencia de popularidad** (recomendar los libros más vendidos).


# ## 1. Bibliotecas

import time
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

SEMILLA = 42                 # para que los resultados se puedan repetir
rng = np.random.default_rng(SEMILLA)
pd.set_option("display.max_colwidth", 60)


# ## 2. Datos
#
# Se usa el conjunto público **goodbooks-10k** (Zając, 2017): 10,000 libros de Goodreads y cerca de 6 millones de
# calificaciones de 1 a 5 estrellas de 53,424 usuarios. No existen datos públicos de compras de una librería, así que
# **se considera que un usuario «compró» un libro cuando lo calificó con 4 o 5 estrellas** (le gustó lo suficiente
# como para recomendarlo). Esta suposición se discute en el reporte como limitación.
#
# Si los archivos no están en la carpeta `datos/`, la celda los descarga del repositorio original.

URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/"
DATOS = Path("datos"); DATOS.mkdir(exist_ok=True)
for archivo in ("books.csv", "ratings.csv"):
    if not (DATOS / archivo).exists():
        print("Descargando", archivo, "...")
        urlretrieve(URL + archivo, DATOS / archivo)

libros = pd.read_csv(DATOS / "books.csv")
calif = pd.read_csv(DATOS / "ratings.csv")
print(f"Libros: {len(libros):,} · Calificaciones: {len(calif):,} · Usuarios: {calif.user_id.nunique():,}")
calif.head()


# ## 3. Preprocesamiento
#
# 1. **Compras:** solo calificaciones de 4 o 5 estrellas.
# 2. **Catálogo:** los 300 libros con más calificaciones. Con 10,000 títulos casi ningún par de libros alcanza un
#    soporte útil y el algoritmo se vuelve muy lento; una librería también concentra sus recomendaciones en su catálogo activo.
# 3. **Canastas:** se agrupan los libros de cada usuario y se conservan los usuarios con al menos 3 libros
#    (se necesitan al menos 2 en el carrito y 1 oculto para evaluar).
# 4. **División:** 80 % de los usuarios para descubrir las reglas (entrenamiento) y 20 % para evaluarlas (prueba).
#    Se divide por usuario para que el modelo nunca vea las compras de las personas con las que se evalúa.
# 5. **Codificación one-hot** con `TransactionEncoder`, el formato que piden Apriori y FP-Growth.

N_CATALOGO = 300
catalogo = calif.book_id.value_counts().index[:N_CATALOGO]
compras = calif[(calif.rating >= 4) & (calif.book_id.isin(catalogo))]

canastas = compras.groupby("user_id").book_id.apply(list)
canastas = canastas[canastas.str.len() >= 3]

usuarios = canastas.index.to_numpy().copy()
rng.shuffle(usuarios)
corte = int(0.8 * len(usuarios))
entrena, prueba = canastas.loc[usuarios[:corte]], canastas.loc[usuarios[corte:]]

codificador = TransactionEncoder()
X = pd.DataFrame(codificador.fit_transform(entrena.tolist()), columns=codificador.columns_)

# títulos cortos para mostrar resultados
titulo = libros.set_index("book_id")["title"].str.replace(r"\s*\(.*\)", "", regex=True).str.slice(0, 45)
nombres = lambda conjunto: ", ".join(titulo[i] for i in conjunto)

print(f"Compras (calificación ≥ 4): {len(compras):,}")
print(f"Canastas: {len(canastas):,}  →  entrenamiento {len(entrena):,} · prueba {len(prueba):,}")
print(f"Matriz one-hot de entrenamiento: {X.shape[0]:,} canastas × {X.shape[1]} libros")
print(f"Libros por canasta: media {canastas.str.len().mean():.1f}, mediana {canastas.str.len().median():.0f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
canastas.str.len().clip(upper=100).hist(bins=40, ax=ax[0], color="#4C72B0")
ax[0].set_title("Libros por canasta (truncado en 100)"); ax[0].set_xlabel("Libros"); ax[0].set_ylabel("Usuarios")
soporte_libro = X.mean().sort_values(ascending=False)
ax[1].plot(range(1, len(soporte_libro) + 1), soporte_libro.values, color="#DD8452")
ax[1].set_title("Soporte de cada libro (ordenado)"); ax[1].set_xlabel("Posición del libro"); ax[1].set_ylabel("Soporte")
plt.tight_layout(); plt.savefig("fig_exploracion.png", dpi=150); plt.show()

pd.DataFrame({"Libro": [titulo[i] for i in soporte_libro.index[:10]],
              "Soporte": soporte_libro.values[:10].round(3)})


# ## 4. Análisis de compras: Apriori frente a FP-Growth
#
# Las **reglas de asociación** tienen la forma «si el carrito tiene A, también tendrá B» y se miden con:
#
# - **Soporte:** proporción de canastas que contienen A y B juntos.
# - **Confianza:** de las canastas que tienen A, qué proporción también tiene B.
# - **Lift:** cuántas veces más probable es B cuando está A que en general (lift > 1 indica una asociación real).
#
# Primero se buscan los **conjuntos frecuentes** con los dos algoritmos del Tema 4.5 y se compara su tiempo.

SOPORTE_MIN = 0.03
resultados = {}
for nombre, algoritmo in (("Apriori", apriori), ("FP-Growth", fpgrowth)):
    inicio = time.perf_counter()
    frecuentes = algoritmo(X, min_support=SOPORTE_MIN, use_colnames=True, max_len=3)
    resultados[nombre] = (frecuentes, time.perf_counter() - inicio)

iguales = set(resultados["Apriori"][0].itemsets) == set(resultados["FP-Growth"][0].itemsets)
tabla_alg = pd.DataFrame({"Conjuntos frecuentes": [len(f) for f, _ in resultados.values()],
                          "Tiempo (s)": [round(t, 1) for _, t in resultados.values()]},
                         index=resultados.keys())
print("¿Encontraron exactamente los mismos conjuntos?", iguales)
print(tabla_alg)

frecuentes = resultados["FP-Growth"][0]
reglas = association_rules(frecuentes, metric="confidence", min_threshold=0.3)
reglas = reglas[["antecedents", "consequents", "support", "confidence", "lift"]]
print(f"Reglas con confianza ≥ 0.3: {len(reglas):,} · lift medio {reglas.lift.mean():.2f} · "
      f"reglas con lift > 1: {(reglas.lift > 1).mean():.0%}")

def tabla_reglas(r, n=10):
    return pd.DataFrame({"Si el carrito tiene": r.antecedents.map(nombres).values[:n],
                         "Recomendar": r.consequents.map(nombres).values[:n],
                         "Soporte": r.support.round(3).values[:n],
                         "Confianza": r.confidence.round(2).values[:n],
                         "Lift": r.lift.round(2).values[:n]})

print(tabla_reglas(reglas.sort_values("lift", ascending=False)))


# Las reglas con mayor lift son **libros de la misma saga**: quien leyó dos tomos de una serie casi siempre
# leyó el siguiente. Son reglas correctas, pero poco útiles para descubrir libros nuevos. La siguiente celda lo
# mide y muestra las reglas más fuertes entre libros que **no** son de la misma serie:

serie = libros.set_index("book_id")["title"].str.extract(r"\(([^,#]+)")[0].str.strip()
def misma_serie(fila):
    s = {serie.get(i) for i in fila.antecedents | fila.consequents}
    return len(s) == 1 and None not in s and not pd.isna(next(iter(s)))

reglas["misma_serie"] = reglas.apply(misma_serie, axis=1)
por_lift = reglas.sort_values("lift", ascending=False)
for n in (20, 50, 100):
    print(f"De las {n} reglas con mayor lift, {por_lift.head(n).misma_serie.mean():.0%} son de una misma saga")
print(f"En el total de reglas: {reglas.misma_serie.mean():.0%}")
print(tabla_reglas(reglas[~reglas.misma_serie].sort_values("lift", ascending=False)))

fig, ax = plt.subplots(figsize=(7, 5))
p = ax.scatter(reglas.support, reglas.confidence, c=reglas.lift, cmap="viridis", s=8, alpha=0.7)
plt.colorbar(p, label="Lift")
ax.set_xlabel("Soporte"); ax.set_ylabel("Confianza"); ax.set_title("Reglas de asociación encontradas")
plt.tight_layout(); plt.savefig("fig_reglas.png", dpi=150); plt.show()


# ## 5. Sistema de recomendación
#
# Dado un carrito, el sistema busca las reglas cuyo antecedente está **completamente** en el carrito y recomienda
# los consecuentes que el cliente aún no tiene. Se prueban dos formas de ordenarlos:
#
# - **Por confianza:** primero los libros con mayor probabilidad de compra dado el carrito.
# - **Por lift:** primero los libros cuya compra *aumenta más* respecto a lo normal, aunque sean menos populares.
#
# Como referencia se usa la **popularidad**: recomendar los libros más comprados que no estén en el carrito.

def preparar_reglas(r):
    return [(set(a), list(c), cf, lf) for a, c, cf, lf in
            zip(r.antecedents, r.consequents, r.confidence, r.lift)]

LISTA_REGLAS = preparar_reglas(reglas)
POPULARES = soporte_libro.index.tolist()

def recomendar_reglas(carrito, k=5, orden="confianza"):
    puntaje = {}
    for antecedente, consecuente, confianza, lift in LISTA_REGLAS:
        if antecedente <= carrito:
            valor = confianza if orden == "confianza" else lift
            for libro in consecuente:
                if libro not in carrito:
                    puntaje[libro] = max(puntaje.get(libro, 0), valor)
    return sorted(puntaje, key=puntaje.get, reverse=True)[:k]

def recomendar_reglas_lift(carrito, k=5):
    return recomendar_reglas(carrito, k, orden="lift")

def recomendar_popularidad(carrito, k=5):
    return [libro for libro in POPULARES if libro not in carrito][:k]


# ## 6. Evaluación
#
# Para cada usuario de **prueba** (que el sistema nunca vio) se oculta un libro al azar y se pone en el carrito hasta
# 5 de los demás. La recomendación **acierta** si el libro oculto aparece entre las *k* sugerencias.
#
# - **Tasa de acierto@k (hit rate):** proporción de usuarios con acierto.
# - **Cobertura de usuarios:** proporción de carritos para los que el método da al menos una recomendación.
# - **Cobertura del catálogo:** cuántos libros distintos llega a recomendar el método (diversidad).
# - **Sesgo de popularidad:** qué proporción de las recomendaciones son los 20 libros más populares.

def evaluar(metodo, canastas_prueba, k, max_carrito=5, semilla=SEMILLA):
    gen = np.random.default_rng(semilla)
    aciertos = con_recomendacion = 0
    recomendados = set(); populares = 0
    top20 = set(POPULARES[:20])
    for libros_usuario in canastas_prueba:
        libros_usuario = list(libros_usuario); gen.shuffle(libros_usuario)
        oculto, carrito = libros_usuario[-1], set(libros_usuario[:-1][:max_carrito])
        sugerencias = metodo(carrito, k)
        aciertos += oculto in sugerencias
        con_recomendacion += len(sugerencias) > 0
        recomendados.update(sugerencias)
        populares += len(set(sugerencias) & top20) / max(1, len(sugerencias))
    n = len(canastas_prueba)
    return aciertos / n, con_recomendacion / n, len(recomendados), populares / n

muestra = prueba.sample(3000, random_state=SEMILLA)
filas = []
for k in (5, 10):
    for nombre, metodo in (("Reglas (confianza)", recomendar_reglas), ("Reglas (lift)", recomendar_reglas_lift),
                           ("Popularidad", recomendar_popularidad)):
        acierto, cobertura, catalogo_rec, pop = evaluar(metodo, muestra, k)
        filas.append({"Método": nombre, "k": k, "Acierto@k": round(acierto, 3),
                      "Cobertura de usuarios": f"{cobertura:.1%}", "Libros distintos recomendados": catalogo_rec,
                      "% entre los 20 más populares": f"{pop:.0%}"})
evaluacion = pd.DataFrame(filas)
print(evaluacion)

pivote = evaluacion.pivot(index="k", columns="Método", values="Acierto@k")
pivote = pivote[["Popularidad", "Reglas (confianza)", "Reglas (lift)"]]
ax = pivote.plot(kind="bar", figsize=(7, 4), color=["#999999", "#4C72B0", "#55A868"], rot=0)
ax.set_ylabel("Tasa de acierto"); ax.set_title("Efectividad de las recomendaciones (usuarios de prueba)")
ax.set_ylim(0, pivote.values.max() * 1.3); ax.legend(title="Método", loc="upper left")
for c in ax.containers: ax.bar_label(c, fmt="%.3f")
plt.tight_layout(); plt.savefig("fig_evaluacion.png", dpi=150); plt.show()
print("Mejora de las reglas (confianza) sobre la popularidad:",
      ", ".join(f"k={k}: {pivote.loc[k, 'Reglas (confianza)'] / pivote.loc[k, 'Popularidad']:.1f}×" for k in pivote.index))


# ### Efecto del soporte mínimo
#
# El soporte mínimo es el principal parámetro del método: si es alto, hay pocas reglas y muchos carritos se quedan
# sin recomendación; si es bajo, el cálculo es más lento y aparecen reglas basadas en pocos casos.

filas = []
for s in (0.02, 0.03, 0.05, 0.08):
    inicio = time.perf_counter()
    f = fpgrowth(X, min_support=s, use_colnames=True, max_len=3)
    r = association_rules(f, metric="confidence", min_threshold=0.3)
    LISTA_REGLAS = preparar_reglas(r)
    acierto, cobertura, _, _ = evaluar(recomendar_reglas, muestra, 10)
    filas.append({"Soporte mínimo": s, "Reglas": len(r), "Tiempo (s)": round(time.perf_counter() - inicio, 1),
                  "Acierto@10": round(acierto, 3), "Cobertura de usuarios": f"{cobertura:.1%}"})
sensibilidad = pd.DataFrame(filas)
# se restauran las reglas del modelo elegido (soporte 0.03)
LISTA_REGLAS = preparar_reglas(reglas)
print(sensibilidad)


# ## 7. Demostración: recomendar a partir de un carrito
#
# Se buscan los libros por una parte de su título y se muestran las recomendaciones de los dos métodos.

def buscar(texto):
    encontrados = [i for i in X.columns if texto.lower() in titulo[i].lower()]
    return encontrados[0] if encontrados else None

def demo(*textos, k=5):
    carrito = {buscar(t) for t in textos} - {None}
    print("Carrito:", nombres(carrito))
    print("\nReglas de asociación, ordenadas por confianza:")
    for i, libro in enumerate(recomendar_reglas(carrito, k), 1): print(f"  {i}. {titulo[libro]}")
    print("\nReglas de asociación, ordenadas por lift:")
    for i, libro in enumerate(recomendar_reglas_lift(carrito, k), 1): print(f"  {i}. {titulo[libro]}")
    print("\nRecomendación por popularidad:")
    for i, libro in enumerate(recomendar_popularidad(carrito, k), 1): print(f"  {i}. {titulo[libro]}")

demo("The Hobbit", "The Fellowship of the Ring")

demo("Pride and Prejudice", "Jane Eyre")


# ## 8. Conclusiones
#
# - Apriori y FP-Growth encuentran **exactamente los mismos** conjuntos frecuentes; FP-Growth lo hace en menos tiempo
#   porque no genera candidatos.
# - El recomendador por reglas de asociación **acierta alrededor del doble** que la referencia de popularidad y
#   recomienda una variedad mucho mayor de libros.
# - Ordenar por confianza da el acierto más alto, pero la mayoría de sus recomendaciones siguen siendo los libros más
#   populares. Ordenar por lift acierta casi lo mismo y reduce ese **sesgo de popularidad**.
# - Las reglas más fuertes son libros de la misma saga: el método funciona, pero tiende a recomendar «más de lo
#   mismo». Estos y otros riesgos éticos se analizan en el reporte.
