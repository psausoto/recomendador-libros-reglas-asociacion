# Recomendación de libros basada en reglas de asociación

Proyecto final de la asignatura **Inteligencia Artificial y su Ética** (Maestría en Inteligencia Artificial, TecNM – Instituto Tecnológico de Hermosillo).
Actividad 25 · Tema 4.5, Minería de datos.

**Autor:** Pablo Sau Soto (M90330379)

## Qué hace

Simula el sistema de recomendación de una librería en línea:

1. **Análisis de compras:** descubre qué libros se compran juntos con los algoritmos **Apriori** y **FP-Growth**.
2. **Sistema de recomendación:** sugiere libros a partir del carrito actual, usando las reglas de asociación ordenadas por confianza o por lift.
3. **Evaluación:** mide la tasa de acierto, la cobertura y el sesgo de popularidad de las recomendaciones, y las compara con una referencia que recomienda los libros más populares.

## Datos

Se usa el conjunto público [goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) (Zając, 2017; licencia CC BY-SA 4.0): 10,000 libros de Goodreads y cerca de 6 millones de calificaciones de 53,424 usuarios.
Se considera que un usuario «compró» un libro cuando lo calificó con 4 o 5 estrellas.

Los datos **no están incluidos** en este repositorio. El cuaderno descarga automáticamente `books.csv` y `ratings.csv` (unos 75 MB) en la carpeta `datos/` la primera vez que se ejecuta.

## Requisitos

- Python 3.10 o superior (probado con Python 3.14).
- Bibliotecas: ver `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Cómo ejecutarlo

**Cuaderno (recomendado):**

```bash
jupyter notebook PSS_Proyecto_Act25_Recomendador_Libros.ipynb
```

Ejecutar todas las celdas en orden (*Run All*). Tarda unos 2 o 3 minutos; la parte más lenta es Apriori.

**Script:**

```bash
python PSS_Proyecto_Act25_Recomendador_Libros.py
```

## Contenido

| Archivo | Descripción |
|---|---|
| `PSS_Proyecto_Act25_Recomendador_Libros.ipynb` | Cuaderno documentado con el código y sus resultados |
| `PSS_Proyecto_Act25_Recomendador_Libros.py` | El mismo código como script de Python |
| `requirements.txt` | Bibliotecas necesarias |

## Probar con otro carrito

Al final del cuaderno, la función `demo()` recibe partes de títulos de libros (en inglés, como en el conjunto de datos):

```python
demo("The Hobbit", "The Fellowship of the Ring")
demo("Pride and Prejudice", "Jane Eyre")
```
