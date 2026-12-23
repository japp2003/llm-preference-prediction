# ¿Qué respuesta prefiere la gente?

Proyecto sobre la competición de Kaggle
[LLM Classification Finetuning](https://www.kaggle.com/competitions/llm-classification-finetuning):
dos modelos de lenguaje responden a la misma pregunta y hay que predecir las
probabilidades de que la persona prefiera A, B o declare empate.
La métrica es *log loss* (cuanto más baja, mejor).

## Estado

- [x] Análisis de sesgos (longitud, posición)
- [x] Modelo base (longitud y formato, TF-IDF)
- [x] Modelo de lenguaje ajustado (DeBERTa-v3)

## Cómo reproducirlo

1. Acepta las reglas de la competición, descarga los datos y deja `train.csv` y `test.csv` en `data/`.
2. Instala y ejecuta:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/eda.py
.venv/bin/python src/baseline.py
```

Los datos no se incluyen en el repositorio.

## Fine-tuning (GPU de Kaggle)

`src/transformer.py` ajusta DeBERTa-v3-base. No se ejecuta en local.

1. **Entrenar:** notebook con GPU e internet; pega el script. Primero con `SMOKE = True`
   (prueba rápida) y después con `SMOKE = False`, usando *Save Version → Save & Run All*.
2. **Entregar:** segundo notebook sin internet, con la salida del primero como *input*,
   el mismo script y `MODE = "predict"`.

## Archivos

| Archivo | Qué hace |
|---|---|
| `src/eda.py` | Análisis de sesgos y gráfico |
| `src/baseline.py` | Modelo base |
| `src/transformer.py` | DeBERTa corregido: entrenar y predecir |
| `src/transformer_v1.py` | Primer intento, conservado para el diagnóstico |
| `src/diagnostico.py`, `src/prueba_rapida.py` | Pruebas cortas que localizaron el fallo |

## Resultados

57.477 conversaciones. Una misma pregunta nunca está a la vez en entrenamiento y validación.

| Modelo | Log loss | Validación |
|---|---|---|
| Frecuencia de cada clase | 1.0973 ± 0.0005 | 5 particiones |
| DeBERTa, primer intento | 1.0782 | 1 partición |
| Longitud y formato | 1.0486 ± 0.0030 | 5 particiones |
| Longitud, formato y TF-IDF | 1.0222 ± 0.0026 | 5 particiones |
| **DeBERTa, corregido** | **1.0088** | 1 partición |

DeBERTa se evaluó solo en la primera partición por el coste de GPU (unas 2 horas por entrenamiento).

**Resultado en Kaggle:** 1.0075 (*public score*, con datos ocultos). Coincide con la validación
propia (1.0088), señal de que la evaluación era fiable.

### Por qué falló el primer intento

El primer DeBERTa quedó por detrás de un modelo que solo mira longitud y formato.
En lugar de repetir entrenamientos de 3 horas, hice pruebas cortas cambiando una cosa cada vez.

**1. Descartar causas** (`src/diagnostico.py`, 4.800 ejemplos de entrenamiento y 1.000 de validación):

| Prueba | Log loss |
|---|---|
| Igual que el primer intento | 1.0904 |
| Sin precisión mixta | 1.0909 |
| Capa final con tasa de aprendizaje x20 | 1.0866 |
| Referencia: solo longitud | 1.0637 |

Ninguna lo explicaba. La pista: las probabilidades de A y B variaban casi a la par, así que
el modelo aprendía algo sobre los empates y muy poco sobre quién gana.

**2. Probar la hipótesis** (`src/prueba_rapida.py`, modelo pequeño, 8.000 y 2.000 ejemplos):

| Prueba | Log loss | Acierta el ganador (sin empates) |
|---|---|---|
| Un único resumen de todo el texto | 1.0823 | 58,0 % |
| Referencia: solo longitud | 1.0586 | 61,9 % |
| Un resumen por respuesta | 1.0413 | 62,6 % |
| Un resumen por respuesta + longitud | 1.0316 | 63,7 % |

**3. Arreglo:** el modelo promedia por separado los tokens de cada respuesta y la capa final
compara los dos resúmenes. Con el modelo grande y todos los datos: de 1.0782 a 1.0088.

Las tablas 1 y 2 usan datos y modelos distintos: solo se pueden comparar filas de una misma tabla.

### Sesgos en los datos

![Sesgos de posición y longitud](reports/sesgos.png)

- **Posición:** pesa poco (A gana el 34,9 %, B el 34,2 %, empate el 30,9 %).
- **Longitud:** pesa mucho. En el 10 % de casos donde una respuesta es mucho más larga
  que la otra, la larga gana alrededor del 51 % de las veces y la corta el 23 %.
- **Empate:** es más frecuente cuando las dos respuestas tienen un tamaño parecido.

Son asociaciones: no demuestran que la longitud sea la causa de la preferencia.

## Posibles mejoras

- **Combinar modelos:** promediar DeBERTa con el modelo base, que se fija en señales distintas.
- **Usar un modelo más grande**, con más horas de GPU.
- **Evaluar DeBERTa en las 5 particiones**, para medir cuánto varía su resultado.
