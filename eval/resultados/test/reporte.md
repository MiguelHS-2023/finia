# Evaluación de FinIA — prueba final (110 audios)

Generado: 2026-12-13 00:40 (America/Bogota). Whisper: `whisper-large-v3` (config 35c0fee96e07). LLM: `openai/gpt-oss-120b` (prompt 5ba6127b3c33). Llamadas nuevas a Groq: 110 de voz, 146 de extracción.

<!-- inicio:resumen -->
## Resumen de las metas del proyecto

| Meta | Objetivo | Resultado | IC 95 % | Muestra | ¿Cumple? |
|---|---|---|---|---|---|
| Precisión en captura de montos | ≥ 85 % | 90,9 % | [83,6 % – 95,1 %] | 110 audios de prueba | ✅ Sí |
| F1 macro de categoría | ≥ 80 % | 86,6 % | [79,6 % – 92,4 %] | 110 audios de prueba | ✅ Sí |
| Tiempo de registro (media) | < 10 s | 3,86 s (p95 5,31 s) | [3,62 s – 4,09 s] | 57 mensajes reales | ✅ Sí |
| Latencia de extremo a extremo (media) | < 25 s | 6,15 s (p95 7,69 s) | [5,82 s – 6,45 s] | 57 mensajes reales | ✅ Sí |

En «Precisión en captura de montos» y «F1 macro de categoría» el resultado supera la meta, pero el límite inferior del IC 95 % queda por debajo: con esta muestra no se puede descartar que el valor real esté ligeramente bajo la meta.

Fuentes: calidad = 110 audios de prueba final (abajo); tiempos = mensajes reales por WhatsApp registrados en W&B (sección «Monitoreo en producción»). El «tiempo de procesamiento» que aparece más abajo es solo Whisper + LLM: no es el tiempo de registro y no se compara con la meta de 10 s.

### Gráficas para la sustentación

En `eval/resultados/graficas/` (se generan con `python eval/graficas.py`):

- `resumen_metas.png`: Las 4 metas del proyecto y si se cumplen (diapositiva de resultados).
- `test/02_matriz_confusion.png`: Qué categorías se confunden entre sí.
- `test/07_origen_errores.png`: Errores de voz (Whisper) vs. de extracción (LLM).
- `test/06_whisper_vs_literal.png`: Cuánto pierde el sistema por los errores de Whisper.
- `test/05_desglose_hablante_ruido_tipo.png`: Robustez: por hablante, con ruido y con varios gastos.
- `00_desarrollo_vs_prueba_final.png`: El sistema no quedó sobreajustado a los audios de desarrollo.
- `produccion/01_tiempos_vs_meta.png`: Registro y extremo a extremo frente a las metas de 10 s y 25 s.
- `produccion/03_desglose_del_tiempo.png`: A dónde se va el tiempo de cada mensaje.
- `produccion/04_tiempo_segun_gastos.png`: Varios gastos por mensaje casi no aumentan el tiempo.
- `produccion/05_respuesta_del_bot.png`: Cuándo guarda directo y cuándo pregunta antes de guardar.
<!-- fin:resumen -->

## Objetivo vs. resultado

| Meta (CLAUDE.md) | Objetivo | Resultado | IC 95 % | ¿Cumple? |
|---|---|---|---|---|
| Precisión en captura de montos | ≥ 85 % | 90,9 % | [83,6 % – 95,1 %] | ✅ Sí |
| F1 macro de categoría | ≥ 80 % | 86,6 % | [79,6 % – 92,4 %] | ✅ Sí |

«¿Cumple?» compara la estimación puntual con la meta. Si el intervalo de confianza cruza la meta, con esta muestra no se puede afirmar con seguridad que se cumpla (ni que no).

Las metas de tiempo (registro < 10 s y extremo a extremo < 25 s) no se miden con estos audios: se miden con mensajes reales por WhatsApp registrados en W&B (ver «Monitoreo en producción»).

## Todas las métricas

La columna «Transcripción literal» pasa `texto_hablado` por el mismo extractor: es lo que lograría el sistema si Whisper no se equivocara.

| Métrica | Pipeline real (Whisper) | Transcripción literal |
|---|---|---|
| WER normalizado | 4,5 % | — |
| Accuracy de monto (por audio) | 90,9 % [83,6 % – 95,1 %] (n=99) | 100,0 % [96,3 % – 100,0 %] (n=99) |
| Accuracy de categoría (por gasto) | 84,7 % [78,0 % – 89,7 %] (n=144) | 92,4 % [86,8 % – 95,7 %] (n=144) |
| F1 macro de categoría | 86,6 % [79,6 % – 92,4 %] | 92,0 % [86,1 % – 96,8 %] |
| Accuracy de intención | 99,1 % [95,0 % – 99,8 %] (n=110) | 100,0 % [96,6 % – 100,0 %] (n=110) |
| Gastos guardados sin preguntar | 100,0 % [96,1 % – 100,0 %] (n=94) | 100,0 % [96,1 % – 100,0 %] (n=94) |
| Guardados sin preguntar y con montos correctos | 91,5 % [84,1 % – 95,6 %] (n=94) | 100,0 % [96,1 % – 100,0 %] (n=94) |
| Tiempo de procesamiento (Whisper + LLM): media / p50 / p95 | 1,07 s / 1,00 s / 1,45 s | — |

El tiempo de procesamiento es solo Whisper + LLM por audio. **No es el tiempo de registro del proyecto** (no incluye la descarga desde Meta, la base de datos ni el envío por WhatsApp), así que no se compara con ninguna meta; es un dato de diagnóstico. Los resultados en caché conservan el tiempo de la primera llamada.

## Desglose (pipeline real con Whisper)

### Por hablante

| Grupo | Audios | WER | Monto | Categoría | F1 macro | Intención | Procesamiento medio |
|---|---|---|---|---|---|---|---|
| H1 | 55 | 5,5 % | 88,0 % [76,2 % – 94,4 %] (n=50) | 84,5 % [74,3 % – 91,1 %] (n=71) | 87,8 % | 100,0 % [93,5 % – 100,0 %] (n=55) | 1,12 s |
| H2 | 55 | 3,5 % | 93,9 % [83,5 % – 97,9 %] (n=49) | 84,9 % [75,0 % – 91,4 %] (n=73) | 85,4 % | 98,2 % [90,4 % – 99,7 %] (n=55) | 1,03 s |

### Por ruido

| Grupo | Audios | WER | Monto | Categoría | F1 macro | Intención | Procesamiento medio |
|---|---|---|---|---|---|---|---|
| bus | 10 | 8,7 % | 90,0 % [59,6 % – 98,2 %] (n=10) | 71,4 % [45,4 % – 88,3 %] (n=14) | 74,8 % | 100,0 % [72,2 % – 100,0 %] (n=10) | 1,04 s |
| calle | 10 | 2,0 % | 87,5 % [52,9 % – 97,8 %] (n=8) | 91,7 % [64,6 % – 98,5 %] (n=12) | 87,5 % | 100,0 % [72,2 % – 100,0 %] (n=10) | 0,96 s |
| casa | 10 | 5,4 % | 77,8 % [45,3 % – 93,7 %] (n=9) | 85,7 % [60,1 % – 96,0 %] (n=14) | 92,6 % | 100,0 % [72,2 % – 100,0 %] (n=10) | 1,07 s |
| no | 80 | 4,2 % | 93,1 % [84,8 % – 97,0 %] (n=72) | 85,6 % [77,6 % – 91,1 %] (n=104) | 86,5 % | 98,8 % [93,3 % – 99,8 %] (n=80) | 1,09 s |

### Por tipo de audio

| Grupo | Audios | WER | Monto | Categoría | F1 macro | Intención | Procesamiento medio |
|---|---|---|---|---|---|---|---|
| corrección | 5 | 7,7 % | 80,0 % [37,6 % – 96,4 %] (n=5) | 66,7 % [20,8 % – 93,9 %] (n=3) | 66,7 % | 100,0 % [56,6 % – 100,0 %] (n=5) | 0,99 s |
| sin gasto | 11 | 2,9 % | — — (n=0) | — — (n=0) | — | 90,9 % [62,3 % – 98,4 %] (n=11) | 0,89 s |
| un gasto | 61 | 3,1 % | 95,1 % [86,5 % – 98,3 %] (n=61) | 86,9 % [76,2 % – 93,2 %] (n=61) | 88,3 % | 100,0 % [94,1 % – 100,0 %] (n=61) | 1,04 s |
| varios gastos | 33 | 6,1 % | 84,8 % [69,1 % – 93,3 %] (n=33) | 83,8 % [74,2 % – 90,3 %] (n=80) | 84,1 % | 100,0 % [89,6 % – 100,0 %] (n=33) | 1,21 s |

## Origen de los errores

Voz = falla con Whisper pero acierta con la transcripción literal. Extracción = falla con ambos textos.

| Métrica | Errores | De voz | De extracción |
|---|---|---|---|
| Monto (audios) | 9 | 9 | 0 |
| Categoría (gastos) | 22 | 12 | 10 |
| Intención (audios) | 1 | 1 | 0 |

<!-- inicio:produccion -->
## Monitoreo en producción (W&B)

Mensajes reales enviados por WhatsApp con datos ficticios, registrados en Weights & Biases (`produccion-2026-12-14 12:07`). Cuentan 57 de 57 mensajes: los que pasaron por todo el flujo (Whisper o texto → LLM → base de datos) y cuya respuesta Meta aceptó.

- **Tiempo de registro** (`t_total`): desde que el webhook llega al servidor hasta que Meta acepta la respuesta.
- **Latencia de extremo a extremo** (`t_extremo`): desde que el usuario envía el mensaje (hora que pone Meta en el webhook) hasta que Meta acepta la respuesta.

### Tiempos frente a las metas

| Grupo | Mensajes | Registro: media [IC 95 %] | p95 | máx. | Extremo a extremo: media [IC 95 %] | p95 | máx. |
|---|---|---|---|---|---|---|---|
| Todos los mensajes | 57 | 3,86 s [3,62 s – 4,09 s] | 5,31 s | 6,35 s | 6,15 s [5,82 s – 6,45 s] | 7,69 s | 8,55 s |
| Notas de voz | 49 | 4,15 s [3,99 s – 4,33 s] | 5,33 s | 6,35 s | 6,56 s [6,37 s – 6,76 s] | 7,76 s | 8,55 s |
| Textos | 8 | 2,06 s [1,83 s – 2,43 s] | 2,82 s | 3,20 s | 3,67 s [3,22 s – 4,43 s] | 5,24 s | 6,10 s |
| Voz con 1 gasto | 34 | 4,01 s [3,87 s – 4,18 s] | 4,73 s | 5,40 s | 6,41 s [6,22 s – 6,62 s] | 7,47 s | 7,65 s |
| Voz con 2 a 5 gastos | 10 | 4,64 s [4,23 s – 5,16 s] | 5,90 s | 6,35 s | 7,20 s [6,79 s – 7,66 s] | 8,27 s | 8,55 s |

Cumplen la meta de registro (< 10 s): 57 de 57 mensajes. Cumplen la de extremo a extremo (< 25 s): 57 de 57.

### A dónde se va el tiempo (notas de voz, promedio)

| Tramo | Segundos | % del extremo a extremo |
|---|---|---|
| Meta → servidor | 2,40 s | 37 % |
| Descarga del audio | 1,35 s | 21 % |
| Whisper (voz a texto) | 0,60 s | 9 % |
| LLM (monto y categoría) | 1,02 s | 16 % |
| Respuesta y base de datos | 1,17 s | 18 % |

«Meta → servidor» es la diferencia entre extremo a extremo y registro: el viaje del mensaje por Meta y ngrok (incluye hasta 1 s porque Meta da la hora en segundos enteros).

### Qué respondió el bot

| Respuesta | Mensajes | % |
|---|---|---|
| Guardó el gasto directamente | 45 | 78,9 % |
| Pidió confirmar el monto | 4 | 7,0 % |
| Respondió el acumulado | 3 | 5,3 % |
| Otra respuesta (ayuda, otro) | 2 | 3,5 % |
| Pidió la categoría | 2 | 3,5 % |
| Corrigió el último gasto | 1 | 1,8 % |

Gastos por mensaje (mensajes con al menos un gasto): 1 gasto: 39, 2 gastos: 1, 3 gastos: 5, 4 gastos: 1, 5 gastos: 3.

### Gastos guardados por categoría

| Categoría | Gastos | % |
|---|---|---|
| Comida y antojos | 25 | 35,2 % |
| Transporte | 13 | 18,3 % |
| Otros | 9 | 12,7 % |
| Ocio | 7 | 9,9 % |
| Deudas y fiado | 5 | 7,0 % |
| Servicios del hogar | 5 | 7,0 % |
| Salud | 4 | 5,6 % |
| Recargas y datos | 2 | 2,8 % |
| Mercado | 1 | 1,4 % |

En producción no hay etiqueta correcta: estos conteos muestran el uso, no la precisión (la precisión sale de los 110 audios de prueba).

### Limitaciones de la medición de tiempos

- El tiempo termina cuando Meta acepta la respuesta; no incluye el último tramo hasta el celular.
- Servidor local en un PC con ngrok; en Render o Railway los tiempos de red pueden cambiar.
- Mensajes enviados de a uno, con pausas: no se midió el sistema con muchos usuarios a la vez (el plan gratuito de Groq permite ~3 extracciones por minuto).
- `t_extremo` depende de que el reloj del PC esté sincronizado.
<!-- fin:produccion -->

## Limitaciones

- Solo 2 hablantes de Barranquilla (los desarrolladores); no se evalúa diversidad por edad, género ni otras regiones.
- Los intervalos de confianza son amplios porque la muestra es pequeña.
- Las correcciones se evalúan como mensajes sueltos (sin el gasto anterior en la conversación).
