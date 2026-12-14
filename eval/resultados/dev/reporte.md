# Evaluación de FinIA — desarrollo (40 audios)

Generado: 2026-12-13 00:41 (America/Bogota). Whisper: `whisper-large-v3` (config 35c0fee96e07). LLM: `openai/gpt-oss-120b` (prompt 5ba6127b3c33). Llamadas nuevas a Groq: 0 de voz, 1 de extracción.

## Objetivo vs. resultado

| Meta (CLAUDE.md) | Objetivo | Resultado | IC 95 % | ¿Cumple? |
|---|---|---|---|---|
| Precisión en captura de montos | ≥ 85 % | 97,1 % | [85,1 % – 99,5 %] | ✅ Sí |
| F1 macro de categoría | ≥ 80 % | 98,8 % | [96,3 % – 100,0 %] | ✅ Sí |

«¿Cumple?» compara la estimación puntual con la meta. Si el intervalo de confianza cruza la meta, con esta muestra no se puede afirmar con seguridad que se cumpla (ni que no).

Las metas de tiempo (registro < 10 s y extremo a extremo < 25 s) no se miden con estos audios: se miden con mensajes reales por WhatsApp registrados en W&B (ver «Monitoreo en producción»).

## Todas las métricas

La columna «Transcripción literal» pasa `texto_hablado` por el mismo extractor: es lo que lograría el sistema si Whisper no se equivocara.

| Métrica | Pipeline real (Whisper) | Transcripción literal |
|---|---|---|
| WER normalizado | 2,4 % | — |
| Accuracy de monto (por audio) | 97,1 % [85,1 % – 99,5 %] (n=34) | 100,0 % [89,8 % – 100,0 %] (n=34) |
| Accuracy de categoría (por gasto) | 98,0 % [89,3 % – 99,6 %] (n=49) | 100,0 % [92,7 % – 100,0 %] (n=49) |
| F1 macro de categoría | 98,8 % [96,3 % – 100,0 %] | 100,0 % [100,0 % – 100,0 %] |
| Accuracy de intención | 97,5 % [87,1 % – 99,6 %] (n=40) | 100,0 % [91,2 % – 100,0 %] (n=40) |
| Gastos guardados sin preguntar | 100,0 % [89,3 % – 100,0 %] (n=32) | 100,0 % [89,3 % – 100,0 %] (n=32) |
| Guardados sin preguntar y con montos correctos | 96,9 % [84,3 % – 99,4 %] (n=32) | 100,0 % [89,3 % – 100,0 %] (n=32) |
| Tiempo de procesamiento (Whisper + LLM): media / p50 / p95 | 0,98 s / 0,95 s / 1,27 s | — |

El tiempo de procesamiento es solo Whisper + LLM por audio. **No es el tiempo de registro del proyecto** (no incluye la descarga desde Meta, la base de datos ni el envío por WhatsApp), así que no se compara con ninguna meta; es un dato de diagnóstico. Los resultados en caché conservan el tiempo de la primera llamada.

## Desglose (pipeline real con Whisper)

### Por hablante

| Grupo | Audios | WER | Monto | Categoría | F1 macro | Intención | Procesamiento medio |
|---|---|---|---|---|---|---|---|
| H1 | 20 | 3,3 % | 94,1 % [73,0 % – 99,0 %] (n=17) | 95,8 % [79,8 % – 99,3 %] (n=24) | 98,4 % | 100,0 % [83,9 % – 100,0 %] (n=20) | 0,97 s |
| H2 | 20 | 1,4 % | 100,0 % [81,6 % – 100,0 %] (n=17) | 100,0 % [86,7 % – 100,0 %] (n=25) | 100,0 % | 95,0 % [76,4 % – 99,1 %] (n=20) | 0,99 s |

### Por ruido

| Grupo | Audios | WER | Monto | Categoría | F1 macro | Intención | Procesamiento medio |
|---|---|---|---|---|---|---|---|
| bus | 3 | 2,7 % | 100,0 % [43,9 % – 100,0 %] (n=3) | 100,0 % [61,0 % – 100,0 %] (n=6) | 100,0 % | 100,0 % [43,9 % – 100,0 %] (n=3) | 1,00 s |
| calle | 4 | 4,4 % | 66,7 % [20,8 % – 93,9 %] (n=3) | 75,0 % [30,1 % – 95,4 %] (n=4) | 88,9 % | 100,0 % [51,0 % – 100,0 %] (n=4) | 0,93 s |
| casa | 3 | 0,0 % | 100,0 % [43,9 % – 100,0 %] (n=3) | 100,0 % [51,0 % – 100,0 %] (n=4) | 100,0 % | 100,0 % [43,9 % – 100,0 %] (n=3) | 1,03 s |
| no | 30 | 2,3 % | 100,0 % [86,7 % – 100,0 %] (n=25) | 100,0 % [90,1 % – 100,0 %] (n=35) | 100,0 % | 96,7 % [83,3 % – 99,4 %] (n=30) | 0,98 s |

### Por tipo de audio

| Grupo | Audios | WER | Monto | Categoría | F1 macro | Intención | Procesamiento medio |
|---|---|---|---|---|---|---|---|
| corrección | 2 | 0,0 % | 100,0 % [34,2 % – 100,0 %] (n=2) | 100,0 % [20,7 % – 100,0 %] (n=1) | 100,0 % | 100,0 % [34,2 % – 100,0 %] (n=2) | 1,12 s |
| sin gasto | 6 | 2,4 % | — — (n=0) | — — (n=0) | — | 83,3 % [43,6 % – 97,0 %] (n=6) | 0,91 s |
| un gasto | 20 | 2,1 % | 100,0 % [83,9 % – 100,0 %] (n=20) | 100,0 % [83,9 % – 100,0 %] (n=20) | 100,0 % | 100,0 % [83,9 % – 100,0 %] (n=20) | 0,96 s |
| varios gastos | 12 | 2,8 % | 91,7 % [64,6 % – 98,5 %] (n=12) | 96,4 % [82,3 % – 99,4 %] (n=28) | 97,8 % | 100,0 % [75,8 % – 100,0 %] (n=12) | 1,01 s |

## Origen de los errores

Voz = falla con Whisper pero acierta con la transcripción literal. Extracción = falla con ambos textos.

| Métrica | Errores | De voz | De extracción |
|---|---|---|---|
| Monto (audios) | 1 | 1 | 0 |
| Categoría (gastos) | 1 | 1 | 0 |
| Intención (audios) | 1 | 1 | 0 |

## Limitaciones

- Solo 2 hablantes de Barranquilla (los desarrolladores); no se evalúa diversidad por edad, género ni otras regiones.
- Los intervalos de confianza son amplios porque la muestra es pequeña.
- Las correcciones se evalúan como mensajes sueltos (sin el gasto anterior en la conversación).
