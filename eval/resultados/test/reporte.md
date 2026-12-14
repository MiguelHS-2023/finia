# Evaluación de FinIA — prueba final (110 audios)

Generado: 2026-12-13 00:40 (America/Bogota). Whisper: `whisper-large-v3` (config 35c0fee96e07). LLM: `openai/gpt-oss-120b` (prompt 5ba6127b3c33). Llamadas nuevas a Groq: 110 de voz, 146 de extracción.

## Objetivo vs. resultado

| Meta (CLAUDE.md) | Objetivo | Resultado | IC 95 % | ¿Cumple? |
|---|---|---|---|---|
| Precisión en captura de montos | ≥ 85 % | 90,9 % | [83,6 % – 95,1 %] | ✅ Sí |
| F1 macro de categoría | ≥ 80 % | 86,6 % | [79,6 % – 92,4 %] | ✅ Sí |
| Tiempo de procesamiento (Whisper + LLM, media) | < 10 s | 1,07 s | [1,01 s – 1,14 s] | ✅ Sí |

«¿Cumple?» compara la estimación puntual con la meta. Si el intervalo de confianza cruza la meta, con esta muestra no se puede afirmar con seguridad que se cumpla (ni que no).

El tiempo de procesamiento no incluye la descarga desde Meta ni el envío por WhatsApp; la meta de < 10 s del tiempo de registro (webhook → respuesta) se mide con mensajes reales en W&B (Fase 9).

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
| Latencia media / p50 / p95 | 1,07 s / 1,00 s / 1,45 s | — |

La latencia es Whisper + LLM por audio. No incluye la descarga desde Meta ni el envío de la respuesta por WhatsApp; eso se mide en producción (Fase 9). Los resultados en caché conservan la latencia de la primera llamada.

## Desglose (pipeline real con Whisper)

### Por hablante

| Grupo | Audios | WER | Monto | Categoría | F1 macro | Intención | Latencia media |
|---|---|---|---|---|---|---|---|
| H1 | 55 | 5,5 % | 88,0 % [76,2 % – 94,4 %] (n=50) | 84,5 % [74,3 % – 91,1 %] (n=71) | 87,8 % | 100,0 % [93,5 % – 100,0 %] (n=55) | 1,12 s |
| H2 | 55 | 3,5 % | 93,9 % [83,5 % – 97,9 %] (n=49) | 84,9 % [75,0 % – 91,4 %] (n=73) | 85,4 % | 98,2 % [90,4 % – 99,7 %] (n=55) | 1,03 s |

### Por ruido

| Grupo | Audios | WER | Monto | Categoría | F1 macro | Intención | Latencia media |
|---|---|---|---|---|---|---|---|
| bus | 10 | 8,7 % | 90,0 % [59,6 % – 98,2 %] (n=10) | 71,4 % [45,4 % – 88,3 %] (n=14) | 74,8 % | 100,0 % [72,2 % – 100,0 %] (n=10) | 1,04 s |
| calle | 10 | 2,0 % | 87,5 % [52,9 % – 97,8 %] (n=8) | 91,7 % [64,6 % – 98,5 %] (n=12) | 87,5 % | 100,0 % [72,2 % – 100,0 %] (n=10) | 0,96 s |
| casa | 10 | 5,4 % | 77,8 % [45,3 % – 93,7 %] (n=9) | 85,7 % [60,1 % – 96,0 %] (n=14) | 92,6 % | 100,0 % [72,2 % – 100,0 %] (n=10) | 1,07 s |
| no | 80 | 4,2 % | 93,1 % [84,8 % – 97,0 %] (n=72) | 85,6 % [77,6 % – 91,1 %] (n=104) | 86,5 % | 98,8 % [93,3 % – 99,8 %] (n=80) | 1,09 s |

### Por tipo de audio

| Grupo | Audios | WER | Monto | Categoría | F1 macro | Intención | Latencia media |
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

## Limitaciones

- Solo 2 hablantes de Barranquilla (los desarrolladores); no se evalúa diversidad por edad, género ni otras regiones.
- Los intervalos de confianza son amplios porque la muestra es pequeña.
- Las correcciones se evalúan como mensajes sueltos (sin el gasto anterior en la conversación).
