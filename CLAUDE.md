# CLAUDE.md — Contexto del proyecto FinIA

> Lee este archivo completo antes de escribir o modificar código. Si una instrucción del usuario contradice una regla de la sección "Reglas innegociables", avisa y no la ejecutes sin confirmación explícita.

## 1. Qué es este proyecto

**FinIA** es un MVP de un asistente de organización financiera personal que vive en **WhatsApp**. Es un proyecto académico (Especialización en Inteligencia Artificial, Universidad Autónoma del Caribe, equipo: David Venegas y Miguel Herrera).

**Problema:** colombianos de estratos 1, 2 y 3 no registran sus gastos diarios por la fricción de las apps tradicionales, lo que genera "gastos hormiga" invisibles, endeudamiento y ansiedad financiera.

**Solución:** el usuario manda una **nota de voz** (o texto) en lenguaje coloquial colombiano, por ejemplo «me tomé un tinto y una empanada por cinco lucas». El sistema la transcribe, extrae monto y categoría, guarda el gasto y responde en segundos con lo que escuchó y anotó («Escuché: … / Anoté $5.000 en Comida y antojos»). El acumulado semanal se muestra solo cuando el usuario lo pide («¿cuánto llevo esta semana?»; decisión del 2026-12-14).

### Objetivos medibles (criterios de éxito)

| Métrica | Meta |
|---|---|
| Precisión en captura de montos | ≥ 85 % |
| F1-score (macro) en categorización de gastos | ≥ 80 % |
| Tiempo de registro (webhook → respuesta) | < 10 s |
| Latencia de extremo a extremo | < 25 s en promedio |

Se miden contra un **Ground Truth propio de 150 audios** con habla y jerga de **Barranquilla**, grabados por los dos desarrolladores (`eval/ground_truth.csv`), y se registran en **Weights & Biases**. Los audios son **solo para evaluar**: en este proyecto no se entrena ni se afina ningún modelo.

### Alcance

- **Incluido (MVP):** voz y texto en WhatsApp, transcripción, extracción de **uno o varios gastos por mensaje** (monto y categoría de cada uno), acumulado semanal (a pedido del usuario), consentimiento, corrección conversacional, borrado de datos.
- **Excluido (no lo implementes salvo que el usuario lo pida):** visión por computadora (fotos de despensa), análisis de sentimientos, integración con bancos o billeteras (Nequi, Daviplata), forecasting, entrenamiento de modelos propios.

## 2. Perfil del usuario y forma de trabajar

El usuario es **estudiante y principiante** en las herramientas de este proyecto (FastAPI, webhooks, APIs de Meta, Whisper, Weights & Biases). Por eso:

1. **Explica antes de hacer.** En 2 o 3 líneas, di qué vas a hacer y por qué. Al terminar, explica cada archivo nuevo en máximo 2 líneas.
2. **Un paso a la vez.** Implementa una pieza, pruébala y solo entonces sigue. No generes el sistema completo de una vez.
3. **Usa lenguaje sencillo.** Define cualquier término técnico la primera vez que aparezca (webhook, token, hash, idempotencia, etc.).
4. **Indica cómo verificar.** Después de cada cambio, da el comando exacto para probarlo y qué resultado debe verse.
5. **Pasos manuales claros.** Cuando algo deba hacerlo el usuario (crear una cuenta, copiar un token desde el panel de Meta), dilo con una lista numerada y espera su confirmación.
6. **Commits pequeños.** Sugiere un commit tras cada paso que funcione, con mensaje descriptivo en español.
7. **Si algo falla,** lee el error completo, explica qué significa en palabras simples y propone la corrección más pequeña posible.
8. **No inventes.** Para la versión de la Graph API de Meta, nombres de modelos de Groq, límites de planes o precios, consulta la documentación oficial (o dile al usuario que la verifique). No asumas valores de memoria.

## 3. Reglas innegociables

### 3.1 Secretos, llaves y tokens

- **Todas las llaves, tokens y secretos viven únicamente en el archivo `.env`** (raíz del proyecto), y se leen con `python-dotenv` / variables de entorno.
- `.env` **debe estar en `.gitignore` desde el primer commit.** Verifícalo antes de cualquier `git add`.
- Mantén un **`.env.example`** con los nombres de las variables y valores vacíos o ficticios (nunca reales). Debe actualizarse cada vez que se agregue una variable.
- **Nunca** escribas un secreto en el código, en comentarios, en tests, en README, en logs, en mensajes de commit ni en ejemplos de respuesta.
- **Nunca** imprimas ni registres (log, consola, W&B) el valor de un secreto, ni un número de teléfono en claro, ni el contenido de un encabezado `Authorization`.
- **Nunca** leas el contenido de `.env` para mostrarlo en el chat. Si necesitas saber si una variable existe, comprueba solo su presencia.
- Si el usuario pega un token o llave en el chat, **avísale que debe regenerarlo** y que lo guarde solo en `.env`.
- Al arrancar la app, valida que las variables obligatorias existan y falla con un mensaje claro que nombre la variable faltante (sin mostrar valores).
- Nunca subas a Git: `.env`, audios de usuarios o voluntarios, la base de datos (`*.db`, `*.sqlite`), carpetas `wandb/`, `.venv/`, `__pycache__/`.

Variables previstas (nombres de referencia):

```
WHATSAPP_TOKEN=            # token permanente de Meta (System User)
WHATSAPP_PHONE_NUMBER_ID=
WHATSAPP_VERIFY_TOKEN=     # cadena inventada para verificar el webhook
WHATSAPP_APP_SECRET=       # para validar la firma de los webhooks
GRAPH_API_VERSION=         # verificar versión vigente en la documentación de Meta
GROQ_API_KEY=
WANDB_API_KEY=
PHONE_HASH_KEY=            # clave secreta para HMAC del teléfono
DATABASE_URL=sqlite:///./finia.db
```

### 3.2 Privacidad y datos personales (Ley 1581 de 2012, Habeas Data)

- **Privacy by Design.** Nunca almacenes el número de teléfono en claro. Conviértelo de inmediato en `HMAC-SHA256(PHONE_HASH_KEY, telefono)`. No uses un SHA-256 simple (se puede revertir probando todos los números).
- **Consentimiento previo y expreso:** el primer mensaje a un usuario nuevo es el aviso de privacidad y la pregunta de aceptación. Hasta que acepte, no proceses audios ni texto de gastos. Guarda `consent_at`.
- **No guardes los audios.** Bórralos del disco y de memoria apenas se transcriban; conserva solo el texto.
- **Derechos del titular desde el chat:** consultar sus gastos, corregir y **borrar todos sus datos**.
- **Minimiza los logs:** registra IDs hash, tiempos y categorías; nunca texto completo de mensajes de usuarios reales ni teléfonos.
- Los audios de voluntarios del Ground Truth **no se suben a GitHub**. Usa `hablante_id` anónimo, nunca nombres.

### 3.3 Seguridad de la aplicación

- **Valida la firma** (`X-Hub-Signature-256`) de cada POST al webhook usando `WHATSAPP_APP_SECRET`.
- **Responde 200 al webhook rápido** y procesa en segundo plano (`BackgroundTasks`).
- **Idempotencia:** guarda el ID de cada mensaje procesado; si llega repetido, ignóralo.
- **Defensa contra inyección de prompts (Intent Router):**
  - El texto transcrito **nunca** se pasa crudo como instrucción al LLM.
  - Sanitiza (recorta a ~500 caracteres, elimina caracteres de control).
  - El prompt de sistema es **fijo**; el texto del usuario va solo como dato entre delimitadores.
  - El LLM responde **solo JSON**, con temperatura 0, validado con `pydantic`. Si no valida, se descarta.
  - La salida del LLM **nunca ejecuta acciones por sí misma**: solo rellena campos que Python valida.
  - Cada monto debe ser un entero entre 100 y 5.000.000 COP; si no, el bot pide confirmación antes de guardar.
- No uses `eval`, `exec` ni construyas SQL concatenando texto; usa el ORM (SQLModel) con consultas parametrizadas.
- No agregues dependencias sin explicar para qué sirven; fíjalas en `requirements.txt`.

## 4. Stack técnico

| Pieza | Herramienta |
|---|---|
| Lenguaje y servidor | Python 3.12, FastAPI, Uvicorn |
| Canal | WhatsApp Cloud API de Meta (número de prueba / sandbox) |
| Túnel en desarrollo | ngrok |
| Voz a texto | Whisper large-v3 vía Groq (`language="es"`, parámetro `prompt` con vocabulario colombiano) |
| Extracción | `openai/gpt-oss-120b` en Groq, salida JSON estricta (`json_schema`), `reasoning_effort=low`. Decisión del 2026-12-10: la cuenta de Groq no tiene acceso a modelos Llama de chat. Plan gratuito: 8.000 tokens/min; cada extracción gasta ~2.400 tokens (medido el 2026-12-12), o sea ~3 extracciones/min |
| Base de datos | SQLite + SQLModel (migrable a Postgres) |
| Monitoreo | Weights & Biases (`wandb`) |
| Evaluación | `jiwer` (WER), `scikit-learn` (accuracy, F1), `pandas` |
| Pruebas | `pytest` |
| Despliegue | Render o Railway (plan que no se duerma) |

### Estructura de carpetas

```
finia/
  app/
    main.py            # FastAPI: /health, GET/POST /webhook
    whatsapp.py        # enviar mensajes, descargar media
    stt.py             # audio -> texto (Groq Whisper)
    nlp.py             # texto -> JSON estructurado (LLM)
    intent_router.py   # sanitiza, valida y decide la acción
    db.py              # modelos y consultas
    privacy.py         # HMAC del teléfono, consentimiento
    messages.py        # textos del bot
    conversation.py    # flujo: consentimiento -> router -> base de datos
  eval/
    ground_truth.csv   # 150 audios etiquetados (40 dev + 110 prueba final)
    audios/            # (no subir a Git)
    run_eval.py        # métricas y desglose
  tests/
  .env  .env.example  .gitignore  requirements.txt  README.md  CLAUDE.md
```

## 5. Reglas del dominio

- **Categorías (lista cerrada):** Transporte, Comida y antojos, Mercado, Servicios del hogar, Recargas y datos, Salud, Ocio, Deudas y fiado, Otros.
- **Intenciones:** `registrar_gasto`, `consultar_acumulado`, `corregir`, `borrar_datos`, `ayuda`, `otro`.
- **Léxico colombiano de montos** (lo validan los desarrolladores, que conocen el habla de Barranquilla; no inventes jerga costeña: si dudas de una expresión, pregunta): «una luca» = 1.000; «veinte lucas» = 20.000; «mil quinientos» = 1.500; «un palo» = 1.000.000; «medio palo» = 500.000. Otras palabras frecuentes: tinto, buseta, mototaxi, mecato, domicilio, recarga, fiado, gota a gota, rebusque, parche.
- Los montos se manejan como **enteros en COP**, sin decimales.
- La semana va de **lunes a domingo**, con zona horaria **America/Bogota**.
- **Tono del bot:** corto, cálido, en español colombiano cotidiano, **sin jerga financiera**. Si hay duda (monto o categoría dudosa), pregunta antes de guardar.
- **Doble verificación de montos:** un parser determinista en Python corre en paralelo al LLM; si la suma de los montos del LLM no coincide con la suma de los montos del parser, se pide confirmación.
- **Varios gastos por mensaje** (decisión del 2026-12-11, para no obligar al usuario a mandar un audio por gasto):
  - El LLM devuelve una lista `gastos`; cada gasto tiene `monto_cop`, `categoria` y `descripcion`.
  - Un gasto por cada precio dicho: «un tinto de mil y una empanada de dos mil» son 2 gastos; «un tinto y una empanada por cinco lucas» es 1 gasto.
  - Máximo **5 gastos** por mensaje; si hay más, el bot pide dividirlo.
  - **Todo o nada:** si algún gasto tiene monto o categoría dudosa, no se guarda ninguno y el bot pregunta primero.
  - Las correcciones se aplican al último mensaje; si tenía varios gastos y no está claro cuál se corrige, el bot pregunta.

## 6. Evaluación

- **Ground Truth propio:** 150 audios de habla y jerga de Barranquilla, grabados por los dos desarrolladores como notas de voz de WhatsApp (formato `ogg/opus`), con al menos 25 % con ruido (calle, bus, casa). Sirven **solo para medir**, no para entrenar.
- **Columnas de `ground_truth.csv`:** `audio_id, archivo, hablante_id, ruido, conjunto, texto_hablado, monto_cop, categoria, intent`. `texto_hablado` es lo que realmente se dijo; `conjunto` es `dev` o `test`. Si el audio tiene varios gastos, `monto_cop` y `categoria` llevan los valores separados por `|` y en el mismo orden (ej.: `3700|2500` y `Transporte|Comida y antojos`).
- **Reparto:** **40 audios de desarrollo** (para ajustar prompt, few-shot y parser) y **110 de prueba final** (al menos 12 gastos por categoría). Mezcla propuesta: ~70 % audios de un gasto y ~30 % de varios gastos (2 a 5); los desarrolladores pueden ajustar el porcentaje. **No ajustes el sistema con los audios de prueba final** ni los uses para depurar; las métricas reportadas salen solo de ellos.
- **`eval/run_eval.py`** debe usar **el mismo pipeline de producción** y reportar, por separado para `dev` y `test`: WER normalizado (minúsculas, sin puntuación, números escritos de una sola forma, con `jiwer`), accuracy de monto (un audio acierta solo si todos sus montos coinciden exactamente), accuracy y F1 macro de categoría (por gasto, emparejando cada gasto esperado con el predicho del mismo monto; un gasto sin pareja cuenta como error), accuracy de intención y latencia media/p50/p95. Cada accuracy lleva intervalo de confianza del 95 %. Desglosa por hablante, por ruido y por audios de un gasto vs. varios gastos, y guarda la matriz de confusión y un CSV de errores.
- **Separar errores de voz y de extracción:** corre el extractor dos veces, con la transcripción de Whisper y con `texto_hablado` (transcripción literal). Si falla solo con Whisper, el error es de voz; si falla con ambas, es de extracción. Marca cada error en el CSV.
- Respeta los límites de la capa gratuita de Groq (aprox. 20 solicitudes/min para Whisper; verificar valores vigentes). Ejecuta en tandas con pausas.
- **Limitaciones que deben quedar escritas en el informe:** son 2 hablantes de Barranquilla; no se evalúa diversidad por edad, género u otras regiones. No uses datasets públicos de audio por ahora.

## 7. Estilo de código

- Python con **type hints**, funciones pequeñas con un solo propósito y nombres en inglés para código; **textos al usuario y comentarios en español**.
- Cada módulo nuevo trae pruebas en `tests/` (`pytest`). No des por terminado un cambio con pruebas rotas.
- Maneja errores de red con `try/except`, tiempos límite (`timeout`) y reintentos acotados; nunca dejes que una excepción tumbe el webhook.
- Mide y registra por mensaje: `t_descarga`, `t_stt`, `t_llm`, `t_total` (segundos) en W&B.
- No dejes código muerto ni `print` de depuración con datos sensibles.
- Antes de decir "listo", ejecuta las pruebas y confirma que el servidor arranca.

## 8. Cosas que NO debes hacer

- No hardcodear secretos ni subirlos a Git (ver 3.1).
- No guardar teléfonos en claro ni audios (ver 3.2).
- No pasar el texto del usuario sin sanitizar al LLM (ver 3.3).
- No implementar funciones fuera del alcance del MVP sin permiso.
- No borrar archivos, reescribir el historial de Git ni ejecutar comandos destructivos sin confirmación.
- No usar el número de WhatsApp de producción ni datos financieros reales durante el desarrollo; usa el número de prueba y datos ficticios.
- No instalar ni ejecutar nada que el usuario no haya pedido.

## 9. Comandos útiles

```bash
# Entorno
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Servidor en desarrollo
uvicorn app.main:app --reload

# Túnel para que Meta alcance el webhook (en otra terminal)
ngrok http 8000

# Pruebas y evaluación
pytest
python eval/run_eval.py
```

## 10. Estado actual del proyecto

Actualiza esta lista a medida que avance el trabajo (marca con `x`).

- [x] Fase 0: cuentas, instalación y entorno
- [x] Fase 1: conceptos mínimos
- [x] Fase 2: esqueleto FastAPI (`/health`)
- [x] Fase 3: WhatsApp conectado (el bot responde "Eco")
- [x] Fase 4: audio a texto
- [x] Fase 5: extracción con LLM + Intent Router
- [x] Fase 6: base de datos, consentimiento, acumulados, correcciones
- [x] Fase 7: Ground Truth de 150 audios propios
- [x] Fase 8: evaluación y ajuste
- [x] Fase 9: monitoreo en W&B
- [ ] Fase 10: despliegue
- [ ] Fase 11: cierre (README y resultados de la evaluación)
