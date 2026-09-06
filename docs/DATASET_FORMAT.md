# Formatos de dataset soportados

El script normaliza varios formatos a `prompt/completion` conversacional para `trl.SFTTrainer`.

## Formato recomendado

JSONL con una muestra por línea:

```json
{"instruction":"Resume este texto.","input":"Texto...","output":"Resumen..."}
```

Campos alternativos aceptados:

- Pregunta: `instruction`, `question`, `input_text`, `prompt_text`
- Contexto: `input`, `context`, `source`
- Respuesta: `output`, `response`, `answer`, `completion`, `target`

## Prompt/completion

```json
{"prompt":"¿Qué es LoRA?","completion":"LoRA es..."}
```

`prompt` y `completion` también pueden ser listas de mensajes (`{"role": ..., "content": ...}`); en ese caso el prompt tiene que contener al menos un turno `user`.

## Conversación

```json
{"messages":[
  {"role":"system","content":"Responde en español."},
  {"role":"user","content":"¿Qué es QLoRA?"},
  {"role":"assistant","content":"QLoRA es..."}
]}
```

El script toma el último mensaje `assistant` como completion y todo lo anterior como prompt. Si la conversación termina en un turno `user`, ese turno se descarta (no forma parte de la respuesta a aprender).

## System prompt

`dataset.system_prompt` del YAML se antepone a cada ejemplo, salvo que el ejemplo ya traiga su propio mensaje `system`.

## Ficheros mezclados

Un mismo JSONL puede mezclar filas de los tres formatos. `datasets` alinea el esquema del fichero, así que cada fila llega con todas las columnas y las que no le corresponden valen `null`; el script las ignora y detecta el formato por las columnas con valor.

## Errores que se detectan

Estas filas detienen la preparación del dataset con un `ValueError` que indica el problema, en lugar de producir ejemplos vacíos en silencio:

| Fila | Excepción (`src/data_utils.py`) |
|------|--------------------------------|
| Sin instrucción/pregunta o sin respuesta objetivo | `UnknownFormat` |
| `prompt` o `completion` vacíos, `messages` vacío | `EmptyField` |
| `messages` sin ningún turno `assistant` | `NoAssistantTurn` |
| Conversación que empieza por `assistant` (o que sólo tiene `system` antes de la respuesta): no hay pregunta a la que aprender a responder | `NoUserTurn` |

Todas heredan de `DatasetRowError`, que a su vez es un `ValueError`.

## Revisar un fichero antes de entrenar

```bash
python -m src.validate_dataset --config configs/qwen15b_8gb.yaml
python -m src.validate_dataset --train-file data/train.jsonl
python -m src.validate_dataset --config configs/qwen15b_8gb.yaml --json
```

El comando recorre cada línea con `to_prompt_completion` -la misma función que
usa el entrenamiento- después de **alinear el esquema** como hace `datasets`, y
comprueba, por fila:

| Comprobación | Cómo aparece en el informe |
|--------------|----------------------------|
| La línea es JSON y es un objeto | `json_invalido`, `fila_no_es_objeto` |
| Encaja con alguno de los formatos soportados | `formato_desconocido` |
| Ningún mensaje se queda sin contenido (incluidos los `content: ""` dentro de `messages`) | `campo_vacio` |
| Hay un turno `user` en el prompt | `sin_turno_user` |
| Hay una respuesta que aprender | `sin_turno_assistant` |
| Los papeles del prompt son `[system?] user (assistant user)*` | `roles_invalidos` |
| Cualquier otra forma inesperada (por ejemplo `messages: 5`) | `error` |

Y, sobre el fichero entero: la distribución de formatos, los ejemplos repetidos
(mismo prompt y misma respuesta, agrupados por línea) y los percentiles de
longitud frente a `training.max_length`, que es donde se trunca al entrenar.

Códigos de salida: `0` sin errores, `1` con filas que el entrenamiento no podrá
convertir, `2` si no puede ejecutarse (fichero o configuración inexistentes).
`--max-errors N` limita el detalle, no el recuento; `--tokenizer none` mide en
caracteres sin intentar cargar el tokenizador.

## Evaluación

Con ficheros locales hay dos opciones:

```yaml
dataset:
  train_file: data/train.jsonl
  eval_file: data/eval.jsonl   # fichero propio de evaluación
  eval_ratio: 0.0              # o una fracción del train (0.1 = 10 %) si no hay eval_file
```

Un `eval_file` que no existe es un error de configuración (antes se ignoraba y el entrenamiento seguía sin evaluación). Sin `eval_file` ni `eval_ratio` no hay evaluación.

## Usar dataset del Hub

Edita el YAML:

```yaml
dataset:
  hf_dataset: trl-lib/Capybara
  hf_config: null
  train_split: train
  eval_split: null
```

`eval_split` sólo se aplica a datasets del Hub; para ficheros locales usa `eval_file` o `eval_ratio`. Si el dataset es privado, configura `HF_TOKEN`.
