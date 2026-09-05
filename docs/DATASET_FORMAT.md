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

- Sin instrucción/pregunta o sin respuesta objetivo.
- `prompt` o `completion` vacíos.
- `messages` sin ningún turno `assistant`.
- Conversación que empieza por `assistant` (o que sólo tiene `system` antes de la respuesta): no hay pregunta a la que aprender a responder.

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
