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

## Conversación

```json
{"messages":[
  {"role":"system","content":"Responde en español."},
  {"role":"user","content":"¿Qué es QLoRA?"},
  {"role":"assistant","content":"QLoRA es..."}
]}
```

El script toma el último mensaje `assistant` como completion y todo lo anterior como prompt.

## Usar dataset del Hub

Edita el YAML:

```yaml
dataset:
  hf_dataset: trl-lib/Capybara
  hf_config: null
  train_split: train
  eval_split: null
```

Si el dataset es privado, configura `HF_TOKEN`.
