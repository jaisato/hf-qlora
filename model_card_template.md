---
base_model: {{base_model_id}}
{{license_metadata}}
library_name: peft
pipeline_tag: text-generation
tags:
- qlora
- lora
- sft
- peft
- transformers
---

# Adaptador QLoRA local

Adaptador LoRA entrenado con [este proyecto](https://github.com/jaisato/hf-qlora) sobre `{{base_model_id}}`.

## Modelo base

`{{base_model_id}}`

## Dataset

`{{dataset}}`

## Configuración relevante

- 4-bit: `{{use_4bit}}`
- LoRA r: `{{lora_r}}`
- LoRA alpha: `{{lora_alpha}}`
- LoRA dropout: `{{lora_dropout}}`
- Módulos objetivo: `{{target_modules}}`
- Max length: `{{max_length}}`
- Optimizer: `{{optim}}`
- Learning rate: `{{learning_rate}}`
- Duración: `{{training_duration}}`

## Métricas

```json
{{metrics_json}}
```

## Uso

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "{{base_model_id}}"
adapter = "ruta/o/repo/del/adaptador"

tokenizer = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, device_map="auto")
model = PeftModel.from_pretrained(model, adapter)
```

## Limitaciones

Es un adaptador entrenado en local sobre un dataset pequeño: hereda los sesgos
y las limitaciones del modelo base y sólo ajusta el estilo y el dominio de las
respuestas. Evalúa con prompts que no estén en el conjunto de entrenamiento
antes de usarlo para nada serio.
