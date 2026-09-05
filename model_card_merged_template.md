---
base_model: {{base_model_id}}
library_name: transformers
pipeline_tag: text-generation
tags:
- qlora
- lora
- sft
- merged
---

# Modelo fusionado (base + adaptador QLoRA)

Pesos de `{{base_model_id}}` con el adaptador LoRA `{{adapter}}` ya fusionado
(`merge_and_unload`), guardados en `{{dtype}}`. Se carga como cualquier modelo
de transformers, sin `peft`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir = "ruta/o/repo/del/modelo/fusionado"

tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto")
```

## Limitaciones

Hereda las del modelo base y las del adaptador con el que se ha fusionado.
