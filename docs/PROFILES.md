# Perfiles de entrenamiento

Cada YAML de `configs/` es un perfil completo: modelo, datos, entrenamiento,
LoRA, publicación y generación. Todos están pensados para una GPU de 8 GB y se
usan igual:

```bash
make train CONFIG=configs/llama32_3b_8gb.yaml
make print-config CONFIG=configs/llama32_3b_8gb.yaml   # la configuración resuelta, sin GPU
```

## Tabla

| Perfil | Modelo base | Licencia | `max_length` | LoRA r / alpha, módulos | Batch × acumulación | VRAM pico | Procedencia |
|---|---|---|---|---|---|---|---|
| `qwen05b_smoke.yaml` | `Qwen/Qwen2.5-0.5B-Instruct` | `apache-2.0` | 512 | 8 / 16, los 7 lineales | 1 × 4 | 1,9 GiB | este kit (prueba de humo, 10 pasos) |
| `qwen15b_8gb.yaml` | `Qwen/Qwen2.5-1.5B-Instruct` | `apache-2.0` | 768 | 8 / 16, los 7 lineales | 1 × 16 | 3,5 GiB | este kit (perfil por defecto) |
| `qwen15b_ultrachat.yaml` | `Qwen/Qwen2.5-1.5B-Instruct` | `apache-2.0` | 768 | 8 / 16, los 7 lineales | 1 × 16 | como `qwen15b_8gb` | este kit (datos de UltraChat 200k desde el Hub) |
| `qwen3b_8gb_experimental.yaml` | `Qwen/Qwen2.5-3B-Instruct` | `other` (Qwen Research) | 512 | 4 / 8, los 7 lineales | 1 × 32 | 4,2 GiB | este kit |
| `llama32_3b_8gb.yaml` | `meta-llama/Llama-3.2-3B-Instruct` 🔒 | `llama3.2` | 1024 | 16 / 32, `q_proj` + `v_proj` | 1 × 8 | 5,7 GiB ¹ | [qlora-rtx8gb](#procedencia-qlora-rtx8gb), `rtx8gb_llama3_2_3b.yaml` |
| `llama7b_8gb_tight.yaml` | `meta-llama/Llama-2-7b-chat-hf` 🔒 | `llama2` | 768 | 8 / 16, `q_proj` + `v_proj` | 1 × 16 | 5,2 GiB ¹ | [qlora-rtx8gb](#procedencia-qlora-rtx8gb), `rtx8gb_llama7b_tight.yaml`, con otro modelo |

¹ Medida con un espejo público del modelo, no con el id del perfil: ver
[VRAM medida](#vram-medida) y [Pendiente](#pendiente-ejecutarlos-con-el-modelo-real).

Comunes a todos: base en 4 bits NF4 con doble cuantización, atención `sdpa`,
gradient checkpointing, `paged_adamw_8bit`, `max_grad_norm: 0.3` y
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (lo fijan el Dockerfile y
`src/train.py`).

**VRAM pico** es `torch.cuda.max_memory_reserved()` entrenando con ejemplos
que llenan `max_length`, medida como se explica en [VRAM medida](#vram-medida).
El proceso ocupa además el contexto CUDA (unos 0,2–0,3 GiB más). En WSL2, el
escritorio de Windows se queda con parte de los 8 GB: entre 0,5 y 1,2 GiB en la
máquina de la medida, según el momento.

**Licencia** es la del modelo base, con el identificador que usa el Hub: la
que va en `hub.license` si publicas el adaptador (ver [Publicar](#publicar)).
`Qwen2.5-3B-Instruct` no es Apache como sus hermanos pequeños: es la Qwen
Research License, solo para uso no comercial.

**Pasos o épocas.** Los Qwen entrenan por épocas (`max_steps: -1`), salvo el de
humo, que da 10 pasos. Los `llama*` dan **800 pasos de optimizador exactos**,
como su fuente: con `max_steps > 0` transformers ignora `num_train_epochs` y
repite el dataset hasta completarlos. Con el `data/train.jsonl` de ejemplo (16
filas) son 400 épocas en el 3B (2 pasos por época con la acumulación de 8) y
800 en el 7B (1 paso por época con la de 16), así que antes de entrenar con
ellos apunta `dataset.train_file` a un dataset tuyo. Con 6400 ejemplos o más
(12800 en el 7B), 800 pasos son una época o menos. Para entrenar por épocas,
`max_steps: -1` y las que quieras en `num_train_epochs`. La model card dice lo
que se entrena: «800 pasos de optimizador», no «1 época».

🔒 Los repos `meta-llama/*` tienen acceso restringido. Acepta la licencia en la
página del modelo en el Hub y pon `HF_TOKEN` en `.env`; basta con un token de
lectura.

## Qué hace caber QLoRA en 8 GB

| Palanca | Clave del YAML | Efecto |
|---|---|---|
| Base en 4 bits NF4 + doble cuantización | `model.use_4bit`, `model.bnb_4bit_quant_type: nf4`, `model.bnb_4bit_use_double_quant: true` | Los pesos de las capas lineales ocupan unos 4,1 bits por parámetro. Es lo que más ahorra. |
| Gradient checkpointing | `training.gradient_checkpointing: true` | Las activaciones de cada capa se recalculan en el paso hacia atrás en vez de guardarse. Va con `use_reentrant: False`. |
| Optimizador paginado de 8 bits | `training.optim: paged_adamw_8bit` | Los estados de Adam ocupan 8 bits y se paginan a RAM si hay un pico. Con LoRA son pocos parámetros, así que lo que aporta es sobre todo el margen ante picos. |
| Batch 1 con acumulación | `training.per_device_train_batch_size: 1`, `training.gradient_accumulation_steps` | El batch efectivo sale de la acumulación, que no cuesta memoria. |
| Secuencia acotada | `training.max_length` | Las activaciones y los logits crecen con la longitud. Los logits crecen además con el vocabulario, y con los 128k tokens de Llama 3 son el mayor consumo variable. |
| Adaptador pequeño | `lora.r`, `lora.alpha`, `lora.target_modules` | Pocos parámetros entrenables, así que gradientes y estados del optimizador son despreciables. Los perfiles Llama adaptan solo `q_proj` y `v_proj`; los Qwen, los 7 lineales con r más bajo. |
| Todo en la GPU 0 | (fijo en `src/model_loader.py`: `device_map={"": 0}`) | Ni `max_memory` ni offload a CPU: accelerate se niega a entrenar un modelo cargado en 4 bits con capas en CPU o disco. |

Lo que **no** se reduce con estas palancas es el vocabulario.
`prepare_model_for_kbit_training` de peft sube a fp32 todo lo que no está
cuantizado, que en la práctica son los embeddings y la cabeza de salida. En
Llama 3.2 3B (128k tokens, embeddings atados) son 1,47 GiB de los 2,82 GiB que
ocupa el modelo cargado. Los logits también escalan con el vocabulario: del
modelo cargado al pico, Llama 3.2 3B sube 2,6 GiB con 1024 tokens, y Llama 2
7B (32k tokens) solo 0,95 GiB con 768.

Por eso el perfil de 7B solo vale para modelos con vocabulario pequeño, como
los 32k de Llama 2. Con los 128k tokens de Llama 3.1 8B o los 152k de Qwen2.5
7B, embeddings y cabeza en fp32 sumarían unos 4 GiB (3,9 y 4,1), y con la base
en NF4 el modelo cargado pasaría de 7 GiB antes del primer paso. Son
estimaciones, no medidas: vocabulario × dimensión × 4 bytes por cada una de las
dos matrices (ninguno de los dos modelos ata los embeddings), más unos 4,1 bits
por parámetro para el resto.

## Procedencia: qlora-rtx8gb

Los dos perfiles `llama*` vienen de
[`jaisato/qlora-rtx8gb`](https://github.com/jaisato/qlora-rtx8gb), un proyecto
QLoRA para portátiles con RTX de 8 GB, en el commit `f9fa6ed`:
`configs/rtx8gb_llama3_2_3b.yaml` y `configs/rtx8gb_llama7b_tight.yaml`. Se
han traducido al esquema de este kit (`src/config_schema.py`) sin cambiar
ninguna de las palancas de memoria; `tests/test_profiles_8gb.py` lo comprueba
contra los valores de la fuente.

| qlora-rtx8gb | Este kit | Nota |
|---|---|---|
| `model.model_id` | `model.base_model_id` | En el 7B cambia el modelo; ver abajo. |
| `model.use_4bit`, `bnb_4bit_quant_type`, `bnb_4bit_use_double_quant`, `attn_implementation` | los mismos, en `model` | |
| `model.torch_dtype: auto` | `model.mixed_precision: auto` | bf16 si la GPU lo admite, si no fp16. |
| `model.gradient_checkpointing` | `training.gradient_checkpointing` | |
| `data.max_seq_length` | `training.max_length` | 1024 (3B) y 768 (7B). |
| `data.train_on_inputs: false` | siempre | `SFTConfig(completion_only_loss=True)`: la pérdida solo cuenta la respuesta. |
| `data.validation_split: 0.0` | `dataset.eval_ratio: 0.0` | Los perfiles evalúan con `data/eval.jsonl`, como el resto. |
| `data.preprocessing_num_proc: 8` | `dataset.dataset_num_proc: 1` | Solo CPU; 1 como en los demás perfiles. |
| `data.default_system_prompt` | `dataset.system_prompt` | El de este kit, como en los demás perfiles. |
| `lora.r`, `alpha`, `dropout`, `bias` | los mismos | 16/32 (3B) y 8/16 (7B). |
| `lora.target_modules: auto_slim` | `lora.target_modules: [q_proj, v_proj]` | `auto_slim` era q + v cuando existen; en Llama existen. |
| `training.micro_batch_size: 1` | `training.per_device_train_batch_size: 1` | |
| `gradient_accumulation_steps`, `learning_rate`, `max_steps`, `num_train_epochs`, `warmup_ratio`, `lr_scheduler_type`, `logging_steps`, `save_steps`, `eval_steps`, `save_total_limit`, `optim` | los mismos, en `training` | `max_steps: 800` son 800 pasos exactos, no un tope: con `max_steps > 0` se ignora `num_train_epochs` y el dataset se repite. Para entrenar por épocas, `max_steps: -1`. |
| `training.seed` | `seed` (raíz) | |
| `max_grad_norm: 0.3`, `weight_decay: 0.0` (fijos en su `train.py`) | `training.max_grad_norm`, `training.weight_decay` | |
| `training.report_to: none` | `training.report_to: wandb` | En modo offline salvo que configures W&B, como los demás perfiles. |

**El modelo del perfil de 7B.** La fuente usaba `meta-llama/Llama-2-7b-hf`, el
modelo base, con una plantilla de texto propia (`### Usuario:` / `###
Asistente:`). Este kit entrena siempre en formato conversacional:
`src/data_utils.py` convierte cada fila en mensajes y `SFTTrainer` les aplica
la plantilla de chat del tokenizador, igual que la inferencia, la evaluación y
la API. El tokenizador del modelo base no trae plantilla, así que la
preparación del dataset falla con `ValueError: Cannot use chat template
functions because tokenizer.chat_template is not set`. El perfil usa
`meta-llama/Llama-2-7b-chat-hf`, la variante chat del mismo modelo: misma
arquitectura y el mismo vocabulario de 32k, así que ocupa lo mismo.

**Lo que no se ha portado**, y por qué no cambia la memoria:

- `group_by_length: true`. Con batch 1 no hay relleno que ahorrar, y este kit
  no expone esa opción (en transformers 5 se llama `train_sampling_strategy`).
  Lo que sí cambia es *cuándo* aparecería un OOM: el muestreo por longitud pone
  primero el lote más largo, así que con él un OOM salta en el paso 1; sin él,
  el ejemplo más largo puede tocar en cualquier paso, y el OOM llegar a mitad
  del entrenamiento. Los checkpoints de cada `save_steps` acotan lo que se
  pierde (`--resume-from-checkpoint auto`), y `make validate-data` dice cuántos
  ejemplos llegan a `max_length`, que es el caso que se midió.
- `dataloader_num_workers: 4`. Este kit lo fija en 0. Afecta a la CPU, no a la
  VRAM.
- `max_split_size_mb:128` en `PYTORCH_CUDA_ALLOC_CONF`. Aquí se fija solo
  `expandable_segments:True`. Fuera de Docker, `src/train.py` usa `setdefault`,
  así que una variable exportada antes manda. En Docker no basta con exportarla
  en el host: el contenedor no hereda ese entorno y el `Dockerfile` ya la fija.
  El cambio va en `.env` (la plantilla `.env.example` trae la línea), que
  compose aplica por encima de la imagen; para la de la fuente,
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128`.
- La línea de órdenes de la fuente (`accelerate launch train.py --max_seq_length
  …`). Aquí no hay overrides por argumentos: se copia el YAML y se edita, y
  `make print-config` enseña el resultado.

## VRAM medida

Medido el 4 de octubre de 2026 en una RTX 4070 Laptop de 8 GB (8188 MiB) bajo WSL2, con la
pila del lock: torch 2.13.0+cu129, transformers 5.16.1, trl 0.29.1, peft
0.20.0, bitsandbytes 0.50.2 y Python 3.10.

Estas mediciones son históricas: la imagen actual usa Python 3.12 y CUDA
12.9.1. La migración no vuelve a medir los perfiles completos de entrenamiento.

Cada perfil se ejecutó con `src.train.main` sin tocar ninguna palanca de
memoria. Solo cambiaron cinco cosas:

- **Modelo**, solo en los Llama: un espejo público, porque los `meta-llama/*`
  piden aceptar la licencia y la cuenta con la que se midió no tiene acceso.
  Para Llama 3.2 3B, `unsloth/Llama-3.2-3B-Instruct`, con los mismos pesos y
  cuantizado al vuelo como en el perfil. Para Llama 2 7B chat,
  `unsloth/llama-2-7b-chat-bnb-4bit`, **ya cuantizado** con la misma
  configuración (NF4, doble cuantización y cómputo en bf16), porque el original
  pesa 13,5 GB. Una vez cargado, el modelo en NF4 es el mismo, y la memoria
  durante el entrenamiento también debería serlo; lo que esa medida **no**
  cubre es la carga del id real, que lee esos 13,5 GB sin cuantizar y los
  cuantiza al vuelo. Los Qwen usan su propio modelo, que es público.
- **Datos**: respuestas de unos 12.000 caracteres, así que todos los ejemplos
  se truncan a `max_length` y cada paso es el peor caso.
- **Pasos**: unos pocos pasos de optimizador (`max_steps`).
- **Salida**: un directorio temporal.
- **Registro**: sin W&B.

| Perfil | Modelo medido | Tras cargar | Pico asignado | Pico reservado | Proceso (nvidia-smi) | Tokens por paso | Tiempo por paso |
|---|---|---|---|---|---|---|---|
| `qwen05b_smoke.yaml` | `Qwen/Qwen2.5-0.5B-Instruct` | 0,68 GiB | 1,89 GiB | 1,93 GiB | 2,10 GiB | 4 × 512 = 2048 | 2,2 s |
| `qwen15b_8gb.yaml` | `Qwen/Qwen2.5-1.5B-Instruct` | 1,50 GiB | 3,44 GiB | 3,51 GiB | 3,68 GiB | 16 × 768 = 12288 | 12,3 s |
| `qwen3b_8gb_experimental.yaml` | `Qwen/Qwen2.5-3B-Instruct` | 2,49 GiB | 4,15 GiB | 4,20 GiB | 4,37 GiB | 32 × 512 = 16384 | 28,0 s |
| `llama32_3b_8gb.yaml` | `unsloth/Llama-3.2-3B-Instruct` | 2,82 GiB | 5,41 GiB | 5,72 GiB | 6,00 GiB | 8 × 1024 = 8192 | 8,6 s |
| `llama7b_8gb_tight.yaml` | `unsloth/llama-2-7b-chat-bnb-4bit` | 4,09 GiB | 5,04 GiB | 5,15 GiB | 5,31 GiB | 16 × 768 = 12288 | 28,2 s |

- *Tras cargar*: la memoria con el modelo cuantizado y preparado, antes del
  primer paso.
- *Pico asignado*: `torch.cuda.max_memory_allocated()`, lo que ocupan los
  tensores.
- *Pico reservado*: `torch.cuda.max_memory_reserved()`, lo que el asignador de
  PyTorch retiene en la GPU y lo que cuenta para un OOM.
- *Proceso*: el pico de `nvidia-smi` (muestreado cada 200 ms) menos lo que
  había antes de arrancar, es decir, lo reservado más el contexto CUDA.
- *Tiempo por paso*: un paso de optimizador entero, con todos sus micro-lotes.

El tiempo es orientativo: depende de la GPU y, en un portátil, de la
refrigeración.

Con el escritorio de Windows ocupando entre 0,5 y 1,2 GiB, `llama32_3b_8gb` es
el perfil con menos margen: le quedan entre 0,8 y 1,4 GiB. El de 7B ocupa menos
a pesar de su tamaño, por el vocabulario (ver
[arriba](#qué-hace-caber-qlora-en-8-gb)), pero tarda unas 2,2 veces más por
token. `qwen15b_ultrachat.yaml` no se midió aparte: tiene el mismo modelo, la
misma longitud y el mismo adaptador que `qwen15b_8gb.yaml`.

## Pendiente: ejecutarlos con el modelo real

Ninguno de los dos perfiles `llama*` se ha ejecutado todavía con su modelo: la
cuenta de Hugging Face con la que se midió no tiene acceso a los repos
`meta-llama/*`, y las cifras de la tabla son de los espejos. Queda para quien
los vaya a usar:

1. Pedir acceso en la página de cada modelo,
   [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
   y [Llama 2 7B chat](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf), y
   esperar a que lo concedan.
2. Poner en `.env` un `HF_TOKEN` de esa cuenta. Si es *fine-grained*, con el
   permiso «Read access to contents of all public gated repos you can access».
3. Hacer un `make train` de 2 o 3 pasos con cada id real. Como no hay
   overrides por argumentos, se copia el perfil fuera de `configs/` con
   `max_steps: 3` y salidas propias:

   ```bash
   mkdir -p outputs
   for p in llama32_3b_8gb llama7b_8gb_tight; do
     sed -e 's/^  max_steps: 800$/  max_steps: 3/' \
         -e "s#^  output_dir: .*#  output_dir: outputs/check_$p#" \
         -e "s#^  final_adapter_dir: .*#  final_adapter_dir: outputs/check_$p/final_adapter#" \
         configs/$p.yaml > outputs/check_$p.yaml
     make train CONFIG=outputs/check_$p.yaml
   done
   ```

   Basta con que descargue, cargue y dé los tres pasos sin error, con una VRAM
   en `nvidia-smi` parecida a la de la tabla. En el 7B es además la primera
   carga con cuantización al vuelo: si se queda sin memoria al cargar y no al
   entrenar, es justo lo que la medida no cubrió.

## Publicar

Publicar el adaptador es distribuir un derivado del modelo base, así que cuenta
su licencia: la de la columna **Licencia** de la [tabla](#tabla). Con
`hub.license` la card la declara en su frontmatter (`license: llama3.2`), y los
perfiles `llama*` ya la traen. Es lo único que el kit hace por ti: publicar un
derivado de un Llama tiene condiciones que cumple quien publica. Resumidas, de
la cláusula 1.b de cada acuerdo (lo que vale es el texto, el `LICENSE.txt` del
repo de cada modelo):

- **Llama 3.2** (`llama32_3b_8gb.yaml`, Llama 3.2 Community License):
  - el nombre del modelo debe empezar por «Llama»: en `HF_HUB_REPO_ID`, algo
    como `tu_usuario/Llama-3.2-3B-Instruct-qlora-tu-tarea`;
  - hay que incluir una copia del acuerdo;
  - hay que mostrar «Built with Llama» de forma visible, por ejemplo en la card;
  - y un fichero `NOTICE` con el aviso de atribución: «Llama 3.2 is licensed
    under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc. All
    Rights Reserved.»
- **Llama 2** (`llama7b_8gb_tight.yaml`, Llama 2 Community License):
  - hay que incluir una copia del acuerdo;
  - y un fichero `NOTICE` con su aviso de atribución: «Llama 2 is licensed
    under the LLAMA 2 Community License, Copyright (c) Meta Platforms, Inc. All
    Rights Reserved.»

En los dos rige además la política de uso aceptable (`USE_POLICY.md` en el repo
del modelo). Para `qwen3b_8gb_experimental.yaml` la licencia es `other`: la
Qwen Research License, solo para uso no comercial, que pide también una copia
del acuerdo, un `NOTICE` y mostrar «Built with Qwen» o «Improved using Qwen».

La publicación sube la carpeta entera del adaptador salvo su lista de
exclusión (ver «Publicar adaptador en Hugging Face Hub» en el README), así que
basta con dejar ahí esos ficheros y publicar a mano con `make push`. Con
`hub.push_to_hub: true` no da tiempo: publica en cuanto termina el
entrenamiento. Para el 3B:

```bash
dir=outputs/llama32_3b_qlora_8gb/final_adapter
docker compose run --rm --no-deps tools \
  hf download meta-llama/Llama-3.2-3B-Instruct LICENSE.txt USE_POLICY.md --local-dir "$dir"
echo 'Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.' > "$dir/NOTICE"
# Añade «Built with Llama» a "$dir/README.md", o pon esa línea en una plantilla
# propia (hub.model_card_template) antes de entrenar.
make push CONFIG=configs/llama32_3b_8gb.yaml
```

`hf download --local-dir` deja sus metadatos en `.cache/huggingface/` dentro de
la carpeta, y `huggingface_hub` nunca la sube.
