# Troubleshooting

## Docker no ve la GPU

Pruebas:

```bash
nvidia-smi
docker compose run --rm test-gpu
```

En Windows:

```powershell
wsl --update
wsl -l -v
```

Revisa Docker Desktop:

- Use WSL 2 based engine
- Resources > WSL Integration > Ubuntu
- Linux containers, no Windows containers

## `docker compose` se queja de `env_file` o de `gpus`

Hace falta Docker Compose 2.24 o superior (sintaxis larga de `env_file` con `required: false`). Actualiza Docker Desktop.

## Permission denied en `outputs/`, `wandb/` o la caché de modelos

El contenedor corre con un usuario sin privilegios (UID/GID 1000 por defecto). Si tu usuario de WSL tiene otro UID (`id -u`), reconstruye con el tuyo:

```bash
echo "APP_UID=$(id -u)" >> .env
echo "APP_GID=$(id -g)" >> .env
docker compose build
```

Si vienes de una versión anterior (contenedor como root), las carpetas `outputs/` y `wandb/` pueden ser de root: `sudo chown -R $(id -u):$(id -g) outputs wandb`. Las cachés usan volúmenes nuevos (`hf_home`, `torch_home`); los antiguos se pueden borrar con `docker volume rm hf-qlora-wsl2_hf_cache hf-qlora-wsl2_torch_cache`.

## CUDA out of memory

Edita el YAML:

```yaml
training:
  max_length: 512
lora:
  r: 4
```

Mantén:

```yaml
per_device_train_batch_size: 1
gradient_checkpointing: true
model:
  use_4bit: true
```

También puedes usar:

```bash
docker compose run --rm train python -m src.train --config configs/qwen05b_smoke.yaml
```

Con los perfiles `llama*`, baja primero `training.max_length` (1024 → 768 → 512):
con los 128k tokens de vocabulario de Llama 3, los logits son el mayor consumo
que depende de la longitud. En WSL2 el escritorio de Windows ocupa parte de los
8 GB; lo que cuenta es la memoria libre que enseña `nvidia-smi` antes de
entrenar. La VRAM medida de cada perfil está en `docs/PROFILES.md`.

En la API, un OOM durante una petición devuelve `503` con `Retry-After` y libera la caché de CUDA; reduce `max_new_tokens` o el historial.

## bitsandbytes falla

Este kit está pensado para Linux/WSL2 con NVIDIA. Comprueba:

```bash
docker compose run --rm train python - <<'PY'
import torch, bitsandbytes as bnb
print(torch.cuda.is_available())
print(bnb.__version__)
PY
```

Si falla, reconstruye sin caché:

```bash
docker compose build --no-cache
```

## Entrenamiento muy lento

- Asegúrate de que `torch.cuda.is_available()` sea `True`.
- Trabaja en `~/projects`, no en `/mnt/c`.
- Reduce logging/eval si el dataset es pequeño.
- Revisa que no estás en CPU.

## El entrenamiento falla antes de empezar

- `No existe dataset.eval_file`: el YAML apunta a un fichero de evaluación que no existe. Quítalo o usa `dataset.eval_ratio`.
- `hub.push_to_hub está activo pero ... no está definido`: publicar exige `HF_TOKEN` y `HF_HUB_REPO_ID` en `.env`; se comprueba antes de entrenar para no descubrirlo al cabo de horas.
- `ValueError` al preparar el dataset: alguna fila no tiene pregunta o respuesta; ver `docs/DATASET_FORMAT.md`.
- `Cannot use chat template functions because tokenizer.chat_template is not set`: el modelo es un base sin plantilla de chat (p. ej. `meta-llama/Llama-2-7b-hf`). El kit entrena siempre en formato conversacional; usa la variante instruct/chat del modelo.

## La API responde 503

- `{"loading": true}` en `/health`: el modelo aún se está cargando (descarga + carga de pesos). Espera; `Retry-After` indica cuánto.
- `{"error": "..."}` en `/health`: la carga falló; el mensaje dice por qué (ruta del adaptador inexistente, token sin permisos...). Corrige y reinicia el servicio.
- `El modelo está ocupado`: sólo se genera de una en una y la cola superó `GENERATION_QUEUE_TIMEOUT_S`.
- `Sin memoria en el dispositivo`: OOM en la GPU; reduce `max_new_tokens` o el historial.

## La API responde 413

- `Content Too Large`: el cuerpo de la petición pasa de `MAX_BODY_BYTES` (por defecto, 12 bytes por carácter de `MAX_TOTAL_CHARS` más 1 MiB). Se corta antes de leerlo entero. Si de verdad necesitas peticiones mayores, sube `MAX_TOTAL_CHARS` (el tope de bytes crece con él) o fija `MAX_BODY_BYTES`.

## La API responde 422

- Los papeles de `messages` no alternan `user`/`assistant` empezando por `user`, hay más de un `system` o la conversación no termina en `user`. El detalle indica la posición del mensaje que falla.
- La conversación no cabe en la ventana del modelo ni recortando: el detalle dice cuántos tokens ocupa, cuántos se piden y cuántos admite el modelo.
- Un valor fuera de rango (`temperature`, `top_p`, `max_new_tokens`, tamaño total).

## Error de token Hugging Face

Configura `.env`:

```env
HF_TOKEN=hf_xxx
HF_HUB_REPO_ID=tu_usuario/tu_modelo
HF_HUB_PRIVATE=true
```

Para publicar necesitas token con permiso de escritura.

Los perfiles `llama*` descargan modelos `meta-llama/*`, que tienen acceso restringido. Un 401, un 403 o un `GatedRepoError` al descargar quiere decir una de estas cosas:

- falta `HF_TOKEN`;
- tu cuenta aún no ha pedido acceso (aceptando la licencia en la página del modelo), o lo ha pedido y la solicitud sigue pendiente;
- el token es *fine-grained* y no tiene el permiso «Read access to contents of all public gated repos you can access».

Para descargar basta con un token de lectura: uno clásico de tipo *read*, o uno *fine-grained* con ese permiso.

## `make test` sin Docker

`make test` ejecuta la suite dentro del contenedor. Para correrla en el host:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
make test RUNNER=
```

No hace falta torch: la suite ligera lo sustituye por dobles. Los tests contra la pila real están en `tests/heavy` y los ejecuta CI.

## El modelo no responde con el estilo esperado

El dataset de ejemplo es mínimo. Para notar una adaptación real, usa decenas/centenas/miles de ejemplos consistentes y evalúa con prompts que no estén copiados del training set.
