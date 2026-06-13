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

## Error de token Hugging Face

Configura `.env`:

```env
HF_TOKEN=hf_xxx
HF_HUB_REPO_ID=tu_usuario/tu_modelo
HF_HUB_PRIVATE=true
```

Para publicar necesitas token con permiso de escritura.

## El modelo no responde con el estilo esperado

El dataset de ejemplo es mínimo. Para notar una adaptación real, usa decenas/centenas/miles de ejemplos consistentes y evalúa con prompts que no estén copiados del training set.
