# HF QLoRA WSL2 Docker Kit

Proyecto completo para entrenar localmente un modelo de Hugging Face con una GPU NVIDIA de 8 GB de VRAM en WSL2 Ubuntu + Docker.

Optimizado para un portátil tipo ASUS ROG Strix 16 con 64 GB de RAM y una GPU NVIDIA portátil de 8 GB. Si tu `nvidia-smi` muestra otra GPU, no pasa nada: el perfil por defecto está pensado para el límite de 8 GB.

## Qué incluye

- Fine-tuning SFT de LLM causal con `trl.SFTTrainer`.
- LoRA/QLoRA con `peft` + `bitsandbytes` 4-bit NF4.
- Modelo por defecto: `Qwen/Qwen2.5-1.5B-Instruct`.
- Perfil rápido: `Qwen/Qwen2.5-0.5B-Instruct`.
- Perfil experimental: `Qwen/Qwen2.5-3B-Instruct`.
- Docker GPU para WSL2 Ubuntu.
- Dataset local JSONL de ejemplo.
- Entrenamiento con W&B offline por defecto.
- Publicación opcional a Hugging Face Hub usando `HF_TOKEN`.
- API local FastAPI para inferencia.
- Script CLI para chat/inferencia.
- Script para mergear el adaptador LoRA.
- CI básico de sintaxis/tests.

## Requisitos en Windows + WSL2

En PowerShell como administrador:

```powershell
wsl --update
wsl --install -d Ubuntu
wsl -l -v
```

Asegúrate de que Ubuntu esté en versión 2. Si no:

```powershell
wsl --set-version Ubuntu 2
wsl --set-default-version 2
```

Instala Docker Desktop, activa:

- Settings > General > Use WSL 2 based engine
- Settings > Resources > WSL Integration > Ubuntu
- GPU support funciona con `--gpus all`

Trabaja dentro del filesystem Linux, no en `/mnt/c`, para evitar I/O lento:

```bash
mkdir -p ~/projects
cd ~/projects
```

## Configuración de memoria WSL opcional

Copia `.wslconfig.example` a `C:\Users\<TU_USUARIO>\.wslconfig` y reinicia WSL:

```powershell
wsl --shutdown
```

Con 64 GB de RAM, el ejemplo reserva hasta 56 GB a WSL y 16 GB de swap. Ajusta si usas muchas apps abiertas.

## Primer arranque

```bash
unzip hf-qlora-wsl2-docker-kit.zip
cd hf-qlora-wsl2-docker-kit

cp .env.example .env
nano .env
```

Pon tu token de Hugging Face en `.env`:

```env
HF_TOKEN=hf_xxx
HF_HUB_REPO_ID=tu_usuario/qwen15b-qlora-asus
HF_HUB_PRIVATE=true
```

El token necesita permisos de escritura si vas a publicar.

## Build Docker

```bash
docker compose build
```

## Validar GPU dentro de Docker

```bash
docker compose run --rm test-gpu
```

Deberías ver `torch.cuda.is_available(): True` y el nombre de tu GPU.

## Entrenamiento rápido de humo, recomendado primero

Usa el modelo 0.5B para verificar todo:

```bash
docker compose run --rm train python -m src.train --config configs/qwen05b_smoke.yaml
```

## Entrenamiento recomendado para 8 GB VRAM

```bash
docker compose run --rm train
```

Equivale a:

```bash
docker compose run --rm train python -m src.train --config configs/qwen15b_8gb.yaml
```

La salida queda en:

```text
outputs/qwen15b_qlora_asus/final_adapter
```

## Inferencia CLI después de entrenar

```bash
docker compose run --rm train python -m src.infer \
  --config configs/qwen15b_8gb.yaml \
  --prompt "Dame una checklist para desplegar un modelo LoRA en local."
```

También puedes entrar en modo interactivo:

```bash
docker compose run --rm train python -m src.infer --config configs/qwen15b_8gb.yaml
```

El modo interactivo conserva el historial de la sesión (`/reset` lo vacía) y lo
recorta por **tokens**, no por número de mensajes: veinte turnos largos
desbordan la ventana igual que cien cortos, así que se descartan los turnos más
antiguos hasta que la conversación cabe dejando sitio para la respuesta.

## API local FastAPI

Después de entrenar:

```bash
docker compose up api
```

Prueba:

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Explica QLoRA en 5 líneas.","max_new_tokens":180}'
```

Conversación con varios turnos — se envía el historial completo, así que el
modelo tiene contexto para las preguntas de seguimiento:

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"messages":[
        {"role":"system","content":"Responde en español y de forma concisa."},
        {"role":"user","content":"¿Qué es QLoRA?"},
        {"role":"assistant","content":"Es fine-tuning con LoRA sobre un modelo cuantizado a 4 bits."},
        {"role":"user","content":"¿Y cuánta VRAM necesito?"}
      ]}'
```

Dos límites acotan el coste de cada petición: `MAX_MESSAGES` (50) mensajes y
`MAX_TOTAL_CHARS` (32.000) caracteres **sumando toda la conversación**, incluido
`prompt`. El segundo es el que de verdad acota: 50 mensajes de 32.000 caracteres
serían 1,6 millones, y el historial se tokeniza entero y se copia a la GPU en
cada llamada. El tope total coincide con el que ya regía cuando sólo se enviaba
un mensaje, de modo que admitir conversación no amplía lo que un cliente puede
hacer gastar al servidor.

Ese tope es una aproximación: un carácter no es un token -el ratio depende del
alfabeto- y la plantilla de chat añade los suyos. La comprobación que de verdad
protege la ventana de contexto se hace con el tokenizador delante, justo antes
de copiar nada a la GPU, reservando sitio para `max_new_tokens`. Si no cabe, la
API responde **422** diciendo cuántos tokens ocupa la conversación, cuántos se
piden de respuesta y cuántos admite el modelo, en lugar de fallar dentro de
`transformers` o agotar la memoria del dispositivo.

Enviar los turnos anteriores en `messages` y la pregunta nueva en `prompt` es
válido: el prompt se añade después del historial.

Health check — devuelve **503** mientras el modelo no está cargado, de modo que
una sonda de readiness no dé por buena la instancia durante el arranque (que
tarda: hay que descargar y cargar los pesos):

```bash
curl -i http://localhost:8000/health
```

### Variables de entorno de la API

| Variable | Por defecto | Descripción |
|----------|-------------|-------------|
| `GENERATION_QUEUE_TIMEOUT_S` | `60` | Segundos que espera una petición a que el modelo quede libre antes de devolver `503`. Sólo se genera de una en una, y el cronómetro corre desde que la petición entra. |
| `MAX_TOTAL_CHARS` | `32000` | Máximo de caracteres sumando `prompt` y todos los `messages`. |

## Publicar adaptador en Hugging Face Hub

Edita `.env`:

```env
HF_TOKEN=hf_xxx
HF_HUB_REPO_ID=tu_usuario/qwen15b-qlora-asus
HF_HUB_PRIVATE=true
```

Entrena con push automático activando `hub.push_to_hub: true` en el YAML, o publica manualmente:

```bash
docker compose run --rm train python -m src.push_to_hub \
  --config configs/qwen15b_8gb.yaml
```

## Mergear adaptador LoRA con el modelo base

Para generar un modelo fusionado:

```bash
docker compose run --rm train python -m src.merge_adapter \
  --config configs/qwen15b_8gb.yaml \
  --output-dir outputs/qwen15b_qlora_asus/merged
```

En 1.5B debería caber en 8 GB. En 3B puede requerir bajar carga o usar CPU/RAM.

## Tu propio dataset

Formato recomendado JSONL:

```json
{"instruction":"Resume este texto.","input":"Texto largo...","output":"Resumen..."}
{"instruction":"Responde como experto en MLOps.","input":"¿Qué es un model registry?","output":"Un model registry..."}
```

Archivos por defecto:

```text
data/train.jsonl
data/eval.jsonl
```

También soporta formatos TRL:

```json
{"prompt":"Pregunta","completion":"Respuesta"}
```

o conversación:

```json
{"messages":[{"role":"user","content":"Hola"},{"role":"assistant","content":"Hola, ¿en qué ayudo?"}]}
```

## Ajustes para 8 GB VRAM

El perfil recomendado usa:

- `load_in_4bit: true`
- LoRA `r: 8`
- batch por GPU `1`
- gradient accumulation `16`
- `max_length: 768`
- gradient checkpointing
- optimizador `paged_adamw_8bit`

Si hay OOM:

1. Baja `training.max_length` a `512`.
2. Baja LoRA `r` a `4`.
3. Usa `configs/qwen05b_smoke.yaml`.
4. Cierra apps que usen GPU.
5. Revisa que Docker tenga GPU y suficiente RAM WSL.

## Comandos útiles

```bash
make build
make gpu
make smoke
make train
make api
make chat PROMPT="¿Qué aprendiste del dataset?"
make push
```

## Estructura

```text
.
├── api/
│   └── app.py
├── configs/
│   ├── qwen05b_smoke.yaml
│   ├── qwen15b_8gb.yaml
│   └── qwen3b_8gb_experimental.yaml
├── data/
│   ├── train.jsonl
│   └── eval.jsonl
├── docs/
│   ├── DATASET_FORMAT.md
│   └── TROUBLESHOOTING.md
├── scripts/
├── src/
├── tests/
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── .env.example
```

## Seguridad

No subas `.env` a Git. `HF_TOKEN` nunca debe quedar en commits, issues, notebooks ni capturas.

### Migración a transformers 5

`requirements.txt` exige `transformers>=5.10.0` y `datasets>=5.0.1`. No es una
actualización cosmética: la rama 4.x arrastra cuatro RCE sin parche que afectan
a los caminos que este proyecto usa a diario -cargar un modelo del Hub con
`from_pretrained`, reanudar entrenamiento desde un checkpoint y guardar el
tokenizador-, y `datasets <= 5.0.0` añade un path traversal. Los identificadores
concretos y el porqué de cada suelo de versión están comentados en
`requirements.txt`.

Cambios que la migración obligó a hacer en el código:

| Antes | Ahora | Motivo |
|-------|-------|--------|
| `warmup_ratio=0.03` | `warmup_steps=0.03` | En transformers 5 `warmup_steps` acepta un float en `[0, 1)` como proporción y `warmup_ratio` ya no existe. La clave `warmup_ratio` de los YAML **no** cambia. |
| `save_safetensors=True` | *(eliminado)* | safetensors es el único formato de guardado, la opción ya no selecciona nada. |
| `torch_dtype=` | `dtype=` | Renombrado; el alias antiguo aún funciona pero avisa en cada carga. |

Las pruebas unitarias, `py_compile` y `pyflakes` pasan, pero el CI de este
repositorio no instala torch ni la pila de ML, así que **no** ejercitan un
entrenamiento real. Antes de confiar en esta rama para una tirada larga, pasa el
entrenamiento de humo, que es rápido y toca todo el camino crítico:

```bash
./scripts/smoke.sh
```
