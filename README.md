# HF QLoRA WSL2 Docker Kit

Proyecto completo para entrenar localmente un modelo de Hugging Face con una GPU NVIDIA de 8 GB de VRAM en WSL2 Ubuntu + Docker.

Optimizado para un portátil tipo ASUS ROG Strix 16 con 64 GB de RAM y una GPU NVIDIA portátil de 8 GB. Si tu `nvidia-smi` muestra otra GPU, no pasa nada: el perfil por defecto está pensado para el límite de 8 GB.

## Qué incluye

- Fine-tuning SFT de LLM causal con `trl.SFTTrainer`.
- LoRA/QLoRA con `peft` + `bitsandbytes` 4-bit NF4.
- Modelo por defecto: `Qwen/Qwen2.5-1.5B-Instruct`.
- Perfil rápido: `Qwen/Qwen2.5-0.5B-Instruct`.
- Perfil experimental: `Qwen/Qwen2.5-3B-Instruct`.
- Perfiles Llama para 8 GB portados de `qlora-rtx8gb`: `meta-llama/Llama-3.2-3B-Instruct` y `meta-llama/Llama-2-7b-chat-hf` (ver [Perfiles](#perfiles)).
- Docker GPU para WSL2 Ubuntu (imagen con usuario sin privilegios).
- Dataset local JSONL de ejemplo.
- Entrenamiento con W&B offline por defecto.
- Publicación opcional a Hugging Face Hub usando `HF_TOKEN`.
- API local FastAPI para inferencia, con carga del modelo en segundo plano, `/health` real, respuesta en streaming (SSE) y un endpoint compatible con OpenAI.
- Script CLI para chat/inferencia.
- Script para mergear el adaptador LoRA.
- Dependencias fijadas (`requirements.lock`), `ruff`, `mypy`, `pytest` con cobertura y CI en GitHub Actions.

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

Instala Docker Desktop (con Docker Compose 2.24 o superior), activa:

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
git clone https://github.com/jaisato/hf-qlora.git
cd hf-qlora

cp .env.example .env
nano .env
```

El `.env` es opcional: sin él todo funciona salvo publicar en el Hub, descargar modelos con acceso restringido (los perfiles `llama*`, que además piden aceptar la licencia en la página del modelo) y usar W&B online. Si vas a publicar, pon tu token de Hugging Face:

```env
HF_TOKEN=hf_xxx
HF_HUB_REPO_ID=tu_usuario/qwen15b-qlora-asus
HF_HUB_PRIVATE=true
```

El token necesita permisos de escritura si vas a publicar. Todas las variables están documentadas en `.env.example`.

El contenedor corre con un usuario sin privilegios (UID/GID 1000 por defecto), así que `outputs/` y `wandb/` quedan con ese propietario en tu disco. Si tu usuario de WSL tiene otro UID (`id -u`), pásalo al build con `APP_UID`/`APP_GID` en `.env`.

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

Junto al adaptador se escriben el tokenizador, `all_metrics.json` (en `output_dir`) y una model card generada desde `model_card_template.md`. La plantilla se renderiza **al arrancar**, con los valores de verdad y tirando el resultado: la card se escribe al final, y una `hub.model_card_template` rota descubierta ahí se lleva por delante la publicación tras horas de entrenamiento.

### Reanudar un entrenamiento interrumpido

`training.save_steps` va dejando `checkpoint-N` en `output_dir`. Para continuar
desde el último sin tener que mirar cuál es:

```bash
docker compose run --rm train python -m src.train \
  --config configs/qwen15b_8gb.yaml --resume-from-checkpoint auto
```

`auto` elige por **número de paso**, no por fecha: copiar o restaurar la carpeta
cambia las fechas y dejaría `checkpoint-50` por delante de `checkpoint-500`, que
es reanudar 450 pasos atrás sin que nada lo diga. También vale la ruta concreta
de un checkpoint, o `training.resume_from_checkpoint: auto` en el YAML. Si no
hay ninguno -o la ruta no existe- falla al instante, antes de descargar el
modelo y preparar el dataset.

## Perfiles

Todos los YAML de `configs/` están pensados para 8 GB de VRAM. Se elige uno
con `CONFIG`:

```bash
make train CONFIG=configs/llama32_3b_8gb.yaml
```

| Perfil | Modelo base | Licencia | `max_length` | LoRA | VRAM pico | Procedencia |
|---|---|---|---|---|---|---|
| `qwen05b_smoke.yaml` | `Qwen/Qwen2.5-0.5B-Instruct` | `apache-2.0` | 512 | r 8, los 7 lineales | 1,9 GiB | este kit (humo) |
| `qwen15b_8gb.yaml` | `Qwen/Qwen2.5-1.5B-Instruct` | `apache-2.0` | 768 | r 8, los 7 lineales | 3,5 GiB | este kit (por defecto) |
| `qwen15b_ultrachat.yaml` | `Qwen/Qwen2.5-1.5B-Instruct` | `apache-2.0` | 768 | r 8, los 7 lineales | como `qwen15b_8gb` | este kit (UltraChat 200k) |
| `qwen3b_8gb_experimental.yaml` | `Qwen/Qwen2.5-3B-Instruct` | `other` (Qwen Research) | 512 | r 4, los 7 lineales | 4,2 GiB | este kit |
| `llama32_3b_8gb.yaml` | `meta-llama/Llama-3.2-3B-Instruct` 🔒 | `llama3.2` | 1024 | r 16, `q_proj` + `v_proj` | 5,7 GiB | `qlora-rtx8gb` |
| `llama7b_8gb_tight.yaml` | `meta-llama/Llama-2-7b-chat-hf` 🔒 | `llama2` | 768 | r 8, `q_proj` + `v_proj` | 5,2 GiB | `qlora-rtx8gb` (variante chat) |

🔒 Acceso restringido en el Hub: acepta la licencia y pon `HF_TOKEN` en `.env`.

**Los perfiles `llama*` dan 800 pasos de optimizador exactos**, como su fuente:
con `max_steps > 0` transformers ignora `num_train_epochs` y repite el dataset
hasta completarlos. Con el `data/train.jsonl` de ejemplo (16 filas) eso son 400
épocas en el 3B y 800 en el 7B, así que antes de entrenar con ellos apunta
`dataset.train_file` a un dataset tuyo (o pon `max_steps: -1` para entrenar
por épocas).

La VRAM pico es la que reserva PyTorch con ejemplos que llenan `max_length`,
medida en una RTX 4070 Laptop de 8 GB; el contexto CUDA y, en WSL2, el
escritorio de Windows ocupan aparte. Los `llama*` se midieron con espejos
públicos de los mismos pesos, porque la cuenta con la que se midió no tiene
acceso a `meta-llama/*`, y el del 7B ya venía cuantizado en NF4: su cifra no
incluye la carga del id real, que cuantiza al vuelo 13,5 GB de pesos. Ninguno
de los dos se ha ejecutado aún con su modelo real; queda
[pendiente](docs/PROFILES.md#pendiente-ejecutarlos-con-el-modelo-real).

Los perfiles `llama*` vienen de
[`qlora-rtx8gb`](https://github.com/jaisato/qlora-rtx8gb) con las mismas
palancas de memoria; el de 7B usa la variante chat de Llama 2 porque este kit
entrena siempre con la plantilla de chat del tokenizador. Traen `hub.license`
para la model card, pero publicar un derivado de Llama tiene más condiciones
(el nombre, una copia del acuerdo, la atribución): ver
[Publicar](docs/PROFILES.md#publicar). La equivalencia clave a clave, lo que no
se portó y cómo se midió están en [`docs/PROFILES.md`](docs/PROFILES.md).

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

El puerto 8000 se publica en `127.0.0.1`, así que sólo responde desde esta máquina (con
Docker Desktop en WSL2, también desde el `localhost` de Windows). Para llegar desde otro
equipo de la red, o si con Docker Engine dentro de WSL2 Windows no ve `localhost:8000`,
`BIND_ADDRESS=0.0.0.0 docker compose up api` (o la misma variable en `.env`).
En ese caso define también `API_KEY` en `.env`: sin ella cualquiera que llegue al
puerto puede ocupar la GPU. Con `API_KEY` las rutas que generan (`/generate`,
`/generate/stream`, `/v1/chat/completions`) exigen `Authorization: Bearer <API_KEY>`
y responden **401** sin ella; `/health` sigue abierta para el healthcheck de compose,
pero sin la clave sólo devuelve `ok`, `loaded` y `loading` (el modelo, el adaptador, la GPU y el
error de carga, sólo con `Authorization: Bearer <API_KEY>`).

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

Los papeles tienen que alternar `user`/`assistant` empezando por `user` y la
conversación tiene que terminar en un turno `user` (es al que responde el
modelo); se admite un único `system`, al principio. Una conversación mal
formada devuelve **422** con el mensaje que falla, en lugar del 500 que antes
salía de la plantilla de chat. Enviar los turnos anteriores en `messages` y la
pregunta nueva en `prompt` es válido: el prompt se añade después del historial.

Dos límites acotan el coste de cada petición: `MAX_MESSAGES` (50) mensajes y
`MAX_TOTAL_CHARS` (32.000) caracteres **sumando toda la conversación**, incluido
`prompt`. El segundo es el que de verdad acota: 50 mensajes de 32.000 caracteres
serían 1,6 millones, y el historial se tokeniza entero y se copia a la GPU en
cada llamada.

Ese tope es una aproximación: un carácter no es un token -el ratio depende del
alfabeto- y la plantilla de chat añade los suyos. La comprobación que de verdad
protege la ventana de contexto se hace con el tokenizador delante, igual que en
el CLI: si la conversación no cabe, la API **descarta los turnos más antiguos**
hasta que quepa dejando sitio para `max_new_tokens`, y dice cuántos quitó en el
campo `trimmed_messages` de la respuesta. El último mensaje nunca se descarta;
si ni él solo cabe, la API responde **422** diciendo cuántos tokens ocupa,
cuántos se piden de respuesta y cuántos admite el modelo.

Si la GPU se queda sin memoria durante una petición, la API libera la caché de
CUDA y responde **503** con `Retry-After`: es transitorio, no un fallo del
servidor.

### Respuesta en streaming (SSE)

`POST /generate/stream` acepta exactamente el mismo cuerpo que `/generate` y
devuelve el texto según se genera, en formato Server-Sent Events:

```bash
curl -N -X POST http://localhost:8000/generate/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Explica QLoRA en 5 líneas.","max_new_tokens":180}'
```

```text
data: {"base_model_id":"Qwen/Qwen2.5-1.5B-Instruct","adapter":"outputs/...","trimmed_messages":0,"prompt_tokens":42}

data: {"delta":"QLoRA"}

data: {"delta":" combina"}

data: [DONE]
```

El primer evento son los metadatos que en `/generate` van en la respuesta
(`trimmed_messages`, `prompt_tokens`); los siguientes traen cada trozo de texto
en `delta`, y el flujo termina siempre con `data: [DONE]`.

Comparte con `/generate` el turno de generación (se genera de una en una), los
límites de tamaño, el recorte del historial y el trato del OOM. Las diferencias:

- El recorte y la comprobación del contexto se hacen **antes** de abrir el
  flujo, así que un prompt que no cabe sigue siendo un **422** de verdad y un
  servidor ocupado sigue siendo un **503**, no un error escondido dentro de un
  200.
- Un OOM **a mitad** del flujo ya no puede cambiar el código de respuesta: llega
  como un evento `{"error": ..., "code": 503}` seguido de `[DONE]`.
- Si el cliente cierra la conexión, la generación se aborta en el token
  siguiente y el turno queda libre; sin eso la GPU seguiría trabajando para
  nadie hasta `max_new_tokens` con la cola parada detrás.

Health check — el modelo se carga en segundo plano, así que el servidor acepta
conexiones en seguida y `/health` devuelve **503** (con `loading: true` y
`Retry-After`) hasta que los pesos están cargados, **200** después, y 503 con el
campo `error` si la carga falló. Una sonda de readiness no da por buena la
instancia durante el arranque:

```bash
curl -i http://localhost:8000/health
```

### Endpoint compatible con OpenAI

`POST /v1/chat/completions` sirve el subconjunto de la API de OpenAI que este
kit puede cumplir, para que cualquier cliente pensado para ella -el SDK oficial,
LangChain, una extensión del editor- apunte aquí cambiando `base_url`:

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen-qlora","messages":[{"role":"user","content":"¿Qué es QLoRA?"}],"max_tokens":180}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="no-hace-falta")
respuesta = client.chat.completions.create(
    model="qwen-qlora",
    messages=[{"role": "user", "content": "¿Qué es QLoRA?"}],
    stream=True,
)
```

| Campo | Qué hace aquí |
|-------|----------------|
| `messages` | La conversación, con las mismas reglas que `/generate`: un `system` opcional al principio, papeles alternos y último turno `user`. |
| `max_tokens` / `max_completion_tokens` | Tokens de respuesta (máx. 4096). Gana el segundo si vienen los dos. |
| `temperature`, `top_p` | Igual que en `/generate`. |
| `stream` | `true` devuelve `chat.completion.chunk` por SSE terminando en `data: [DONE]`. |
| `model` | Se devuelve tal cual en la respuesta (hay clientes que lo comprueban). El modelo que se sirve lo fija `BASE_MODEL_ID`/`ADAPTER_DIR_OR_REPO`, no la petición. |
| `n` | Sólo `1`: pedir más responde 422 en vez de devolver menos de lo pedido en silencio. |
| `stop`, `seed`, `logprobs`, `tools`, `presence_penalty`, `frequency_penalty`... | Se **ignoran**. Rechazarlos rompería a clientes que los mandan por defecto; aplicarlos a medias sería peor. |

`finish_reason` es `stop` cuando el modelo terminó solo y `length` cuando se
agotó `max_tokens`. Manda el token de fin de secuencia, no la cuenta: una
respuesta que lo pone justo en el último token disponible los ha gastado todos
y aun así la cerró el modelo, así que se anuncia como `stop`. La respuesta trae
`usage` con los tokens de prompt y de respuesta contados con el tokenizador.

**Todos** los errores de `/v1/...` usan el cuerpo que esperan esos clientes,
las 422 de validación del propio cuerpo incluidas (un `role` inexistente, un
`n` distinto de 1, un `messages` vacío):

```json
{"error": {"message": "messages: List should have at least 1 item after validation, not 0", "type": "invalid_request_error", "code": 422}}
```

El `{"detail": [...]}` de FastAPI es lo que sigue llegando fuera de `/v1`
(`/generate`, `/generate/stream`), donde no hay cliente de OpenAI que leerlo.
Sin `API_KEY` no hay autenticación y cualquier `api_key` vale. Con `API_KEY`
definida, el `api_key` del cliente tiene que ser esa clave: el SDK de OpenAI la
manda como `Authorization: Bearer`, que es justo lo que se comprueba, y el 401
llega también en el sobre de OpenAI.

### Variables de entorno de la API

| Variable | Por defecto | Descripción |
|----------|-------------|-------------|
| `BASE_MODEL_ID` | `Qwen/Qwen2.5-1.5B-Instruct` | Modelo base. |
| `ADAPTER_DIR_OR_REPO` | `outputs/qwen15b_qlora_asus/final_adapter` | Adaptador LoRA (carpeta o repo del Hub). `none` para servir sólo el modelo base. |
| `API_USE_4BIT` | `true` | Cargar el modelo base en 4 bits. |
| `TRUST_REMOTE_CODE` | `false` | Ejecutar el código del repo del modelo. Sólo para modelos que no están en transformers. |
| `MIXED_PRECISION` | `auto` | `auto`, `bf16`, `fp16` o `fp32`. |
| `ATTN_IMPLEMENTATION` | `sdpa` | Implementación de atención (`sdpa`, `eager`, `flash_attention_2`). |
| `GENERATION_QUEUE_TIMEOUT_S` | `60` | Segundos que espera una petición a que el modelo quede libre antes de devolver `503`. Sólo se genera de una en una, y el cronómetro corre desde que la petición entra. `0` es «sin cola»: se atiende si el turno está libre y se rechaza al instante si no lo está, sin esperar. |
| `MAX_TOTAL_CHARS` | `32000` | Máximo de caracteres sumando `prompt` y todos los `messages`. |
| `MAX_BODY_BYTES` | 12 × `MAX_TOTAL_CHARS` + 1 MiB | Máximo de bytes del cuerpo HTTP. FastAPI lee y decodifica el cuerpo entero antes de comprobar `API_KEY` y de validar el esquema, así que sin tope cualquiera que llegue al puerto podía llenar la RAM del proceso; pasado el tope la respuesta es **413** sin leer el resto. El valor por defecto admite cualquier petición que pase `MAX_TOTAL_CHARS`, aunque el cliente escape cada carácter en JSON. |
| `API_KEY` | (vacía) | Si se define, `/generate`, `/generate/stream` y `/v1/chat/completions` exigen `Authorization: Bearer <API_KEY>` (401 si falta o no coincide). `/health` queda abierta, pero sin la clave sólo dice `ok`/`loaded`/`loading`. Imprescindible con `BIND_ADDRESS=0.0.0.0`. |

Un valor mal formado (por ejemplo `GENERATION_QUEUE_TIMEOUT_S=60s`) no impide arrancar: se registra un aviso y se usa el valor por defecto.

## Inferencia por lotes (JSONL → JSONL)

Para responder a muchas peticiones de una vez sin cargar el modelo mil veces:

```bash
make batch IN=data/prompts.jsonl OUT=outputs/answers.jsonl
# o directamente:
python -m src.batch_infer --config configs/qwen15b_8gb.yaml \
  --input data/prompts.jsonl --output outputs/answers.jsonl \
  --batch-size 4 --max-new-tokens 256
```

Cada línea de entrada puede traer `prompt`, `instruction` (+`input`) o
`messages`, con un `id` opcional (si no lo hay, el id es el número de línea).
`prompt` también puede ser una lista de mensajes, como en el formato
prompt/completion del dataset, así que un fichero de evaluación se responde tal
cual (su `completion` se ignora); un objeto o una lista donde se espera texto
es un error de la fila, no una pregunta.
En `messages`, cada mensaje tiene que traer `role` y un `content` de texto no
vacío: sin esa comprobación, un `content` nulo o ausente se generaba a partir de
la palabra «None» o de nada, y la respuesta salía con el mismo aspecto que
cualquier otra. Cada línea de salida es `{"id", "prompt", "output"}`, o
`{"id", "error"}` si esa petición no se pudo atender —con el mismo `id` que
declaró la fila, para poder casar cada salida con su entrada.

- **Reanudable**: la salida se escribe según se genera y al volver a lanzarlo se
  saltan los `id` que ya están en el fichero. Un proceso muerto a mitad no
  obliga a repetir nada (una última línea a medio escribir se ignora y esa
  petición se reintenta).
- **Por lotes**, que es donde la GPU rinde, con relleno **a la izquierda**: en un
  decoder-only el modelo continúa a partir del último token, así que rellenar
  por la derecha haría que las filas cortas continuaran a partir de tokens de
  relleno y sus respuestas salieran basura.
- Un prompt que no cabe en el contexto, o un lote que se queda sin memoria, se
  anotan como error en su línea y el trabajo sigue; con `--batch-size 1` se
  reintenta lo que falló. El código de salida es 1 si hubo algún error.
- El progreso va a **stderr**, así que `stdout` queda libre.
- `--limit N` procesa sólo N pendientes (útil para probar; `0` no procesa
  ninguna y un negativo se rechaza), `--max-new-tokens N` sustituye el
  presupuesto de la configuración y tiene que ser mayor que cero,
  `--adapter-dir` sirve otro adaptador y `--quiet` calla el progreso.
- `dataset.system_prompt` se aplica también aquí, a la fila que no traiga un
  turno `system` propio: es el mismo que antepone el entrenamiento, y generar
  sin él es generar con una plantilla distinta de aquella con la que el modelo
  aprendió.

## Evaluar el adaptador entrenado

`all_metrics.json` guarda la pérdida del último paso de entrenamiento, que
depende del checkpoint y del scheduler. Para medir el adaptador tal y como se
va a usar:

```bash
make evaluate CONFIG=configs/qwen15b_8gb.yaml
# o directamente:
python -m src.evaluate --config configs/qwen15b_8gb.yaml --samples 3
python -m src.evaluate --config configs/qwen15b_8gb.yaml --adapter-dir none   # el modelo base, para comparar
```

Recorre `dataset.eval_file` (o `--eval-file`) y da **loss** y **perplexity**,
medidas sólo sobre la respuesta -los tokens del prompt se enmascaran, igual que
en el entrenamiento con `completion_only_loss`- y ponderadas por tokens, así
que un ejemplo largo pesa lo que ocupa. Con `--samples N` genera además las N
primeras respuestas junto a su referencia, para leerlas.

El informe se escribe en `metrics.json` **junto al adaptador** (o en
`training.output_dir` si el adaptador es un repo del Hub; `--output` lo
cambia, salvo que apunte al propio fichero de evaluación: se escribe
truncando, así que eso lo borraría, y se rechaza antes de cargar el modelo).
`--json` lo saca también por pantalla. Los ejemplos que no caben en
`training.max_length` se descartan y se cuentan aparte: mezclarlos truncados
con los enteros haría la cifra incomparable entre datasets.

## Publicar adaptador en Hugging Face Hub

Edita `.env`:

```env
HF_TOKEN=hf_xxx
HF_HUB_REPO_ID=tu_usuario/qwen15b-qlora-asus
HF_HUB_PRIVATE=true
```

Entrena con push automático activando `hub.push_to_hub: true` en el YAML (se comprueba **antes** de entrenar que existen `HF_TOKEN` y `HF_HUB_REPO_ID`), o publica manualmente:

```bash
docker compose run --rm train python -m src.push_to_hub \
  --config configs/qwen15b_8gb.yaml
```

Los dos caminos suben sólo la carpeta final del adaptador (con su model card) y
excluyen lo que no debe salir de la máquina: `training_args.bin` (el pickle de
los argumentos de entrenamiento), estados del optimizador y del scheduler,
estados aleatorios y checkpoints intermedios. La visibilidad del repo se aplica
también cuando ya existía (`HF_HUB_PRIVATE` o `--private true|false`).

Con `hub.license` en el YAML (un identificador del Hub, como `llama3.2`), la
card declara la licencia en su frontmatter; los perfiles `llama*` la traen.
Publicar un derivado de Llama tiene más condiciones: una copia del acuerdo y su
aviso de atribución y, en Llama 3.2, un nombre que empiece por «Llama» y
«Built with Llama» a la vista. Ver [Publicar](docs/PROFILES.md#publicar).

## Mergear adaptador LoRA con el modelo base

Para generar un modelo fusionado:

```bash
docker compose run --rm train python -m src.merge_adapter \
  --config configs/qwen15b_8gb.yaml \
  --output-dir outputs/qwen15b_qlora_asus/merged
```

Opciones: `--adapter-dir` (carpeta local o repo del Hub; por defecto
`training.final_adapter_dir`), `--device-map auto|cpu|cuda` y `--max-shard-size`
(por defecto `2GB`). El resultado incluye el tokenizador y una model card
(`model_card_merged_template.md`).

`outputs/final_adapter` y `usuario/modelo` tienen la misma forma, así que si la
carpeta no está pero su primer tramo sí -un `outputs/` con el nombre mal
escrito, o un `usuario/` que por casualidad existe aquí-, el comando se para y
pregunta en vez de elegir: `./usuario/modelo` es la carpeta y
`hf://usuario/modelo` es el repo del Hub.

En 1.5B debería caber en 8 GB. En 3B puede requerir `--device-map cpu` (se fusiona en RAM).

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

Si sólo tienes un fichero, `dataset.eval_ratio: 0.1` reserva esa fracción del
train como evaluación. Un `eval_file` que no existe es un error, no un aviso.
Más detalles y los errores que se detectan en `docs/DATASET_FORMAT.md`.

### Revisar el dataset antes de entrenar

```bash
make validate-data CONFIG=configs/qwen15b_8gb.yaml
# o directamente:
python -m src.validate_dataset --config configs/qwen15b_8gb.yaml
python -m src.validate_dataset --train-file data/train.jsonl --tokenizer none
python -m src.validate_dataset --config configs/qwen15b_8gb.yaml --json
```

Recorre cada fila con la misma función que el entrenamiento
(`to_prompt_completion`), después de alinear el esquema igual que hace
`datasets`, y dice:

- **distribución de formatos** (`instruction/output`, `prompt/completion`, `messages`, `desconocido`);
- **filas que el entrenamiento no podrá convertir**, con su número de línea y el
  motivo: JSON inválido, campos vacíos, sin turno `user`, sin turno `assistant`,
  papeles que no alternan, una respuesta objetivo con más de un turno
  `assistant` (pegada al prompt rompe la alternancia que exigen las plantillas
  estrictas), columnas que no encajan con ningún formato;
- **duplicados**, agrupados por las líneas que comparten prompt y respuesta (el rol y
  el contenido de cada mensaje, la misma comparación que la fuga train/eval);
- **fuga train/eval**: con `dataset.eval_file` (o `--train-file` y `--eval-file`), las
  filas de evaluación que ya están en el train con el mismo prompt y la misma respuesta,
  por número de línea. Es un aviso, como los duplicados, pero la `eval_loss` y la
  perplejidad de `make evaluate` las miden como si fueran nuevas;
- **percentiles de longitud** (p50/p90/p95/p99) y cuántos ejemplos pasan de
  `training.max_length`, que son los que se truncan al entrenar.

Sale con código **1** si encuentra errores y **2** si no puede ni ejecutarse
(fichero o configuración que no existen), así que sirve de puerta en un script.
Un fichero sin ninguna fila -vacío, o con sólo líneas en blanco- cuenta como
error: no hay nada que entrenar, y sin esto salía válido y `SFTTrainer` recibía
cero ejemplos.
`--max-errors N` limita cuántos se detallan (el recuento sigue completo) y
`--json` da el informe entero para procesarlo.

Las longitudes se miden **en tokens** con el tokenizador del modelo base. Si no
se puede cargar (sin `transformers`, sin caché ni red) el informe pasa a
caracteres, lo dice, y omite la comparación con `training.max_length`: el ratio
carácter/token depende del idioma y compararlos daría un porcentaje inventado.

## Configuración: esquema y comprobación

El YAML se valida al cargarlo contra un esquema tipado (`src/config_schema.py`,
pydantic). Una clave que no existe, un valor fuera de rango o de otro tipo
detienen el arranque en milisegundos con un mensaje que nombra la clave, en vez
de colarse como valor por defecto y aparecer horas después dentro del modelo:

```text
La configuración de configs/mio.yaml no es válida:
  - training.lerning_rate: clave desconocida (revisa si es una errata)
  - lora.r: Input should be greater than or equal to 1 (valor recibido: 0)
  - dataset.eval_ratio: Input should be less than 1 (valor recibido: 1.5)
```

Para ver la configuración **resuelta** -con los valores por defecto ya
aplicados y `final_adapter_dir`/`run_name` derivados, que es lo que de verdad
va a usar el entrenamiento-:

```bash
make print-config CONFIG=configs/qwen15b_8gb.yaml
# o, sin Docker:
python -m src.print_config --config configs/qwen15b_8gb.yaml
python -m src.print_config --config configs/qwen15b_8gb.yaml --section training
python -m src.print_config --config configs/qwen15b_8gb.yaml --json
```

Secciones y claves admitidas:

| Sección | Claves |
|---------|--------|
| (raíz) | `project_name`, `seed` |
| `model` | `base_model_id`, `trust_remote_code`, `attn_implementation` (`sdpa`\|`eager`\|`flash_attention_2`), `use_4bit`, `bnb_4bit_quant_type` (`nf4`\|`fp4`), `bnb_4bit_use_double_quant`, `mixed_precision` (`auto`\|`bf16`\|`fp16`\|`fp32`) |
| `dataset` | `train_file`, `eval_file`, `eval_ratio` (0 ≤ x < 1), `hf_dataset`, `hf_config`, `train_split`, `eval_split`, `max_train_samples`, `max_eval_samples`, `dataset_num_proc`, `system_prompt` |
| `training` | `output_dir`, `final_adapter_dir`, `run_name`, `num_train_epochs`, `max_steps`, `per_device_train_batch_size`, `per_device_eval_batch_size`, `gradient_accumulation_steps`, `learning_rate`, `lr_scheduler_type`, `warmup_ratio`, `weight_decay`, `max_grad_norm`, `max_length`, `packing`, `gradient_checkpointing`, `optim`, `logging_steps`, `save_steps`, `eval_steps`, `save_total_limit`, `report_to`, `torch_empty_cache_steps`, `resume_from_checkpoint` |
| `lora` | `r`, `alpha`, `dropout`, `bias` (`none`\|`all`\|`lora_only`), `target_modules` (lista o `all-linear`) |
| `hub` | `push_to_hub`, `repo_id_env`, `private_env`, `commit_message`, `model_card_template`, `license` (identificador del Hub, p. ej. `llama3.2`; va al frontmatter de la card) |
| `generation` | `max_new_tokens`, `temperature`, `top_p`, `repetition_penalty` |

Todas tienen valor por defecto: un YAML vacío es una configuración válida. Lo
que el esquema **no** decide es si hay dataset — `src/infer.py` y
`src/merge_adapter.py` leen el mismo fichero y no lo necesitan; entrenar sin
`dataset.train_file` ni `dataset.hf_dataset` lo sigue rechazando `src/train.py`,
antes de cargar el modelo.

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
make build      # docker compose build
make gpu        # valida la GPU dentro del contenedor
make smoke      # entrenamiento de humo (0.5B)
make train      # entrenamiento con CONFIG (por defecto configs/qwen15b_8gb.yaml)
make api        # levanta la API
make shell      # bash dentro del contenedor con GPU
make chat PROMPT="¿Qué aprendiste del dataset?"
make push       # publica el adaptador en el Hub
make merge      # fusiona adaptador y modelo base
make print-config # valida el YAML y enseña la configuración resuelta
make validate-data # revisa el dataset antes de entrenar
make evaluate   # loss y perplexity del adaptador sobre dataset.eval_file
make batch IN=data/prompts.jsonl OUT=outputs/answers.jsonl  # inferencia por lotes
make clean      # borra outputs/, wandb/ y cachés
```

## Desarrollo y calidad

Los tests, el lint y el typecheck corren por defecto **dentro del contenedor**
(servicio `tools`, sin GPU), así que no necesitas Python en el host:

```bash
make test        # pytest con cobertura (mínimo 80 %)
make lint        # ruff check + ruff format --check
make format      # ruff format + ruff check --fix
make typecheck   # mypy src api
make check       # lint + typecheck + test
make lock        # regenera requirements.lock (uv pip compile)
make audit       # pip-audit del lock y del entorno
make lint-docker # hadolint sobre el Dockerfile (necesita hadolint en el host)
```

Para usar un entorno local en vez del contenedor, instala las dependencias de
desarrollo (ligeras: sin torch ni la pila de ML, que los tests sustituyen por
dobles) y vacía `RUNNER`:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
make test RUNNER=
```

### Dependencias

| Fichero | Qué es |
|---------|--------|
| `requirements.txt` | Dependencias de ejecución con cotas (`transformers>=5.25,<6`, `datasets>=5.1,<6`, `trl<1`, `huggingface_hub>=2.4,<3`, ...). |
| `requirements.lock` | Resolución exacta de las anteriores para Python 3.12/Linux, generada con `scripts/lock.sh`. Es lo que instala el Dockerfile. |
| `requirements-torch.txt` | Versión de torch (2.13.0). Se instala aparte con el wheel de la plataforma (cu129 en Docker, cpu en CI) y sirve de restricción al compilar el lock. |
| `requirements-dev.txt` | Herramientas (pytest, ruff, mypy, pip-audit, uv) y las dependencias ligeras que importan los tests. |

Para actualizar dependencias: edita las cotas en `requirements.txt`, ejecuta `make lock` y revisa el diff de `requirements.lock`.

El lock no lleva torch ni las librerías CUDA que arrastra: dependen del wheel
que se instale, y fijar las del wheel genérico de PyPI chocaría con el de
cu129 (y en CI, sobre el wheel cpu, descargaría gigas de cuBLAS y cuDNN que
nada usa). `scripts/lock.sh` las excluye por nombre en sus dos generaciones
(`nvidia-*-cu12` y `triton` hasta torch 2.8; `cuda-toolkit`, `cuda-bindings`
y `nvidia-*` con o sin sufijo `-cu13` desde 2.9), y
`tests/test_project_layout.py` falla si el lock vuelve a emitir alguna.

#### Python, CUDA y bloqueos de caché

La imagen usa Ubuntu 24.04 con Python 3.12 (incluidas sus cabeceras), CUDA
12.9.1 y torch 2.13.0 del índice cu129. El lock se resuelve para Python 3.12;
la suite ligera cubre Python 3.12 y 3.13. Python 3.10/3.11 deja de ser una
plataforma soportada por esta imagen y este lock. En instalaciones locales,
crea un entorno nuevo con `python3.12 -m venv .venv` y reinstala dependencias.

`filelock>=4.2.1,<5` permite retirar las doce excepciones de la rama 3.x.
`make audit` comprueba el lock y las dependencias ligeras sin ignorar avisos.
El build ejecuta `pip check`; cambiar `CUDA_IMAGE` exige conservar Python
3.12 y sus cabeceras para los kernels compilados por Triton.

Para validar la imagen sin descargar modelos ni ejecutar un entrenamiento:

```bash
docker compose build tools
docker compose run --rm tools python -m pip check
docker compose run --rm -e REQUIRE_HEAVY_DEPS=1 -e CUDA_VISIBLE_DEVICES= tools pytest tests/heavy/test_real_stack_smoke.py -q
docker compose run --rm -e REQUIRE_CUDA=1 test-gpu pytest tests/heavy/test_cuda_smoke.py -q
```

La prueba CUDA verifica matmul/autograd, cuantización NF4 y un kernel de
Triton en la GPU. Si se exige CUDA y no está disponible, falla. Las pruebas
pesadas de CPU también se ejecutan en las PR antes de fusionarlas.

#### Migración a transformers 5

Las cotas anteriores (`transformers<5`, `datasets<5`, `huggingface_hub<1`)
arrastraban cinco avisos de seguridad sin arreglo dentro de esas ramas
(PYSEC-2026-2288/2289/2290 y CVE-2026-9856 en transformers, PYSEC-2026-3716 en
datasets), que `scripts/audit.sh` tenía que aceptar uno a uno. El suelo que
los cierra todos es transformers 5.10 y datasets 5.0.1. CVE-2026-145808
sube el suelo de transformers a 5.25.0; esa versión exige `huggingface_hub`
2.x, y datasets 5.0.1 todavía pide hub `<2`, así que el suelo de datasets
pasa a 5.1.0. Lo que cambió en el código al subir de rama mayor, por si
mantienes un fork con la 4.x:

- `warmup_ratio` desaparece de `TrainingArguments`: la proporción del YAML
  (`training.warmup_ratio`, que conserva su nombre) viaja a `SFTConfig` como
  `warmup_steps` en coma flotante dentro de `[0, 1)`, que la 5 interpreta como
  proporción. Un `1.0` (todo el entrenamiento, que la 4.x admitía) ya no tiene
  traducción: la 5 lo leería como un solo paso, así que el esquema lo rechaza.
- `save_safetensors` desaparece (safetensors es el único formato de guardado).
- `torch_dtype` pasa a `dtype` en `from_pretrained` (ya estaba hecho).
- transformers 5.25 exige `huggingface_hub` 2.x; lo que este kit importa de él
  (`create_repo`, `upload_folder`, `update_repo_settings`) no cambia.

torch pasa a 2.13.0, la versión que `peft`/`trl` de esa generación piden. El
job `heavy-cpu` de CI instala ese torch desde el índice `cpu` y ejecuta
`tests/heavy` con la pila real, así que es quien comprueba que los argumentos
de `SFTConfig` siguen siendo los que trl acepta. El índice `cu128` de PyTorch
no publica torch posterior a 2.11.0, así que el Dockerfile usa `cu129`, que sí
tiene 2.13.0 (comprobado el 2026-10-04 en https://download.pytorch.org/whl/cu129/torch/).
Para otro índice o imagen base, usa los `build args` `PYTORCH_CUDA_INDEX` y
`CUDA_IMAGE` del Dockerfile.

### CI

`.github/workflows/ci.yml` ejecuta en cada push y pull request:

- **Python**, el workflow reutilizable [`python-ci`](https://github.com/jaisato/.github/blob/main/.github/workflows/python-ci.yml) de `jaisato/.github`: `ruff check` y `ruff format --check` (job *Lint*), `mypy src api` (*Tipos*) y la suite ligera con cobertura mínima del 80 % en Python 3.12 y 3.13 (*Tests*). Instala sólo `requirements-dev.txt`, sin torch ni la pila de ML.
- **hadolint + actionlint**: `hadolint` sobre el Dockerfile y `actionlint` sobre los workflows, que el reutilizable no cubre.
- **heavy-cpu**: instala torch CPU y la pila real (trl, transformers, peft, datasets) desde el lock y ejecuta `tests/heavy`, que con un modelo diminuto construye el `SFTConfig` real con los argumentos de `src/train.py`, normaliza `data/*.jsonl` con `datasets` y recorre carga, generación, streaming (`TextIteratorStreamer` y el criterio de parada), evaluación (pérdida con etiquetas enmascaradas), inferencia por lotes (relleno a la izquierda real), fusión y los endpoints de la API. Es el único sitio que puede detectar un argumento que trl no acepta, o que la pila deje de admitir algo de lo que dependen esas rutas.

No se construye la imagen CUDA en CI (pesa demasiado para los runners; el build del reutilizable queda desactivado); el Dockerfile se valida con hadolint. Las acciones de terceros van ancladas a un SHA, con la versión en un comentario, y la imagen de actionlint a un digest.

`.github/workflows/audit.yml` ejecuta `pip-audit` sobre `requirements.lock` y el entorno de desarrollo (`scripts/audit.sh`, sin excepciones de vulnerabilidades). Corre en cada push y pull request y, además, el día 1 de cada mes por programación: un aviso publicado contra una versión que el lock ya fija llega sin ningún commit, y sólo una ejecución programada lo pone en rojo. GitHub desactiva los workflows programados tras 60 días sin commits y avisa por correo; se reactivan desde la pestaña Actions. No usa el pip-audit del reutilizable, que hace una sola pasada: aquí son dos (el lock con `--no-deps`, para no resolver torch, y `requirements-dev.txt`) sin lista de avisos ignorados, tanto en CI como en `make audit`.

## Estructura

```text
.
├── api/
│   ├── app.py                 FastAPI: /health, /generate, /generate/stream y /v1/chat/completions
│   └── schemas.py             Modelos de petición/respuesta y lectura del entorno
├── configs/                   perfiles para 8 GB (ver docs/PROFILES.md)
│   ├── llama32_3b_8gb.yaml
│   ├── llama7b_8gb_tight.yaml
│   ├── qwen05b_smoke.yaml
│   ├── qwen15b_8gb.yaml
│   ├── qwen15b_ultrachat.yaml
│   └── qwen3b_8gb_experimental.yaml
├── data/
│   ├── train.jsonl
│   └── eval.jsonl
├── docs/
│   ├── DATASET_FORMAT.md
│   ├── PROFILES.md            tabla de perfiles, procedencia y VRAM medida
│   └── TROUBLESHOOTING.md
├── scripts/                   wrappers de docker compose, lock.sh, audit.sh
├── src/
│   ├── train.py               entrenamiento SFT + publicación
│   ├── infer.py               CLI de inferencia/chat
│   ├── merge_adapter.py       fusión adaptador + base
│   ├── push_to_hub.py         publicación manual
│   ├── hub.py                 subida al Hub con lista de exclusión
│   ├── model_card.py          model cards desde las plantillas
│   ├── config_schema.py       esquema pydantic del YAML
│   ├── print_config.py        imprime la configuración resuelta
│   ├── validate_dataset.py    revisa el dataset antes de entrenar
│   ├── evaluate.py            loss/perplexity de un adaptador
│   ├── batch_infer.py         inferencia por lotes, reanudable
│   ├── model_loader.py, data_utils.py, chat.py, config.py, oom.py, check_gpu.py
├── tests/                     suite ligera (sin torch) y tests/heavy (pila real, CI)
├── model_card_template.md     plantilla de la card del adaptador
├── model_card_merged_template.md
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml             configuración de ruff, mypy, pytest y coverage
├── requirements*.txt, requirements.lock
└── .env.example
```

## Migración desde versiones anteriores

- Las cachés de modelos viven ahora en volúmenes nuevos (`hf_home`, `torch_home`) porque el contenedor ya no corre como root y no podría escribir en los antiguos. Los volúmenes `hf_cache`/`torch_cache` se pueden borrar con `docker volume rm hf-qlora-wsl2_hf_cache hf-qlora-wsl2_torch_cache`.
- Si tu `.env` tenía `HF_HOME`, `TRANSFORMERS_CACHE` o `HF_DATASETS_CACHE`, ya no mandan: `docker-compose.yml` los fija en `environment`, que gana a `env_file`, apuntando al home del usuario del contenedor. Puedes quitarlos del `.env` igualmente.
- `hub.push_to_hub: true` exige `HF_TOKEN` y `HF_HUB_REPO_ID` antes de empezar a entrenar.

## Seguridad

No subas `.env` a Git. `HF_TOKEN` nunca debe quedar en commits, issues, notebooks ni capturas. El token tampoco se pasa a `SFTConfig`: así no acaba dentro de `training_args.bin`, que además nunca se sube al Hub.
