"""Esquema tipado de la configuración YAML.

Antes el YAML era un diccionario libre que cada módulo leía con
`cfg.get("seccion", {}).get("clave", default)`. Una errata (`lerning_rate`,
`max_lenght`) no fallaba: se leía el valor por defecto y el entrenamiento
arrancaba con otra cosa, y el fallo -si es que se notaba- aparecía horas
después, en el modelo. Un valor imposible (`eval_ratio: 1.5`, `lora.r: 0`)
tampoco: reventaba dentro de peft o de datasets, con una traza que no
mencionaba el fichero.

Aquí se declara qué claves existen, de qué tipo son y en qué rango, con
`extra="forbid"`: cualquier clave que no esté en el esquema es un error que
nombra la sección y la clave. La validación tarda milisegundos y ocurre al
cargar, antes de descargar un modelo o un dataset.

Lo que **no** se valida aquí son las reglas que dependen de para qué se use la
configuración: `src/infer.py` y `src/merge_adapter.py` cargan el mismo fichero
y no necesitan dataset, así que "hay que configurar train_file o hf_dataset" lo
sigue exigiendo `src/train.py` cuando de verdad va a entrenar.
"""

from __future__ import annotations

import os
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import ErrorDetails

MixedPrecision = Literal["auto", "bf16", "bfloat16", "fp16", "float16", "half", "fp32", "float32"]
AttnImplementation = Literal["sdpa", "eager", "flash_attention_2"]
# Miembro por miembro `transformers.SchedulerType`, en su orden, para todo el
# rango de transformers que fija requirements.txt (>=5.25.0,<6). El esquema
# rechaza lo que no esté aquí, así que una ausencia no es una omisión: es un
# scheduler que el runtime acepta y esta validación refusa antes de llegar a
# él. `cosine_warmup_with_min_lr` faltaba, y una configuración que lo usaba y
# entrenaba -la validación anterior dejaba pasar cualquier nombre- pasó a
# fallar con ConfigError nada más arrancar. `greedy` entra con transformers
# 5.25+.
LrSchedulerType = Literal[
    "linear",
    "cosine",
    "cosine_with_restarts",
    "polynomial",
    "constant",
    "constant_with_warmup",
    "inverse_sqrt",
    "reduce_lr_on_plateau",
    "cosine_with_min_lr",
    "cosine_warmup_with_min_lr",
    "warmup_stable_decay",
    "greedy",
]


class _Section(BaseModel):
    """Base de todas las secciones: prohíbe claves desconocidas."""

    model_config = ConfigDict(extra="forbid")


class ModelCfg(_Section):
    base_model_id: str = Field(default="Qwen/Qwen2.5-1.5B-Instruct", min_length=1)
    trust_remote_code: bool = False
    attn_implementation: AttnImplementation = "sdpa"
    use_4bit: bool = True
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True
    mixed_precision: MixedPrecision = "auto"


class DatasetCfg(_Section):
    train_file: str | None = None
    eval_file: str | None = None
    # Fracción del train que se reserva como evaluación cuando no hay eval_file.
    # 1.0 dejaría el entrenamiento sin datos, así que el extremo queda fuera.
    eval_ratio: float = Field(default=0.0, ge=0.0, lt=1.0)
    hf_dataset: str | None = None
    hf_config: str | None = None
    train_split: str = Field(default="train", min_length=1)
    eval_split: str | None = None
    # 0 (o None) significa "sin límite", igual que en `_select_samples`.
    max_train_samples: int | None = Field(default=None, ge=0)
    max_eval_samples: int | None = Field(default=None, ge=0)
    dataset_num_proc: int = Field(default=1, ge=1)
    system_prompt: str | None = None


class TrainingCfg(_Section):
    output_dir: str = Field(default="outputs/run", min_length=1)
    # Se resuelve a `<output_dir>/final_adapter` si no se indica.
    final_adapter_dir: str | None = None
    # Se resuelve a `project_name` en `TrainConfig`.
    run_name: str | None = None
    num_train_epochs: float = Field(default=3.0, gt=0.0)
    # -1 = sin tope de pasos (manda num_train_epochs); cualquier otro valor
    # negativo es una errata.
    max_steps: int = Field(default=-1, ge=-1)
    per_device_train_batch_size: int = Field(default=1, ge=1)
    per_device_eval_batch_size: int = Field(default=1, ge=1)
    gradient_accumulation_steps: int = Field(default=16, ge=1)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    lr_scheduler_type: LrSchedulerType = "cosine"
    # Estrictamente menor que 1: transformers 5 recibe la proporción como un
    # `warmup_steps` en coma flotante y lee cualquier valor >= 1 como un número
    # de pasos. Un 1.0 -todo el entrenamiento, que la 4.x admitía- sería un
    # solo paso, en silencio; ver `_warmup_steps` en src/train.py.
    warmup_ratio: float = Field(default=0.03, ge=0.0, lt=1.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    max_grad_norm: float = Field(default=0.3, gt=0.0)
    max_length: int = Field(default=768, ge=8)
    packing: bool = False
    gradient_checkpointing: bool = True
    optim: str = Field(default="paged_adamw_8bit", min_length=1)
    logging_steps: int = Field(default=10, ge=1)
    save_steps: int = Field(default=50, ge=1)
    eval_steps: int = Field(default=50, ge=1)
    save_total_limit: int = Field(default=2, ge=1)
    # "wandb", "wandb,tensorboard", ["wandb"], "none" o nada: lo normaliza
    # `src.config.as_report_to`.
    report_to: str | list[str] | None = None
    torch_empty_cache_steps: int | None = Field(default=None, ge=1)
    # Ruta de un checkpoint, "auto" (el más reciente de output_dir) o nada.
    resume_from_checkpoint: str | None = None

    @model_validator(mode="after")
    def _resolve_final_adapter_dir(self) -> TrainingCfg:
        if not self.final_adapter_dir:
            self.final_adapter_dir = os.path.join(self.output_dir, "final_adapter")
        return self


class LoraCfg(_Section):
    r: int = Field(default=8, ge=1)
    alpha: int = Field(default=16, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    bias: Literal["none", "all", "lora_only"] = "none"
    # Lista de módulos o la cadena "all-linear".
    target_modules: str | list[str] | None = None


class HubCfg(_Section):
    push_to_hub: bool = False
    repo_id_env: str = Field(default="HF_HUB_REPO_ID", min_length=1)
    private_env: str = Field(default="HF_HUB_PRIVATE", min_length=1)
    commit_message: str | None = None
    model_card_template: str | None = None
    # Identificador de licencia del Hub (`apache-2.0`, `llama3.2`, `llama2`,
    # `other`...) para el `license:` del frontmatter de la card del adaptador.
    # Sin él la card no declara ninguna. Va tal cual dentro del YAML de la
    # card, así que sólo se admite la forma de esos identificadores.
    license: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9.+-]*$")


class GenerationCfg(_Section):
    max_new_tokens: int = Field(default=256, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=5.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.05, gt=0.0, le=5.0)

    @model_validator(mode="after")
    def _top_p_requires_sampling(self) -> GenerationCfg:
        # La misma regla que en la API (`api/schemas.py`): con temperature 0 se
        # decodifica greedy y top_p ni se envía, así que 0 es válido ahí; con
        # muestreo activo transformers lo rechaza desde dentro de generate().
        if self.top_p == 0.0 and self.temperature > 0.0:
            raise ValueError("top_p debe ser mayor que 0 salvo que temperature sea 0 (decodificación greedy)")
        return self


class TrainConfig(BaseModel):
    """La configuración completa, con todo resuelto."""

    model_config = ConfigDict(extra="forbid")

    project_name: str = Field(default="hf-qlora-wsl2", min_length=1)
    seed: int = Field(default=42, ge=0)
    model: ModelCfg = Field(default_factory=ModelCfg)
    dataset: DatasetCfg = Field(default_factory=DatasetCfg)
    training: TrainingCfg = Field(default_factory=TrainingCfg)
    lora: LoraCfg = Field(default_factory=LoraCfg)
    hub: HubCfg = Field(default_factory=HubCfg)
    generation: GenerationCfg = Field(default_factory=GenerationCfg)

    @model_validator(mode="after")
    def _resolve_run_name(self) -> TrainConfig:
        if not self.training.run_name:
            self.training.run_name = self.project_name
        return self

    def to_dict(self) -> dict[str, Any]:
        """La configuración resuelta como diccionario plano.

        Es lo que devuelve `load_config()`: el resto del código la lee con
        `cfg["seccion"]["clave"]` desde antes de que existiera el esquema, y no
        hay razón para reescribirlo -ni para tener dos maneras de leer lo mismo-.
        """
        return self.model_dump()


class ConfigError(ValueError):
    """Configuración inválida, con una línea por problema y la clave que falla.

    Hereda de `ValueError` a propósito: era lo que lanzaba `load_config` para un
    YAML que no fuera un mapa, y quien ya lo capturaba sigue funcionando.
    """

    def __init__(self, source: str, problems: list[str]) -> None:
        self.source = source
        self.problems = problems
        detail = "\n".join(f"  - {problem}" for problem in problems)
        super().__init__(f"La configuración de {source} no es válida:\n{detail}")


def _describe(error: ErrorDetails) -> str:
    """Una línea legible por error de pydantic, empezando por la clave."""
    location = ".".join(str(part) for part in error["loc"]) or "(raíz)"
    if error["type"] == "extra_forbidden":
        return f"{location}: clave desconocida (revisa si es una errata)"
    return f"{location}: {error['msg']} (valor recibido: {error.get('input')!r})"


def validate_config(data: dict[str, Any], source: str = "la configuración") -> TrainConfig:
    """Valida un diccionario ya leído del YAML.

    Raises:
        ConfigError: con una línea por problema, cada una nombrando la clave.
    """
    try:
        return TrainConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(source, [_describe(error) for error in exc.errors()]) from exc
