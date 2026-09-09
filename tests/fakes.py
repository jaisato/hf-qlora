"""Dobles de la pila de ML y utilidades compartidas por la suite ligera.

Ningún test de esta carpeta necesita torch, transformers, peft, trl ni
datasets: los módulos del proyecto que los importan se cargan con estos dobles
instalados en `sys.modules` (fixture `ml_stubs`, en conftest.py). Los dobles
registran las llamadas que reciben para que los tests comprueben *qué* se le
pidió a la pila de ML, que es lo único que se puede verificar sin GPU. Que la
pila real acepte esas llamadas lo comprueba `tests/heavy` en CI.
"""

from __future__ import annotations

import contextlib
import json
import math
import queue
import random
import sys
import time
import types
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

# Módulos del proyecto que importan la pila de ML al cargarse. Se descartan de
# sys.modules al instalar los dobles para que se importen de nuevo contra ellos;
# monkeypatch restaura lo que hubiera al terminar cada test, así que nada se
# filtra de un test a otro.
PROJECT_MODULES_BOUND_TO_ML = (
    "src.train",
    "src.model_loader",
    "src.infer",
    "src.merge_adapter",
    "src.check_gpu",
    "src.oom",
    "src.evaluate",
    "src.batch_infer",
    "api.app",
)


class FakeDType:
    """Sustituto de `torch.dtype`: el código compara con `is`, así que cada uno es un objeto distinto."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"torch.{self.name}"


class FakeOutOfMemoryError(RuntimeError):
    """`torch.cuda.OutOfMemoryError` de mentira; en torch real también hereda de RuntimeError."""


class FakeTensor(list):
    """Lista con `.shape` y `.to()`: lo justo que usa `generate_text`.

    Una lista de listas se comporta como un tensor 2D (lotes), así que
    `shape[-1]` es el ancho en los dos casos.
    """

    @property
    def shape(self) -> tuple[int, int]:
        if self and isinstance(self[0], list):
            return (len(self), len(self[0]))
        return (1, len(self))

    def to(self, device: Any) -> FakeTensor:
        return self

    def __getitem__(self, item: Any) -> Any:
        result = super().__getitem__(item)
        return FakeTensor(result) if isinstance(item, slice) else result


class FakeParameter:
    device = "cpu"


class FakeConfig:
    def __init__(self, **attrs: Any) -> None:
        self.__dict__.update(attrs)


class FakeModel:
    """Modelo de mentira: registra las llamadas y genera siempre los mismos tokens."""

    def __init__(
        self,
        *,
        max_position_embeddings: int | None = None,
        new_tokens: Iterable[int] = (7, 8, 9),
        losses: Iterable[float] = (1.0,),
        chunk_every: int = 1,
    ) -> None:
        self.config = FakeConfig(use_cache=True)
        if max_position_embeddings is not None:
            self.config.max_position_embeddings = max_position_embeddings
        self.new_tokens = list(new_tokens)
        self.losses = list(losses)
        # Cuántos tokens caben en cada trozo del streamer. El de verdad
        # decodifica y entrega texto cuando tiene un fragmento imprimible, así
        # que un trozo puede llevar varios tokens: con esto se puede probar que
        # quien cuenta tokens no está contando trozos.
        self.chunk_every = max(1, chunk_every)
        self.generate_calls: list[dict[str, Any]] = []
        self.forward_calls: list[dict[str, Any]] = []
        self.eval_calls = 0
        self.saved_to: list[dict[str, Any]] = []
        # Gancho para los tests de streaming: se llama antes de emitir cada
        # token, que es donde un test puede simular que el cliente se va.
        self.before_token: Callable[[int], None] | None = None

    def __call__(self, **kwargs: Any) -> Any:
        """Paso hacia delante con `labels`: devuelve una pérdida de la lista, en bucle."""
        self.forward_calls.append(kwargs)
        loss = self.losses[(len(self.forward_calls) - 1) % len(self.losses)]
        return types.SimpleNamespace(loss=loss)

    def parameters(self) -> Iterator[FakeParameter]:
        yield FakeParameter()

    def eval(self) -> FakeModel:
        self.eval_calls += 1
        return self

    def print_trainable_parameters(self) -> None:
        pass

    def generate(self, **kwargs: Any) -> list[FakeTensor]:
        """Como `generate` de verdad: publica en el streamer y respeta los criterios de parada."""
        self.generate_calls.append(kwargs)
        streamer = kwargs.get("streamer")
        criteria = kwargs.get("stopping_criteria")

        prompt = kwargs["input_ids"]
        sequence = list(prompt[0]) if prompt and isinstance(prompt[0], list) else list(prompt)

        emitted: list[int] = []
        pending: list[int] = []
        for token in self.new_tokens:
            if self.before_token is not None:
                self.before_token(token)
            emitted.append(token)
            pending.append(token)
            sequence.append(token)
            if streamer is not None and len(pending) >= self.chunk_every:
                streamer.put(" ".join(str(t) for t in pending) + " ")
                pending = []
            # Después del token, como transformers, y con la secuencia hasta
            # ese momento -no con el prompt-: los criterios reales la reciben
            # completa, y es de su último token de donde sale si la respuesta
            # la cerró el modelo. Pasando el prompt, este doble no podía
            # distinguirlo. Consultarlos antes también lo hacía más indulgente
            # que el modelo real: un stop ya marcado producía cero tokens aquí
            # y uno de verdad allí, y la diferencia sólo salía en el job pesado
            # de CI.
            if criteria is not None and criteria([sequence], None):
                break
        if streamer is not None:
            if pending:
                streamer.put(" ".join(str(t) for t in pending) + " ")
            streamer.end()

        input_ids = kwargs["input_ids"]
        if input_ids and isinstance(input_ids[0], list):
            # Lote: cada fila continúa con los mismos tokens nuevos.
            return FakeTensor([FakeTensor([*row, *emitted]) for row in input_ids])
        return [FakeTensor([*input_ids, *emitted])]

    def merge_and_unload(self) -> FakeModel:
        return self

    def save_pretrained(self, path: Any, **kwargs: Any) -> None:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        (target / "model.safetensors").write_bytes(b"")
        (target / "config.json").write_text("{}", encoding="utf-8")
        self.saved_to.append({"path": str(target), **kwargs})


def _assert_alternating(messages: list[dict[str, Any]]) -> None:
    turns = [m for m in messages if m.get("role") != "system"]
    for idx, message in enumerate(turns):
        expected = "user" if idx % 2 == 0 else "assistant"
        if message.get("role") != expected:
            raise ValueError("Conversation roles must alternate user/assistant/user/assistant/...")


class FakeTokenizer:
    """Un token por carácter; la "plantilla de chat" concatena los contenidos.

    Con `strict=True` se comporta como las plantillas de Llama 2 / Mistral: se
    niega a renderizar una conversación cuyos papeles no alternen empezando por
    `user`.
    """

    def __init__(
        self, *, model_max_length: int | None = None, strict: bool = False, pad_token: str | None = None
    ) -> None:
        if model_max_length is not None:
            self.model_max_length = model_max_length
        self.strict = strict
        self.pad_token = pad_token
        self.pad_token_id = -1
        self.eos_token = "<eos>"
        self.eos_token_id = 0
        self.bos_token = "<bos>"
        self.bos_token_id = 1
        self.padding_side = "right"
        self.saved_to: list[str] = []
        self.template_calls: list[list[dict[str, Any]]] = []

    def apply_chat_template(
        self, messages: list[dict[str, Any]], tokenize: bool = False, add_generation_prompt: bool = False
    ) -> str:
        self.template_calls.append([dict(m) for m in messages])
        if self.strict:
            _assert_alternating(messages)
        return "".join(str(m["content"]) for m in messages)

    def __call__(
        self,
        text: str | list[str],
        return_tensors: str | None = None,
        padding: bool = False,
        add_special_tokens: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if isinstance(text, (list, tuple)):
            return self._encode_batch(list(text), padding=padding, add_special_tokens=add_special_tokens)
        ids = self._encode(text, add_special_tokens)
        return {"input_ids": FakeTensor(ids) if return_tensors else ids}

    def _encode(self, text: str, add_special_tokens: bool) -> list[int]:
        """Un token por carácter, con el BOS delante si se piden los especiales.

        Como las plantillas de Llama, Mistral y Qwen: el BOS lo escribe la
        plantilla en el propio texto, así que tokenizar lo ya renderizado sin
        `add_special_tokens=False` lo pone una segunda vez.
        """
        ids = list(range(len(text)))
        return [self.bos_token_id, *ids] if add_special_tokens else ids

    def _encode_batch(self, texts: list[str], padding: bool, add_special_tokens: bool = True) -> dict[str, Any]:
        """Rellena por el lado que diga `padding_side`, como el tokenizador real."""
        rows = [self._encode(item, add_special_tokens) for item in texts]
        width = max((len(row) for row in rows), default=0) if padding else 0
        padded, mask = [], []
        for row in rows:
            gap = [self.pad_token_id] * (width - len(row))
            attention = [0] * len(gap)
            if self.padding_side == "left":
                padded.append(FakeTensor([*gap, *row]))
                mask.append(FakeTensor([*attention, *[1] * len(row)]))
            else:
                padded.append(FakeTensor([*row, *gap]))
                mask.append(FakeTensor([*[1] * len(row), *attention]))
        return {"input_ids": FakeTensor(padded), "attention_mask": FakeTensor(mask)}

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(i)) for i in ids)

    def save_pretrained(self, path: Any) -> None:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        (target / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        self.saved_to.append(str(target))


class FakeTextIteratorStreamer:
    """Como `transformers.TextIteratorStreamer`: cola de texto que termina en `end()`.

    El de verdad recibe ids de token y los decodifica; aquí el modelo de mentira
    publica ya el texto, que es lo único que mira el código que lo consume.
    """

    _DONE = object()

    def __init__(self, tokenizer: Any = None, **kwargs: Any) -> None:
        self.tokenizer = tokenizer
        self.kwargs = kwargs
        self.queue: queue.Queue[Any] = queue.Queue()

    def put(self, value: Any) -> None:
        self.queue.put(value)

    def end(self) -> None:
        self.queue.put(self._DONE)

    def __iter__(self) -> FakeTextIteratorStreamer:
        return self

    def __next__(self) -> str:
        item = self.queue.get(timeout=10)
        if item is self._DONE:
            raise StopIteration
        return str(item)


class FakeStoppingCriteria:
    """Base vacía: el código real hereda de ella y define `__call__`."""


class FakeStoppingCriteriaList(list):
    def __call__(self, input_ids: Any = None, scores: Any = None, **kwargs: Any) -> bool:
        return any(criteria(input_ids, scores, **kwargs) for criteria in self)


class FakeDataset:
    """Lo que `src` usa de `datasets.Dataset`: column_names, len, select, map y train_test_split."""

    def __init__(self, rows: Iterable[dict[str, Any]]) -> None:
        self.rows = [dict(row) for row in rows]

    @classmethod
    def from_jsonl(cls, data_files: Any) -> FakeDataset:
        paths = [data_files] if isinstance(data_files, (str, Path)) else list(data_files)
        rows: list[dict[str, Any]] = []
        for path in paths:
            with open(path, encoding="utf-8") as fh:
                rows.extend(json.loads(line) for line in fh if line.strip())
        return cls(rows)

    @property
    def column_names(self) -> list[str]:
        seen: dict[str, None] = {}
        for row in self.rows:
            for key in row:
                seen.setdefault(key, None)
        return list(seen)

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]

    def select(self, indices: Iterable[int]) -> FakeDataset:
        return FakeDataset(self.rows[i] for i in indices)

    def map(
        self,
        function: Callable[[dict[str, Any]], dict[str, Any]],
        remove_columns: Iterable[str] | None = None,
        num_proc: int | None = None,
        desc: str | None = None,
    ) -> FakeDataset:
        # Como `datasets`: todas las filas comparten esquema, y las columnas que
        # una fila no trae llegan como None.
        columns = self.column_names
        removed = set(remove_columns or [])
        mapped = []
        for row in self.rows:
            aligned = {column: row.get(column) for column in columns}
            output = function(dict(aligned))
            kept = {key: value for key, value in aligned.items() if key not in removed}
            kept.update(output)
            mapped.append(kept)
        return FakeDataset(mapped)

    def train_test_split(
        self, test_size: float, seed: int | None = None, shuffle: bool = True
    ) -> dict[str, FakeDataset]:
        n_test = max(1, math.ceil(len(self.rows) * test_size))
        order = list(range(len(self.rows)))
        if shuffle:
            random.Random(seed).shuffle(order)
        return {"test": self.select(order[:n_test]), "train": self.select(order[n_test:])}


class MLStubs:
    """Módulos torch/transformers/peft/trl/datasets de mentira, con registro de llamadas.

    `install(monkeypatch)` los mete en `sys.modules` y descarta los módulos del
    proyecto que ya los hubieran importado, para que el test los importe de
    nuevo contra estos dobles.
    """

    def __init__(self, *, cuda: bool = False, bf16: bool = False, compute_capability: tuple[int, int] = (8, 6)) -> None:
        self.cuda = cuda
        # La de una RTX 3060 por defecto: Ampere, con TF32. Una Turing (RTX
        # 2070/2080, también de 8 GB) es (7, 5).
        self.compute_capability = compute_capability
        self.calls: dict[str, list[Any]] = defaultdict(list)
        self.tokenizer: Any = FakeTokenizer()
        self.model: Any = FakeModel()
        self.hub_datasets: dict[tuple[str, str | None], list[dict[str, Any]]] = {}
        self.reject_attn_implementation = False
        self.train_raises: BaseException | None = None
        self.trainer: Any = None
        self.torch = self._build_torch(cuda, bf16)
        self.modules: dict[str, types.ModuleType] = {
            "torch": self.torch,
            "transformers": self._build_transformers(),
            "peft": self._build_peft(),
            "trl": self._build_trl(),
            "datasets": self._build_datasets(),
        }

    def install(self, monkeypatch: Any) -> MLStubs:
        for name, module in self.modules.items():
            monkeypatch.setitem(sys.modules, name, module)
        for name in PROJECT_MODULES_BOUND_TO_ML:
            monkeypatch.delitem(sys.modules, name, raising=False)
        return self

    def _build_torch(self, cuda: bool, bf16: bool) -> types.ModuleType:
        torch = types.ModuleType("torch")
        calls = self.calls

        def empty_cache() -> None:
            calls["empty_cache"].append(True)

        @contextlib.contextmanager
        def inference_mode() -> Iterator[None]:
            yield

        torch.__version__ = "0.0.0+stub"  # type: ignore[attr-defined]
        torch.version = types.SimpleNamespace(cuda="12.8" if cuda else None)  # type: ignore[attr-defined]
        torch.dtype = FakeDType  # type: ignore[attr-defined]
        torch.bfloat16 = FakeDType("bfloat16")  # type: ignore[attr-defined]
        torch.float16 = FakeDType("float16")  # type: ignore[attr-defined]
        torch.float32 = FakeDType("float32")  # type: ignore[attr-defined]
        torch.OutOfMemoryError = FakeOutOfMemoryError  # type: ignore[attr-defined]
        torch.inference_mode = inference_mode  # type: ignore[attr-defined]
        torch.no_grad = inference_mode  # type: ignore[attr-defined]
        torch.tensor = lambda data, **kwargs: FakeTensor(data)  # type: ignore[attr-defined]
        torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
            is_available=lambda: cuda,
            is_bf16_supported=lambda: bf16,
            get_device_name=lambda index=0: "Fake GPU",
            device_count=lambda: 1 if cuda else 0,
            get_device_properties=lambda index=0: types.SimpleNamespace(total_memory=8 * 1024**3),
            get_device_capability=lambda index=0: self.compute_capability,
            empty_cache=empty_cache,
            OutOfMemoryError=FakeOutOfMemoryError,
        )
        torch.backends = types.SimpleNamespace(  # type: ignore[attr-defined]
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False))
        )
        return torch

    def _build_transformers(self) -> types.ModuleType:
        stubs = self
        module = types.ModuleType("transformers")

        class AutoTokenizer:
            @staticmethod
            def from_pretrained(name: str, **kwargs: Any) -> Any:
                stubs.calls["AutoTokenizer.from_pretrained"].append({"name": name, **kwargs})
                return stubs.tokenizer

        class AutoModelForCausalLM:
            @staticmethod
            def from_pretrained(name: str, **kwargs: Any) -> Any:
                stubs.calls["AutoModelForCausalLM.from_pretrained"].append({"name": name, **kwargs})
                if stubs.reject_attn_implementation and "attn_implementation" in kwargs:
                    raise TypeError("__init__() got an unexpected keyword argument 'attn_implementation'")
                return stubs.model

        class BitsAndBytesConfig:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs
                stubs.calls["BitsAndBytesConfig"].append(kwargs)

        def set_seed(seed: int) -> None:
            stubs.calls["set_seed"].append(seed)

        module.AutoTokenizer = AutoTokenizer  # type: ignore[attr-defined]
        module.AutoModelForCausalLM = AutoModelForCausalLM  # type: ignore[attr-defined]
        module.BitsAndBytesConfig = BitsAndBytesConfig  # type: ignore[attr-defined]
        module.set_seed = set_seed  # type: ignore[attr-defined]
        module.TextIteratorStreamer = FakeTextIteratorStreamer  # type: ignore[attr-defined]
        module.StoppingCriteria = FakeStoppingCriteria  # type: ignore[attr-defined]
        module.StoppingCriteriaList = FakeStoppingCriteriaList  # type: ignore[attr-defined]
        return module

    def _build_peft(self) -> types.ModuleType:
        stubs = self
        module = types.ModuleType("peft")

        class LoraConfig:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs
                self.target_modules = kwargs.get("target_modules")
                stubs.calls["LoraConfig"].append(kwargs)

        class PeftModel:
            @staticmethod
            def from_pretrained(model: Any, adapter: str, **kwargs: Any) -> Any:
                stubs.calls["PeftModel.from_pretrained"].append({"adapter": adapter, **kwargs})
                return model

        def prepare_model_for_kbit_training(model: Any, **kwargs: Any) -> Any:
            stubs.calls["prepare_model_for_kbit_training"].append(kwargs)
            return model

        module.LoraConfig = LoraConfig  # type: ignore[attr-defined]
        module.PeftModel = PeftModel  # type: ignore[attr-defined]
        module.prepare_model_for_kbit_training = prepare_model_for_kbit_training  # type: ignore[attr-defined]
        return module

    def _build_trl(self) -> types.ModuleType:
        stubs = self
        module = types.ModuleType("trl")

        class SFTConfig:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs
                self.output_dir = kwargs.get("output_dir")
                stubs.calls["SFTConfig"].append(kwargs)

        class SFTTrainer:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs
                stubs.calls["SFTTrainer"].append(kwargs)
                stubs.trainer = self

            def train(self, resume_from_checkpoint: Any = None) -> Any:
                stubs.calls["train"].append(resume_from_checkpoint)
                if stubs.train_raises is not None:
                    raise stubs.train_raises
                return types.SimpleNamespace(metrics={"train_loss": 0.5, "train_runtime": 1.0})

            def log_metrics(self, split: str, metrics: dict[str, Any]) -> None:
                stubs.calls["log_metrics"].append((split, dict(metrics)))

            def save_metrics(self, split: str, metrics: dict[str, Any]) -> None:
                stubs.calls["save_metrics"].append((split, dict(metrics)))

            def save_state(self) -> None:
                stubs.calls["save_state"].append(True)

            def evaluate(self) -> dict[str, Any]:
                stubs.calls["evaluate"].append(True)
                return {"eval_loss": 0.7}

            def save_model(self, output_dir: str) -> None:
                # Igual que Trainer._save: el pickle de los argumentos de
                # entrenamiento se escribe junto al adaptador.
                target = Path(output_dir)
                target.mkdir(parents=True, exist_ok=True)
                (target / "adapter_model.safetensors").write_bytes(b"")
                (target / "adapter_config.json").write_text("{}", encoding="utf-8")
                (target / "training_args.bin").write_bytes(b"pickle-con-secretos")
                stubs.calls["save_model"].append(str(target))

            def push_to_hub(self, **kwargs: Any) -> None:
                stubs.calls["trainer.push_to_hub"].append(kwargs)

        module.SFTConfig = SFTConfig  # type: ignore[attr-defined]
        module.SFTTrainer = SFTTrainer  # type: ignore[attr-defined]
        return module

    def _build_datasets(self) -> types.ModuleType:
        stubs = self
        module = types.ModuleType("datasets")

        def load_dataset(
            path: str,
            name: str | None = None,
            *,
            split: str | None = None,
            data_files: Any = None,
            token: str | None = None,
            **kwargs: Any,
        ) -> FakeDataset:
            stubs.calls["load_dataset"].append(
                {"path": path, "name": name, "split": split, "data_files": data_files, "token": token}
            )
            if path == "json":
                return FakeDataset.from_jsonl(data_files)
            rows = stubs.hub_datasets.get((path, split))
            if rows is None:
                raise KeyError(f"dataset de prueba no registrado: {path!r} split={split!r}")
            return FakeDataset(rows)

        module.load_dataset = load_dataset  # type: ignore[attr-defined]
        module.Dataset = FakeDataset  # type: ignore[attr-defined]
        return module


def deep_update(target: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_update(target[key], value)
        else:
            target[key] = value
    return target


def write_config(
    tmp_path: Path, overrides: dict[str, Any] | None = None, *, base: str = "configs/qwen05b_smoke.yaml"
) -> Path:
    """Copia un YAML de configs/ con las salidas en tmp_path y aplica `overrides` (anidados)."""
    cfg = yaml.safe_load((REPO_ROOT / base).read_text(encoding="utf-8"))
    cfg["dataset"]["train_file"] = str(REPO_ROOT / "data" / "train.jsonl")
    cfg["dataset"]["eval_file"] = str(REPO_ROOT / "data" / "eval.jsonl")
    cfg["training"]["output_dir"] = str(tmp_path / "out")
    cfg["training"]["final_adapter_dir"] = str(tmp_path / "out" / "final_adapter")
    deep_update(cfg, overrides or {})
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def wait_for_health(client: Any, ready: Callable[[dict[str, Any]], bool], timeout: float = 10.0) -> dict[str, Any]:
    """Consulta /health hasta que `ready(body)` sea cierto (la carga ocurre en segundo plano)."""
    deadline = time.monotonic() + timeout
    while True:
        body = client.get("/health").json()
        if ready(body):
            return body
        if time.monotonic() > deadline:
            raise AssertionError(f"/health no alcanzó el estado esperado a tiempo: {body}")
        time.sleep(0.01)


def wait_until_loaded(client: Any, timeout: float = 10.0) -> dict[str, Any]:
    return wait_for_health(client, lambda body: bool(body["loaded"]), timeout=timeout)


class TorchLikeTensor:
    """Un tensor con la parte del contrato de torch que importa aquí.

    `FakeTensor` es una lista, así que indexar una fila da un `int` de Python y
    todo lo que mire "¿esto es una secuencia?" acierta por casualidad. Un
    `torch.Tensor` no: indexar una fila da un tensor de 0 dimensiones, que trae
    `__len__` -es un método de la clase- y lanza `TypeError` al llamarlo. Ésa es
    justo la diferencia que dejaba sin efecto la detección de EOS contra el
    modelo real mientras las pruebas pasaban.
    """

    def __init__(self, data: Any) -> None:
        self.data = data

    def _is_scalar(self) -> bool:
        return not isinstance(self.data, list)

    def __len__(self) -> int:
        if self._is_scalar():
            raise TypeError("len() of a 0-d tensor")
        return len(self.data)

    def __getitem__(self, index: Any) -> TorchLikeTensor:
        if self._is_scalar():
            raise IndexError("invalid index of a 0-dim tensor")
        return TorchLikeTensor(self.data[index])

    def __int__(self) -> int:
        if not self._is_scalar():
            raise TypeError("only one element tensors can be converted to Python scalars")
        return int(self.data)
