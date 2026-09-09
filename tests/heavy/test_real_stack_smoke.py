"""Smoke tests contra la pila de ML real (trl, transformers, peft, datasets) en CPU.

La suite ligera sustituye estas librerías por dobles, así que no puede detectar
un argumento que `SFTConfig` no acepta -exactamente el fallo que impedía
arrancar el entrenamiento-. Estos tests construyen los objetos reales con los
argumentos reales del código y recorren carga, generación y fusión con un
modelo diminuto creado al vuelo (sin red).

Se saltan si la pila no está instalada, salvo con REQUIRE_HEAVY_DEPS=1 (el job
`heavy-cpu` de CI), donde faltar es un fallo.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.heavy

REPO_ROOT = Path(__file__).resolve().parents[2]


def _import_or_skip(name: str):
    if os.environ.get("REQUIRE_HEAVY_DEPS") == "1":
        return importlib.import_module(name)
    return pytest.importorskip(name)


torch = _import_or_skip("torch")
transformers = _import_or_skip("transformers")
trl = _import_or_skip("trl")
peft = _import_or_skip("peft")
datasets = _import_or_skip("datasets")

from src.config import load_config
from src.data_utils import prepare_dataset_for_sft
from src.infer import generate_text
from src.model_loader import _from_pretrained_with_fallback, load_base_model, load_model_for_inference, load_tokenizer
from src.train import build_peft_config, build_sft_config_kwargs, load_train_eval_datasets

CONFIGS = sorted((REPO_ROOT / "configs").glob("*.yaml"))


class TestSftConfig:
    @pytest.mark.parametrize("config_path", CONFIGS, ids=lambda p: p.name)
    def test_accepts_the_kwargs_built_from_every_shipped_config(self, config_path, tmp_path):
        cfg = load_config(config_path)
        kwargs = build_sft_config_kwargs(
            cfg,
            output_dir=str(tmp_path / "out"),
            seed=42,
            bf16=False,
            fp16=False,
            tf32=False,
            eval_strategy="steps",
            report_to="none",
        )

        args = trl.SFTConfig(**kwargs)

        assert args.max_length == cfg["training"]["max_length"]
        assert args.completion_only_loss is True
        assert args.push_to_hub is False
        assert args.hub_token is None
        assert args.eval_strategy == "steps"
        # El código no lo pasa: en transformers 5 es un campo con False por
        # defecto, y el Trainer lo escribe en model.config al construirse.
        assert args.use_cache is False

    def test_use_cache_is_a_training_argument_that_defaults_to_off(self, tmp_path):
        """El argumento que impedía arrancar cambió de sitio, no de valor.

        En transformers 4.x `use_cache` no era un campo de `TrainingArguments` y
        pasarlo a `SFTConfig` era un `TypeError`; la 5 lo añade con False por
        defecto y `Trainer.__init__` lo escribe en `model.config.use_cache`. Es
        el valor que el entrenamiento quiere (con gradient checkpointing la caché
        no sirve), así que `build_sft_config_kwargs` lo deja en su defecto y este
        test fija que el defecto siga siendo ése.
        """
        args = trl.SFTConfig(output_dir=str(tmp_path), bf16=False, use_cache=False)
        assert args.use_cache is False
        assert trl.SFTConfig(output_dir=str(tmp_path), bf16=False).use_cache is False


class TestDatasets:
    @pytest.mark.parametrize("data_file", ["data/train.jsonl", "data/eval.jsonl"])
    def test_prepare_dataset_for_sft_on_the_sample_data(self, data_file):
        is_conversational = importlib.import_module("trl.data_utils").is_conversational
        dataset = datasets.load_dataset("json", data_files=str(REPO_ROOT / data_file), split="train")
        prepared = prepare_dataset_for_sft(dataset, system_prompt="Sistema", num_proc=1)

        assert set(prepared.column_names) == {"prompt", "completion"}
        assert len(prepared) == len(dataset)
        for row in prepared:
            assert is_conversational(row)
            assert row["prompt"][0] == {"role": "system", "content": "Sistema"}
            assert row["completion"][0]["role"] == "assistant"

    def test_load_train_eval_datasets_with_eval_ratio(self):
        cfg = {"seed": 1, "dataset": {"train_file": str(REPO_ROOT / "data" / "train.jsonl"), "eval_ratio": 0.25}}
        train, evaluation = load_train_eval_datasets(cfg)
        assert evaluation is not None
        assert len(train) + len(evaluation) == 16
        assert len(evaluation) == 4


class TestPeft:
    def test_lora_config_accepts_all_linear_and_explicit_lists(self):
        assert build_peft_config({"target_modules": "all-linear"}).target_modules == "all-linear"
        explicit = build_peft_config({"target_modules": ["q_proj", "v_proj"]})
        assert set(explicit.target_modules) == {"q_proj", "v_proj"}


@pytest.fixture
def tiny_model_dir(tmp_path):
    """Un GPT-2 de juguete con tokenizador y plantilla de chat, guardado en disco."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"[PAD]": 0, "[UNK]": 1, "<eos>": 2}
    for word in ["hola", "mundo", "user", "assistant", "system", ":", "qué", "es", "lora", "sistema", "adiós"]:
        vocab[word] = len(vocab)
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", eos_token="<eos>"
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} <eos> {% endfor %}"
        "{% if add_generation_prompt %}assistant :{% endif %}"
    )
    # Como los tokenizadores de los modelos reales: sin token_type_ids.
    tokenizer.model_input_names = ["input_ids", "attention_mask"]
    model_dir = tmp_path / "tiny-base"
    tokenizer.save_pretrained(model_dir)

    config = transformers.GPT2Config(
        vocab_size=len(vocab),
        n_positions=32,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=2,
        eos_token_id=2,
        pad_token_id=0,
    )
    transformers.GPT2LMHeadModel(config).save_pretrained(model_dir)
    return model_dir


class TestModelLoading:
    def test_from_pretrained_accepts_dtype(self, tiny_model_dir):
        """`dtype=` es el nombre actual; `torch_dtype=` está deprecado desde 4.56."""
        model = _from_pretrained_with_fallback(
            str(tiny_model_dir), {"dtype": torch.float32, "trust_remote_code": False}
        )
        assert next(model.parameters()).dtype is torch.float32

    def test_load_base_model_on_cpu(self, tiny_model_dir):
        training = load_base_model(
            {"base_model_id": str(tiny_model_dir), "attn_implementation": "sdpa"}, for_training=True
        )
        assert training.config.use_cache is False
        inference = load_base_model({"base_model_id": str(tiny_model_dir)}, for_training=False)
        assert inference.config.use_cache is True

    def test_tokenizer_padding_sides(self, tiny_model_dir):
        assert load_tokenizer(str(tiny_model_dir)).padding_side == "right"
        assert load_tokenizer(str(tiny_model_dir), padding_side="left").padding_side == "left"


class TestGeneration:
    def test_generate_text_runs_end_to_end(self, tiny_model_dir):
        model, tokenizer = load_model_for_inference(str(tiny_model_dir), adapter_dir_or_repo=None, use_4bit=False)
        assert tokenizer.padding_side == "left"
        text = generate_text(model, tokenizer, prompt="hola mundo", max_new_tokens=3, temperature=0.0)
        assert isinstance(text, str)

    def test_streaming_emits_text_and_honours_the_stop_event(self, tiny_model_dir):
        """`TextIteratorStreamer` y el criterio de parada, con las clases de verdad.

        El criterio devuelve un `bool` de Python y `StoppingCriteriaList` lo
        combina con un tensor: si transformers dejara de admitirlo, el aborto
        por desconexión del cliente dejaría de funcionar y sólo se vería aquí.
        """
        import threading

        from src.infer import prepare_prompt, stream_tokens

        model, tokenizer = load_model_for_inference(str(tiny_model_dir), adapter_dir_or_repo=None, use_4bit=False)
        prepared = prepare_prompt(model, tokenizer, prompt="hola mundo", max_new_tokens=5)

        chunks = list(stream_tokens(model, tokenizer, prepared, max_new_tokens=5, temperature=0.0))
        assert all(isinstance(chunk, str) for chunk in chunks)

        stopped = threading.Event()
        stopped.set()
        assert list(stream_tokens(model, tokenizer, prepared, max_new_tokens=5, stop=stopped)) == []

    def test_context_budget_is_enforced_with_the_real_config(self, tiny_model_dir):
        from src.chat import ContextBudgetExceeded

        model, tokenizer = load_model_for_inference(str(tiny_model_dir), adapter_dir_or_repo=None, use_4bit=False)
        with pytest.raises(ContextBudgetExceeded) as excinfo:
            generate_text(model, tokenizer, prompt="hola", max_new_tokens=100)
        assert excinfo.value.limit == 32


class TestBatchInference:
    def test_batched_generation_with_real_left_padding(self, tiny_model_dir, tmp_path):
        """Lo que los dobles no pueden comprobar: el relleno real del tokenizador.

        Con `padding_side="left"` los tokens nuevos empiezan en la misma
        posición para todas las filas del lote; con relleno a la derecha el
        corte se llevaría por delante tokens reales de las filas cortas.
        """
        import json

        from src.batch_infer import row_to_request, run

        model, tokenizer = load_model_for_inference(str(tiny_model_dir), adapter_dir_or_repo=None, use_4bit=False)
        assert tokenizer.padding_side == "left"
        requests = [
            row_to_request({"id": "corto", "prompt": "hola"}, 1),
            row_to_request({"id": "largo", "prompt": "hola mundo adiós"}, 2),
        ]
        output = tmp_path / "out.jsonl"

        done, failed = run(model, tokenizer, requests, output, batch_size=2, max_new_tokens=2, quiet=True)

        assert (done, failed) == (2, 0)
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert {row["id"] for row in rows} == {"corto", "largo"}
        assert all("output" in row for row in rows)

    def test_the_penalty_leaves_a_token_that_is_only_padding_alone(self):
        """La cuenta con tensores de verdad, que es donde vive el fallo.

        La penalización de transformers castiga todo id que aparezca en
        `input_ids`, relleno incluido; y un tokenizador sin token de relleno
        propio rellena con el EOS. La fila corta del lote llevaba entonces N
        copias de EOS delante y su probabilidad de terminar bajaba en proporción
        a lo corta que fuese: salía cortada por `max_new_tokens` mientras la
        misma petición, generada sola, terminaba donde debía.
        """
        from src.batch_infer import RepetitionPenaltyOverRealTokens

        pad, real, unseen = 0, 1, 2
        # Fila corta con dos posiciones de relleno; fila larga sin ninguna.
        input_ids = torch.tensor([[pad, pad, real], [real, real, real]])
        mask = torch.tensor([[0, 0, 1], [1, 1, 1]])
        scores = torch.tensor([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]])

        penalised = RepetitionPenaltyOverRealTokens(2.0, mask)(input_ids, scores)

        assert penalised[0][pad].item() == 2.0, "sólo estaba de relleno"
        assert penalised[0][real].item() == 1.0
        assert penalised[0][unseen].item() == 2.0
        assert penalised[1][real].item() == 1.0

    def test_it_matches_transformers_when_there_is_no_padding(self):
        """Sin relleno hace exactamente lo que hace la de transformers."""
        from src.batch_infer import RepetitionPenaltyOverRealTokens

        input_ids = torch.tensor([[1, 1, 3]])
        scores = torch.tensor([[0.5, -1.0, 2.0, 4.0]])

        theirs = transformers.RepetitionPenaltyLogitsProcessor(penalty=1.5)(input_ids, scores.clone())
        ours = RepetitionPenaltyOverRealTokens(1.5, torch.ones_like(input_ids))(input_ids, scores.clone())

        assert torch.allclose(ours, theirs)

    def test_generate_accepts_it_as_a_logits_processor(self, tiny_model_dir):
        """Y `generate` lo toma tal cual: es un invocable de dos argumentos."""
        from src.batch_infer import RepetitionPenaltyOverRealTokens

        model, tokenizer = load_model_for_inference(str(tiny_model_dir), adapter_dir_or_repo=None, use_4bit=False)
        encoded = tokenizer(["hola", "hola mundo adiós"], return_tensors="pt", padding=True, add_special_tokens=False)

        outputs = model.generate(
            **encoded,
            max_new_tokens=2,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            logits_processor=[RepetitionPenaltyOverRealTokens(1.2, encoded["attention_mask"])],
        )

        assert outputs.shape[0] == 2
        assert outputs.shape[-1] == encoded["input_ids"].shape[-1] + 2


class TestMergeAdapter:
    def test_merge_end_to_end_with_a_tiny_adapter(self, tiny_model_dir, tmp_path):
        base = transformers.AutoModelForCausalLM.from_pretrained(str(tiny_model_dir), dtype=torch.float32)
        lora = peft.LoraConfig(r=2, lora_alpha=4, target_modules=["c_attn"], task_type="CAUSAL_LM")
        adapter_dir = tmp_path / "adapter"
        peft.get_peft_model(base, lora).save_pretrained(str(adapter_dir))
        assert (adapter_dir / "adapter_config.json").exists()

        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "model": {"base_model_id": str(tiny_model_dir), "mixed_precision": "fp32"},
                    "training": {"output_dir": str(tmp_path / "out"), "final_adapter_dir": str(adapter_dir)},
                }
            ),
            encoding="utf-8",
        )
        output = tmp_path / "merged"

        from src.merge_adapter import main

        main(["--config", str(config_path), "--output-dir", str(output), "--device-map", "cpu"])

        assert (output / "config.json").exists()
        assert (output / "README.md").exists()
        assert (output / "tokenizer_config.json").exists()
        merged = transformers.AutoModelForCausalLM.from_pretrained(str(output))
        assert not any("lora" in name for name, _ in merged.named_parameters())


class TestEvaluate:
    """La evaluación toca dos cosas que sólo la pila real puede confirmar.

    Que `model(input_ids=..., labels=...)` devuelve una pérdida con las
    etiquetas enmascaradas a -100, y que el prompt renderizado con
    `add_generation_prompt=True` es prefijo del ejemplo completo, que es de
    donde sale cuántos tokens son respuesta.
    """

    def test_loss_and_perplexity_on_a_tiny_model(self, tiny_model_dir, tmp_path):
        import math

        from src.evaluate import Example, evaluate, example_loss

        model, tokenizer = load_model_for_inference(str(tiny_model_dir), adapter_dir_or_repo=None, use_4bit=False)
        example = Example(1, [{"role": "user", "content": "hola"}], [{"role": "assistant", "content": "mundo"}])

        loss, tokens = example_loss(model, tokenizer, example)

        assert tokens > 0
        assert math.isfinite(loss)

        result = evaluate(model, tokenizer, [example])
        assert result.examples == 1
        assert result.perplexity == pytest.approx(math.exp(result.loss))

    def test_command_writes_metrics_next_to_the_adapter(self, tiny_model_dir, tmp_path):
        import json

        from src.evaluate import main

        eval_file = tmp_path / "eval.jsonl"
        eval_file.write_text(json.dumps({"prompt": "hola", "completion": "mundo"}) + "\n", encoding="utf-8")
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "model": {"base_model_id": str(tiny_model_dir), "mixed_precision": "fp32", "use_4bit": False},
                    "dataset": {"eval_file": str(eval_file)},
                    "training": {"output_dir": str(tmp_path / "out"), "max_length": 32},
                    "generation": {"max_new_tokens": 2},
                }
            ),
            encoding="utf-8",
        )

        assert main(["--config", str(config_path), "--adapter-dir", "none", "--samples", "1"]) == 0

        metrics = json.loads((tmp_path / "out" / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["examples"] == 1
        assert metrics["perplexity"] > 0
        assert metrics["samples"][0]["reference"] == "mundo"


class TestApi:
    def test_generate_endpoint_with_the_real_stack(self, tiny_model_dir, monkeypatch):
        from fastapi.testclient import TestClient

        monkeypatch.setenv("BASE_MODEL_ID", str(tiny_model_dir))
        monkeypatch.setenv("ADAPTER_DIR_OR_REPO", "none")
        monkeypatch.setenv("API_USE_4BIT", "false")
        app_module = importlib.import_module("api.app")

        from tests.fakes import wait_until_loaded

        with TestClient(app_module.app) as client:
            wait_until_loaded(client, timeout=60)
            ok = client.post("/generate", json={"prompt": "hola", "max_new_tokens": 3, "temperature": 0})
            assert ok.status_code == 200, ok.text
            assert isinstance(ok.json()["text"], str)

            too_big = client.post("/generate", json={"prompt": "hola", "max_new_tokens": 4096})
            assert too_big.status_code == 422

            with client.stream(
                "POST", "/generate/stream", json={"prompt": "hola", "max_new_tokens": 3, "temperature": 0}
            ) as streamed:
                assert streamed.status_code == 200
                assert streamed.headers["content-type"].startswith("text/event-stream")
                body = "".join(streamed.iter_text())
            assert body.rstrip().endswith("[DONE]")

            openai = client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny",
                    "messages": [{"role": "user", "content": "hola"}],
                    "max_tokens": 3,
                    "temperature": 0,
                },
            )
            assert openai.status_code == 200, openai.text
            payload = openai.json()
            assert payload["object"] == "chat.completion"
            assert payload["choices"][0]["message"]["role"] == "assistant"
            assert payload["usage"]["prompt_tokens"] > 0
