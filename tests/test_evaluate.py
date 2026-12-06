"""Evaluación de un adaptador: `python -m src.evaluate`."""

from __future__ import annotations

import importlib
import json
import math

import pytest
import yaml

from tests.fakes import FakeModel, FakeTokenizer

ROWS = [
    {"instruction": "¿Qué es LoRA?", "input": "", "output": "Adaptadores de bajo rango."},
    {"prompt": "¿Y QLoRA?", "completion": "LoRA sobre 4 bits."},
]


@pytest.fixture
def evaluate_module(ml_stubs):
    """`src.evaluate` importado contra los dobles de este test."""
    return importlib.import_module("src.evaluate")


def write_jsonl(tmp_path, rows, name="eval.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def write_config(tmp_path, overrides=None):
    data = {
        "model": {"base_model_id": "org/modelo", "use_4bit": False},
        "dataset": {"train_file": str(tmp_path / "train.jsonl"), "eval_file": str(tmp_path / "eval.jsonl")},
        "training": {"output_dir": str(tmp_path / "out"), "max_length": 4096},
    }
    for section, values in (overrides or {}).items():
        data.setdefault(section, {}).update(values)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


class TestPureHelpers:
    def test_perplexity_is_exp_of_the_loss(self, evaluate_module):
        assert evaluate_module.perplexity(0.0) == 1.0
        assert evaluate_module.perplexity(1.0) == pytest.approx(math.e)

    def test_perplexity_of_an_absurd_loss_is_infinite_not_an_error(self, evaluate_module):
        assert evaluate_module.perplexity(1e6) == float("inf")

    def test_perplexity_of_nan(self, evaluate_module):
        assert math.isnan(evaluate_module.perplexity(float("nan")))

    @pytest.mark.parametrize(
        ("first", "second", "expected"),
        [([1, 2, 3], [1, 2, 3, 4], 3), ([1, 2], [1, 9], 1), ([], [1], 0), ([1, 2], [], 0)],
    )
    def test_common_prefix_length(self, evaluate_module, first, second, expected):
        assert evaluate_module.common_prefix_length(first, second) == expected

    def test_mask_prompt_labels_hides_the_prompt(self, evaluate_module):
        assert evaluate_module.mask_prompt_labels([1, 2, 3, 4], 2) == [-100, -100, 3, 4]

    def test_metrics_go_next_to_a_local_adapter(self, evaluate_module, tmp_path):
        adapter = tmp_path / "final_adapter"
        adapter.mkdir()

        assert evaluate_module.metrics_path(str(adapter), "out", None) == adapter / "metrics.json"

    def test_metrics_fall_back_to_the_output_dir_for_a_hub_repo(self, evaluate_module, tmp_path):
        assert evaluate_module.metrics_path("usuario/repo", str(tmp_path), None) == tmp_path / "metrics.json"

    def test_output_option_wins(self, evaluate_module, tmp_path):
        assert evaluate_module.metrics_path(None, "out", str(tmp_path / "m.json")) == tmp_path / "m.json"


class TestLoadExamples:
    def test_converts_every_readable_row(self, evaluate_module, tmp_path):
        examples, skipped = evaluate_module.load_examples(write_jsonl(tmp_path, ROWS))

        assert skipped == 0
        assert [example.line for example in examples] == [1, 2]
        assert examples[0].completion[0]["content"] == "Adaptadores de bajo rango."

    def test_broken_rows_are_counted_not_fatal(self, evaluate_module, tmp_path):
        path = tmp_path / "eval.jsonl"
        path.write_text('{"instruction": "a", "output": "b"}\n{roto\n{"nada": 1}\n', encoding="utf-8")

        examples, skipped = evaluate_module.load_examples(path)

        assert len(examples) == 1
        assert skipped == 2

    def test_the_system_prompt_is_prepended(self, evaluate_module, tmp_path):
        examples, _ = evaluate_module.load_examples(write_jsonl(tmp_path, ROWS), system_prompt="Eres útil")

        assert examples[0].prompt[0] == {"role": "system", "content": "Eres útil"}


class TestExampleLoss:
    def test_masks_the_prompt_and_weighs_by_completion_tokens(self, evaluate_module, tmp_path):
        model = FakeModel(losses=[2.0])
        tokenizer = FakeTokenizer()
        (example,) = evaluate_module.load_examples(write_jsonl(tmp_path, ROWS[:1]))[0]

        loss, tokens = evaluate_module.example_loss(model, tokenizer, example)

        assert loss == 2.0
        # El doble tokeniza un carácter por token: la respuesta son sus letras.
        assert tokens == len("Adaptadores de bajo rango.")
        labels = list(model.forward_calls[0]["labels"][0])
        prompt_length = len(labels) - tokens
        assert labels[:prompt_length] == [-100] * prompt_length
        assert -100 not in labels[prompt_length:]

    def test_an_empty_completion_contributes_nothing(self, evaluate_module):
        example = evaluate_module.Example(1, [{"role": "user", "content": "Hola"}], [])
        model = FakeModel()

        assert evaluate_module.example_loss(model, FakeTokenizer(), example) == (0.0, 0)
        assert model.forward_calls == []


class TestEvaluate:
    def test_token_weighted_mean_and_perplexity(self, evaluate_module):
        short = evaluate_module.Example(1, [{"role": "user", "content": "a"}], [{"role": "assistant", "content": "b"}])
        long = evaluate_module.Example(2, [{"role": "user", "content": "a"}], [{"role": "assistant", "content": "bbb"}])
        model = FakeModel(losses=[1.0, 3.0])

        result = evaluate_module.evaluate(model, FakeTokenizer(), [short, long])

        assert result.examples == 2
        assert result.completion_tokens == 4
        # (1*1 + 3*3) / 4: el ejemplo largo pesa lo que ocupa.
        assert result.loss == pytest.approx(2.5)
        assert result.perplexity == pytest.approx(math.exp(2.5))

    def test_examples_longer_than_max_length_are_skipped_and_counted(self, evaluate_module):
        example = evaluate_module.Example(
            1, [{"role": "user", "content": "a"}], [{"role": "assistant", "content": "bbbb"}]
        )

        result = evaluate_module.evaluate(FakeModel(), FakeTokenizer(), [example], max_length=3)

        assert result.examples == 0
        assert result.skipped_too_long == 1
        assert math.isnan(result.loss)
        assert result.to_dict()["loss"] is None

    def test_the_limit_applies_to_the_whole_example_not_just_the_answer(self, evaluate_module):
        """Lo que se trunca al entrenar es el ejemplo entero, prompt incluido."""
        example = evaluate_module.Example(
            1, [{"role": "user", "content": "a" * 20}], [{"role": "assistant", "content": "b"}]
        )
        model = FakeModel()

        result = evaluate_module.evaluate(model, FakeTokenizer(), [example], max_length=5)

        assert result.skipped_too_long == 1
        # Descartado antes del paso hacia delante, que es lo caro.
        assert model.forward_calls == []

    def test_examples_without_completion_tokens_are_counted_apart(self, evaluate_module):
        example = evaluate_module.Example(1, [{"role": "user", "content": "a"}], [])

        result = evaluate_module.evaluate(FakeModel(), FakeTokenizer(), [example])

        assert result.skipped_broken == 1

    def test_a_metric_json_cannot_hold_travels_as_null(self, evaluate_module):
        """`json.dumps` escribe `Infinity` y `NaN`, que el JSON estándar no tiene.

        Un adaptador tan divergente que `exp(loss)` desborda es justo cuando
        `metrics.json` importa, y era justo cuando no se podía leer con un
        parser estricto. El `loss` finito que acompaña al `null` sigue diciendo
        lo divergente que era.
        """
        example = evaluate_module.Example(
            1, [{"role": "user", "content": "a"}], [{"role": "assistant", "content": "b"}]
        )
        result = evaluate_module.evaluate(FakeModel(losses=[800.0]), FakeTokenizer(), [example])

        assert math.isinf(result.perplexity)
        report = result.to_dict()
        assert report["perplexity"] is None
        assert report["loss"] == pytest.approx(800.0)
        assert json.loads(json.dumps(report)) == report

    def test_generates_the_requested_samples(self, evaluate_module):
        examples = [
            evaluate_module.Example(
                index,
                [{"role": "system", "content": "Sistema"}, {"role": "user", "content": f"Pregunta {index}"}],
                [{"role": "assistant", "content": "Respuesta"}],
            )
            for index in (1, 2)
        ]
        model = FakeModel()

        result = evaluate_module.evaluate(model, FakeTokenizer(), examples, samples=1)

        assert len(result.samples) == 1
        assert result.samples[0]["prompt"] == "Pregunta 1"
        assert result.samples[0]["reference"] == "Respuesta"
        assert result.samples[0]["generated"]
        # El system prompt viaja por su vía, no como un turno más del historial.
        assert model.generate_calls

    def test_a_sample_that_runs_out_of_memory_does_not_lose_the_metrics(self, evaluate_module, monkeypatch):
        """Generar reserva una caché KV que crece con cada token nuevo.

        Puede agotar la GPU aunque todos los pasos hacia delante hayan cabido, y
        saliendo de `evaluate()` se llevaba por delante la evaluación
        cuantitativa entera, ya calculada: `main()` no llegaba a escribir
        metrics.json y la caché de CUDA se quedaba sin liberar. Es el fallo de
        una muestra, como el presupuesto de contexto.
        """
        examples = [
            evaluate_module.Example(
                index,
                [{"role": "user", "content": f"Pregunta {index}"}],
                [{"role": "assistant", "content": "Respuesta"}],
            )
            for index in (1, 2)
        ]
        freed = []
        monkeypatch.setattr(evaluate_module, "free_cuda_cache", lambda: freed.append(True))

        def out_of_memory(*_args, **_kwargs):
            raise MemoryError("CUDA out of memory")

        monkeypatch.setattr(evaluate_module, "_sample", out_of_memory)

        result = evaluate_module.evaluate(FakeModel(), FakeTokenizer(), examples, samples=2)

        assert result.examples == 2, "la pérdida de todo el fichero sigue ahí"
        assert result.loss == pytest.approx(result.loss_sum / result.completion_tokens)
        assert len(result.samples) == 2
        assert all("CUDA out of memory" in sample["error"] for sample in result.samples)
        assert all("generated" not in sample for sample in result.samples)
        assert freed == [True, True], "y la caché se libera en cada fallo"

    def test_a_sample_failure_that_is_not_a_memory_error_still_propagates(self, evaluate_module, monkeypatch):
        examples = [
            evaluate_module.Example(
                1,
                [{"role": "user", "content": "Pregunta"}],
                [{"role": "assistant", "content": "Respuesta"}],
            )
        ]

        def broken(*_args, **_kwargs):
            raise RuntimeError("el tokenizador no sabe de esto")

        monkeypatch.setattr(evaluate_module, "_sample", broken)

        with pytest.raises(RuntimeError):
            evaluate_module.evaluate(FakeModel(), FakeTokenizer(), examples, samples=1)


class TestCommand:
    def test_writes_metrics_next_to_the_adapter(self, evaluate_module, tmp_path, capsys):
        write_jsonl(tmp_path, ROWS)
        adapter = tmp_path / "out" / "final_adapter"
        adapter.mkdir(parents=True)
        config = write_config(tmp_path)

        assert evaluate_module.main(["--config", str(config)]) == 0

        metrics = json.loads((adapter / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["examples"] == 2
        assert metrics["adapter"] == str(adapter)
        assert metrics["perplexity"] > 0
        assert "loss" in capsys.readouterr().out

    def test_an_evaluation_that_scored_nothing_fails(self, evaluate_module, tmp_path, capsys):
        """Sin un token puntuado no hay medición, sólo el informe de por qué.

        Salir con 0 hacía que un experimento automatizado diese por buena una
        evaluación que nunca ocurrió; el informe se escribe igual, porque esas
        cuentas son lo único útil que queda.
        """
        write_jsonl(tmp_path, ROWS)
        config = write_config(tmp_path, {"training": {"max_length": 8}})
        output = tmp_path / "m.json"

        assert evaluate_module.main(["--config", str(config), "--output", str(output)]) == 2

        assert "No se puntuó ningún token" in capsys.readouterr().err
        metrics = json.loads(output.read_text(encoding="utf-8"))
        assert metrics["loss"] is None
        assert metrics["skipped_too_long"] == 2

    def test_json_output(self, evaluate_module, tmp_path, capsys):
        write_jsonl(tmp_path, ROWS)
        config = write_config(tmp_path)

        assert evaluate_module.main(["--config", str(config), "--json", "--output", str(tmp_path / "m.json")]) == 0

        report = json.loads(capsys.readouterr().out)
        assert report["eval_file"].endswith("eval.jsonl")
        assert (tmp_path / "m.json").is_file()

    def test_adapter_override_and_max_samples(self, evaluate_module, tmp_path, ml_stubs):
        write_jsonl(tmp_path, ROWS)
        config = write_config(tmp_path)

        code = evaluate_module.main(
            [
                "--config",
                str(config),
                "--adapter-dir",
                "none",
                "--max-samples",
                "1",
                "--output",
                str(tmp_path / "m.json"),
            ]
        )

        assert code == 0
        assert json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))["examples"] == 1
        # Con `none` no se carga ningún adaptador sobre el modelo base.
        assert "PeftModel.from_pretrained" not in ml_stubs.calls

    def test_samples_are_written_to_the_report(self, evaluate_module, tmp_path, capsys):
        write_jsonl(tmp_path, ROWS)
        config = write_config(tmp_path)

        assert (
            evaluate_module.main(["--config", str(config), "--samples", "1", "--output", str(tmp_path / "m.json")]) == 0
        )

        report = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
        assert len(report["samples"]) == 1
        assert "Generado" in capsys.readouterr().out

    def test_a_sample_that_could_not_be_generated_is_rendered_not_crashed_on(
        self, evaluate_module, tmp_path, capsys, monkeypatch
    ):
        """Una muestra fallida trae "error" y no "generated".

        Indexar `generated` sin mirar reventaba con KeyError al imprimir el
        informe, después de haber calculado la pérdida y la perplejidad de todo
        el fichero: se perdía justo lo caro por no poder enseñar una muestra.
        """
        write_jsonl(tmp_path, ROWS)
        config = write_config(tmp_path)
        original = evaluate_module.evaluate

        def with_a_failed_sample(*args, **kwargs):
            result = original(*args, **kwargs)
            result.samples = [{"prompt": "P", "reference": "R", "error": "no cabe en el contexto"}]
            return result

        monkeypatch.setattr(evaluate_module, "evaluate", with_a_failed_sample)

        code = evaluate_module.main(["--config", str(config), "--samples", "1", "--output", str(tmp_path / "m.json")])

        assert code == 0
        out = capsys.readouterr().out
        assert "no cabe en el contexto" in out
        assert "Generado" not in out

    def test_sample_text_is_printed_verbatim_not_as_markup(self, evaluate_module, tmp_path, capsys, monkeypatch):
        """El texto de las muestras viene del dataset y del modelo, no es markup de rich.

        Un `[/INST]` -el cierre de turno de Llama 2, texto normal- en el prompt
        o en lo generado reventaba con MarkupError al imprimir el informe, y un
        `[doc](url)` salía sin el `[doc]`.
        """
        write_jsonl(tmp_path, ROWS)
        config = write_config(tmp_path)
        original = evaluate_module.evaluate
        texts = {"prompt": "[INST] P [/INST]", "reference": "ver [doc](https://x.io)", "generated": "G [/b]"}

        def with_bracketed_samples(*args, **kwargs):
            result = original(*args, **kwargs)
            result.samples = [dict(texts), {**texts, "error": "fallo [/x]"}]
            result.samples[1].pop("generated")
            return result

        monkeypatch.setattr(evaluate_module, "evaluate", with_bracketed_samples)

        code = evaluate_module.main(["--config", str(config), "--samples", "2", "--output", str(tmp_path / "m.json")])

        assert code == 0
        out = capsys.readouterr().out
        for text in (*texts.values(), "fallo [/x]"):
            assert text in out

    def test_missing_eval_file_exits_two(self, evaluate_module, tmp_path, capsys):
        config = write_config(tmp_path)

        assert evaluate_module.main(["--config", str(config)]) == 2

        assert "No existe el fichero de evaluación" in capsys.readouterr().err

    def test_config_without_eval_file_exits_two(self, evaluate_module, tmp_path, capsys):
        config = write_config(tmp_path, {"dataset": {"eval_file": None}})

        assert evaluate_module.main(["--config", str(config)]) == 2

        assert "No hay fichero de evaluación" in capsys.readouterr().err

    def test_invalid_config_exits_two(self, evaluate_module, tmp_path, capsys):
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.safe_dump({"training": {"max_lenght": 1}}), encoding="utf-8")

        assert evaluate_module.main(["--config", str(path)]) == 2

        assert "training.max_lenght" in capsys.readouterr().err

    def test_a_file_with_no_usable_rows_exits_two(self, evaluate_module, tmp_path, capsys):
        write_jsonl(tmp_path, [{"nada": 1}])
        config = write_config(tmp_path)

        assert evaluate_module.main(["--config", str(config)]) == 2

        assert "No hay ejemplos que evaluar" in capsys.readouterr().err

    def test_skipped_rows_are_reported(self, evaluate_module, tmp_path, capsys):
        path = tmp_path / "eval.jsonl"
        path.write_text('{"instruction": "a", "output": "b"}\n{roto\n', encoding="utf-8")
        config = write_config(tmp_path)

        assert evaluate_module.main(["--config", str(config), "--output", str(tmp_path / "m.json")]) == 0

        assert json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))["skipped_unreadable"] == 1
        assert "descartados" in capsys.readouterr().out


class TestTheReportNeverEatsTheDataset:
    """`--output` apuntando al fichero de evaluación lo borraba.

    El informe se escribe con `write_text`, que trunca, y se escribía al final:
    el conjunto de datos desaparecía después de haber pagado la carga del
    modelo y la evaluación entera, sin un aviso previo ni una copia.
    """

    def test_an_output_that_is_the_eval_file_is_refused(self, evaluate_module, tmp_path, capsys):
        evaluation = write_jsonl(tmp_path, ROWS)
        config = write_config(tmp_path)

        code = evaluate_module.main(["--config", str(config), "--output", str(evaluation)])

        assert code == 2
        assert "se escribiría sobre el propio fichero de evaluación" in capsys.readouterr().err
        assert json.loads(evaluation.read_text(encoding="utf-8").splitlines()[0]) == ROWS[0]

    def test_the_same_file_by_another_route_is_refused_too(self, evaluate_module, tmp_path, capsys):
        """La ruta escrita no es el fichero: `./x` y un enlace a `x` son `x`."""
        evaluation = write_jsonl(tmp_path, ROWS)
        config = write_config(tmp_path)
        link = tmp_path / "enlace.jsonl"
        link.symlink_to(evaluation)

        assert evaluate_module.main(["--config", str(config), "--output", str(link)]) == 2
        assert "se escribiría sobre el propio fichero de evaluación" in capsys.readouterr().err

        assert evaluate_module.main(["--config", str(config), "--output", f"{tmp_path}/./eval.jsonl"]) == 2
        assert "se escribiría sobre el propio fichero de evaluación" in capsys.readouterr().err
        assert json.loads(evaluation.read_text(encoding="utf-8").splitlines()[0]) == ROWS[0]

    def test_another_file_in_the_same_folder_is_written(self, evaluate_module, tmp_path):
        """Y no se estorba a quien deja el informe al lado de los datos."""
        evaluation = write_jsonl(tmp_path, ROWS)
        config = write_config(tmp_path)

        assert evaluate_module.main(["--config", str(config), "--output", str(tmp_path / "metrics.json")]) == 0

        assert (tmp_path / "metrics.json").is_file()
        assert evaluation.read_text(encoding="utf-8").count("\n") == 2


class TestSampleCountsAreValidatedBeforeTheModelLoads:
    """Dos cuentas de ejemplos que acababan en una rebanada de Python.

    `--max-samples 0` es falso, así que no recortaba nada y evaluaba el fichero
    entero en silencio; los negativos recortaban *por el final*. Argparse los
    rechaza ahora con su código 2 antes de cargar el modelo.
    """

    @pytest.mark.parametrize(
        ("argument", "message"),
        [("--max-samples", "mayor que cero"), ("--samples", "no puede ser negativo")],
    )
    def test_a_negative_count_is_refused(self, evaluate_module, tmp_path, capsys, argument, message):
        write_jsonl(tmp_path, ROWS)
        config = write_config(tmp_path)

        with pytest.raises(SystemExit) as exit_code:
            evaluate_module.main(["--config", str(config), argument, "-1"])

        assert exit_code.value.code == 2
        assert message in capsys.readouterr().err

    def test_zero_examples_to_evaluate_is_refused(self, evaluate_module, tmp_path, capsys):
        write_jsonl(tmp_path, ROWS)
        config = write_config(tmp_path)

        with pytest.raises(SystemExit) as exit_code:
            evaluate_module.main(["--config", str(config), "--max-samples", "0"])

        assert exit_code.value.code == 2
        assert "mayor que cero" in capsys.readouterr().err

    def test_zero_generations_is_still_the_default(self, evaluate_module, tmp_path):
        """`--samples 0` sí es una petición legítima: mide y no genera nada."""
        write_jsonl(tmp_path, ROWS)
        config = write_config(tmp_path)

        code = evaluate_module.main(["--config", str(config), "--samples", "0", "--output", str(tmp_path / "m.json")])

        assert code == 0
        assert json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))["samples"] == []
