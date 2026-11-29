"""Inferencia por lotes: `python -m src.batch_infer`."""

from __future__ import annotations

import importlib
import json

import pytest
import yaml

from tests.fakes import FakeModel, FakeTokenizer

REQUESTS = [
    {"id": "a", "prompt": "Uno"},
    {"id": "b", "instruction": "Dos", "input": "contexto"},
    {"id": "c", "messages": [{"role": "user", "content": "Tres"}]},
]


@pytest.fixture
def batch_infer(ml_stubs):
    return importlib.import_module("src.batch_infer")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_config(tmp_path, overrides=None):
    data = {
        "model": {"base_model_id": "org/modelo", "use_4bit": False},
        "training": {"output_dir": str(tmp_path / "out")},
        "generation": {"max_new_tokens": 16},
    }
    for section, values in (overrides or {}).items():
        data.setdefault(section, {}).update(values)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


class TestRowToRequest:
    def test_plain_prompt(self, batch_infer):
        request = batch_infer.row_to_request({"prompt": "Hola"}, line=3)

        assert request.id == "3"
        assert request.history == [{"role": "user", "content": "Hola"}]
        assert request.system_prompt is None

    def test_explicit_id_wins_over_the_line_number(self, batch_infer):
        assert batch_infer.row_to_request({"id": 42, "prompt": "Hola"}, line=1).id == "42"

    def test_instruction_and_context_are_joined(self, batch_infer):
        request = batch_infer.row_to_request({"instruction": "Resume", "input": "Un texto"}, line=1)

        assert "Resume" in request.prompt
        assert "Un texto" in request.prompt

    def test_messages_keep_the_history_and_lift_the_system_prompt(self, batch_infer):
        row = {
            "messages": [
                {"role": "system", "content": "Eres útil"},
                {"role": "user", "content": "Uno"},
                {"role": "assistant", "content": "Dos"},
                {"role": "user", "content": "Tres"},
            ]
        }

        request = batch_infer.row_to_request(row, line=1)

        assert request.system_prompt == "Eres útil"
        assert [m["role"] for m in request.history] == ["user", "assistant", "user"]
        assert request.prompt == "Tres"

    def test_the_configured_system_prompt_reaches_a_plain_row(self, batch_infer):
        """El entrenamiento lo antepone y la CLI también; aquí no llegaba.

        Un lote entero se generaba entonces con una plantilla distinta de
        aquella con la que el modelo aprendió -sin la instrucción de sistema
        donde el entrenamiento la puso-, que es exactamente lo que cambia lo que
        sale.
        """
        request = batch_infer.row_to_request({"prompt": "Hola"}, line=1, system_prompt="Eres útil")

        assert request.system_prompt == "Eres útil"

    def test_the_configured_system_prompt_fills_in_a_conversation_without_one(self, batch_infer):
        row = {"messages": [{"role": "user", "content": "Uno"}]}

        request = batch_infer.row_to_request(row, line=1, system_prompt="Eres útil")

        assert request.system_prompt == "Eres útil"

    def test_a_row_with_its_own_system_turn_overrides_the_configured_one(self, batch_infer):
        row = {
            "messages": [
                {"role": "system", "content": "El de la fila"},
                {"role": "user", "content": "Uno"},
            ]
        }

        request = batch_infer.row_to_request(row, line=1, system_prompt="El de la configuración")

        assert request.system_prompt == "El de la fila", "la fila es más concreta que la configuración"

    @pytest.mark.parametrize(
        "row",
        [
            {},
            {"prompt": "  "},
            {"messages": []},
            {"messages": "no soy una lista"},
            # Una lista de mensajes plausible a la vista, y un AttributeError
            # en cuanto se le pide `.get`: reventaba la lectura entera del
            # fichero antes de generar nada.
            {"messages": ["hola"]},
            {"messages": [{"role": "user", "content": "Uno"}, "y otro"]},
            # Un mensaje sin texto. `str(None)` es la palabra "None" y un
            # content ausente se rellenaba con "", así que estas filas se
            # generaban -a partir de esa palabra, o de nada- y la respuesta
            # salía con el mismo aspecto que cualquier otra.
            {"messages": [{"role": "user", "content": None}]},
            {"messages": [{"role": "user"}]},
            {"messages": [{"role": "user", "content": "   "}]},
            {"messages": [{"role": "user", "content": 42}]},
            {"messages": [{"role": "user", "content": "Uno"}, {"role": "assistant", "content": None}]},
            # Y uno sin papel: "None" no es un rol, y decirlo aquí es más claro
            # que dejarlo caer en la validación de la secuencia.
            {"messages": [{"content": "Hola"}]},
        ],
    )
    def test_rows_that_are_not_a_request(self, batch_infer, row):
        from src.data_utils import UnknownFormat

        with pytest.raises(UnknownFormat):
            batch_infer.row_to_request(row, line=1)

    @pytest.mark.parametrize(
        "messages",
        [
            [{"role": "assistant", "content": "Hola"}],
            # Sólo system: no hay turno de usuario al que responder.
            [{"role": "system", "content": "Eres un asistente."}],
            # Varios system, y uno en medio. Validar los papeles después de
            # apartarlos dejaba pasar las dos: la conversación se
            # reinterpretaba en silencio quedándose con el último system,
            # aunque el modelo nunca vio esa forma al entrenar.
            [
                {"role": "system", "content": "A"},
                {"role": "system", "content": "B"},
                {"role": "user", "content": "Uno"},
            ],
            [
                {"role": "user", "content": "Uno"},
                {"role": "system", "content": "En medio"},
                {"role": "user", "content": "Dos"},
            ],
        ],
    )
    def test_messages_with_bad_roles(self, batch_infer, messages):
        from src.chat import InvalidConversation

        with pytest.raises(InvalidConversation):
            batch_infer.row_to_request({"messages": messages}, line=1)

    def test_a_prompt_given_as_messages_is_a_conversation(self, batch_infer):
        """La forma conversacional de prompt/completion que admite el entrenamiento.

        Leída como texto, `str()` la convertía en su repr y esa cadena -con
        corchetes, comillas y `'role': 'user'`- era la pregunta que se generaba.
        """
        row = {
            "prompt": [
                {"role": "system", "content": "Eres útil"},
                {"role": "user", "content": "¿Qué es LoRA?"},
            ],
            "completion": [{"role": "assistant", "content": "Una técnica de ajuste."}],
        }

        request = batch_infer.row_to_request(row, line=1, system_prompt="El de la configuración")

        assert request.history == [{"role": "user", "content": "¿Qué es LoRA?"}]
        assert request.prompt == "¿Qué es LoRA?"
        assert request.system_prompt == "Eres útil"

    def test_a_prompt_list_without_system_takes_the_configured_one(self, batch_infer):
        row = {"prompt": [{"role": "user", "content": "Hola"}]}

        request = batch_infer.row_to_request(row, line=1, system_prompt="Eres útil")

        assert request.system_prompt == "Eres útil"
        assert request.history == [{"role": "user", "content": "Hola"}]

    @pytest.mark.parametrize(
        "row",
        [
            {"prompt": []},
            {"prompt": ["hola"]},
            {"prompt": [{"role": "user", "content": None}]},
            # Un objeto o una lista donde se espera texto: su repr no es una pregunta.
            {"prompt": {"text": "Hola"}},
            {"instruction": ["Resume", "esto"]},
            {"instruction": "Resume", "input": {"texto": "Un texto"}},
        ],
    )
    def test_structured_values_that_are_not_a_request(self, batch_infer, row):
        from src.data_utils import UnknownFormat

        with pytest.raises(UnknownFormat):
            batch_infer.row_to_request(row, line=1)

    def test_a_prompt_list_with_bad_roles(self, batch_infer):
        from src.chat import InvalidConversation

        with pytest.raises(InvalidConversation):
            batch_infer.row_to_request({"prompt": [{"role": "assistant", "content": "Hola"}]}, line=1)

    def test_a_prompt_list_row_is_generated_from_its_messages(self, batch_infer, tmp_path):
        """De punta a punta por `read_requests`: la fila del fichero de evaluación tal cual."""
        path = write_jsonl(
            tmp_path / "in.jsonl",
            [
                {
                    "id": "e1",
                    "prompt": [{"role": "user", "content": "¿Qué es QLoRA?"}],
                    "completion": [{"role": "assistant", "content": "LoRA sobre 4 bits."}],
                }
            ],
        )

        requests, failures, _ = batch_infer.read_requests(path)

        assert failures == []
        assert [(request.id, request.history) for request in requests] == [
            ("e1", [{"role": "user", "content": "¿Qué es QLoRA?"}])
        ]


class TestReadingAndResuming:
    def test_reads_requests_and_records_the_unreadable_ones(self, batch_infer, tmp_path):
        path = tmp_path / "in.jsonl"
        path.write_text('{"prompt": "Uno"}\n{roto\n[1]\n{"nada": 1}\n', encoding="utf-8")

        requests, failures, sources = batch_infer.read_requests(path)

        assert [request.id for request in requests] == ["1"]
        assert [failure["id"] for failure in failures] == ["2", "3", "4"]
        assert set(sources) == {"1", "2", "3", "4"}, "cada fila deja su huella, buena o no"

    def test_a_rejected_row_keeps_the_id_it_declared(self, batch_infer, tmp_path):
        """Un fallo se casa con su petición por el mismo id que una respuesta.

        Iba siempre el número de línea, así que un fallo era la única salida
        que no se podía casar con la entrada que lo produjo - y, al reanudar
        sobre una entrada reordenada, la marca de "ya visto" saltaba otra fila.
        """
        path = tmp_path / "in.jsonl"
        path.write_text(
            '{"id": "buena", "prompt": "Uno"}\n{"id": "vacia", "messages": [{"role": "user"}]}\n{"sin": "id"}\n',
            encoding="utf-8",
        )

        requests, failures, _ = batch_infer.read_requests(path)

        assert [request.id for request in requests] == ["buena"]
        assert [failure["id"] for failure in failures] == ["vacia", "3"]
        assert all(failure[batch_infer.PERMANENT] for failure in failures)

    def test_every_row_of_a_duplicated_id_is_rejected(self, batch_infer, tmp_path):
        """`done_ids` no puede distinguirlas.

        Completada una, la reanudación daba las dos por hechas y la otra
        petición no se generaba nunca. Rechazando sólo la última, la salida
        traía bajo un mismo id la respuesta de la primera y el error de la
        segunda: quien lea el fichero quedándose con el último registro de cada
        id ve el error en vez de la respuesta que sí se generó. Un `id`
        explícito que coincide con el número de línea que otra fila usa por no
        traer ninguno es la forma fácil de tropezar con esto.
        """
        path = tmp_path / "in.jsonl"
        path.write_text(
            '{"id": "2", "prompt": "Uno"}\n{"prompt": "Dos"}\n{"id": "otra", "prompt": "Tres"}\n',
            encoding="utf-8",
        )

        requests, failures, _ = batch_infer.read_requests(path)

        assert [request.id for request in requests] == ["otra"]
        assert sorted(failure["id"] for failure in failures) == ["2", "2"]
        assert all("lo usan varias filas" in failure["error"] for failure in failures)

    def test_a_malformed_row_repeating_a_good_ones_id_rejects_the_group_too(self, batch_infer, tmp_path):
        """El id se resuelve antes que el cuerpo, y por eso.

        Validando primero, la fila mal formada reventaba antes de llegar a la
        comprobación de duplicados, así que el grupo nunca se marcaba: la buena
        seguía aceptada y la mala escribía su error bajo el mismo id. La salida
        traía los dos registros, y quien la lea quedándose con el último de cada
        id -que es como se lee- veía el error en lugar de la respuesta que sí se
        había generado.
        """
        path = tmp_path / "in.jsonl"
        path.write_text(
            '{"id": "repe", "prompt": "Uno"}\n{"id": "repe", "sin": "nada que generar"}\n',
            encoding="utf-8",
        )

        requests, failures, _ = batch_infer.read_requests(path)

        assert [request.id for request in requests] == []
        assert sorted(failure["id"] for failure in failures) == ["repe", "repe"]
        assert all("lo usan varias filas" in failure["error"] for failure in failures)
        assert not any(failure[batch_infer.PERMANENT] for failure in failures), (
            "se arregla editando la entrada, así que la reanudación siguiente vuelve a leerla"
        )

    def test_a_malformed_row_still_claims_its_id(self, batch_infer, tmp_path):
        """Y en el orden contrario: una fila ilegible tampoco cede su id.

        `done_ids` no distingue mejor las dos filas porque la primera sea la
        ilegible: el id sigue nombrando dos cosas.
        """
        path = tmp_path / "in.jsonl"
        path.write_text(
            '{"id": "repe", "sin": "nada que generar"}\n{"id": "repe", "prompt": "Uno"}\n',
            encoding="utf-8",
        )

        requests, failures, _ = batch_infer.read_requests(path)

        assert [request.id for request in requests] == []
        assert sorted(failure["id"] for failure in failures) == ["repe", "repe"]

    def test_a_duplicated_id_is_retried_once_the_input_is_corrected(self, batch_infer, tmp_path):
        """No es un error permanente: se arregla editando la entrada.

        Marcado permanente, la reanudación siguiente daba por hecha la petición
        ya corregida - el id constaba como resuelto por el error de una entrada
        que ya no existe - y la respuesta no se generaba nunca.
        """
        source = tmp_path / "in.jsonl"
        source.write_text(
            '{"id": "2", "prompt": "Uno"}\n{"prompt": "Dos"}\n',
            encoding="utf-8",
        )

        _, failures, sources = batch_infer.read_requests(source)
        out = write_jsonl(tmp_path / "out.jsonl", failures)

        assert batch_infer.already_done(out, sources) == set()

        # Corregida: la fila sin id se le pone uno, y la petición se genera.
        source.write_text(
            '{"id": "2", "prompt": "Uno"}\n{"id": "3", "prompt": "Dos"}\n',
            encoding="utf-8",
        )
        requests, failures, sources = batch_infer.read_requests(source)

        assert [request.id for request in requests] == ["2", "3"]
        assert failures == []
        assert batch_infer.already_done(out, sources) == set()

    def test_already_done_reads_the_ids_of_the_output(self, batch_infer, tmp_path):
        path = write_jsonl(tmp_path / "out.jsonl", [{"id": "a", "output": "x"}, {"id": 2, "output": "y"}])

        assert batch_infer.already_done(path) == {"a", "2"}

    def test_a_missing_output_has_nothing_done(self, batch_infer, tmp_path):
        assert batch_infer.already_done(tmp_path / "nope.jsonl") == set()

    def test_an_error_row_is_not_done_so_a_resume_retries_it(self, batch_infer, tmp_path):
        """Los errores se escriben en el mismo fichero de salida.

        Dándolos por hechos, `--resume` saltaba justo las filas que hay que
        repetir: un OOM pasajero se volvía definitivo y el reintento no
        reintentaba nada.
        """
        path = write_jsonl(
            tmp_path / "out.jsonl",
            [
                {"id": "ok", "output": "x"},
                {"id": "oom", "error": "OutOfMemoryError: sin memoria en el dispositivo"},
                {"id": "grande", "error": "el prompt más 256 tokens no cabe en el contexto"},
            ],
        )

        assert batch_infer.already_done(path) == {"ok"}

    def test_a_half_written_line_is_ignored_so_the_row_is_retried(self, batch_infer, tmp_path):
        path = tmp_path / "out.jsonl"
        path.write_text('{"id": "a", "output": "x"}\n{"id": "b", "outp\n', encoding="utf-8")

        assert batch_infer.already_done(path) == {"a"}

    def test_a_permanent_failure_is_retried_once_its_row_is_corrected(self, batch_infer, tmp_path):
        """Permanente para esa línea, no para ese id.

        La marca decía "esta fila no será una petición nunca", y quien
        corrigiese la fila conservando su id -la forma normal de arreglar un
        error notificado- veía cómo la reanudación siguiente la daba por hecha
        y saltaba la petición ya válida, sin más salida que editar a mano el
        fichero de resultados.
        """
        broken = tmp_path / "in.jsonl"
        broken.write_text('{"id": "r1", "messages": [{"role": "user"}]}\n', encoding="utf-8")
        _, failures, sources = batch_infer.read_requests(broken)
        out = write_jsonl(tmp_path / "out.jsonl", failures)

        assert batch_infer.already_done(out, sources) == {"r1"}, "sin tocar la entrada sigue hecha"

        broken.write_text('{"id": "r1", "prompt": "ya vale"}\n', encoding="utf-8")
        requests, _, corrected = batch_infer.read_requests(broken)

        assert [request.id for request in requests] == ["r1"]
        assert batch_infer.already_done(out, corrected) == set()

    def test_a_permanent_failure_without_a_fingerprint_is_retried(self, batch_infer, tmp_path):
        """Un fichero escrito antes de que la huella existiera.

        No hay con qué comparar, y ante la duda se reintenta: cuesta una línea
        repetida -de la que se queda la última, como en el resto de los casos-
        y evita saltarse en silencio una fila que ya es válida.
        """
        out = write_jsonl(
            tmp_path / "out.jsonl",
            [{"id": "r1", "error": "UnknownFormat: nada", batch_infer.PERMANENT: True}],
        )

        assert batch_infer.already_done(out, {"r1": "loquesea"}) == set()
        assert batch_infer.already_done(out) == {"r1"}, "sin entrada con que comparar, nada que reintentar"

    def test_batches_of_the_requested_size(self, batch_infer):
        assert [len(batch) for batch in batch_infer.batches(list(range(7)), 3)] == [3, 3, 1]


class TestGenerateBatch:
    def test_one_generate_call_for_the_whole_batch(self, batch_infer):
        model, tokenizer = FakeModel(new_tokens=[1, 2]), FakeTokenizer()
        tokenizer.padding_side = "left"
        requests = [batch_infer.row_to_request(row, line=index) for index, row in enumerate(REQUESTS)]

        answers = batch_infer.generate_batch(model, tokenizer, requests, max_new_tokens=4)

        assert len(model.generate_calls) == 1
        assert answers == ["1 2", "1 2", "1 2"]

    def test_left_padding_keeps_every_answer_free_of_the_prompt(self, batch_infer):
        """Con relleno a la derecha el corte se comería tokens reales de las filas cortas."""
        model, tokenizer = FakeModel(new_tokens=[5]), FakeTokenizer()
        tokenizer.padding_side = "left"
        requests = [
            batch_infer.row_to_request({"prompt": "corto"}, line=1),
            batch_infer.row_to_request({"prompt": "un prompt bastante más largo"}, line=2),
        ]

        answers = batch_infer.generate_batch(model, tokenizer, requests, max_new_tokens=2)

        assert answers == ["5", "5"]
        input_ids = model.generate_calls[0]["input_ids"]
        assert input_ids.shape[0] == 2
        # La fila corta lleva relleno delante, no detrás.
        assert input_ids[0][0] == tokenizer.pad_token_id

    def test_the_repetition_penalty_is_applied_over_the_real_tokens(self, batch_infer):
        """Y no a través de la configuración, que cuenta también el relleno.

        Un tokenizador sin token de relleno propio -Llama 2, Mistral- rellena
        con el EOS, así que la penalización de transformers le bajaba a la fila
        más corta del lote la probabilidad de terminar, en proporción a lo corta
        que fuese. La respuesta corta salía cortada por `max_new_tokens` y la
        misma petición, generada sola, terminaba donde debía.
        """
        model, tokenizer = FakeModel(new_tokens=[5]), FakeTokenizer()
        tokenizer.padding_side = "left"
        requests = [
            batch_infer.row_to_request({"prompt": "corto"}, line=1),
            batch_infer.row_to_request({"prompt": "un prompt bastante más largo"}, line=2),
        ]

        batch_infer.generate_batch(model, tokenizer, requests, repetition_penalty=1.2)

        call = model.generate_calls[0]
        assert call["repetition_penalty"] == 1.0, "transformers no monta la suya"
        (processor,) = call["logits_processor"]
        assert isinstance(processor, batch_infer.RepetitionPenaltyOverRealTokens)
        assert processor.penalty == 1.2
        assert processor.prompt_mask is call["attention_mask"], "la máscara del lote, que es la que dice qué es relleno"

    def test_the_system_prompt_is_rendered_once_per_row(self, batch_infer):
        model, tokenizer = FakeModel(), FakeTokenizer()
        request = batch_infer.row_to_request(
            {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]}, line=1
        )

        batch_infer.generate_batch(model, tokenizer, [request])

        assert [m["role"] for m in tokenizer.template_calls[-1]] == ["system", "user"]


class TestRun:
    def _requests(self, batch_infer, rows=None):
        return [batch_infer.row_to_request(row, line=index + 1) for index, row in enumerate(rows or REQUESTS)]

    def test_writes_one_line_per_request(self, batch_infer, tmp_path):
        output = tmp_path / "out.jsonl"

        done, failed = batch_infer.run(
            FakeModel(), FakeTokenizer(), self._requests(batch_infer), output, batch_size=2, quiet=True
        )

        assert (done, failed) == (3, 0)
        rows = read_jsonl(output)
        assert [row["id"] for row in rows] == ["a", "b", "c"]
        assert all(row["output"] for row in rows)
        assert rows[0]["prompt"] == "Uno"

    def test_appends_to_an_existing_output(self, batch_infer, tmp_path):
        output = write_jsonl(tmp_path / "out.jsonl", [{"id": "z", "output": "vieja"}])

        batch_infer.run(FakeModel(), FakeTokenizer(), self._requests(batch_infer), output, quiet=True)

        assert [row["id"] for row in read_jsonl(output)] == ["z", "a", "b", "c"]

    def test_progress_goes_to_stderr(self, batch_infer, tmp_path, capsys):
        batch_infer.run(FakeModel(), FakeTokenizer(), self._requests(batch_infer), tmp_path / "out.jsonl", batch_size=2)

        captured = capsys.readouterr()
        assert captured.out == ""
        assert "[2/3]" in captured.err

    def test_a_request_that_does_not_fit_is_recorded_and_skipped(self, batch_infer, tmp_path):
        model = FakeModel(max_position_embeddings=8)
        output = tmp_path / "out.jsonl"
        requests = self._requests(batch_infer, [{"id": "corto", "prompt": "hi"}, {"id": "largo", "prompt": "x" * 50}])

        done, failed = batch_infer.run(
            model, FakeTokenizer(), requests, output, max_new_tokens=2, batch_size=2, quiet=True
        )

        assert (done, failed) == (1, 1)
        rows = {row["id"]: row for row in read_jsonl(output)}
        assert "no cabe en el contexto" in rows["largo"]["error"]
        assert rows["corto"]["output"]

    def test_an_oom_marks_the_batch_and_keeps_going(self, stub_factory, tmp_path):
        stubs = stub_factory(cuda=True)
        batch_infer = importlib.import_module("src.batch_infer")
        model = FakeModel()
        calls = {"n": 0}
        original = model.generate

        def flaky(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise stubs.torch.cuda.OutOfMemoryError("CUDA out of memory")
            return original(**kwargs)

        model.generate = flaky
        output = tmp_path / "out.jsonl"

        done, failed = batch_infer.run(
            model, FakeTokenizer(), self._requests(batch_infer), output, batch_size=2, quiet=True
        )

        assert (done, failed) == (1, 2)
        rows = {row["id"]: row for row in read_jsonl(output)}
        assert "sin memoria" in rows["a"]["error"]
        assert rows["c"]["output"]
        assert stubs.calls["empty_cache"]


class TestCommand:
    def test_end_to_end(self, batch_infer, tmp_path, capsys):
        write_jsonl(tmp_path / "in.jsonl", REQUESTS)
        config = write_config(tmp_path)
        output = tmp_path / "out.jsonl"

        code = batch_infer.main(
            ["--config", str(config), "--input", str(tmp_path / "in.jsonl"), "--output", str(output)]
        )

        assert code == 0
        assert len(read_jsonl(output)) == 3
        assert "3 peticiones leídas" in capsys.readouterr().err

    def test_running_it_again_generates_nothing_new(self, batch_infer, tmp_path, ml_stubs):
        write_jsonl(tmp_path / "in.jsonl", REQUESTS)
        config = write_config(tmp_path)
        output = tmp_path / "out.jsonl"
        argv = ["--config", str(config), "--input", str(tmp_path / "in.jsonl"), "--output", str(output), "--quiet"]

        assert batch_infer.main(argv) == 0
        generate_calls = len(ml_stubs.model.generate_calls)

        assert batch_infer.main(argv) == 0

        assert len(read_jsonl(output)) == 3
        assert len(ml_stubs.model.generate_calls) == generate_calls

    def test_limit_stops_after_n_pending(self, batch_infer, tmp_path):
        write_jsonl(tmp_path / "in.jsonl", REQUESTS)
        config = write_config(tmp_path)
        output = tmp_path / "out.jsonl"

        batch_infer.main(
            [
                "--config",
                str(config),
                "--input",
                str(tmp_path / "in.jsonl"),
                "--output",
                str(output),
                "--limit",
                "1",
                "--quiet",
            ]
        )

        assert [row["id"] for row in read_jsonl(output)] == ["a"]

    def test_the_configured_system_prompt_is_rendered_into_every_batch(self, batch_infer, ml_stubs, tmp_path):
        """De la configuración al chat template, que es donde se nota.

        El entrenamiento antepone `dataset.system_prompt` y la CLI de inferencia
        también; este camino no lo pasaba, así que un lote entero se generaba
        con una plantilla distinta de aquella con la que el modelo aprendió.
        """
        write_jsonl(tmp_path / "in.jsonl", [{"id": "a", "prompt": "Hola"}])
        config = write_config(tmp_path, {"dataset": {"system_prompt": "Eres útil"}})
        output = tmp_path / "out.jsonl"

        assert (
            batch_infer.main(
                [
                    "--config",
                    str(config),
                    "--input",
                    str(tmp_path / "in.jsonl"),
                    "--output",
                    str(output),
                    "--quiet",
                ]
            )
            == 0
        )

        rendered = ml_stubs.tokenizer.template_calls[-1]
        assert rendered[0] == {"role": "system", "content": "Eres útil"}

    def test_a_limit_of_zero_generates_nothing(self, batch_infer, ml_stubs, tmp_path):
        """`if args.limit` leía el 0 como "sin límite" y generaba el fichero entero.

        Quien escribe `--limit 0` no está pidiendo un lote completo, y ese lote
        cuesta GPU de verdad.
        """
        write_jsonl(tmp_path / "in.jsonl", REQUESTS)
        config = write_config(tmp_path)
        output = tmp_path / "out.jsonl"

        code = batch_infer.main(
            [
                "--config",
                str(config),
                "--input",
                str(tmp_path / "in.jsonl"),
                "--output",
                str(output),
                "--limit",
                "0",
                "--quiet",
            ]
        )

        assert code == 0
        assert ml_stubs.model.generate_calls == [], "ni siquiera se llegó a generar"
        assert not output.exists() or read_jsonl(output) == []

    def test_a_generation_budget_of_zero_or_less_is_refused(self, batch_infer, tmp_path):
        """`args.max_new_tokens or config...` read a zero as "not given".

        So `--max-new-tokens 0` quietly got the configured budget and generated
        whole answers, and a negative one reached `generate`, which aborts the
        batch - after the model is loaded - instead of answering row by row.
        """
        config = write_config(tmp_path)

        for budget in ("0", "-1"):
            with pytest.raises(SystemExit) as exit_code:
                batch_infer.main(
                    [
                        "--config",
                        str(config),
                        "--input",
                        str(tmp_path / "in.jsonl"),
                        "--output",
                        str(tmp_path / "out.jsonl"),
                        "--max-new-tokens",
                        budget,
                    ]
                )

            assert exit_code.value.code == 2, budget

    def test_a_negative_limit_is_refused(self, batch_infer, tmp_path):
        """Y no una rebanada desde el final: `pending[:-2]` es todo menos dos."""
        config = write_config(tmp_path)

        with pytest.raises(SystemExit) as exit_code:
            batch_infer.main(
                [
                    "--config",
                    str(config),
                    "--input",
                    str(tmp_path / "in.jsonl"),
                    "--output",
                    str(tmp_path / "out.jsonl"),
                    "--limit",
                    "-2",
                ]
            )

        assert exit_code.value.code == 2

    def test_unreadable_rows_are_written_and_the_exit_code_is_one(self, batch_infer, tmp_path):
        path = tmp_path / "in.jsonl"
        path.write_text('{"prompt": "Uno"}\n{"nada": 1}\n', encoding="utf-8")
        config = write_config(tmp_path)
        output = tmp_path / "out.jsonl"

        code = batch_infer.main(["--config", str(config), "--input", str(path), "--output", str(output), "--quiet"])

        assert code == 1
        rows = {row["id"]: row for row in read_jsonl(output)}
        assert "UnknownFormat" in rows["2"]["error"]
        assert rows["1"]["output"]

    def test_an_unreadable_row_is_not_written_again_on_every_resume(self, batch_infer, tmp_path):
        """`_write_failures` promete no repetirlas, y `already_done` las excluía.

        Reanudar es volver a ejecutar sobre la misma salida. Una fila que no es
        una petición no lo será tampoco la próxima vez, así que reintentarla no
        reintenta nada: sólo añade la misma línea al fichero una vez por
        ejecución, sin final.
        """
        path = tmp_path / "in.jsonl"
        path.write_text('{"prompt": "Uno"}\n{"nada": 1}\n', encoding="utf-8")
        config = write_config(tmp_path)
        output = tmp_path / "out.jsonl"
        argv = ["--config", str(config), "--input", str(path), "--output", str(output), "--quiet"]

        assert batch_infer.main(argv) == 1
        assert batch_infer.main(argv) == 1

        assert [row["id"] for row in read_jsonl(output)] == ["1", "2"]

    def test_a_run_time_failure_is_still_retried_on_resume(self, batch_infer, tmp_path, ml_stubs):
        """Lo contrario: un OOM pasajero tiene que volver a intentarse."""
        write_jsonl(tmp_path / "in.jsonl", REQUESTS[:1])
        config = write_config(tmp_path)
        output = tmp_path / "out.jsonl"
        output.write_text(json.dumps({"id": "a", "error": "OOM: sin memoria"}) + "\n", encoding="utf-8")
        argv = ["--config", str(config), "--input", str(tmp_path / "in.jsonl"), "--output", str(output), "--quiet"]

        assert batch_infer.main(argv) == 0

        rows = read_jsonl(output)
        assert [row["id"] for row in rows] == ["a", "a"]
        assert rows[-1]["output"]

    def test_the_tokenizer_pads_on_the_left(self, batch_infer, tmp_path, ml_stubs):
        ml_stubs.tokenizer.padding_side = "right"
        write_jsonl(tmp_path / "in.jsonl", REQUESTS)
        config = write_config(tmp_path)

        batch_infer.main(
            [
                "--config",
                str(config),
                "--input",
                str(tmp_path / "in.jsonl"),
                "--output",
                str(tmp_path / "out.jsonl"),
                "--quiet",
            ]
        )

        assert ml_stubs.tokenizer.padding_side == "left"

    def test_adapter_override(self, batch_infer, tmp_path, ml_stubs):
        write_jsonl(tmp_path / "in.jsonl", REQUESTS[:1])
        config = write_config(tmp_path)

        batch_infer.main(
            [
                "--config",
                str(config),
                "--input",
                str(tmp_path / "in.jsonl"),
                "--output",
                str(tmp_path / "out.jsonl"),
                "--adapter-dir",
                "usuario/adaptador",
                "--quiet",
            ]
        )

        assert ml_stubs.calls["PeftModel.from_pretrained"][0]["adapter"] == "usuario/adaptador"

    def test_missing_input_exits_two(self, batch_infer, tmp_path, capsys):
        config = write_config(tmp_path)

        code = batch_infer.main(
            ["--config", str(config), "--input", str(tmp_path / "nope.jsonl"), "--output", str(tmp_path / "o.jsonl")]
        )

        assert code == 2
        assert "No existe el fichero de entrada" in capsys.readouterr().err

    def test_an_output_that_is_the_input_exits_two(self, batch_infer, tmp_path, capsys):
        """La salida se abre en modo añadir y se relee para saber qué está hecho.

        Apuntada al fichero de entrada, `already_done()` lee las peticiones como
        si fueran resultados -no llevan `error`, luego cuentan como terminadas- y
        salta todas las que traen id, mientras las respuestas de las demás se
        añaden al final del fichero de origen: se pierden peticiones y se
        corrompe la entrada.
        """
        config = write_config(tmp_path)
        path = tmp_path / "in.jsonl"
        write_jsonl(path, REQUESTS)
        before = path.read_text(encoding="utf-8")

        code = batch_infer.main(["--config", str(config), "--input", str(path), "--output", str(path)])

        assert code == 2
        assert "--output" in capsys.readouterr().err
        assert path.read_text(encoding="utf-8") == before

    def test_an_output_that_is_the_input_by_another_name_exits_two(self, batch_infer, tmp_path):
        """La misma ruta escrita de otra manera es el mismo fichero."""
        config = write_config(tmp_path)
        path = tmp_path / "in.jsonl"
        write_jsonl(path, REQUESTS)
        detour = tmp_path / "sub" / ".." / "in.jsonl"
        (tmp_path / "sub").mkdir()

        code = batch_infer.main(["--config", str(config), "--input", str(path), "--output", str(detour)])

        assert code == 2

    def test_invalid_config_exits_two(self, batch_infer, tmp_path, capsys):
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.safe_dump({"training": {"max_lenght": 1}}), encoding="utf-8")
        write_jsonl(tmp_path / "in.jsonl", REQUESTS)

        code = batch_infer.main(
            ["--config", str(path), "--input", str(tmp_path / "in.jsonl"), "--output", str(tmp_path / "o.jsonl")]
        )

        assert code == 2
        assert "training.max_lenght" in capsys.readouterr().err

    def test_a_batch_size_below_one_exits_two(self, batch_infer, tmp_path, capsys):
        code = batch_infer.main(
            ["--input", str(tmp_path / "in.jsonl"), "--output", str(tmp_path / "o.jsonl"), "--batch-size", "0"]
        )

        assert code == 2
        assert "--batch-size" in capsys.readouterr().err

    def test_nothing_pending_does_not_load_the_model(self, batch_infer, tmp_path, ml_stubs):
        write_jsonl(tmp_path / "in.jsonl", REQUESTS)
        write_jsonl(tmp_path / "out.jsonl", [{"id": row["id"]} for row in REQUESTS])
        config = write_config(tmp_path)

        code = batch_infer.main(
            [
                "--config",
                str(config),
                "--input",
                str(tmp_path / "in.jsonl"),
                "--output",
                str(tmp_path / "out.jsonl"),
                "--quiet",
            ]
        )

        assert code == 0
        assert ml_stubs.calls["AutoModelForCausalLM.from_pretrained"] == []
