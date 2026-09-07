import pytest

from src.chat import InvalidConversation
from src.data_utils import (
    EmptyField,
    prepare_dataset_for_sft,
    split_messages_to_prompt_completion,
    to_prompt_completion,
)
from tests.fakes import FakeDataset


def test_instruction_input_output_to_prompt_completion():
    row = {
        "instruction": "Resume",
        "input": "Texto",
        "output": "Resumen",
    }
    out = to_prompt_completion(row, system_prompt="Sistema")
    assert out["prompt"][0]["role"] == "system"
    assert out["prompt"][1]["role"] == "user"
    assert out["completion"][0]["role"] == "assistant"
    assert "Resumen" in out["completion"][0]["content"]


def test_split_messages_uses_last_assistant():
    messages = [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Hola"},
        {"role": "user", "content": "Adiós"},
        {"role": "assistant", "content": "Adiós"},
    ]
    out = split_messages_to_prompt_completion(messages)
    assert len(out["prompt"]) == 3
    assert out["completion"][0]["content"] == "Adiós"


def test_prompt_completion_string():
    out = to_prompt_completion({"prompt": "Pregunta", "completion": "Respuesta"})
    assert out["prompt"][0]["role"] == "user"
    assert out["completion"][0]["role"] == "assistant"


def test_completion_excludes_turns_after_the_last_assistant():
    """A conversation may end on a user turn; only the assistant reply is the target."""
    messages = [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Respuesta"},
        {"role": "user", "content": "Turno colgante"},
    ]
    out = split_messages_to_prompt_completion(messages)

    assert out["completion"] == [{"role": "assistant", "content": "Respuesta"}]
    assert all(m["role"] != "assistant" for m in out["prompt"])


def test_completion_is_a_single_assistant_turn():
    messages = [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Uno"},
        {"role": "user", "content": "Y?"},
        {"role": "assistant", "content": "Dos"},
    ]
    out = split_messages_to_prompt_completion(messages)

    assert len(out["completion"]) == 1
    assert out["completion"][0]["content"] == "Dos"
    assert len(out["prompt"]) == 3


class TestTheCompletionIsAlwaysOneAssistantTurn:
    """La regla vive en la conversión, no en quien la llama.

    La rama `prompt`/`completion` acepta una lista de mensajes y la devolvía
    intacta. `validate_dataset` lo comprobaba y pasarlo es opcional:
    `prepare_dataset_for_sft()` y `evaluate.load_examples()` llaman a
    `to_prompt_completion()` directamente, así que entrenar o evaluar sin ese
    paso enseñaba al modelo a escribir el turno del usuario como parte de su
    respuesta, o medía la loss contra un objetivo que no lo es.
    """

    def test_a_user_turn_as_the_target_is_refused(self):
        row = {
            "prompt": [{"role": "user", "content": "Hola"}],
            "completion": [{"role": "user", "content": "Esto no es una respuesta"}],
        }

        with pytest.raises(InvalidConversation, match="assistant"):
            to_prompt_completion(row)

    def test_a_system_turn_as_the_target_is_refused(self):
        row = {
            "prompt": [{"role": "user", "content": "Hola"}],
            "completion": [{"role": "system", "content": "Eres un asistente"}],
        }

        with pytest.raises(InvalidConversation):
            to_prompt_completion(row)

    def test_two_assistant_turns_as_the_target_are_refused(self):
        row = {
            "prompt": [{"role": "user", "content": "Hola"}],
            "completion": [
                {"role": "assistant", "content": "Uno"},
                {"role": "assistant", "content": "Dos"},
            ],
        }

        with pytest.raises(InvalidConversation):
            to_prompt_completion(row)

    def test_the_dataset_mapping_refuses_it_too(self):
        """Es el camino por el que entra el entrenamiento."""
        dataset = FakeDataset(
            [
                {
                    "prompt": [{"role": "user", "content": "Hola"}],
                    "completion": [{"role": "user", "content": "No"}],
                }
            ]
        )

        with pytest.raises(InvalidConversation):
            prepare_dataset_for_sft(dataset)

    def test_a_well_formed_target_still_passes(self):
        row = {
            "prompt": [{"role": "user", "content": "Hola"}],
            "completion": [{"role": "assistant", "content": "Qué tal"}],
        }

        assert to_prompt_completion(row)["completion"] == [{"role": "assistant", "content": "Qué tal"}]


class TestThePromptHasTheShapeTheTemplatesExpect:
    """La misma regla que exige `/generate`, y por la misma razón.

    Sólo se comprobaba que hubiera *algún* turno `user`. Pegado a la completion,
    un prompt que no alterna produce una conversación que las plantillas
    estrictas (Llama 2, Mistral) rechazan -el entrenamiento falla al aplicarlas-
    y que las permisivas (Qwen) convierten en un texto sin sentido contra el que
    se mide la loss.
    """

    def test_two_user_turns_in_a_row_are_refused(self):
        row = {
            "prompt": [
                {"role": "user", "content": "Hola"},
                {"role": "user", "content": "¿Sigues ahí?"},
            ],
            "completion": [{"role": "assistant", "content": "Sí"}],
        }

        with pytest.raises(InvalidConversation, match="alternar"):
            to_prompt_completion(row)

    def test_a_prompt_ending_in_assistant_is_refused(self):
        """Pegada a la completion son dos turnos assistant seguidos."""
        row = {
            "prompt": [
                {"role": "user", "content": "Hola"},
                {"role": "assistant", "content": "Dime"},
            ],
            "completion": [{"role": "assistant", "content": "Ya voy"}],
        }

        with pytest.raises(InvalidConversation, match="terminar con un mensaje user"):
            to_prompt_completion(row)

    def test_a_system_turn_in_the_middle_is_refused(self):
        row = {
            "prompt": [
                {"role": "user", "content": "Hola"},
                {"role": "system", "content": "Eres un asistente"},
            ],
            "completion": [{"role": "assistant", "content": "Sí"}],
        }

        with pytest.raises(InvalidConversation, match="system"):
            to_prompt_completion(row)

    def test_a_messages_row_that_does_not_alternate_is_refused(self):
        """La rama `messages` corta por el último assistant y no miraba el resto."""
        row = {
            "messages": [
                {"role": "user", "content": "Hola"},
                {"role": "user", "content": "¿Hola?"},
                {"role": "assistant", "content": "Aquí estoy"},
            ]
        }

        with pytest.raises(InvalidConversation, match="alternar"):
            to_prompt_completion(row)

    def test_a_well_formed_multi_turn_prompt_still_passes(self):
        row = {
            "messages": [
                {"role": "system", "content": "S"},
                {"role": "user", "content": "Uno"},
                {"role": "assistant", "content": "Dos"},
                {"role": "user", "content": "Tres"},
                {"role": "assistant", "content": "Cuatro"},
            ]
        }

        out = to_prompt_completion(row)

        assert [m["role"] for m in out["prompt"]] == ["system", "user", "assistant", "user"]
        assert out["completion"] == [{"role": "assistant", "content": "Cuatro"}]

    def test_the_dataset_mapping_refuses_it_too(self):
        dataset = FakeDataset(
            [
                {
                    "prompt": [
                        {"role": "user", "content": "Hola"},
                        {"role": "user", "content": "¿Hola?"},
                    ],
                    "completion": [{"role": "assistant", "content": "Sí"}],
                }
            ]
        )

        with pytest.raises(InvalidConversation):
            prepare_dataset_for_sft(dataset)


class TestNoTurnIsEmpty:
    """La rama de texto plano rechazaba el campo vacío; la de lista, no.

    Un turno sin `content` entrena contra el vacío -o pregunta nada- sin que la
    loss lo señale: es una fila menos, no un error visible.
    """

    @pytest.mark.parametrize("content", ["", "   ", None])
    def test_an_empty_turn_in_the_prompt_is_refused(self, content):
        row = {
            "prompt": [{"role": "user", "content": content}],
            "completion": [{"role": "assistant", "content": "C"}],
        }

        with pytest.raises(EmptyField, match="prompt"):
            to_prompt_completion(row)

    def test_a_turn_without_a_content_key_is_refused(self):
        row = {"prompt": [{"role": "user"}], "completion": [{"role": "assistant", "content": "C"}]}

        with pytest.raises(EmptyField, match="prompt"):
            to_prompt_completion(row)

    def test_an_empty_turn_in_the_completion_is_refused(self):
        row = {
            "prompt": [{"role": "user", "content": "P"}],
            "completion": [{"role": "assistant", "content": ""}],
        }

        with pytest.raises(EmptyField, match="completion"):
            to_prompt_completion(row)

    def test_an_empty_turn_in_messages_is_refused(self):
        row = {
            "messages": [
                {"role": "user", "content": "Hola"},
                {"role": "assistant", "content": "   "},
            ]
        }

        with pytest.raises(EmptyField, match="messages"):
            to_prompt_completion(row)

    def test_the_position_of_the_empty_turn_is_named(self):
        row = {
            "messages": [
                {"role": "user", "content": "Hola"},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": "¿Y?"},
                {"role": "assistant", "content": "Ya"},
            ]
        }

        with pytest.raises(EmptyField, match="mensaje 2"):
            to_prompt_completion(row)


class TestMixedSchemas:
    """`datasets` alinea el esquema del fichero: las columnas ajenas llegan como None."""

    def test_instruction_row_with_null_prompt_completion_columns(self):
        row = {
            "instruction": "Resume",
            "input": "",
            "output": "Resumen",
            "prompt": None,
            "completion": None,
            "messages": None,
        }
        out = to_prompt_completion(row)
        assert out["prompt"] == [{"role": "user", "content": "Resume"}]
        assert out["completion"] == [{"role": "assistant", "content": "Resumen"}]

    def test_prompt_completion_row_with_null_instruction_columns(self):
        row = {"instruction": None, "input": None, "output": None, "prompt": "P", "completion": "C", "messages": None}
        out = to_prompt_completion(row)
        assert out["prompt"] == [{"role": "user", "content": "P"}]
        assert out["completion"] == [{"role": "assistant", "content": "C"}]

    def test_messages_row_with_null_siblings(self):
        row = {
            "instruction": None,
            "output": None,
            "prompt": None,
            "completion": None,
            "messages": [{"role": "user", "content": "Hola"}, {"role": "assistant", "content": "Hey"}],
        }
        out = to_prompt_completion(row)
        assert out["completion"] == [{"role": "assistant", "content": "Hey"}]


class TestRejectedRows:
    def test_assistant_first_conversation(self):
        """Una respuesta sin pregunta enseñaría al modelo a contestar a nada."""
        with pytest.raises(ValueError, match="turno user"):
            split_messages_to_prompt_completion([{"role": "assistant", "content": "Hola"}])

    def test_system_then_assistant_is_still_a_conversation_without_a_question(self):
        messages = [{"role": "system", "content": "S"}, {"role": "assistant", "content": "Hola"}]
        with pytest.raises(ValueError, match="turno user"):
            split_messages_to_prompt_completion(messages)

    def test_conversation_without_assistant(self):
        with pytest.raises(ValueError, match="assistant"):
            split_messages_to_prompt_completion([{"role": "user", "content": "Hola"}])

    @pytest.mark.parametrize(
        ("tail", "why"),
        [
            ([{"role": "user", "content": "y otra"}, {"role": "user", "content": "y otra más"}], "dos user seguidos"),
            ([{"role": "system", "content": "S"}], "un system a mitad de conversación"),
        ],
        ids=["two user turns", "a system turn at the end"],
    )
    def test_a_broken_tail_is_reported_rather_than_dropped(self, tail, why):
        """Lo que va después del último turno assistant también es la fila.

        El prompt acaba antes de ese turno y la completion es ese turno solo,
        así que la cola no la miraba nadie: una conversación exportada mal
        pasaba como una fila buena y más corta, sin número de línea y con
        `validate_dataset` diciendo que el fichero está limpio.
        """
        messages = [
            {"role": "user", "content": "Hola"},
            {"role": "assistant", "content": "Hey"},
            *tail,
        ]

        with pytest.raises(InvalidConversation):
            split_messages_to_prompt_completion(messages)

    def test_one_unanswered_question_at_the_end_is_still_a_good_row(self):
        """Y no toda cola es un error: la pregunta sin respuesta se deja fuera.

        Es la forma normal de un registro de chat cortado en el momento en que
        se guardó, y no hay nada que aprender de un turno sin respuesta.
        """
        messages = [
            {"role": "user", "content": "Hola"},
            {"role": "assistant", "content": "Hey"},
            {"role": "user", "content": "¿sigues ahí?"},
        ]

        out = split_messages_to_prompt_completion(messages)

        assert out["prompt"] == [{"role": "user", "content": "Hola"}]
        assert out["completion"] == [{"role": "assistant", "content": "Hey"}]

    def test_empty_messages(self):
        with pytest.raises(ValueError):
            split_messages_to_prompt_completion([])

    def test_conversational_prompt_without_user_turn(self):
        row = {"prompt": [{"role": "system", "content": "S"}], "completion": [{"role": "assistant", "content": "C"}]}
        with pytest.raises(ValueError, match="turno user"):
            to_prompt_completion(row)

    @pytest.mark.parametrize("row", [{"prompt": "", "completion": "C"}, {"prompt": "   ", "completion": "C"}])
    def test_empty_prompt_string(self, row):
        with pytest.raises(ValueError, match="prompt"):
            to_prompt_completion(row)

    def test_empty_completion_string(self):
        with pytest.raises(ValueError, match="completion"):
            to_prompt_completion({"prompt": "P", "completion": ""})

    def test_missing_instruction(self):
        with pytest.raises(ValueError, match="instrucción"):
            to_prompt_completion({"input": "x", "output": "y"})

    def test_missing_output(self):
        with pytest.raises(ValueError, match="respuesta objetivo"):
            to_prompt_completion({"instruction": "x"})


class TestAliasesAndSystemPrompt:
    def test_question_answer_aliases(self):
        out = to_prompt_completion({"question": "¿Qué es LoRA?", "answer": "Adaptadores."})
        assert out["prompt"] == [{"role": "user", "content": "¿Qué es LoRA?"}]
        assert out["completion"] == [{"role": "assistant", "content": "Adaptadores."}]

    def test_input_text_context_response_aliases(self):
        out = to_prompt_completion({"input_text": "Resume", "context": "Texto", "response": "Resumen"})
        assert out["prompt"][0]["content"] == "Resume\n\nEntrada/contexto:\nTexto"
        assert out["completion"][0]["content"] == "Resumen"

    def test_values_are_stripped(self):
        out = to_prompt_completion({"instruction": "  Hola  ", "output": " Adiós\n"})
        assert out["prompt"][0]["content"] == "Hola"
        assert out["completion"][0]["content"] == "Adiós"

    def test_system_prompt_is_not_duplicated_when_the_prompt_has_one(self):
        row = {
            "prompt": [{"role": "system", "content": "Propio"}, {"role": "user", "content": "Hola"}],
            "completion": [{"role": "assistant", "content": "Hey"}],
        }
        out = to_prompt_completion(row, system_prompt="Externo")
        assert [m["role"] for m in out["prompt"]] == ["system", "user"]
        assert out["prompt"][0]["content"] == "Propio"

    def test_system_prompt_is_prepended_to_conversations(self):
        messages = [{"role": "user", "content": "Hola"}, {"role": "assistant", "content": "Hey"}]
        out = split_messages_to_prompt_completion(messages, system_prompt="Sistema")
        assert out["prompt"] == [{"role": "system", "content": "Sistema"}, {"role": "user", "content": "Hola"}]


class TestPrepareDatasetForSft:
    def test_normalises_rows_and_drops_the_original_columns(self):
        dataset = FakeDataset(
            [
                {"instruction": "Resume", "input": "Texto", "output": "Resumen"},
                {"prompt": "P", "completion": "C"},
                {"messages": [{"role": "user", "content": "Hola"}, {"role": "assistant", "content": "Hey"}]},
            ]
        )
        prepared = prepare_dataset_for_sft(dataset, system_prompt="Sistema", num_proc=1)

        assert set(prepared.column_names) == {"prompt", "completion"}
        assert len(prepared) == 3
        for row in prepared:
            assert row["prompt"][0] == {"role": "system", "content": "Sistema"}
            assert row["completion"][0]["role"] == "assistant"

    def test_a_bad_row_fails_loudly(self):
        dataset = FakeDataset([{"instruction": "ok", "output": "ok"}, {"instruction": "", "output": "sin pregunta"}])
        with pytest.raises(ValueError):
            prepare_dataset_for_sft(dataset)

    def test_works_on_the_sample_data(self):
        from tests.fakes import REPO_ROOT

        for name in ("train.jsonl", "eval.jsonl"):
            dataset = FakeDataset.from_jsonl(REPO_ROOT / "data" / name)
            prepared = prepare_dataset_for_sft(dataset, system_prompt="Sistema")
            assert len(prepared) == len(dataset)
            assert set(prepared.column_names) == {"prompt", "completion"}
