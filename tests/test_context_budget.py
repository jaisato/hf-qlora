"""Presupuesto de contexto: límites medidos en tokens, no en caracteres.

El tope de caracteres de la API es una aproximación. Un carácter no es un token
-el ratio depende del alfabeto- y la plantilla de chat añade sus propios tokens
de control, así que la comprobación que de verdad protege la ventana de contexto
necesita el tokenizador. Estas pruebas usan uno de mentira para poder correr sin
modelo ni GPU.
"""

from src.chat import (
    ContextBudgetExceeded,
    advance_conversation,
    count_prompt_tokens,
    encode_rendered,
    resolve_context_limit,
    trim_history_to_budget,
)
from tests.fakes import FakeTokenizer as SharedFakeTokenizer


class FakeConfig:
    def __init__(self, max_position_embeddings=None):
        if max_position_embeddings is not None:
            self.max_position_embeddings = max_position_embeddings


class FakeModel:
    def __init__(self, max_position_embeddings=None):
        self.config = FakeConfig(max_position_embeddings)


class FakeTokenizer:
    """Un token por carácter: hace la aritmética evidente."""

    def __init__(self, model_max_length=None):
        if model_max_length is not None:
            self.model_max_length = model_max_length


def tokens_for(messages):
    return sum(len(m["content"]) for m in messages)


class TestResolveContextLimit:
    def test_uses_the_model_configuration(self):
        assert resolve_context_limit(FakeModel(4096), FakeTokenizer()) == 4096

    def test_uses_the_tokenizer_when_the_model_says_nothing(self):
        assert resolve_context_limit(FakeModel(), FakeTokenizer(2048)) == 2048

    def test_takes_the_smaller_of_the_two(self):
        assert resolve_context_limit(FakeModel(8192), FakeTokenizer(2048)) == 2048

    def test_ignores_the_unset_sentinel(self):
        """Muchos tokenizadores traen un centinela enorme cuando no está fijado.

        Tomarlo por un límite real dejaría pasar cualquier conversación.
        """
        sentinel = 1000000000000000019884624838656
        assert resolve_context_limit(FakeModel(4096), FakeTokenizer(sentinel)) == 4096

    def test_returns_none_when_nothing_is_known(self):
        assert resolve_context_limit(FakeModel(), FakeTokenizer()) is None


class TestTrimHistoryToBudget:
    def test_leaves_a_conversation_that_fits(self):
        history = [{"role": "user", "content": "hola"}]
        assert trim_history_to_budget(history, tokens_for, 100, 10) == history

    def test_drops_the_oldest_turns_until_it_fits(self):
        history = [
            {"role": "user", "content": "a" * 40},
            {"role": "assistant", "content": "b" * 40},
            {"role": "user", "content": "c" * 10},
        ]
        # 90 tokens of history. With a limit of 60 reserving 10 for the answer,
        # dropping the oldest turn leaves 50 + 10 = 60, which fits exactly - but
        # that leaves the assistant reply "b" first, with the question it
        # answers gone, so the realignment drops it too and only "c" survives.
        trimmed = trim_history_to_budget(history, tokens_for, 60, 10)
        assert [m["content"][0] for m in trimmed] == ["c"]
        assert tokens_for(trimmed) + 10 <= 60

    def test_never_leaves_the_conversation_starting_on_an_assistant_turn(self):
        """Recortar por delante no puede dejar una respuesta sin su pregunta.

        Las plantillas de chat de Llama 2 y Mistral exigen que los papeles
        alternen empezando por `user` y lanzan si no; las que lo toleran le dan
        al modelo una respuesta colgada como primer contexto.
        """
        history = [
            {"role": "user", "content": "a" * 40},
            {"role": "assistant", "content": "b" * 40},
            {"role": "user", "content": "c" * 10},
            {"role": "assistant", "content": "d" * 10},
        ]

        trimmed = trim_history_to_budget(history, tokens_for, 60, 10)

        assert trimmed[0]["role"] == "user"
        assert tokens_for(trimmed) + 10 <= 60

    def test_the_measuring_callback_never_sees_an_orphaned_assistant_head(self):
        """El realineado tiene que ocurrir dentro del bucle, no al salir.

        `prompt_tokens_for` no es una función pura de conteo: en el CLI es
        `_prompt_tokens()`, que aplica la plantilla de chat del modelo. Si el
        realineado se hace sólo al final, la condición del bucle mide la lista
        en el estado intermedio -encabezada por el asistente huérfano- y una
        plantilla estricta lanza ahí, con lo que el arreglo no sirve justo
        cuando hace falta recortar.

        Este `strict_tokens_for` es esa plantilla: se niega a renderizar una
        conversación que no empiece por `user`, igual que hacen Llama 2 y
        Mistral.
        """
        seen = []

        def strict_tokens_for(messages):
            seen.append([m["role"] for m in messages])
            if messages and messages[0]["role"] != "user":
                raise ValueError("Conversation roles must alternate user/assistant/...")
            return tokens_for(messages)

        history = [
            {"role": "user", "content": "a" * 40},
            {"role": "assistant", "content": "b" * 40},
            {"role": "user", "content": "c" * 10},
            {"role": "assistant", "content": "d" * 10},
        ]

        trimmed = trim_history_to_budget(history, strict_tokens_for, 60, 10)

        assert trimmed[0]["role"] == "user"
        assert all(roles[0] == "user" for roles in seen if roles)

    def test_a_lone_assistant_reply_is_not_kept_as_the_last_message(self):
        """Conservar el último mensaje vale para un turno de `user`, no para una
        respuesta suelta.

        [user, assistant] con un presupuesto que obligue a quitar los dos
        llegaba al callback como [assistant]: el guardia de "no te quedes sin
        nada" preservaba justo el estado que rompe la plantilla. Una respuesta
        cuya pregunta ya no está no sirve para enviarla, así que se descarta y
        la lista queda vacía.
        """
        seen = []

        def strict_tokens_for(messages):
            seen.append([m["role"] for m in messages])
            if messages and messages[0]["role"] != "user":
                raise ValueError("Conversation roles must alternate user/assistant/...")
            return tokens_for(messages)

        history = [
            {"role": "user", "content": "a" * 40},
            {"role": "assistant", "content": "b" * 40},
        ]

        assert trim_history_to_budget(history, strict_tokens_for, 30, 10) == []
        assert all(roles[0] == "user" for roles in seen if roles)

    def test_a_history_that_fits_is_returned_untouched(self):
        """La realineación es sólo para lo que rompe el propio recorte.

        Si no se ha descartado nada, el historial se entrega tal cual llegó: no
        es esta función quien decide que un historial que cabe entero está mal
        formado.
        """
        history = [
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ]

        assert trim_history_to_budget(history, tokens_for, 100, 10) == history

    def test_drops_as_many_turns_as_needed(self):
        history = [
            {"role": "user", "content": "a" * 40},
            {"role": "assistant", "content": "b" * 40},
            {"role": "user", "content": "c" * 10},
        ]
        # A tighter budget has to go further back.
        trimmed = trim_history_to_budget(history, tokens_for, 30, 10)
        assert [m["content"][0] for m in trimmed] == ["c"]

    def test_message_count_is_not_what_matters(self):
        """Veinte turnos cortos caben; dos largos no.

        Un tope por número de mensajes deja pasar los segundos, que es
        justamente el caso que desborda la ventana.
        """
        many_short = [{"role": "user", "content": "x"} for _ in range(20)]
        assert trim_history_to_budget(many_short, tokens_for, 100, 10) == many_short

        two_long = [
            {"role": "user", "content": "a" * 500},
            {"role": "user", "content": "b" * 500},
        ]
        assert len(trim_history_to_budget(two_long, tokens_for, 100, 10)) == 1

    def test_keeps_the_last_message_even_if_it_does_not_fit(self):
        """Recortar no puede arreglar un único mensaje demasiado grande.

        Se devuelve igualmente para que quien llame decida: generate_text lanza
        ContextBudgetExceeded y la API responde 422.
        """
        history = [{"role": "user", "content": "a" * 1000}]
        assert trim_history_to_budget(history, tokens_for, 100, 10) == history

    def test_no_limit_means_no_trimming(self):
        history = [{"role": "user", "content": "a" * 10_000}]
        assert trim_history_to_budget(history, tokens_for, None, 10) == history

    def test_reserves_room_for_the_answer(self):
        history = [{"role": "user", "content": "a" * 90}, {"role": "user", "content": "b" * 5}]
        # 95 tokens of history fit in a 100 limit only if nothing is generated.
        assert len(trim_history_to_budget(history, tokens_for, 100, 50)) == 1


class TestContextBudgetExceeded:
    def test_message_reports_the_three_numbers(self):
        exc = ContextBudgetExceeded(prompt_tokens=3000, max_new_tokens=1500, limit=4096)
        text = str(exc)
        assert "3000" in text and "1500" in text and "4096" in text
        assert "4500" in text  # the sum that does not fit


class TestAdvanceConversation:
    """Orden de operaciones de un turno interactivo.

    Los tres fallos que han aparecido en este bucle han sido de orden, no de
    cálculo, así que la lógica vive en `advance_conversation` y se prueba aquí
    con un `trim` y un `generate` de mentira.
    """

    @staticmethod
    def _trim_to(limit):
        """Recorta por caracteres, conservando siempre el último mensaje."""

        def trim(messages):
            kept = list(messages)
            while len(kept) > 1 and tokens_for(kept) > limit:
                kept.pop(0)
            return kept

        return trim

    def test_appends_the_answer_and_keeps_the_conversation(self):
        history = [
            {"role": "user", "content": "hola"},
            {"role": "assistant", "content": "buenas"},
        ]
        new_history, answer = advance_conversation(
            history, "¿qué tal?", trim=self._trim_to(1000), generate=lambda msgs: "bien"
        )

        assert answer == "bien"
        assert [m["content"] for m in new_history] == ["hola", "buenas", "¿qué tal?", "bien"]

    def test_trims_before_generating_not_after(self):
        """El recorte tiene que haber ocurrido ya cuando se genera.

        Recortando después, la petición se envía sin comprobar y es la
        generación la que falla.
        """
        seen = {}

        def generate(msgs):
            seen["messages"] = list(msgs)
            return "ok"

        history = [{"role": "user", "content": "a" * 100}]
        advance_conversation(history, "b" * 10, trim=self._trim_to(50), generate=generate)

        # El mensaje viejo se descartó ANTES de llegar a generate.
        assert [m["content"] for m in seen["messages"]] == ["b" * 10]

    def test_keeps_the_conversation_when_the_new_message_does_not_fit(self):
        """Un mensaje demasiado grande no puede borrar la sesión.

        El recorte ya habrá descartado los turnos previos intentando hacerle
        sitio, así que quedarse con su resultado dejaría el historial vacío.
        """
        history = [
            {"role": "user", "content": "pregunta"},
            {"role": "assistant", "content": "respuesta"},
        ]

        def generate(msgs):
            raise ContextBudgetExceeded(5000, 256, 4096)

        new_history, answer = advance_conversation(history, "x" * 10_000, trim=self._trim_to(50), generate=generate)

        assert answer is None
        assert new_history == history

    def test_does_not_mutate_the_history_it_was_given(self):
        history = [{"role": "user", "content": "hola"}]
        original = list(history)

        advance_conversation(history, "otra", trim=self._trim_to(1000), generate=lambda msgs: "ok")

        assert history == original


class TestEncodeRendered:
    """Lo que ya salió de la plantilla no vuelve a llevar tokens especiales.

    Las plantillas de las familias Llama, Mistral y Qwen escriben el BOS -y el
    resto de tokens de control- en el propio texto. Tokenizarlo con los ajustes
    por defecto lo pone una segunda vez: el modelo recibe un prefijo duplicado,
    que degrada lo que genera, y el recuento deja de cuadrar con el que hace la
    propia plantilla al tokenizar de una vez.
    """

    def test_the_rendered_text_is_not_given_a_second_bos(self):
        tokenizer = SharedFakeTokenizer()

        rendered = encode_rendered(tokenizer, "hola")["input_ids"]

        assert rendered == [0, 1, 2, 3]
        assert tokenizer("hola")["input_ids"] == [tokenizer.bos_token_id, 0, 1, 2, 3]

    def test_it_is_what_the_template_would_have_produced_tokenising_in_one_go(self):
        tokenizer = SharedFakeTokenizer()
        messages = [{"role": "user", "content": "hola"}]

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        assert len(encode_rendered(tokenizer, text)["input_ids"]) == len(text)

    def test_extra_arguments_travel_through(self):
        tokenizer = SharedFakeTokenizer()

        encoded = encode_rendered(tokenizer, ["hola", "adiós"], padding=True)

        assert len(encoded["input_ids"]) == 2

    def test_the_budget_counts_what_generation_will_actually_send(self):
        tokenizer = SharedFakeTokenizer()
        history = [{"role": "user", "content": "hola"}]

        assert count_prompt_tokens(tokenizer, history) == 4
