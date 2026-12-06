"""`src.infer`: generación y bucle interactivo, con torch y el cargador sustituidos por dobles."""

from __future__ import annotations

import importlib

import pytest

from src.chat import ContextBudgetExceeded
from tests.fakes import FakeModel, FakeTokenizer, TorchLikeTensor, write_config


def _infer():
    return importlib.import_module("src.infer")


class TestGenerateText:
    def test_decodes_only_the_new_tokens(self, ml_stubs):
        model, tokenizer = FakeModel(), FakeTokenizer()
        text = _infer().generate_text(model, tokenizer, prompt="hola", temperature=0.0)
        assert text == "7 8 9"
        call = model.generate_calls[0]
        assert list(call["input_ids"]) == list(range(len("hola")))
        assert call["pad_token_id"] == tokenizer.eos_token_id

    def test_temperature_zero_is_greedy(self, ml_stubs):
        model = FakeModel()
        _infer().generate_text(model, FakeTokenizer(), prompt="hola", temperature=0.0, top_p=0.5)
        call = model.generate_calls[0]
        assert call["do_sample"] is False
        assert call["temperature"] is None
        assert call["top_p"] is None

    def test_sampling_parameters_are_forwarded(self, ml_stubs):
        model = FakeModel()
        _infer().generate_text(
            model, FakeTokenizer(), prompt="hola", temperature=0.3, top_p=0.8, repetition_penalty=1.2, max_new_tokens=5
        )
        call = model.generate_calls[0]
        assert call["do_sample"] is True
        assert call["temperature"] == 0.3
        assert call["top_p"] == 0.8
        assert call["repetition_penalty"] == 1.2
        assert call["max_new_tokens"] == 5

    def test_history_and_prompt_are_rendered_together(self, ml_stubs):
        tokenizer = FakeTokenizer()
        history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
        _infer().generate_text(FakeModel(), tokenizer, prompt="c", system_prompt="S", history=history)
        assert [m["role"] for m in tokenizer.template_calls[0]] == ["system", "user", "assistant", "user"]

    def test_raises_when_the_conversation_does_not_fit(self, ml_stubs):
        model = FakeModel(max_position_embeddings=20)
        with pytest.raises(ContextBudgetExceeded) as excinfo:
            _infer().generate_text(model, FakeTokenizer(), prompt="a" * 15, max_new_tokens=10)
        assert excinfo.value.prompt_tokens == 15
        assert excinfo.value.limit == 20
        assert model.generate_calls == []

    def test_requires_a_user_message(self, ml_stubs):
        with pytest.raises(ValueError):
            _infer().generate_text(FakeModel(), FakeTokenizer(), system_prompt="sólo sistema")


class TestInteractiveLoop:
    def _run(self, ml_stubs, lines, model=None):
        infer = _infer()
        replies = iter(lines)

        def read_input(prompt):
            try:
                return next(replies)
            except StopIteration:
                raise EOFError from None

        tokenizer = FakeTokenizer()
        model = model or FakeModel()
        infer.interactive_loop(
            model,
            tokenizer,
            system_prompt="S",
            max_new_tokens=4,
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=1.0,
            read_input=read_input,
        )
        return model, tokenizer

    def test_keeps_the_conversation_between_turns(self, ml_stubs, capsys):
        model, tokenizer = self._run(ml_stubs, ["hola", "otra"])
        assert len(model.generate_calls) == 2
        # El segundo turno lleva el primero y su respuesta.
        second = tokenizer.template_calls[-1]
        assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
        assert "Asistente>" in capsys.readouterr().out

    def test_reset_and_blank_lines(self, ml_stubs, capsys):
        model, tokenizer = self._run(ml_stubs, ["hola", "", "/reset", "otra"])
        assert len(model.generate_calls) == 2
        # Tras /reset la conversación empieza de cero.
        assert [m["role"] for m in tokenizer.template_calls[-1]] == ["system", "user"]
        assert "reiniciada" in capsys.readouterr().out

    def test_a_message_that_does_not_fit_is_dropped_and_the_session_survives(self, ml_stubs, capsys):
        model = FakeModel(max_position_embeddings=30)
        model, _tokenizer = self._run(ml_stubs, ["hola", "x" * 100, "adiós"], model=model)
        out = capsys.readouterr().out
        assert "no cabe" in out
        # "hola" y "adiós" se generan; el mensaje enorme no, y no borra la sesión.
        assert len(model.generate_calls) == 2

    def test_keyboard_interrupt_ends_the_loop(self, ml_stubs):
        infer = _infer()

        def read_input(prompt):
            raise KeyboardInterrupt

        infer.interactive_loop(
            FakeModel(),
            FakeTokenizer(),
            system_prompt=None,
            max_new_tokens=4,
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=1.0,
            read_input=read_input,
        )


class TestMain:
    def test_prompt_mode_prints_the_answer(self, ml_stubs, tmp_path, capsys):
        config = write_config(tmp_path)
        _infer().main(["--config", str(config), "--prompt", "hola", "--max-new-tokens", "3", "--temperature", "0"])
        assert "7 8 9" in capsys.readouterr().out
        load = ml_stubs.calls["AutoModelForCausalLM.from_pretrained"][-1]
        assert load["name"] == "Qwen/Qwen2.5-0.5B-Instruct"
        assert ml_stubs.calls["PeftModel.from_pretrained"][0]["adapter"] == str(tmp_path / "out" / "final_adapter")
        assert ml_stubs.model.generate_calls[0]["max_new_tokens"] == 3

    def test_cli_overrides_and_no_4bit(self, stub_factory, tmp_path):
        stubs = stub_factory(cuda=True)
        config = write_config(tmp_path)
        _infer().main(
            [
                "--config",
                str(config),
                "--prompt",
                "hola",
                "--base-model-id",
                "org/otro",
                "--adapter-dir",
                "none",
                "--no-4bit",
                "--system-prompt",
                "S",
                "--top-p",
                "0.5",
            ]
        )
        load = stubs.calls["AutoModelForCausalLM.from_pretrained"][-1]
        assert load["name"] == "org/otro"
        assert "quantization_config" not in load
        assert stubs.calls["PeftModel.from_pretrained"] == []
        assert stubs.model.generate_calls[0]["top_p"] == 0.5
        assert stubs.tokenizer.template_calls[0][0] == {"role": "system", "content": "S"}

    def test_missing_config_falls_back_to_defaults(self, ml_stubs, tmp_path, capsys):
        _infer().main(["--config", str(tmp_path / "nope.yaml"), "--prompt", "hola"])
        assert ml_stubs.calls["AutoModelForCausalLM.from_pretrained"][-1]["name"] == "Qwen/Qwen2.5-1.5B-Instruct"
        assert "7 8 9" in capsys.readouterr().out

    def test_interactive_mode_reads_stdin(self, ml_stubs, tmp_path, monkeypatch, capsys):
        answers = iter(["hola"])

        def fake_input(prompt=""):
            try:
                return next(answers)
            except StopIteration:
                raise EOFError from None

        monkeypatch.setattr("builtins.input", fake_input)
        _infer().main(["--config", str(write_config(tmp_path))])
        assert "Asistente>" in capsys.readouterr().out


# Lo que un modelo escribe sin querer decir nada a rich: el cierre de turno de
# las plantillas Llama 2 / Mistral (texto normal, `skip_special_tokens` no lo
# quita) y un enlace en Markdown. Corto, para que rich no lo parta en dos líneas.
BRACKETED_ANSWER = "Hecho [/INST] ver [doc](https://x.io)"


class TestModelTextIsNotMarkup:
    """Lo que genera el modelo se imprime tal cual, no como markup de rich.

    `console.print(cadena)` interpreta los corchetes: `[/INST]` reventaba con
    MarkupError -en el modo interactivo, llevándose la conversación- y
    `[doc]` desaparecía de la salida sin decir nada.
    """

    def test_the_interactive_answer_is_printed_verbatim(self, ml_stubs, monkeypatch, capsys):
        infer = _infer()
        monkeypatch.setattr(infer, "generate_text", lambda *args, **kwargs: BRACKETED_ANSWER)
        turns = iter(["hola", "otra"])

        def read_input(prompt):
            try:
                return next(turns)
            except StopIteration:
                raise EOFError from None

        infer.interactive_loop(
            FakeModel(),
            FakeTokenizer(),
            system_prompt=None,
            max_new_tokens=4,
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=1.0,
            read_input=read_input,
        )

        # Los dos turnos: el primero ya no tumba la sesión.
        assert capsys.readouterr().out.count(f"Asistente> {BRACKETED_ANSWER}") == 2

    def test_the_prompt_mode_answer_is_printed_verbatim(self, ml_stubs, tmp_path, monkeypatch, capsys):
        infer = _infer()
        monkeypatch.setattr(infer, "generate_text", lambda *args, **kwargs: BRACKETED_ANSWER)

        infer.main(["--config", str(write_config(tmp_path)), "--prompt", "hola"])

        assert BRACKETED_ANSWER in capsys.readouterr().out


class TestEndsWithEos:
    """La detección de EOS, contra listas y contra tensores.

    `FakeTensor` es una lista, así que indexar una fila devuelve un `int` y
    cualquier "¿esto es una secuencia?" acierta. Un tensor de verdad no: una
    fila indexada da un tensor de 0 dimensiones que *tiene* `__len__` y revienta
    al llamarlo, y preguntarlo con `hasattr` hacía bajar un nivel de más y
    devolver `False` siempre. La detección no funcionaba con el modelo real -ni
    en 1-D ni en el 2-D del streaming- y estas pruebas eran las que decían que
    sí.
    """

    def test_a_list_row_ending_in_eos(self, ml_stubs):
        assert _infer().ends_with_eos([1, 2, 3], {3}) is True
        assert _infer().ends_with_eos([1, 2, 3], {9}) is False

    def test_a_batch_of_lists(self, ml_stubs):
        assert _infer().ends_with_eos([[1, 2, 3]], {3}) is True

    def test_a_one_dimensional_tensor(self, ml_stubs):
        row = TorchLikeTensor([1, 2, 3])
        assert _infer().ends_with_eos(row, {3}) is True
        assert _infer().ends_with_eos(row, {2}) is False

    def test_a_batched_tensor_as_the_streaming_criteria_receives_it(self, ml_stubs):
        assert _infer().ends_with_eos(TorchLikeTensor([[1, 2, 3]]), {3}) is True
        assert _infer().ends_with_eos(TorchLikeTensor([[1, 2, 3]]), {1}) is False

    def test_anything_without_a_last_token_is_not_eos(self, ml_stubs):
        infer = _infer()
        assert infer.ends_with_eos([], {3}) is False
        assert infer.ends_with_eos(TorchLikeTensor([]), {3}) is False
        assert infer.ends_with_eos(TorchLikeTensor(3), {3}) is False, "un escalar no es una fila"
        assert infer.ends_with_eos(None, {3}) is False
        assert infer.ends_with_eos("abc", {3}) is False, "bajar por el primer elemento no termina solo"

    def test_without_eos_ids_nothing_ends_at_eos(self, ml_stubs):
        assert _infer().ends_with_eos(TorchLikeTensor([1, 2, 3]), set()) is False
