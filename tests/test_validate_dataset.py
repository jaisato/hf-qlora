"""El validador de datasets: `python -m src.validate_dataset`."""

from __future__ import annotations

import json
import sys

import pytest
import yaml

from src.validate_dataset import (
    KIND_EMPTY,
    KIND_JSON,
    KIND_NO_ASSISTANT,
    KIND_NO_USER,
    KIND_NOT_AN_OBJECT,
    KIND_OTHER,
    KIND_ROLES,
    KIND_UNKNOWN_FORMAT,
    _percentile,
    align_schema,
    detect_format,
    main,
    read_jsonl,
    validate_file,
)

GOOD_ROWS = [
    {"instruction": "¿Qué es LoRA?", "input": "", "output": "Una técnica de adaptación."},
    {"prompt": "¿Y QLoRA?", "completion": "LoRA sobre un modelo cuantizado."},
    {"messages": [{"role": "user", "content": "Hola"}, {"role": "assistant", "content": "Hola"}]},
]


def write_jsonl(tmp_path, rows, name="train.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def write_config(tmp_path, overrides=None, name="config.yaml"):
    data = {
        "model": {"base_model_id": "org/modelo"},
        "dataset": {"train_file": str(tmp_path / "train.jsonl")},
        "training": {"output_dir": str(tmp_path / "out"), "max_length": 512},
    }
    for section, values in (overrides or {}).items():
        data.setdefault(section, {}).update(values)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


class TestReadJsonl:
    def test_reads_objects_and_skips_blank_lines(self, tmp_path):
        path = tmp_path / "d.jsonl"
        path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")

        rows, problems = read_jsonl(path)

        assert [row.value for row in rows] == [{"a": 1}, {"a": 2}]
        assert problems == []

    def test_every_row_carries_the_line_it_came_from(self, tmp_path):
        """Una línea en blanco no es una fila, así que la posición deja de ser la línea."""
        path = tmp_path / "d.jsonl"
        path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")

        rows, _ = read_jsonl(path)

        assert [row.line for row in rows] == [1, 3]

    def test_reports_the_line_of_broken_json(self, tmp_path):
        path = tmp_path / "d.jsonl"
        path.write_text('{"a": 1}\n{no\n', encoding="utf-8")

        rows, problems = read_jsonl(path)

        assert [row.value for row in rows] == [{"a": 1}, None]
        assert [(p.line, p.kind) for p in problems] == [(2, KIND_JSON)]

    def test_a_line_that_is_not_an_object(self, tmp_path):
        path = tmp_path / "d.jsonl"
        path.write_text("[1, 2]\n", encoding="utf-8")

        _, problems = read_jsonl(path)

        assert problems[0].kind == KIND_NOT_AN_OBJECT
        assert "list" in problems[0].message


class TestAlignSchema:
    def test_every_row_gets_every_column_with_none(self):
        """Es lo que hace `datasets`, y la razón del fallo de esquemas mezclados."""
        aligned = align_schema([{"instruction": "a", "output": "b"}, {"prompt": "c", "completion": "d"}])

        assert aligned[0] == {"instruction": "a", "output": "b", "prompt": None, "completion": None}
        assert aligned[1] == {"instruction": None, "output": None, "prompt": "c", "completion": "d"}

    def test_broken_rows_keep_their_place(self):
        assert align_schema([None, {"a": 1}]) == [None, {"a": 1}]


class TestDetectFormat:
    @pytest.mark.parametrize(
        ("row", "expected"),
        [
            ({"messages": [], "prompt": None}, "messages"),
            ({"prompt": "a", "completion": "b"}, "prompt/completion"),
            ({"instruction": "a", "output": "b"}, "instruction/output"),
            ({"question": "a"}, "instruction/output"),
            ({"otra": 1}, "desconocido"),
            ({"prompt": "a", "completion": None}, "desconocido"),
        ],
    )
    def test_detects_by_the_columns_that_have_a_value(self, row, expected):
        assert detect_format(row) == expected


class TestPercentile:
    def test_empty(self):
        assert _percentile([], 50) == 0

    def test_single_value(self):
        assert _percentile([7], 99) == 7

    def test_interpolates(self):
        assert _percentile([1, 2, 3, 4], 50) == 2  # 2.5 redondeado a par por round()
        assert _percentile([1, 2, 3, 4], 100) == 4
        assert _percentile([10, 20], 0) == 10


class TestValidateFile:
    def test_clean_file_has_no_problems(self, tmp_path):
        report = validate_file(write_jsonl(tmp_path, GOOD_ROWS))

        assert report.ok
        assert report.rows == 3
        assert dict(report.formats) == {"instruction/output": 1, "prompt/completion": 1, "messages": 1}
        assert report.lengths["counted"] == 3
        assert report.lengths["unit"] == "caracteres"

    def test_mixed_schema_rows_are_still_valid(self, tmp_path):
        """El fallo que motivó este comando: alineado el esquema, ninguna fila queda vacía."""
        report = validate_file(write_jsonl(tmp_path, GOOD_ROWS[:2]))

        assert report.ok

    def test_row_without_user_turn(self, tmp_path):
        rows = [{"messages": [{"role": "assistant", "content": "Respondo sin pregunta"}]}]

        report = validate_file(write_jsonl(tmp_path, rows))

        assert [p.kind for p in report.problems] == [KIND_NO_USER]
        assert report.problems[0].line == 1

    def test_row_without_assistant_turn(self, tmp_path):
        rows = [{"messages": [{"role": "user", "content": "Hola"}]}]

        report = validate_file(write_jsonl(tmp_path, rows))

        assert [p.kind for p in report.problems] == [KIND_NO_ASSISTANT]

    def test_invalid_role_sequence(self, tmp_path):
        rows = [
            {
                "messages": [
                    {"role": "user", "content": "Uno"},
                    {"role": "user", "content": "Dos"},
                    {"role": "assistant", "content": "Respuesta"},
                ]
            }
        ]

        report = validate_file(write_jsonl(tmp_path, rows))

        assert [p.kind for p in report.problems] == [KIND_ROLES]

    def test_a_completion_that_is_not_the_assistants(self, tmp_path):
        """La forma del prompt se comprobaba y la de la respuesta no.

        Una fila cuya respuesta objetivo trae un turno `user` entrena al modelo
        a escribir el turno del usuario dentro de su propia respuesta, y pasaba
        la validación entera.
        """
        rows = [
            {
                "prompt": [{"role": "user", "content": "Hola"}],
                "completion": [
                    {"role": "assistant", "content": "Buenas"},
                    {"role": "user", "content": "¿Y ahora?"},
                ],
            }
        ]

        report = validate_file(write_jsonl(tmp_path, rows))

        assert [p.kind for p in report.problems] == [KIND_ROLES]
        assert "assistant" in report.problems[0].message

    def test_a_completion_with_a_system_message(self, tmp_path):
        rows = [
            {
                "prompt": [{"role": "user", "content": "Hola"}],
                "completion": [{"role": "system", "content": "Sé breve"}],
            }
        ]

        report = validate_file(write_jsonl(tmp_path, rows))

        assert [p.kind for p in report.problems] == [KIND_ROLES]

    def test_a_completion_of_two_assistant_turns(self, tmp_path):
        """Cada mensaje tiene el papel permitido, y la respuesta sigue mal.

        Pegados al prompt, dos assistant seguidos rompen la alternancia que
        exigen las plantillas estrictas -Mistral entre ellas-: el entrenamiento
        falla al aplicarla, o con una plantilla permisiva entrena contra un
        objetivo mal formado. Una respuesta es un turno.
        """
        rows = [
            {
                "prompt": [{"role": "user", "content": "Hola"}],
                "completion": [
                    {"role": "assistant", "content": "Buenas"},
                    {"role": "assistant", "content": "¿En qué ayudo?"},
                ],
            }
        ]

        report = validate_file(write_jsonl(tmp_path, rows))

        assert [p.kind for p in report.problems] == [KIND_ROLES]
        assert "un solo turno" in report.problems[0].message

    def test_a_well_formed_completion_passes(self, tmp_path):
        rows = [
            {
                "prompt": [{"role": "user", "content": "Hola"}],
                "completion": [{"role": "assistant", "content": "Buenas"}],
            }
        ]

        assert validate_file(write_jsonl(tmp_path, rows)).problems == []

    def test_empty_content_inside_a_conversation(self, tmp_path):
        rows = [{"messages": [{"role": "user", "content": "   "}, {"role": "assistant", "content": "Ya"}]}]

        report = validate_file(write_jsonl(tmp_path, rows))

        assert [p.kind for p in report.problems] == [KIND_EMPTY]

    def test_row_with_no_known_columns(self, tmp_path):
        report = validate_file(write_jsonl(tmp_path, [{"texto": "suelto"}]))

        assert [p.kind for p in report.problems] == [KIND_UNKNOWN_FORMAT]
        assert report.formats["desconocido"] == 1

    def test_duplicates_are_grouped_by_line(self, tmp_path):
        rows = [GOOD_ROWS[0], GOOD_ROWS[1], GOOD_ROWS[0], GOOD_ROWS[0]]

        report = validate_file(write_jsonl(tmp_path, rows))

        assert report.duplicate_rows == 2
        assert report.duplicates == [{"lines": [1, 3, 4], "count": 3}]

    def test_same_text_in_other_turns_is_not_a_duplicate(self, tmp_path):
        # Los contenidos unidos con saltos de línea coinciden ("a\nb\nc" -> "d"), pero son
        # conversaciones distintas: tres turnos y un solo turno user de tres líneas. La
        # plantilla de chat las renderiza distinto, como en la fuga train/eval.
        three_turns = {
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
                {"role": "user", "content": "c"},
                {"role": "assistant", "content": "d"},
            ]
        }
        one_turn = {"messages": [{"role": "user", "content": "a\nb\nc"}, {"role": "assistant", "content": "d"}]}

        report = validate_file(write_jsonl(tmp_path, [three_turns, one_turn, three_turns]))

        assert report.duplicates == [{"lines": [1, 3], "count": 2}]
        assert report.duplicate_rows == 1

    def test_the_same_conversation_in_two_formats_is_a_duplicate(self, tmp_path):
        # instruction/output y prompt/completion se convierten a la misma conversación.
        rows = [
            {"instruction": "¿Qué es LoRA?", "output": "Una técnica."},
            {"prompt": "¿Qué es LoRA?", "completion": "Una técnica."},
        ]

        report = validate_file(write_jsonl(tmp_path, rows))

        assert report.duplicates == [{"lines": [1, 2], "count": 2}]

    def test_the_system_prompt_does_not_hide_a_missing_user_turn(self, tmp_path):
        rows = [{"messages": [{"role": "assistant", "content": "Solo respuesta"}]}]

        report = validate_file(write_jsonl(tmp_path, rows), system_prompt="Eres útil")

        assert [p.kind for p in report.problems] == [KIND_NO_USER]

    def test_max_errors_caps_the_detail_but_not_the_count(self, tmp_path):
        rows = [{"nada": index} for index in range(10)]

        report = validate_file(write_jsonl(tmp_path, rows), max_errors=3)

        assert report.problem_count == 10
        assert len(report.problems) == 3

    def test_broken_json_lines_count_as_problems_and_keep_the_numbering(self, tmp_path):
        path = tmp_path / "train.jsonl"
        path.write_text(
            json.dumps(GOOD_ROWS[0]) + "\n{roto\n" + json.dumps({"texto": "suelto"}) + "\n",
            encoding="utf-8",
        )

        report = validate_file(path)

        assert report.problem_count == 2
        assert [(p.line, p.kind) for p in report.problems] == [(2, KIND_JSON), (3, KIND_UNKNOWN_FORMAT)]
        assert report.rows == 3

    def test_a_blank_line_does_not_shift_the_lines_that_follow(self, tmp_path):
        """El informe manda al usuario a una línea; si es la equivocada, no sirve."""
        path = tmp_path / "train.jsonl"
        path.write_text(
            json.dumps(GOOD_ROWS[0]) + "\n\n" + json.dumps({"texto": "suelto"}) + "\n",
            encoding="utf-8",
        )

        report = validate_file(path)

        assert [(p.line, p.kind) for p in report.problems] == [(3, KIND_UNKNOWN_FORMAT)]

    def test_duplicates_after_a_blank_line_name_their_real_lines(self, tmp_path):
        path = tmp_path / "train.jsonl"
        path.write_text(
            json.dumps(GOOD_ROWS[0]) + "\n\n" + json.dumps(GOOD_ROWS[0]) + "\n",
            encoding="utf-8",
        )

        report = validate_file(path)

        assert report.duplicates == [{"lines": [1, 3], "count": 2}]

    def test_an_unexpected_shape_is_reported_instead_of_crashing(self, tmp_path):
        report = validate_file(write_jsonl(tmp_path, [{"messages": 5}]))

        assert [p.kind for p in report.problems] == [KIND_OTHER]

    def test_an_empty_file_is_not_a_dataset(self, tmp_path):
        """Sin filas no hay nada que entrenar, y no había ningún problema que contar.

        `ok` era "cero problemas", así que un fichero vacío -o con sólo líneas
        en blanco- salía válido y la orden terminaba con 0 diciendo que el
        dataset se puede entrenar. `load_dataset` le daba luego cero ejemplos a
        `SFTTrainer`, que es donde se enteraba quien lo lanzó; esta comprobación
        existe justamente para enterarse antes.
        """
        path = tmp_path / "train.jsonl"
        path.write_text("", encoding="utf-8")

        report = validate_file(path)

        assert not report.ok
        assert report.rows == 0
        assert report.lengths == {"unit": "caracteres", "counted": 0}

    def test_a_file_of_blank_lines_is_not_a_dataset_either(self, tmp_path):
        path = tmp_path / "train.jsonl"
        path.write_text("\n   \n\n", encoding="utf-8")

        report = validate_file(path)

        assert not report.ok
        assert report.rows == 0

    def test_length_limit_is_not_compared_against_characters(self, tmp_path):
        """`training.max_length` está en tokens: sin tokenizador no se compara."""
        report = validate_file(write_jsonl(tmp_path, GOOD_ROWS), max_length=1)

        assert "over_limit" not in report.lengths

    def test_lengths_in_tokens_when_a_tokenizer_is_available(self, tmp_path, ml_stubs):
        from src.validate_dataset import _Counter, load_tokenizer_or_none

        tokenizer, reason = load_tokenizer_or_none("org/modelo")
        assert reason is None

        report = validate_file(write_jsonl(tmp_path, GOOD_ROWS), counter=_Counter(tokenizer), max_length=10)

        assert report.lengths["unit"] == "tokens"
        # El doble cuenta un token por carácter: dos de las tres filas se pasan de 10.
        assert report.lengths["over_limit"] == 2
        assert report.lengths["limit"] == 10

    def test_tokenizer_that_cannot_be_imported_is_reported_not_raised(self, monkeypatch):
        """Sin `transformers` (ni torch) el informe sigue saliendo, en caracteres."""
        from src.validate_dataset import load_tokenizer_or_none

        monkeypatch.delitem(sys.modules, "src.model_loader", raising=False)
        monkeypatch.setitem(sys.modules, "torch", None)

        tokenizer, reason = load_tokenizer_or_none("org/modelo")

        assert tokenizer is None
        assert "Error" in str(reason)

    def test_no_base_model_no_tokenizer(self):
        from src.validate_dataset import load_tokenizer_or_none

        assert load_tokenizer_or_none(None) == (None, "no hay model.base_model_id en la configuración")


class TestCommand:
    def test_config_drives_the_files_and_exits_zero(self, tmp_path, capsys):
        write_jsonl(tmp_path, GOOD_ROWS)
        write_jsonl(tmp_path, GOOD_ROWS, name="eval.jsonl")
        config = write_config(tmp_path, {"dataset": {"eval_file": str(tmp_path / "eval.jsonl")}})

        assert main(["--config", str(config), "--tokenizer", "none"]) == 0

        out = capsys.readouterr().out
        assert "train.jsonl" in out and "eval.jsonl" in out
        assert "OK: el dataset se puede entrenar." in out

    def test_a_broken_row_exits_one_and_says_where(self, tmp_path, capsys):
        write_jsonl(tmp_path, [*GOOD_ROWS, {"texto": "suelto"}])
        config = write_config(tmp_path)

        assert main(["--config", str(config), "--tokenizer", "none"]) == 1

        out = capsys.readouterr().out
        assert "línea 4" in out
        assert KIND_UNKNOWN_FORMAT in out

    def test_train_file_overrides_the_config(self, tmp_path, capsys):
        write_jsonl(tmp_path, GOOD_ROWS)
        other = write_jsonl(tmp_path, [{"texto": "suelto"}], name="otro.jsonl")
        config = write_config(tmp_path)

        assert main(["--config", str(config), "--train-file", str(other), "--tokenizer", "none"]) == 1

        assert "otro.jsonl" in capsys.readouterr().out

    def test_works_without_a_config_at_all(self, tmp_path, capsys):
        path = write_jsonl(tmp_path, GOOD_ROWS)

        assert main(["--config", str(tmp_path / "nope.yaml"), "--train-file", str(path)]) == 0

        assert "caracteres" in capsys.readouterr().out

    def test_json_output(self, tmp_path, capsys):
        write_jsonl(tmp_path, [*GOOD_ROWS, {"texto": "suelto"}])
        config = write_config(tmp_path)

        assert main(["--config", str(config), "--tokenizer", "none", "--json"]) == 1

        report = json.loads(capsys.readouterr().out)
        assert report["ok"] is False
        assert report["unit"] == "caracteres"
        assert report["files"][0]["problems"][0]["kind"] == KIND_UNKNOWN_FORMAT
        assert report["files"][0]["formats"]["instruction/output"] == 1

    def test_max_errors_is_reported_in_the_text_output(self, tmp_path, capsys):
        write_jsonl(tmp_path, [{"nada": index} for index in range(5)])
        config = write_config(tmp_path)

        assert main(["--config", str(config), "--tokenizer", "none", "--max-errors", "2"]) == 1

        assert "y 3 más" in capsys.readouterr().out

    def test_missing_data_file_exits_two(self, tmp_path, capsys):
        config = write_config(tmp_path)

        assert main(["--config", str(config), "--tokenizer", "none"]) == 2

        assert "No existe el fichero de datos" in capsys.readouterr().err

    def test_missing_config_without_train_file_exits_two(self, tmp_path, capsys):
        assert main(["--config", str(tmp_path / "nope.yaml")]) == 2
        assert "No existe el archivo de configuración" in capsys.readouterr().err

    def test_invalid_config_exits_two(self, tmp_path, capsys):
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.safe_dump({"training": {"max_lenght": 1}}), encoding="utf-8")

        assert main(["--config", str(path)]) == 2

        assert "training.max_lenght" in capsys.readouterr().err

    def test_config_without_dataset_exits_two(self, tmp_path, capsys):
        path = tmp_path / "sin-datos.yaml"
        path.write_text(yaml.safe_dump({"model": {"base_model_id": "org/m"}}), encoding="utf-8")

        assert main(["--config", str(path)]) == 2

        assert "No hay nada que validar" in capsys.readouterr().err

    def test_duplicates_and_lengths_appear_in_the_text_report(self, tmp_path, capsys):
        write_jsonl(tmp_path, [GOOD_ROWS[0], GOOD_ROWS[0]])
        config = write_config(tmp_path)

        assert main(["--config", str(config), "--tokenizer", "none"]) == 0

        out = capsys.readouterr().out
        assert "duplicados: 1 filas repetidas" in out
        assert "longitud (caracteres)" in out

    def test_token_lengths_against_max_length(self, tmp_path, capsys, ml_stubs):
        write_jsonl(tmp_path, GOOD_ROWS)
        config = write_config(tmp_path, {"training": {"max_length": 8}})

        assert main(["--config", str(config)]) == 0

        out = capsys.readouterr().out
        assert "longitud (tokens)" in out
        assert "por encima de training.max_length=8" in out

    def test_says_when_nothing_exceeds_the_limit(self, tmp_path, capsys, ml_stubs):
        write_jsonl(tmp_path, GOOD_ROWS)
        config = write_config(tmp_path, {"training": {"max_length": 4096}})

        assert main(["--config", str(config)]) == 0

        assert "ninguna fila supera training.max_length=4096" in capsys.readouterr().out


class TestTrainEvalOverlap:
    """Filas de evaluación que son, tal cual, filas de entrenamiento."""

    def test_the_eval_rows_already_in_train_are_named_by_line(self, tmp_path, capsys):
        write_jsonl(tmp_path, GOOD_ROWS)
        fresh = {"prompt": "¿Qué es un adaptador?", "completion": "Pesos pequeños sobre el modelo base."}
        # La segunda fila de eval es la primera de train con otro formato de columnas: la
        # comparación es sobre la conversación ya convertida, no sobre el JSON.
        same_as_train = {"prompt": "¿Qué es LoRA?", "completion": "Una técnica de adaptación."}
        write_jsonl(tmp_path, [fresh, same_as_train, GOOD_ROWS[2]], name="eval.jsonl")
        config = write_config(tmp_path, {"dataset": {"eval_file": str(tmp_path / "eval.jsonl")}})

        # Es un aviso, como los duplicados: el dataset se puede entrenar igual.
        assert main(["--config", str(config), "--tokenizer", "none", "--json"]) == 0

        files = json.loads(capsys.readouterr().out)["files"]
        assert files[0]["overlap_with_train"] is None
        assert files[1]["overlap_with_train"] == {
            "train_file": str(tmp_path / "train.jsonl"),
            "rows": 2,
            "lines": [2, 3],
        }

    def test_the_text_report_warns_about_the_leak(self, tmp_path, capsys):
        write_jsonl(tmp_path, GOOD_ROWS)
        write_jsonl(tmp_path, [GOOD_ROWS[1]], name="eval.jsonl")

        args = ["--config", str(tmp_path / "nope.yaml"), "--train-file", str(tmp_path / "train.jsonl")]
        assert main([*args, "--eval-file", str(tmp_path / "eval.jsonl")]) == 0

        assert "fuga train/eval: 1 filas también están en" in capsys.readouterr().out

    def test_disjoint_files_report_no_overlap(self, tmp_path, capsys):
        write_jsonl(tmp_path, GOOD_ROWS[:1])
        write_jsonl(tmp_path, GOOD_ROWS[1:], name="eval.jsonl")
        config = write_config(tmp_path, {"dataset": {"eval_file": str(tmp_path / "eval.jsonl")}})

        assert main(["--config", str(config), "--tokenizer", "none", "--json"]) == 0

        files = json.loads(capsys.readouterr().out)["files"]
        assert files[1]["overlap_with_train"]["rows"] == 0

    @pytest.mark.parametrize("system_prompt", [None, "Eres un asistente."])
    def test_same_text_in_other_turns_is_not_a_leak(self, tmp_path, capsys, system_prompt):
        # Los contenidos unidos con saltos de línea coinciden ("a\nb\nc" -> "d"), pero son
        # conversaciones distintas: tres turnos en train y un solo turno user de tres líneas
        # en eval. La plantilla de chat las renderiza distinto, así que no hay fuga.
        three_turns = {
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
                {"role": "user", "content": "c"},
                {"role": "assistant", "content": "d"},
            ]
        }
        one_turn = {"messages": [{"role": "user", "content": "a\nb\nc"}, {"role": "assistant", "content": "d"}]}
        write_jsonl(tmp_path, [three_turns])
        # La segunda fila de eval sí es la de train, tal cual: esa fuga se sigue avisando.
        write_jsonl(tmp_path, [one_turn, three_turns], name="eval.jsonl")
        dataset = {"eval_file": str(tmp_path / "eval.jsonl"), "system_prompt": system_prompt}
        config = write_config(tmp_path, {"dataset": dataset})

        assert main(["--config", str(config), "--tokenizer", "none", "--json"]) == 0

        files = json.loads(capsys.readouterr().out)["files"]
        assert files[1]["overlap_with_train"]["lines"] == [2]
