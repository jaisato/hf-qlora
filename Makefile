.PHONY: build gpu smoke train api shell chat push merge print-config validate-data evaluate batch test lint lint-docker format typecheck check lock audit clean

CONFIG ?= configs/qwen15b_8gb.yaml
PROMPT ?= "Explica en español qué es LoRA y para qué sirve."

# Dónde se ejecutan test/lint/typecheck/lock: por defecto dentro del contenedor
# (servicio `tools`, sin GPU). Para usar un entorno local con
# requirements-dev.txt instalado: `make test RUNNER=`
RUNNER ?= docker compose run --rm --no-deps tools

build:
	docker compose build

gpu:
	docker compose run --rm test-gpu

smoke:
	docker compose run --rm train python -m src.train --config configs/qwen05b_smoke.yaml

train:
	docker compose run --rm train python -m src.train --config $(CONFIG)

api:
	docker compose up api

shell:
	docker compose run --rm shell

chat:
	docker compose run --rm train python -m src.infer --config $(CONFIG) --prompt $(PROMPT)

push:
	docker compose run --rm train python -m src.push_to_hub --config $(CONFIG)

merge:
	docker compose run --rm train python -m src.merge_adapter --config $(CONFIG)

# Valida el YAML y enseña la configuración resuelta. No necesita GPU ni la pila
# de ML, así que corre en el servicio `tools` como el resto de comprobaciones.
print-config:
	$(RUNNER) python -m src.print_config --config $(CONFIG)

# Revisa el dataset (formatos, filas rotas, duplicados, longitudes). Corre en el
# contenedor `train` para tener el tokenizador y medir en tokens; con
# `RUNNER=` y sin transformers instalado el informe sale en caracteres.
validate-data:
	docker compose run --rm --no-deps train python -m src.validate_dataset --config $(CONFIG)

# Loss y perplejidad del adaptador sobre dataset.eval_file. Necesita GPU (o
# mucha paciencia en CPU): va por el servicio `train`, como la inferencia.
evaluate:
	docker compose run --rm train python -m src.evaluate --config $(CONFIG)

# Inferencia por lotes: make batch IN=data/prompts.jsonl OUT=outputs/answers.jsonl
IN ?= data/prompts.jsonl
OUT ?= outputs/answers.jsonl
batch:
	docker compose run --rm train python -m src.batch_infer --config $(CONFIG) --input $(IN) --output $(OUT)

test:
	$(RUNNER) python -m pytest -q --cov=src --cov=api --cov-report=term-missing --cov-fail-under=80

lint:
	$(RUNNER) ruff check .
	$(RUNNER) ruff format --check .

lint-docker:
	hadolint Dockerfile

format:
	$(RUNNER) ruff format .
	$(RUNNER) ruff check --fix .

typecheck:
	$(RUNNER) mypy src api

check: lint typecheck test

lock:
	$(RUNNER) ./scripts/lock.sh

audit:
	$(RUNNER) ./scripts/audit.sh

clean:
	rm -rf outputs wandb .pytest_cache .ruff_cache .mypy_cache .coverage coverage.xml htmlcov
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
