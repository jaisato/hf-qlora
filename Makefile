.PHONY: build gpu smoke train api shell chat push merge test clean

CONFIG ?= configs/qwen15b_8gb.yaml
PROMPT ?= "Explica en español qué es LoRA y para qué sirve."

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

test:
	python -m pytest -q

clean:
	rm -rf outputs wandb .pytest_cache __pycache__
