.PHONY: install test lint serve web smoke ppo
install:
	pip install -e ".[server,dev]"
test:
	pytest
lint:
	ruff check crucible tests
serve:
	crucible serve --port 8080
web:
	cd web && npm install && npm run dev
smoke:
	python scripts/smoke_grpo.py
ppo:
	crucible train-ppo --env cartpole --steps 200000 && crucible train-ppo --env trading --steps 500000
