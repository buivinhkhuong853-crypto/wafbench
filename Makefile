PYTHON ?= python
VENV ?= .venv
DATA_DIR ?= data/corpus
MODELS_DIR ?= artifacts/models
REPORTS_DIR ?= reports

.PHONY: install lint format typecheck test generate train benchmark report serve clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	ruff check wafbench tests

format:
	ruff format --check wafbench tests

typecheck:
	mypy wafbench

test:
	pytest -v

generate:
	wafbench generate --output-dir $(DATA_DIR) --train-size 3000 --val-size 1000 --test-size 2000 --seed 42

train:
	wafbench train --config configs/baseline.yaml --data-dir $(DATA_DIR) --output-dir $(MODELS_DIR)
	wafbench train --config configs/char_cnn.yaml --data-dir $(DATA_DIR) --output-dir $(MODELS_DIR)
	wafbench train --config configs/tiny_transformer.yaml --data-dir $(DATA_DIR) --output-dir $(MODELS_DIR)

benchmark:
	wafbench benchmark --data-dir $(DATA_DIR) --models-dir $(MODELS_DIR) --output-dir $(REPORTS_DIR) --latency-runs 200

report:
	wafbench report --results-path $(REPORTS_DIR)/benchmark_results.json --output-dir $(REPORTS_DIR)

serve:
	wafbench serve --model-dir $(MODELS_DIR)/tfidf_lr --host 0.0.0.0 --port 8000

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache
