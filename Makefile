SHELL := /usr/bin/env bash
PY := .runtime/venv/bin/python
PYTEST := .runtime/venv/bin/pytest
RUFF := .runtime/venv/bin/ruff

.PHONY: setup lint test build reports gate gate-offline gate-repro gate-resume gate-budget gate-audit

setup:
	bash scripts/setup_env.sh

lint:
	$(RUFF) check .

test:
	$(PYTEST) -q

build:
	UV_CACHE_DIR="$(CURDIR)/.runtime/uv-cache" uv build --out-dir .runtime/dist

reports:
	$(PY) experiments/run_acceptance.py

gate: reports
	$(PY) experiments/check_gate.py

gate-offline:
	$(PY) experiments/gate_contract.py offline

gate-repro:
	$(PY) experiments/gate_contract.py repro

gate-resume:
	$(PY) experiments/gate_contract.py resume

gate-budget:
	$(PY) experiments/gate_contract.py budget

gate-audit:
	$(PY) experiments/gate_contract.py audit
