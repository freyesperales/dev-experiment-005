# forkpoint — dev tasks. Standard library only; no install required to run.

PYTHON ?= python

.PHONY: help run test demo lint examples clean

help:
	@echo "targets:"
	@echo "  make run      - analyze the bundled example corpus (text report)"
	@echo "  make demo     - same as run, then show the JSON output"
	@echo "  make test     - run the pytest suite"
	@echo "  make examples - regenerate the example traces"

run:
	$(PYTHON) -m forkpoint analyze examples/

demo: run
	@echo ""
	@echo "=== JSON ==="
	$(PYTHON) -m forkpoint analyze examples/ --json

test:
	$(PYTHON) -m pytest

examples:
	$(PYTHON) examples/generate_examples.py

clean:
	$(PYTHON) -c "import shutil,glob,os; [shutil.rmtree(p, ignore_errors=True) for p in glob.glob('**/__pycache__', recursive=True)]"
	$(PYTHON) -c "import shutil; shutil.rmtree('.pytest_cache', ignore_errors=True)"
