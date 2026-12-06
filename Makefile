IMAGE ?= yubi-pm
DOCKER_RUN = docker run --rm -e ANTHROPIC_API_KEY -e PM_MODE -v "$(CURDIR)/results:/app/results"

.PHONY: run test stress rogue bench local local-test

run:            ## build + run the full simulation (the one command)
	docker build -q -t $(IMAGE) . && $(DOCKER_RUN) $(IMAGE)

test:
	docker build -q -t $(IMAGE) . && docker run --rm $(IMAGE) python -m pytest -q

stress:
	docker build -q -t $(IMAGE) . && $(DOCKER_RUN) $(IMAGE) python -m pmsim --stress --seed 3

rogue:          ## adversarial PM firing raw bad orders at the gate
	docker build -q -t $(IMAGE) . && $(DOCKER_RUN) $(IMAGE) python -m pmsim --pm rogue --no-baseline

bench:
	docker build -q -t $(IMAGE) . && docker run --rm $(IMAGE) python scripts/benchmark.py

# without docker (python 3.12+, pip install -r requirements.txt)
local:
	PYTHONPATH=src python -m pmsim

local-test:
	python -m pytest -q
