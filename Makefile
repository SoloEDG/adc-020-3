PYTHON ?= python3
.PHONY: check demo bench bench-mixture test-mixture

check:
	$(PYTHON) -m compileall -q survival tests benchmarks
	$(PYTHON) -m unittest discover -s tests -v

test-mixture:
	$(PYTHON) -m unittest tests.test_mixture tests.test_distributed_mixture -v

demo:
	$(PYTHON) -m survival data/demo.jsonl --workers 2 --checkpoint /tmp/adc020-demo.json

bench:
	$(PYTHON) benchmarks/baseline.py

# Feature-dependent mixture-cure competing-risks acceptance scenario:
# seed 22, 800 subjects, 8 features, 16 periods, five rounds; compares the
# real column-owner distributed implementation against the high-precision
# centralized reference at 1e-8 and runs the two-population checks.
bench-mixture:
	$(PYTHON) benchmarks/mixture_scenario.py --owners 2

bench-mixture-strict:
	$(PYTHON) benchmarks/mixture_scenario.py --owners 2 --assert-perf
