PY ?= .venv/bin/python
export OMP_NUM_THREADS ?= 1
export VECLIB_MAXIMUM_THREADS ?= 1

.PHONY: setup sweep log test report demo

setup:
	uv venv -p 3.12 .venv
	uv pip install -p .venv -r requirements.txt

# simulated data, no API calls; both are already in data/
sweep:
	$(PY) src/limp.py --robots 0 24 --workers 16

log:
	$(PY) src/limp.py --log --robots 1000 1400 --trips 8 --out data/fleet_0.parquet --workers 16
	$(PY) src/limp.py --log --robots 1400 1800 --trips 8 --out data/fleet_1.parquet --workers 16
	$(PY) src/limp.py --log --robots 1800 2200 --trips 8 --out data/fleet_2.parquet --workers 16

# every arm in TEST_PLAN.md; needs TABPFN_TOKEN, finished arms are skipped
test:
	xargs -L 1 $(PY) src/compare.py --set test --trips 8 --workers 16 < test_arms.txt

# tables and figures from the saved trips; no key, no simulator
report:
	$(PY) src/report.py

demo:
	$(PY) src/demo.py --out demo.mp4
