# Evaluation

This is the shortest path to a CPU MuJoCo benchmark. Run every command from
the repository root. It does not require Isaac Lab, Isaac Sim, CUDA, or
TensorRT.

## 1. Install the evaluation environment

Python 3.11 or 3.12 is required (3.13 is not supported):

```bash
cd /path/to/giga-brain-wbc
# Resolve uv/pyenv symlinks so venv finds the interpreter's standard library.
"$(readlink -f "$(command -v python3.11)")" -m venv .venv-eval
source .venv-eval/bin/activate
python -m pip install -U pip
python -m pip install -e ".[evaluation,download]"
```

With `uv`, this is equivalent:

```bash
uv venv --python 3.11 --seed .venv-eval
source .venv-eval/bin/activate
python -m pip install -e ".[evaluation,download]"
```

Activate this environment again whenever you open a new terminal:

```bash
cd /path/to/giga-brain-wbc
source .venv-eval/bin/activate
```

## 2. Prepare benchmark data and the released policy

Terrain benchmark data and the released policy are published as Hugging Face
repositories, `open-gigaai/GigaBrain-WBC-0.5-TerrainData` (dataset) and
`open-gigaai/GigaBrain-WBC-0.5` (model):

```bash
python giga_brain_wbc/scripts/download_release.py \
    --benchmark-data --checkpoint unitree_g1_model
```

That writes `evaluation/data/terrain/{robot,terrain}/` and
`models/release/unitree_g1_model/`. The benchmark tree arrives as a verified
tar archive (`bundles/evaluation_data.tar`) that is extracted over the
repository root. One released G1 policy covers all three benchmarks.

```text
models/release/unitree_g1_model/
  checkpoint.pt
  model_config.yaml
  exported/
    policy_encoder.onnx
    policy_decoder.onnx
```

The `standard` and `fall` benchmarks play AMASS motions, which cannot be
redistributed. Fetch and validate them before running those two:

```bash
python -m giga_brain_wbc.scripts.prepare_standard_benchmark
```

It downloads only `SSM_synced` and `Transitions_mocap` from
`ember-lab-berkeley/AMASS_Retargeted_for_G1` into `evaluation/data/standard/`.
The terrain benchmark does not need it.

## 3. Run one clip first

```bash
python -m evaluation.run standard \
    --checkpoint models/release/unitree_g1_model/exported/policy --limit 1
python -m evaluation.run fall \
    --checkpoint models/release/unitree_g1_model/exported/policy --limit 1
python -m evaluation.run terrain \
    --checkpoint models/release/unitree_g1_model/exported/policy --limit 1
```

Each command prints a summary and a `Results:` directory. `Success: False` is
a metric for that motion, not a program failure. Results are written below
`evaluation/results/<benchmark>/`.

## 4. Run the full benchmark

Remove `--limit 1` after the one-clip checks pass:

```bash
python -m evaluation.run standard \
    --checkpoint models/release/unitree_g1_model/exported/policy
python -m evaluation.run fall \
    --checkpoint models/release/unitree_g1_model/exported/policy
python -m evaluation.run terrain \
    --checkpoint models/release/unitree_g1_model/exported/policy
```

Useful optional commands:

```bash
# One headless video (requires an EGL-capable graphics driver).
MUJOCO_GL=egl python -m evaluation.run standard \
    --checkpoint models/release/unitree_g1_model/exported/policy \
    --limit 1 --record-video

# Evaluate a particular NPZ file or directory.
python -m evaluation.run standard \
    --checkpoint models/release/unitree_g1_model/exported/policy \
    --source /path/to/motions
```

## 5. Evaluate your own export

Once the released policy runs, evaluate a policy exported with
`python -m giga_brain_wbc.export`. Evaluation only needs the encoder and
decoder ONNX files; `checkpoint.pt` and `model_config.yaml` are not required.
Point `--checkpoint` directly at the export:

```bash
python -m evaluation.run standard \
    --checkpoint /path/to/run/exported/model_step_XXXXXX \
    --limit 1
```

The runner resolves `<prefix>_encoder.onnx` and `<prefix>_decoder.onnx` and
also accepts the run directory (it looks in `exported/`), the `exported/`
directory itself, or either ONNX file. If several exports share a directory,
pass the prefix of the one you want. Pass `--obs-config <path>` to use a custom
observation configuration.
