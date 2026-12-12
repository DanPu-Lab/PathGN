# GPN-MSA and NTv3 setup

Skip this page if you have both raw feature matrices. From the repository root on Linux or WSL, create a separate extraction environment. Choose the [PyTorch 2.5.1 build](https://pytorch.org/get-started/previous-versions/) for your CPU or CUDA driver.

```bash
python3.11 -m venv .venv-extract
source .venv-extract/bin/activate
python -m pip install "torch==2.5.1"
python -m pip install "transformers==4.55.4" "zarr==2.18.7" \
  "huggingface_hub==0.36.0" "datasets==4.0.0" "numpy==2.2.5" "pandas==2.2.2" \
  "pyarrow==16.1.0" "scipy==1.14.0" "scikit-learn==1.5.0" "einops==0.8.2" \
  "numcodecs==0.15.1" "tokenizers==0.21.0" "safetensors==0.4.3" \
  "gpn @ git+https://github.com/songlab-cal/gpn.git@2a6079b994d54fe0e6c679d7c0be94f8dd8941e1"
```

## Download the models

Leave the 89-species alignment (~36 GB) compressed.

```bash
hf download songlab/gpn-msa-sapiens config.json model.safetensors \
  --revision 4a7d4f75449cb2abd560b2af024d76f99233c6db --local-dir resources/gpn_model
hf download songlab/multiz100way 89.zarr.zip --repo-type dataset \
  --revision a790ef9ea692cd2bc9703f3b918337a6de08db9b --local-dir resources
```

Accept the terms for [NTv3](https://huggingface.co/InstaDeepAI/NTv3_650M_post) and its [model code](https://huggingface.co/InstaDeepAI/ntv3_base_model). Download both into the same directory.

```bash
hf auth login
hf download InstaDeepAI/NTv3_650M_post config.json model.safetensors tokenizer_config.json \
  vocab.json special_tokens_map.json ntv3_interpret_pipeline.py ntv3_tracks_pipeline.py MODEL-LICENSE.md \
  --revision 7294e119e6a636a6ae4684a5abd1af588772f272 --local-dir resources/ntv3_model
hf download InstaDeepAI/ntv3_base_model configuration_ntv3_posttrained.py configuration_ntv3_pretrained.py \
  modeling_ntv3_posttrained.py modeling_ntv3_pretrained.py tokenization_ntv3.py \
  --revision 27682ed2f537a4c4fcc356b6b8201e7dfceca602 --local-dir resources/ntv3_model
```

Point NTv3 to the local Python files for offline loading.

```bash
python - <<'PY'
import json
from pathlib import Path

for name in ("config.json", "tokenizer_config.json"):
    path = Path("resources/ntv3_model") / name
    cfg = json.loads(path.read_text(encoding="utf-8"))
    refs = json.dumps(cfg["auto_map"])
    cfg["auto_map"] = json.loads(refs.replace("InstaDeepAI/ntv3_base_model--", ""))
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
PY
```

## Return to PathGN

```bash
deactivate
source .venv/bin/activate
export GPN_PYTHON="$PWD/.venv-extract/bin/python"
export NTV3_PYTHON="$GPN_PYTHON"
```

Repeat the two exports in each new shell. You can now [predict new variants](../README.md#predict-new-variants) or [train a model](../README.md#train-and-evaluate).
