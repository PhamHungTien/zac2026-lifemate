#!/usr/bin/env bash
# Export a fine-tuned Gipformer checkpoint (exp dir with epoch-99.pt written by gip_ft.py) to ONNX for sherpa-onnx.
# Usage: scripts/export_gipformer.sh <exp_dir> <dst_dir> <icefall_dir> <gipformer_hf_dir>
set -euo pipefail
EXP=$(readlink -f "$1"); DST=$(readlink -m "$2"); ICE=$(readlink -f "$3"); HF=$(readlink -f "$4")
cd "$ICE/egs/librispeech/ASR"; export PYTHONPATH=$ICE:${PYTHONPATH:-}
python - "$EXP" "$HF" <<'PY'
import sys, runpy, importlib.abc, importlib.util, types
exp, hf = sys.argv[1], sys.argv[2]
class M(types.ModuleType):                      # lhotse is only needed for training-time data loading: stub it out
    class D:
        def __init__(s, *a, **k): pass
        def __call__(s, *a, **k): return s
        def __getattr__(s, n): return type(s)()
    def __getattr__(s, n): return s.D
class F(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(s, n, p=None, t=None): return importlib.util.spec_from_loader(n, s, is_package=True) if n == "lhotse" or n.startswith("lhotse.") else None
    def create_module(s, spec): m = M(spec.name); m.__path__ = []; m.__file__ = "<stub>"; m.__version__ = "0.0.0"; return m
    def exec_module(s, m): pass
sys.meta_path.insert(0, F()); sys.path.insert(0, "zipformer")
sys.argv = ["export-onnx.py", "--exp-dir", exp, "--epoch", "99", "--avg", "1", "--use-averaged-model", "0", "--tokens", f"{hf}/tokens.txt",
            "--enable-int8-quantization", "0", "--dynamic-axes", "1"]
runpy.run_path("zipformer/export-onnx.py", run_name="__main__")
PY
mkdir -p "$DST"
for p in encoder decoder joiner; do cp "$EXP/$p-epoch-99-avg-1.onnx" "$DST/$p.onnx"; done
cp "$HF/tokens.txt" "$HF/bpe.model" "$HF/config.json" "$DST/"
echo "exported to $DST"
