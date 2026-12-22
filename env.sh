# source env.sh   (from any cwd)
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DP_ROOT="$HERE"
# cdelan (PICR subset) and rma_baseline (adapter) are vendored under third_party/
export PYTHONPATH="$HERE:$HERE/third_party${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
