#!/bin/bash

pip install torch --extra-index-url https://download.pytorch.org/whl/cu128
pip install triton>=3.3.1
pip install bitsandbytes
pip install vllm --torch-backend=cu128 --extra-index-url https://wheels.vllm.ai/nightly
pip install compressed-tensors
pip install --no-deps xformers trl peft
pip install transformers>=4.46.0 datasets evaluate scikit-learn