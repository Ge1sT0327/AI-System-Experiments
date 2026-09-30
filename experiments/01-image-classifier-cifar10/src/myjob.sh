#!/bin/bash
# Task 0: JSUB script that submits check_pytorch.py to the "aiai" queue.
#   submit with:  jsub < myjob.sh
#JSUB -q aiai
#JSUB -gpgpu 1
#JSUB -m gpu14
#JSUB -e error.%J
#JSUB -o output.%J
#JSUB -n 1

# Load the anaconda3 module installed on the cluster and activate the
# environment that already contains PyTorch.
source /apps/software/anaconda3/etc/profile.d/conda.sh
conda activate pytorch

python check_pytorch.py
echo "nvidia-smi results:"
nvidia-smi -L
