"""Task 0: check that the PyTorch installation can see a CUDA GPU.

Run this on the supercomputing login node or inside a JSUB job before
starting any real training, so that a broken environment is detected
before a long job is queued.
"""

import torch


def main():
    gpu_avail = torch.cuda.is_available()

    print("torch version:", torch.__version__)
    print("torchvision version:", end=" ")
    try:
        import torchvision
        print(torchvision.__version__)
    except ImportError:
        print("not installed")

    print(f"Is the GPU available? {gpu_avail}")

    if gpu_avail:
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(device)
        print(f"Device {device_name} ({device})")
        print("CUDA version:", torch.version.cuda)
        print("GPU count:", torch.cuda.device_count())
    else:
        print("No CUDA device found, training will fall back to CPU.")


if __name__ == "__main__":
    main()
