# -*- coding: utf-8 -*-
"""
Checks for an NVIDIA GPU and makes sure PyTorch can use it. Called by RUN_EXP4_GPU.bat.
Writes gpu_info.json next to this file, which exp4_gpu_baselines.py reads.
"""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "gpu_info.json")
SMI_PATHS = ["nvidia-smi", r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
             r"C:\Windows\System32\nvidia-smi.exe"]


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def nvidia():
    for exe in SMI_PATHS:
        try:
            r = run([exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
            if r.returncode != 0 or not r.stdout.strip():
                continue
            name, mem, drv = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            full = run([exe]).stdout
            m = re.search(r"CUDA Version:\s*([\d.]+)", full)
            return dict(name=name, vram_gb=round(float(mem) / 1024.0, 1), driver=drv, cuda=float(m.group(1)) if m else 0.0)
        except (FileNotFoundError, ValueError):
            continue
    return None


def all_gpu_names():
    try:
        r = run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"])
        return [x.strip() for x in r.stdout.splitlines() if x.strip()]
    except Exception:
        return []


def torch_cuda_ok():
    r = run([sys.executable, "-c", "import torch;print(torch.cuda.is_available())"])
    return r.stdout.strip().endswith("True")


def main():
    print("Python used:", sys.executable)
    names = all_gpu_names()
    print("Graphics adapters found by Windows:", names if names else "unknown")
    info = nvidia()
    if info is None:
        print("\nNo NVIDIA GPU found (nvidia-smi missing).")
        print("AMD and Intel GPUs cannot run these PyTorch models on Windows, so the run will use the CPU")
        print("with the smallest models. That works but is slow. If you DO have an NVIDIA GPU, install or update")
        print("the NVIDIA driver from nvidia.com and run this file again.")
        json.dump(dict(device="cpu", vram_gb=0, name="cpu"), open(OUT, "w"))
        return 0
    print("\nNVIDIA GPU: %(name)s | %(vram_gb)s GB VRAM | driver %(driver)s | max CUDA %(cuda)s" % info)
    if torch_cuda_ok():
        print("PyTorch already sees the GPU. Nothing to install.")
    else:
        print("PyTorch here is the CPU-only build. Installing a CUDA build (about 2.5 GB per try). Please wait...")
        ok = False
        for tag, ver in [("cu128", 12.8), ("cu126", 12.6), ("cu124", 12.4), ("cu121", 12.1), ("cu118", 11.8)]:
            if info["cuda"] and ver > info["cuda"]:
                continue
            print("\nTrying CUDA build:", tag)
            r = subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "--force-reinstall", "--no-deps",
                                "torch", "--index-url", "https://download.pytorch.org/whl/" + tag])
            if r.returncode == 0 and torch_cuda_ok():
                ok = True
                print("\nSUCCESS: PyTorch now uses your GPU (%s)." % tag)
                break
        if not ok:
            print("\nCould not get a CUDA build of PyTorch working. Copy the messages above and send them to me.")
            print("The run will fall back to the CPU.")
            json.dump(dict(device="cpu", vram_gb=0, name="cpu"), open(OUT, "w"))
            return 0
    json.dump(dict(device="cuda", vram_gb=info["vram_gb"], name=info["name"]), open(OUT, "w"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
