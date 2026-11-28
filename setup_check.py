"""Verify the learning environment: python, torch + CUDA, key packages, a tiny GPU op."""
import importlib
import sys

ok = True


def check(label, fn):
    global ok
    try:
        print(f"[ OK ] {label}: {fn()}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[FAIL] {label}: {e}")


check("python", lambda: sys.version.split()[0])

import torch  # noqa: E402

check("torch", lambda: torch.__version__)
check("cuda available", lambda: torch.cuda.is_available() or (_ for _ in ()).throw(RuntimeError("no CUDA")))
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    check("gpu", lambda: f"{p.name}, {p.total_memory / 1e9:.1f} GB, sm_{p.major}{p.minor}")
    check("bf16", lambda: "reported" if torch.cuda.is_bf16_supported() else "no")  # Pascal: emulated + slow, use FP32

    def matmul():
        a = torch.randn(1024, 1024, device="cuda")
        return f"matmul ok, sum={(a @ a).sum().item():.1f}"

    check("gpu matmul (fp32)", matmul)

for pkg in ["tiktoken", "numpy", "matplotlib", "pandas", "transformers",
            "sentence_transformers", "datasets", "peft", "safetensors", "sklearn"]:
    check(pkg, lambda pkg=pkg: getattr(importlib.import_module(pkg), "__version__", "installed"))

print("\nAll good." if ok else "\nSome checks failed.")
sys.exit(0 if ok else 1)
