"""
ONNX Structural & Runtime Inference Benchmarking (Adaptasi Section III-D & Table IV Paper).

Mengukur:
1. Metrik Hardware-Independent via `onnx-tool` (identik dengan Table IV paper):
   - Params (M)
   - MACs (M)
   - Memory Footprint (MB)
   - Ukuran file `.onnx` (MB)
2. Metrik Inference Runtime terkontrol via `onnxruntime` (CPU & GPU bila tersedia):
   - Throughput (FPS) & Latency (ms/img) pada input acak RGB 64-512 px
     yang di-preprocess identik ke 64x64 grayscale [0, 1].
   - Rata-rata utilisasi CPU (%) via `psutil` selama eksekusi.

Contoh penggunaan:
    python benchmark_onnx.py --onnx-dir results/ --runs 1000 --out results/benchmark_table4.csv
"""

import argparse
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from PIL import Image
import onnxruntime as ort


def profile_with_onnx_tool(onnx_path: Path, size: int = 64) -> dict:
    """Profil Params (M), MACs (M), dan Memory Footprint (MB) via onnx-tool."""
    info = {
        "params_m": None,
        "macs_m": None,
        "onnx_tool_memory_mb": None,
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
    }
    try:
        import onnx_tool

        model = onnx_tool.Model(str(onnx_path))
        input_name = model.graph.input[0]
        model.graph.shape_infer({input_name: np.zeros((1, 1, size, size), dtype=np.float32)})
        model.graph.profile()

        raw_macs = getattr(model.graph, "macs", None)
        if raw_macs is not None:
            macs_val = float(raw_macs[0]) if isinstance(raw_macs, (list, tuple, np.ndarray)) else float(raw_macs)
            info["macs_m"] = round(macs_val / 1e6, 2)

        raw_params = getattr(model.graph, "params", None)
        if raw_params is not None:
            params_val = float(raw_params[0]) if isinstance(raw_params, (list, tuple, np.ndarray)) else float(raw_params)
            info["params_m"] = round(params_val / 1e6, 2)

        # Hitung total tensor memory footprint (bytes -> MB) dari profil onnx-tool
        mem_bytes = getattr(model.graph, "memory", None)
        if mem_bytes is None and hasattr(model.graph, "tensormap"):
            total_b = 0
            for t in model.graph.tensormap.values():
                nbytes = getattr(t, "nbytes", None)
                if nbytes is not None:
                    total_b += int(nbytes)
            if total_b > 0:
                mem_bytes = total_b
        if mem_bytes is not None:
            mem_val = float(mem_bytes[0]) if isinstance(mem_bytes, (list, tuple, np.ndarray)) else float(mem_bytes)
            info["onnx_tool_memory_mb"] = round(mem_val / (1024 * 1024), 2)
    except Exception as e:
        print(f"  [onnx-tool warning] {onnx_path.name}: {e}")
    return info


def benchmark_ort(
    onnx_path: Path,
    provider: str = "CPUExecutionProvider",
    size: int = 64,
    runs: int = 1000,
    include_preprocess: bool = False,
    seed: int = 13,
) -> dict:
    """Benchmark ONNXRuntime dengan input acak RGB 64-512 px -> grayscale 64x64."""
    sess = ort.InferenceSession(str(onnx_path), providers=[provider])
    input_name = sess.get_inputs()[0].name

    rng = np.random.default_rng(seed)
    raw_imgs = []
    pre_inputs = []
    for _ in range(100):
        h = int(rng.integers(64, 513))
        w = int(rng.integers(64, 513))
        rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        raw_imgs.append(rgb)
        gray = Image.fromarray(rgb).convert("L").resize((size, size))
        pre_inputs.append((np.array(gray, dtype=np.float32) / 255.0)[None, None, :, :])

    # Warm-up
    for i in range(30):
        sess.run(None, {input_name: pre_inputs[i % len(pre_inputs)]})

    cpu_samples = []
    stop_event = threading.Event()

    def _sample_cpu():
        psutil.cpu_percent(interval=None)
        while not stop_event.is_set():
            cpu_samples.append(psutil.cpu_percent(interval=0.1))

    sampler = threading.Thread(target=_sample_cpu, daemon=True)
    sampler.start()

    t0 = time.perf_counter()
    for i in range(runs):
        if include_preprocess:
            rgb = raw_imgs[i % len(raw_imgs)]
            gray = Image.fromarray(rgb).convert("L").resize((size, size))
            inp = (np.array(gray, dtype=np.float32) / 255.0)[None, None, :, :]
        else:
            inp = pre_inputs[i % len(pre_inputs)]
        sess.run(None, {input_name: inp})
    elapsed = time.perf_counter() - t0

    stop_event.set()
    sampler.join(timeout=1.0)

    fps = runs / elapsed
    ms_per_img = (elapsed / runs) * 1000.0
    avg_cpu = float(np.mean(cpu_samples)) if cpu_samples else 0.0
    return {
        "fps": round(fps, 2),
        "latency_ms": round(ms_per_img, 3),
        "avg_cpu_pct": round(avg_cpu, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark ONNX Models (Table IV Paper)")
    parser.add_argument("--onnx-dir", type=str, required=True, help="Folder berisi file *.onnx (atau path 1 file .onnx)")
    parser.add_argument("--size", type=int, default=64, help="Ukuran input (default: 64)")
    parser.add_argument("--runs", type=int, default=1000, help="Jumlah iterasi inferensi (paper RPi 5: 10000)")
    parser.add_argument(
        "--include-preprocess",
        action="store_true",
        help="Sertakan waktu preprocessing RGB->Grayscale 64x64 di dalam loop timing",
    )
    parser.add_argument("--out", type=str, default="results/benchmark_table4.csv", help="Path output CSV")
    args = parser.parse_args()

    target = Path(args.onnx_dir)
    onnx_files = [target] if target.is_file() else sorted(target.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"Tidak ditemukan file .onnx di: {target}")

    has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    rows = []

    for onnx_path in onnx_files:
        print(f"\nBenchmarking: {onnx_path.name}")
        struct = profile_with_onnx_tool(onnx_path, size=args.size)
        cpu_res = benchmark_ort(
            onnx_path,
            provider="CPUExecutionProvider",
            size=args.size,
            runs=args.runs,
            include_preprocess=args.include_preprocess,
        )
        row = {
            "Model": onnx_path.stem,
            "Params (M)": struct["params_m"],
            "MACs (M)": struct["macs_m"],
            "Memory_onnxtool (MB)": struct["onnx_tool_memory_mb"],
            "ONNX_Size (MB)": struct["onnx_size_mb"],
            "CPU_FPS": cpu_res["fps"],
            "CPU_Latency (ms)": cpu_res["latency_ms"],
            "CPU_Usage (%)": cpu_res["avg_cpu_pct"],
        }
        if has_cuda:
            gpu_res = benchmark_ort(
                onnx_path,
                provider="CUDAExecutionProvider",
                size=args.size,
                runs=args.runs,
                include_preprocess=args.include_preprocess,
            )
            row["GPU_FPS"] = gpu_res["fps"]
            row["GPU_Latency (ms)"] = gpu_res["latency_ms"]

        print(" ", row)
        rows.append(row)

    df = pd.DataFrame(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print("\n" + "=" * 80)
    print("RINGKASAN BENCHMARK ONNX (Adaptasi Table IV Paper)")
    print("=" * 80)
    print(df.to_string(index=False))
    print(f"\nCSV disimpan -> {out_path}")


if __name__ == "__main__":
    main()
