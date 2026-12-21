import sys
import time
import argparse
from pathlib import Path
import numpy as np
from ai_edge_litert.interpreter import Interpreter

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--cache-dir", required=True)
parser.add_argument("--threads", type=int, default=4)
args = parser.parse_args()

cache_dir = Path(args.cache_dir)
manifest_path = cache_dir / "manifest.txt"
rows = [line.strip().split() for line in manifest_path.read_text().splitlines() if line.strip()]

interp = Interpreter(model_path=args.model, num_threads=args.threads)
interp.allocate_tensors()
in_det = interp.get_input_details()[0]
out_det = interp.get_output_details()[0]
_, in_h, in_w, in_c = in_det["shape"]
print(f"Loaded {args.model}: input={in_det['shape']} {in_det['dtype']}, output={out_det['shape']} {out_det['dtype']}")

times_ms = []
for row in rows:
    k = int(row[0])
    in_path = cache_dir / f"kf_{k:04d}_in.bin"
    out_path = cache_dir / f"kf_{k:04d}_out.bin"
    inp = np.fromfile(in_path, dtype=np.float32).reshape(1, in_h, in_w, in_c)
    t0 = time.perf_counter()
    interp.set_tensor(in_det["index"], inp)
    interp.invoke()
    out = interp.get_tensor(out_det["index"]).astype(np.float32).ravel()
    dt = (time.perf_counter() - t0) * 1000.0
    times_ms.append(dt)
    out.tofile(out_path)

print(f"Ran {len(rows)} keyframes through {Path(args.model).name}: "
      f"mean={np.mean(times_ms):.1f} ms, median={np.median(times_ms):.1f} ms, total={np.sum(times_ms)/1000:.2f} s")
