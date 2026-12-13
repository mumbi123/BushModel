import os
import ast
import json
import time
import argparse
from pathlib import Path

os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, backend as K
from tensorflow.python.framework.convert_to_constants import (
    convert_variables_to_constants_v2
)

BASE = Path("/data/yahyaisaac/mml")
P = {"enc_w": str(BASE / "efficientnetb4_notop.h5")}
assert Path(P["enc_w"]).exists(), "Encoder weights not found"
OUT = BASE / "revision/statistics/benchmark"
OUT.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    required=True,
    choices=["dual", "shared", "seg", "cls", "no_cbam"]
)
args = parser.parse_args()

configs = {
    "dual": (
        "train_revision.py",
        "dual_seed42"
    ),
    "shared": (
        "train_revision_shared.py",
        "shared_dual_seed42_no_progressive_bs4-4-4"
    ),
    "seg": (
        "train_revision.py",
        "seg_seed42"
    ),
    "cls": (
        "train_revision.py",
        "cls_seed42"
    ),
    "no_cbam": (
        "train_revision_no_cbam.py",
        "no_cbam_dual_seed42_bs4-4-4"
    )
}

gpus = tf.config.list_physical_devices("GPU")
assert len(gpus) == 1, "Expose exactly one GPU"

tf.config.experimental.set_memory_growth(gpus[0], True)
tf.config.experimental.enable_tensor_float_32_execution(False)
keras.mixed_precision.set_global_policy("float32")

source_name, run_name = configs[args.model]
source = BASE / source_name
run = BASE / "revision/output" / run_name

# Extract architecture functions without executing training.
tree = ast.parse(source.read_text())

needed = {
    "_cbam", "_ag", "_aspp",
    "_dec", "_find_skips", "build_inner"
}

nodes = [
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name in needed
]

module = ast.Module(body=nodes, type_ignores=[])
exec(compile(module, str(source), "exec"), globals())

full = build_inner(512, 4, .2)

if args.model == "seg":
    training_model = keras.Model(
        full.input, full.outputs[:3]
    )

    checkpoint = run / "best_seg.weights.h5"
    training_model.load_weights(str(checkpoint))

    model = keras.Model(
        full.input, full.outputs[0]
    )

elif args.model == "cls":
    model = keras.Model(
        full.input, full.outputs[3]
    )

    checkpoint = run / "best_cls.weights.h5"
    model.load_weights(str(checkpoint))

else:
    checkpoint = run / "phase3_last.weights.h5"
    full.load_weights(str(checkpoint))

    # Deploy only primary segmentation and classification.
    model = keras.Model(
        full.input,
        [full.outputs[0], full.outputs[3]]
    )

shape = [1] + list(model.input_shape[1:])

x = tf.random.stateless_uniform(
    shape,
    seed=[42, 42],
    dtype=tf.float32
)

@tf.function(jit_compile=False)
def infer(x):
    return model(x, training=False)

def sync(outputs):
    for t in tf.nest.flatten(outputs):
        t.numpy()

print("Benchmarking:", args.model)
print("Input shape:", shape)

# Warm-up.
for _ in range(20):
    sync(infer(x))

tf.config.experimental.reset_memory_stats("GPU:0")

memory_before = tf.config.experimental.get_memory_info(
    "GPU:0"
)["current"]

times = []

for _ in range(100):
    start = time.perf_counter()
    sync(infer(x))
    times.append(
        (time.perf_counter() - start) * 1000
    )

memory = tf.config.experimental.get_memory_info("GPU:0")

# Static FLOP estimate.
flops = None
flops_error = None

try:
    concrete = infer.get_concrete_function(
        tf.TensorSpec(shape, tf.float32)
    )

    frozen = convert_variables_to_constants_v2(
        concrete
    )

    options = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
    options["output"] = "none"

    profile = tf.compat.v1.profiler.profile(
        graph=frozen.graph,
        options=options
    )

    if profile is not None:
        flops = int(profile.total_float_ops)

except Exception as e:
    flops_error = str(e)

result = {
    "model": args.model,
    "run": run_name,
    "gpu": tf.config.experimental.get_device_details(
        gpus[0]
    ).get("device_name"),
    "tensorflow": tf.__version__,
    "input_shape": shape,
    "precision": "FP32; TF32 disabled",
    "warmup_iterations": 20,
    "measured_iterations": 100,
    "deployment_parameters": int(model.count_params()),
    "deployment_trainable_parameters": int(
        sum(np.prod(w.shape) for w in model.trainable_weights)
    ),
    "flops": flops,
    "flops_error": flops_error,
    "mean_latency_ms": float(np.mean(times)),
    "median_latency_ms": float(np.median(times)),
    "p95_latency_ms": float(np.percentile(times, 95)),
    "throughput_images_sec": float(
        1000 / np.mean(times)
    ),
    "baseline_tf_memory_mib": memory_before / 1024**2,
    "peak_tf_memory_mib": memory["peak"] / 1024**2,
    "checkpoint_size_mib": checkpoint.stat().st_size / 1024**2
}

(OUT / f"{args.model}.json").write_text(
    json.dumps(result, indent=2)
)

pd.DataFrame({"latency_ms": times}).to_csv(
    OUT / f"{args.model}_latency.csv",
    index=False
)

print(json.dumps(result, indent=2))
