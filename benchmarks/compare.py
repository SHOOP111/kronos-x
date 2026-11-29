"""Compare two already-built workload executables on one GitHub-hosted runner."""
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys


METRICS = {
    "gemm_gflops": "SGEMM GFLOP/s ↑",
    "yield_ns": "pinned wall ns/yield ↓",
    "mux_yield_ns": "unpinned mux wall ns/yield ↓",
    "slab_mops": "slab M ops/s ↑",
    "channel_mmsgs": "channel M msg/s ↑",
    "jit_compile_us": "256-insn dead chain µs/compile+retire ↓",
}


def sample(binary, dest, cpus, dim, kernel):
    cmd = ["taskset", "-c", ",".join(map(str, cpus)), binary, str(len(cpus)), str(dim), kernel]
    with dest.with_suffix(".json").open("w") as out, dest.with_suffix(".stderr").open("w") as err:
        subprocess.run(cmd, stdout=out, stderr=err, timeout=120, check=True)
    data = json.loads(dest.with_suffix(".json").read_text())
    if "skipped" not in data:
        if data["dim"] != dim or data["cores"] != len(cpus):
            raise ValueError(f"{dest}: wrong workload")
        for key in METRICS:
            if not math.isfinite(data[key]) or data[key] <= 0:
                raise ValueError(f"{dest}: invalid {key}: {data[key]}")
    return data


def main(base, head, output):
    root = Path(output)
    root.mkdir(exist_ok=True)
    available = sorted(os.sched_getaffinity(0))
    pool = available[:4]
    cases = [("single", available[:1], 512, "widest"), ("pool", pool, 1024, "widest"),
             ("avx2", pool, 1024, "avx2"), ("9x48", pool, 1024, "avx512-9x48"),
             ("scalar", pool, 384, "scalar")]
    info = {"base_sha": os.environ["BASE_SHA"], "head_sha": os.environ["HEAD_SHA"],
            "available_cpus": available, "cases": {}}
    summary = ["## Paired runtime benchmarks", "",
               f"Base `{info['base_sha']}` → head `{info['head_sha']}` (same Linux VM and compiler).", "",
               "One warm-up process per revision, then four paired samples alternating which revision runs first. "
               "Numbers are medians; brackets show min–max. Δ is the change in the quantity shown (↓ prefers negative).", "",
               "| Case · selected kernel | CPUs | Metric | Base | Head | Δ |", "|---|---|---|---:|---:|---:|"]
    for case, cpus, dim, requested in cases:
        binary = {"base": base, "head": head}
        warm = {rev: sample(exe, root / f"{case}-{rev}-warmup", cpus, dim, requested) for rev, exe in binary.items()}
        row = info["cases"][case] = {"cpus": cpus, "dimension": dim, "requested": requested}
        if any("skipped" in result for result in warm.values()):
            if not all("skipped" in result for result in warm.values()):
                raise ValueError(f"{case}: revisions disagree on ISA availability")
            row["skipped"] = warm["head"]["skipped"]
            summary.append(f"| {case} | {len(cpus)} | skipped: {row['skipped']} | — | — | — |")
            continue
        selected = row["kernel"] = warm["base"]["kernel"]
        if warm["head"]["kernel"] != selected:
            raise ValueError(f"{case}: cannot compare different kernels")
        samples = row["samples"] = {"base": [], "head": []}
        for t in range(4):
            for rev in (("base", "head") if t % 2 == 0 else ("head", "base")):
                result = sample(binary[rev], root / f"{case}-{rev}-{t}", cpus, dim, requested)
                if result.get("kernel") != selected:
                    raise ValueError(f"{case}: dispatch changed between samples")
                samples[rev].append(result)
        row["metrics"] = {}
        for key, label in METRICS.items():
            values = {rev: [s[key] for s in runs] for rev, runs in samples.items()}
            a, b = (statistics.median(values[rev]) for rev in ("base", "head"))
            change = 100 * (b / a - 1)
            row["metrics"][key] = {"base": a, "head": b, "change_pct": change}
            cells = [f"{m:.2f} [{min(values[r]):.2f}–{max(values[r]):.2f}]" for r, m in (("base", a), ("head", b))]
            summary.append(f"| {case} · {selected} | {len(cpus)} | {label} | {cells[0]} | {cells[1]} | {change:+.1f}% |")
    report = "\n".join(summary) + "\n"
    (root / "comparison.json").write_text(json.dumps(info, indent=2) + "\n")
    (root / "summary.md").write_text(report)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as log:
        log.write(report)
    print(report, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
