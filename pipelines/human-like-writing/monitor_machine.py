"""Low-overhead machine telemetry for a local MLX training run.

No administrator privileges are used. macOS restricts sensor-level temperature
and power data to root via powermetrics, so those values are deliberately
recorded as unavailable instead of guessed.
"""
import argparse, csv, datetime as dt, os, re, subprocess, time
from pathlib import Path

ROOT = Path("results/machine_monitor")
CSV = ROOT / "v8_machine_30min_v2.csv"
SVG = ROOT / "v8_machine_30min_v2.svg"
HEADER = ["timestamp", "trainer_pid", "trainer_state", "trainer_cpu_pct", "trainer_rss_gib",
          "system_free_pct", "compressed_gib", "swap_used_gib", "swap_total_gib",
          "temperature_c", "power_w", "sensor_note"]

def run(*cmd):
    return subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout

def value(pattern, text, cast=float, default=None):
    m = re.search(pattern, text, re.M)
    return cast(m.group(1)) if m else default

def sample():
    processes = run("ps", "-ax", "-o", "pid=,command=").splitlines()
    pids = []
    for line in processes:
        match = re.match(r"\s*(\d+)\s+(.*)", line)
        if match and "Python -u experiments/mlx_checkpointing/train.py" in match.group(2):
            pids.append(match.group(1))
    pid = pids[-1] if pids else ""
    ps = run("ps", "-p", pid, "-o", "state=,%cpu=,rss=") if pid else ""
    m = re.search(r"(\S+)\s+([\d.]+)\s+(\d+)", ps)
    state, cpu, rss = (m.group(1), float(m.group(2)), int(m.group(3)) / 1048576) if m else ("", None, None)
    pressure = run("memory_pressure", "-Q")
    free_pct = value(r"free percentage:\s*(\d+)", pressure)
    vm = run("vm_stat")
    page_size = value(r"page size of (\d+)", vm, int, 16384)
    compressed_pages = value(r"Pages occupied by compressor:\s+(\d+)", vm, int, 0)
    compressed_gib = compressed_pages * page_size / 1024**3
    swap = run("sysctl", "vm.swapusage")
    swap_total = value(r"total =\s*([\d.]+)M", swap)
    swap_used = value(r"used =\s*([\d.]+)M", swap)
    return [dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds"), pid, state,
            cpu, rss, free_pct, compressed_gib,
            swap_used / 1024 if swap_used is not None else None,
            swap_total / 1024 if swap_total is not None else None,
            "", "", "temperature/power require sudo powermetrics"]

def f(v):
    return "" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v)

def graph(rows):
    # Compact SVG with independently scaled lines. It is useful for trend review,
    # while CSV remains the authoritative raw telemetry.
    width, height, left, top, bottom = 900, 360, 72, 30, 62
    plot_w, plot_h = width - left - 20, height - top - bottom
    series = [("RSS GiB", 4, "#1677ff"), ("free memory %", 5, "#22a06b"),
              ("swap GiB", 7, "#e07a20"), ("compressor GiB", 6, "#a34be8")]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="#101418"/>',
           '<style>text{font-family:Menlo,monospace;fill:#d7e1e8;font-size:12px}</style>',
           f'<text x="{left}" y="18">v8 machine monitor — 30 minute samples</text>',
           f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#53616b"/>']
    n = max(1, len(rows) - 1)
    legend_y = height - 22
    for j, (label, index, color) in enumerate(series):
        vals = [float(r[index]) for r in rows if r[index] not in ("", None)]
        if not vals: continue
        lo, hi = min(vals), max(vals)
        if hi == lo: hi = lo + 1
        points = []
        for i, r in enumerate(rows):
            if r[index] in ("", None): continue
            x = left + plot_w * i / n
            y = top + plot_h * (1 - (float(r[index]) - lo) / (hi - lo))
            points.append(f"{x:.1f},{y:.1f}")
        out.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>')
        x = left + j * 195
        out.append(f'<rect x="{x}" y="{legend_y-10}" width="12" height="4" fill="{color}"/><text x="{x+18}" y="{legend_y}">{label}: {vals[-1]:.2f}</text>')
    out.append(f'<text x="{left}" y="{height-4}">sensor-level temperature/power unavailable without sudo</text></svg>')
    SVG.write_text("\n".join(out))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--interval", type=int, default=1800)
    args = p.parse_args()
    if args.interval < 60: raise ValueError("interval must be at least 60 seconds")
    ROOT.mkdir(parents=True, exist_ok=True)
    new = not CSV.exists()
    while True:
        row = sample()
        with CSV.open("a", newline="") as fp:
            writer = csv.writer(fp)
            if new: writer.writerow(HEADER); new = False
            writer.writerow([f(v) for v in row])
        with CSV.open() as fp: rows = list(csv.reader(fp))[1:]
        graph(rows[-100:])
        print(" | ".join(f"{k}={v}" for k, v in zip(HEADER, row)), flush=True)
        time.sleep(args.interval)

if __name__ == "__main__": main()
