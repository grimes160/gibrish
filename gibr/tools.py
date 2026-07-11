import os
import time
import requests

PROMETHEUS_URL = os.environ.get("PROMETHEUS_URL", "http://prometheus:9090")
LOKI_URL = os.environ.get("LOKI_URL", "http://loki:3100")
TIMEOUT = 5

ERROR_WINDOW_SECONDS = 1800  # 30 minutes
ERROR_LIMIT = 50

# /proc/loadavg is not virtualized in Proxmox LXCs (lxcfs runs without -l):
# every CT reports the HOST's load average, so per-CT load is host noise —
# two CT reboots spiked the PVE host and "flagged" 7 CTs at once (2026-07-10).
# Only machines with their own kernel get a load reading; CT saturation is
# already covered by the cgroup-accurate per-CT CPU%.
# Comma-separated IPs of bare-metal machines (env LOADAVG_REAL_HOSTS).
LOADAVG_REAL_HOSTS = {
    ip.strip()
    for ip in os.environ.get("LOADAVG_REAL_HOSTS", "").split(",")
    if ip.strip()
}


def _prom_query(query: str) -> list:
    """Run an instant Prometheus query, returning the result list (empty on failure)."""
    try:
        resp = requests.get(
            f"{PROMETHEUS_URL}/api/v1/query",
            params={"query": query},
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json().get("data", {}).get("result", [])
    except Exception:
        return []


def _blank_host(item) -> dict:
    instance = item["metric"].get("instance", "unknown")
    return {
        "host": item["metric"].get("host", instance.split(":")[0]),
        "ip": instance.split(":")[0],
        "up": True,
        "cpu_pct": None,
        "mem_free_pct": None,
        "disk_free_pct": None,
        "load5": None,
        "cores": None,
        "load_per_core": None,
        "swap_used_pct": None,
        "failed_units": None,
        "gpu": None,
    }


def get_host_metrics() -> dict:
    """
    Query Prometheus for a current snapshot of all node_exporter hosts.
    Returns dict keyed by instance (e.g. '192.0.2.30:9100') with up/cpu/mem/disk,
    plus load5, swap, failed systemd units, and — for the GPU host — GPU util/VRAM/temp.
    """
    results = {}

    # Which instances are up
    for item in _prom_query('up{job="node"}'):
        instance = item["metric"].get("instance", "unknown")
        results[instance] = _blank_host(item)
        results[instance]["up"] = item["value"][1] == "1"

    # LXC-safe CPU — sum/sum prevents phantom spikes from LXC /proc/stat exposure
    cpu_query = (
        '100 * (1 - '
        'sum by (instance, host) (rate(node_cpu_seconds_total{mode="idle", job="node"}[5m])) / '
        'sum by (instance, host) (rate(node_cpu_seconds_total{job="node"}[5m])))'
    )
    for item in _prom_query(cpu_query):
        instance = item["metric"].get("instance", "unknown")
        if instance not in results:
            results[instance] = _blank_host(item)
        results[instance]["cpu_pct"] = float(item["value"][1])

    # Memory free %
    for item in _prom_query("100 * node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes"):
        instance = item["metric"].get("instance", "unknown")
        if instance in results:
            results[instance]["mem_free_pct"] = float(item["value"][1])

    # Disk free % — worst (minimum) real filesystem per host, so a full data mount
    # (NFS model archive, /mnt/*) surfaces instead of being hidden behind a healthy root.
    disk_query = (
        'min by (instance) ('
        'node_filesystem_avail_bytes{fstype!~"tmpfs|overlay|squashfs|ramfs", job="node"} / '
        'node_filesystem_size_bytes{fstype!~"tmpfs|overlay|squashfs|ramfs", job="node"} * 100)'
    )
    for item in _prom_query(disk_query):
        instance = item["metric"].get("instance", "unknown")
        if instance in results:
            results[instance]["disk_free_pct"] = float(item["value"][1])

    # Load average (5m, steadier than load1 blips) + core count, so load can be
    # normalized per-core. The model can't divide reliably, so we hand it
    # load_per_core directly (>1.0 == saturation) rather than making it reason
    # about raw load vs cores. LXCs are skipped — see LOADAVG_REAL_HOSTS.
    for item in _prom_query('node_load5{job="node"}'):
        instance = item["metric"].get("instance", "unknown")
        if instance in results and results[instance]["ip"] in LOADAVG_REAL_HOSTS:
            results[instance]["load5"] = float(item["value"][1])
    for item in _prom_query('count by (instance) (node_cpu_seconds_total{mode="idle", job="node"})'):
        instance = item["metric"].get("instance", "unknown")
        if instance in results:
            results[instance]["cores"] = int(float(item["value"][1]))
    for data in results.values():
        if data["load5"] is not None and data["cores"]:
            data["load_per_core"] = data["load5"] / data["cores"]

    # Swap used % — guard against SwapTotal=0 (NaN) hosts
    swap_query = "100 * (1 - node_memory_SwapFree_bytes / node_memory_SwapTotal_bytes)"
    for item in _prom_query(swap_query):
        instance = item["metric"].get("instance", "unknown")
        if instance in results:
            try:
                val = float(item["value"][1])
                if val == val:  # filter NaN
                    results[instance]["swap_used_pct"] = val
            except (TypeError, ValueError):
                pass

    # Failed systemd units. First mark hosts that expose the collector as 0,
    # then overwrite with the real failed count — so "0" means healthy and
    # None means the collector isn't present (e.g. minimal LXC node-exporter).
    for item in _prom_query("count by (instance) (node_systemd_unit_state)"):
        instance = item["metric"].get("instance", "unknown")
        if instance in results:
            results[instance]["failed_units"] = 0
    for item in _prom_query('count by (instance) (node_systemd_unit_state{state="failed"} == 1)'):
        instance = item["metric"].get("instance", "unknown")
        if instance in results:
            results[instance]["failed_units"] = int(float(item["value"][1]))

    # GPU metrics (nvidia_gpu_exporter, separate job/instance). Merge into the
    # host that shares the IP so GIBR can report on the node it lives on.
    gpu_by_ip = {}
    gpu_queries = {
        "util_pct": "nvidia_smi_utilization_gpu_ratio * 100",
        "mem_used_pct": "100 * nvidia_smi_memory_used_bytes / nvidia_smi_memory_total_bytes",
        "mem_used_gb": "nvidia_smi_memory_used_bytes / 1e9",
        "mem_total_gb": "nvidia_smi_memory_total_bytes / 1e9",
        "temp_c": "nvidia_smi_temperature_gpu",
    }
    for key, query in gpu_queries.items():
        for item in _prom_query(query):
            ip = item["metric"].get("instance", "unknown").split(":")[0]
            gpu_by_ip.setdefault(ip, {})[key] = float(item["value"][1])
    for data in results.values():
        if data["ip"] in gpu_by_ip:
            data["gpu"] = gpu_by_ip[data["ip"]]

    return results


def get_recent_errors() -> list:
    """
    Query Loki for error/critical/failed log lines from the last 30 minutes (limit 50),
    then collapse identical lines into counts so repeated noise adds signal, not bulk.
    Returns list of dicts with host, job, line, count keys — most frequent first.
    """
    now_ns = int(time.time() * 1e9)
    start_ns = int((time.time() - ERROR_WINDOW_SECONDS) * 1e9)

    raw = []
    try:
        resp = requests.get(
            f"{LOKI_URL}/loki/api/v1/query_range",
            params={
                "query": '{host=~".+"} |~ "(?i)(error|critical|failed)"',
                "limit": ERROR_LIMIT,
                "start": str(start_ns),
                "end": str(now_ns),
                "direction": "backward",
            },
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        for stream in resp.json().get("data", {}).get("result", []):
            labels = stream.get("stream", {})
            host = labels.get("host", "unknown")
            job = labels.get("job", "unknown")
            for _ts, line in stream.get("values", []):
                raw.append((host, job, line.strip()))
    except Exception:
        return []

    # Collapse identical (host, job, line) tuples into counts, preserving first-seen order
    grouped = {}
    for host, job, line in raw:
        key = (host, job, line)
        grouped[key] = grouped.get(key, 0) + 1

    deduped = [
        {"host": host, "job": job, "line": line, "count": count}
        for (host, job, line), count in grouped.items()
    ]
    deduped.sort(key=lambda e: e["count"], reverse=True)
    return deduped
