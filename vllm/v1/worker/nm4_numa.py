# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-worker NUMA pinning (VLLM_NM4_PIN_NUMA=1, opt-in lever, off by default).

The GB300 node has two Grace sockets; a TP worker whose threads run on the
socket far from its GPU pays more host time per step (step logs: mixed-step
host time follows the socket). vLLM's own --numa-bind exits on this stack, so
each worker pins itself right after selecting its device."""
import ctypes
import os


def gpu_numa_node(dev: int) -> tuple[int, str]:
    """(NUMA node, PCI address) of CUDA device dev, from sysfs. torch's
    pci_bus_id is the bus number (an int), so the address is composed from
    the domain, bus and device ids."""
    import torch

    p = torch.cuda.get_device_properties(dev)
    for dom in (f"{p.pci_domain_id:04x}", f"{p.pci_domain_id:08x}"):
        bus = f"{dom}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
        try:
            with open(f"/sys/bus/pci/devices/{bus}/numa_node") as f:
                return int(f.read().strip()), bus
        except OSError:
            continue
    raise OSError(f"no sysfs numa_node for GPU {dev} (pci {p.pci_domain_id}:{p.pci_bus_id}:{p.pci_device_id})")


def pin_to_gpu_numa(dev: int) -> str:
    """VLLM_NM4_PIN_NUMA=1 (opt-in lever, off by default): this worker's
    threads run on the CPUs of its GPU's NUMA node (sched_setaffinity; threads
    created later inherit it) and its new host allocations prefer that node
    (set_mempolicy MPOL_PREFERRED). Returns what was done, for the log."""
    node, bus = gpu_numa_node(dev)
    if node < 0:
        return f"GPU {dev} ({bus}) has no NUMA node: not pinned"
    with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
        spec = f.read().strip()
    cpus: set[int] = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    os.sched_setaffinity(0, cpus)
    mp = "mempolicy not set"
    try:
        mask = ctypes.c_ulong(1 << node)
        libc = ctypes.CDLL(None, use_errno=True)
        # set_mempolicy(MPOL_PREFERRED=1, nodemask, maxnode)
        if libc.syscall(_SYS_SET_MEMPOLICY, 1, ctypes.byref(mask), 64) == 0:
            mp = f"mempolicy preferred node {node}"
    except Exception:  # noqa: BLE001
        pass
    return f"GPU {dev} ({bus}) NUMA node {node}: affinity {spec} ({len(cpus)} CPUs), {mp}"


# set_mempolicy syscall number (aarch64 / x86_64)
_SYS_SET_MEMPOLICY = 237 if os.uname().machine == "aarch64" else 238
