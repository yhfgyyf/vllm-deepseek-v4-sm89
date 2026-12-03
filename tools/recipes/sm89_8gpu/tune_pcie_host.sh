#!/usr/bin/env bash
# Host PCIe & P2P tuning for 8x RTX 4090 48GB (SM89) dual-4-GPU PCIe switch servers.
# Adapted from hughmadden/flare-ds41-sm89 PCIe tuning recommendations.
# Run as root on the bare-metal host before starting vLLM:
#   sudo bash tools/recipes/sm89_8gpu/tune_pcie_host.sh
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "ERROR: Please run as root (sudo bash $0)." >&2
  exit 1
fi

echo "=== 1. Disable PCIe ACS on all PCIe bridges/switches ==="
acs_disabled=0
for bdf in $(lspci -d "*:*:*" | awk '{print $1}'); do
  if setpci -v -s "${bdf}" ECAP_ACS+0x6.w >/dev/null 2>&1; then
    setpci -v -s "${bdf}" ECAP_ACS+0x6.w=0000 >/dev/null
    acs_disabled=$((acs_disabled + 1))
  fi
done
echo "Disabled ACS on ${acs_disabled} PCIe bridges/switches."

echo "=== 2. Raise PCIe MaxReadReq to 4096B (0x5) on NVIDIA GPUs ==="
gpu_tuned=0
for bdf in $(lspci -d 10de:* | awk '/VGA|3D|Display/ {print $1}'); do
  cur=$(setpci -s "${bdf}" CAP_EXP+0x08.w)
  # Bits [14:12] = MaxReadReq; 5 (0x5000) = 4096B
  new=$(printf "%04x" $(( (0x${cur} & 0x8fff) | 0x5000 )))
  setpci -s "${bdf}" CAP_EXP+0x08.w="${new}"
  echo "  GPU ${bdf}: DevCtl 0x${cur} -> 0x${new}"
  gpu_tuned=$((gpu_tuned + 1))
done
echo "Tuned MaxReadReq=4096B on ${gpu_tuned} NVIDIA GPUs."

echo "=== 3. Check NVIDIA kernel module options & Persistence Mode ==="
nvidia-smi -pm 1 >/dev/null || true
if [[ -f /proc/driver/nvidia/params ]]; then
  grep -E 'EnablePCIERelaxedOrderingMode|EnableGpuFirmware|RegistryDwords' /proc/driver/nvidia/params || true
fi
echo "Tip: Ensure /etc/modprobe.d/nvidia.conf sets:"
echo "  options nvidia NVreg_EnablePCIERelaxedOrderingMode=1"
echo "(plus P2P-unlocked open kernel module if stock driver blocks 4090 P2P)."

echo "=== 4. Current GPU topology & Resizable BAR status ==="
nvidia-smi topo -m
nvidia-smi --query-gpu=index,name,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,memory.total,power.limit --format=csv
