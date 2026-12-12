set -euo pipefail

# Install prerequisites
sudo apt install -y gnupg2 wget ca-certificates

# Install NVIDIA repository signing key
wget -qO- https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/7fa2af80.pub \
  | gpg --dearmor \
  | sudo tee /usr/share/keyrings/nvidia-devtools-keyring.gpg > /dev/null

# Configure the correct NVIDIA DevTools repository for Ubuntu 24.04
source /etc/lsb-release
ARCH=$(dpkg --print-architecture)
DISTRO=$(echo "$DISTRIB_RELEASE" | tr -d '.')

echo "deb [signed-by=/usr/share/keyrings/nvidia-devtools-keyring.gpg] https://developer.download.nvidia.com/devtools/repos/ubuntu${DISTRO}/${ARCH}/ /" \
  | sudo tee /etc/apt/sources.list.d/nvidia-devtools.list

# Update and install Nsight Systems CLI
sudo apt update
sudo apt install -y nsight-systems-cli