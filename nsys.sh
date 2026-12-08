sudo apt update && sudo apt install -y gnupg2 wget ca-certificates
echo "deb [signed-by=/usr/share/keyrings/nvidia-devtools-keyring.gpg] https://developer.download.nvidia.com/devtools/repos/ubuntu$(source /etc/lsb-release; echo "$DISTRIB_RELEASE" | tr -d .)/$(dpkg --print-architecture)/ /"   | sudo tee /etc/apt/sources.list.d/nvidia-devtools.list
wget -O- https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/7fa2af80.pub   | gpg --dearmor   | sudo tee /usr/share/keyrings/nvidia-devtools-keyring.gpg > /dev/null
sudo apt update && sudo apt install -y nsight-systems-cli