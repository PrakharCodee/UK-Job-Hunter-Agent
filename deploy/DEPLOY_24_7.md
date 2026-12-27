# Run 24/7 on a Free Cloud VM (Even When Your Laptop Is Off)

## Step 1: Create a Free Ubuntu Cloud VM
Pick any free-tier cloud provider and launch an **Ubuntu 22.04 / 24.04** virtual machine:
- **Oracle Cloud Always Free** (recommended: 24/7 forever free, no expiry): https://www.oracle.com/cloud/free/
- **AWS EC2 Free Tier** (`t2.micro` / `t3.micro` Ubuntu): https://aws.amazon.com/free/
- **Google Cloud Free Tier** (`e2-micro` Ubuntu in `us-west1` / `us-central1` / `us-east1`): https://cloud.google.com/free

During creation, download your SSH private key file (e.g., `my-vm-key.key` or `.pem`) and note your VM's **Public IP address** and **username** (usually `ubuntu`).

---

## Step 2: Upload Your Project From Windows
Open **Command Prompt** on your Windows PC and run (replace `KEY_PATH` and `VM_IP`):

```bat
ssh -i "C:\path\to\my-vm-key.key" ubuntu@VM_IP "mkdir -p ~/linkedin-hunter"
scp -i "C:\path\to\my-vm-key.key" -r "E:\Linkedin search\src" "E:\Linkedin search\deploy" "E:\Linkedin search\main.py" "E:\Linkedin search\requirements.txt" "E:\Linkedin search\resume.txt" "E:\Linkedin search\.env" ubuntu@VM_IP:~/linkedin-hunter/
```

*(Note: this copies your `.env` with your Gemini key and Gmail App Password directly to your private VM—never share those files publicly.)*

---

## Step 3: Start the 24/7 Background Service
SSH into your VM and run the one-line setup script:

```bash
ssh -i "C:\path\to\my-vm-key.key" ubuntu@VM_IP
cd ~/linkedin-hunter
bash deploy/setup_ubuntu.sh
```

This creates a Linux `systemd` service (`linkedin-job-hunter`) that:
- Runs `main.py watch` **24/7 in the background**
- **Automatically restarts** if it ever crashes
- **Automatically starts** if the VM reboots

---

## Useful Commands on Your VM
- **Check if it's running:** `sudo systemctl status linkedin-job-hunter`
- **Watch live logs:** `sudo journalctl -u linkedin-job-hunter -f`
- **Restart after editing `.env`:** `sudo systemctl restart linkedin-job-hunter`
- **Stop it:** `sudo systemctl stop linkedin-job-hunter`
