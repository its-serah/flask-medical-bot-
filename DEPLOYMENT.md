# MedBot Deployment Guide

This document provides comprehensive deployment instructions for MedBot on various platforms.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Local Development](#local-development)
3. [Docker Deployment](#docker-deployment)
4. [Production Deployment](#production-deployment)
5. [HuggingFace Spaces](#huggingface-spaces)
6. [Cloud Deployment](#cloud-deployment)
7. [Monitoring and Maintenance](#monitoring-and-maintenance)

## Prerequisites

### Hardware Requirements

**Minimum (CPU-only):**
- 16GB RAM
- 50GB free disk space
- Multi-core CPU

**Recommended (GPU-enabled):**
- NVIDIA GPU with 12+ GB VRAM (RTX 3090, RTX 4090, A100)
- 32+ GB RAM
- 100GB free disk space
- CUDA 11.8+ compatible drivers

### Software Requirements

- Python 3.10+
- Docker and Docker Compose (for containerized deployment)
- Git
- CUDA toolkit (for GPU deployment)

## Local Development

### 1. Quick Setup

```bash
# Clone repository
git clone https://github.com/yourusername/MedBot-GPT-NeoX
cd MedBot-GPT-NeoX

# Run automated deployment script
chmod +x deploy.sh
./deploy.sh development
```

### 2. Manual Setup

```bash
# Create virtual environment
python3 -m venv medbot_env
source medbot_env/bin/activate

# Install PyTorch (GPU version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt

# Create configuration
cp .env.example .env
# Edit .env file with your settings

# Create directories
mkdir -p logs model_cache static/uploads

# Run application
python app.py
```

### 3. Development Mode

```bash
# Enable debug mode
export FLASK_ENV=development
export DEBUG=true

# Run with auto-reload
python app.py
```

## Docker Deployment

### 1. GPU-enabled Deployment

```bash
# Build and run with GPU support
docker-compose up --build

# Or run specific services
docker-compose up medbot
```

### 2. CPU-only Deployment

```bash
# Modify docker-compose.yml to remove GPU requirements
# Then build and run
docker-compose -f docker-compose.cpu.yml up --build
```

### 3. Custom Docker Build

```bash
# Build custom image
docker build -t medbot:custom .

# Run with specific configuration
docker run -d \
  --name medbot-app \
  --gpus all \
  -p 5000:5000 \
  -v ./model_cache:/app/model_cache \
  -v ./logs:/app/logs \
  medbot:custom
```

## Production Deployment

### 1. Systemd Service

```bash
# Deploy production setup
./deploy.sh production

# Install systemd service
sudo cp /tmp/medbot.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable medbot
sudo systemctl start medbot

# Check status
sudo systemctl status medbot
```

### 2. Nginx Reverse Proxy

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://localhost:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_connect_timeout 300;
        proxy_send_timeout 300;
        proxy_read_timeout 300;
    }
}
```

### 3. SSL Configuration

```bash
# Install Certbot
sudo apt install certbot python3-certbot-nginx

# Get SSL certificate
sudo certbot --nginx -d your-domain.com

# Auto-renewal
sudo crontab -e
# Add: 0 12 * * * /usr/bin/certbot renew --quiet
```

## HuggingFace Spaces

### 1. Create Space

1. Go to [HuggingFace Spaces](https://huggingface.co/spaces)
2. Click "Create new Space"
3. Choose:
   - **Space name**: medbot-medical-assistant
   - **License**: MIT
   - **Space SDK**: Docker
   - **Space hardware**: CPU basic (or GPU if available)

### 2. Upload Files

```bash
# Clone your new space
git clone https://huggingface.co/spaces/yourusername/medbot-medical-assistant
cd medbot-medical-assistant

# Copy files
cp /path/to/MedBot-GPT-NeoX/* .

# Use HuggingFace-specific files
cp README_HF.md README.md
cp Dockerfile.hf Dockerfile

# Commit and push
git add .
git commit -m "Initial MedBot deployment to HuggingFace Spaces"
git push origin main
```

### 3. Configure Space

Add these environment variables in Space settings:
- `LOAD_IN_4BIT=false` (for CPU deployment)
- `DEVICE_MAP=cpu`
- `MAX_CONCURRENT_REQUESTS=1`

## Cloud Deployment

### 1. AWS EC2

```bash
# Launch EC2 instance with GPU (p3.2xlarge or similar)
# Install NVIDIA drivers and Docker
# Deploy using Docker Compose

# Example user data script:
#!/bin/bash
apt-get update
apt-get install -y docker.io docker-compose git

# Install NVIDIA drivers
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | tee /etc/apt/sources.list.d/nvidia-docker.list

apt-get update && apt-get install -y nvidia-docker2
systemctl restart docker

# Clone and deploy
git clone https://github.com/yourusername/MedBot-GPT-NeoX
cd MedBot-GPT-NeoX
docker-compose up -d
```

### 2. Google Cloud Run

```bash
# Build and push to Container Registry
gcloud builds submit --tag gcr.io/PROJECT-ID/medbot

# Deploy to Cloud Run
gcloud run deploy --image gcr.io/PROJECT-ID/medbot --platform managed
```

### 3. Azure Container Instances

```bash
# Create resource group
az group create --name medbot-rg --location eastus

# Deploy container
az container create \
    --resource-group medbot-rg \
    --name medbot-app \
    --image yourdockerhub/medbot:latest \
    --ports 5000 \
    --dns-name-label medbot-app \
    --environment-variables FLASK_ENV=production
```

## Monitoring and Maintenance

### 1. Health Monitoring

```bash
# Check application health
curl -f http://localhost:5000/health

# Monitor system resources
htop
nvidia-smi  # For GPU monitoring
```

### 2. Log Management

```bash
# View application logs
tail -f logs/medbot.log

# Docker logs
docker-compose logs -f medbot

# Systemd logs
journalctl -u medbot -f
```

### 3. Performance Monitoring

```bash
# System status endpoint
curl http://localhost:5000/api/system_status

# Clear cache if needed
curl -X POST http://localhost:5000/api/clear_cache
```

### 4. Backup Strategy

```bash
# Backup conversations (if enabled)
cp medbot.db medbot.db.backup.$(date +%Y%m%d)

# Backup configuration
tar -czf config-backup-$(date +%Y%m%d).tar.gz .env logs/
```

### 5. Updates

```bash
# Pull latest changes
git pull origin main

# Rebuild and restart
docker-compose down
docker-compose up --build -d

# Or for systemd
sudo systemctl stop medbot
pip install -r requirements.txt  # if dependencies changed
sudo systemctl start medbot
```

## Troubleshooting

### Common Issues

**Out of Memory:**
- Reduce batch size in configuration
- Enable CPU offloading
- Use smaller model variant

**Slow Performance:**
- Check GPU utilization
- Clear model cache
- Verify CUDA installation

**Connection Issues:**
- Check firewall settings
- Verify port availability
- Check DNS resolution

### Debug Mode

```bash
# Enable debug logging
export LOG_LEVEL=DEBUG

# Run in debug mode
python app.py --debug
```

### Performance Tuning

```bash
# Adjust worker processes
export WORKERS=4
export THREADS=2

# Memory optimization
export GPU_MEMORY_FRACTION=0.8
export ENABLE_MEMORY_OPTIMIZATION=true
```

## Security Considerations

### Production Security

1. **Change default secrets:**
   ```bash
   openssl rand -hex 32  # Generate SECRET_KEY
   ```

2. **Enable HTTPS:**
   ```bash
   # Use Let's Encrypt or your SSL certificate
   export ENABLE_HTTPS=true
   export SSL_CERT_PATH=/path/to/cert.pem
   export SSL_KEY_PATH=/path/to/key.pem
   ```

3. **Rate limiting:**
   ```bash
   # Configure in .env
   RATE_LIMIT_PER_MINUTE=60
   ```

4. **Firewall configuration:**
   ```bash
   # Allow only necessary ports
   ufw allow 22    # SSH
   ufw allow 80    # HTTP
   ufw allow 443   # HTTPS
   ufw enable
   ```

### Data Privacy

- Conversations are not logged by default
- Model runs locally (no external API calls)
- Clear conversation history regularly
- Consider encryption for sensitive deployments

## Support

For deployment issues:

1. Check the main README.md
2. Review logs for error messages
3. Verify system requirements
4. Check GitHub issues
5. Contact support with detailed logs

---

**MedBot Deployment Guide v1.0**  
Updated: August 2024
