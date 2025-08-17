#!/bin/bash

# MedBot Deployment Script
# Usage: ./deploy.sh [production|development|docker]

set -e

echo "🚀 MedBot Deployment Script"
echo "=========================="

# Configuration
DEPLOYMENT_TYPE=${1:-development}
PYTHON_VERSION="3.10"
VENV_NAME="medbot_env"
APP_NAME="medbot"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check system requirements
check_requirements() {
    print_status "Checking system requirements..."
    
    # Check Python version
    if ! command -v python3 &> /dev/null; then
        print_error "Python 3 is not installed"
        exit 1
    fi
    
    # Check CUDA if available
    if command -v nvidia-smi &> /dev/null; then
        print_success "NVIDIA GPU detected"
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    else
        print_warning "No NVIDIA GPU detected - CPU mode only"
    fi
    
    # Check available memory
    TOTAL_MEM=$(free -g | awk '/^Mem:/{print $2}')
    if [ "$TOTAL_MEM" -lt 16 ]; then
        print_warning "Less than 16GB RAM detected. Performance may be limited."
    fi
    
    print_success "System requirements check completed"
}

# Setup virtual environment
setup_venv() {
    print_status "Setting up virtual environment..."
    
    if [ ! -d "$VENV_NAME" ]; then
        python3 -m venv $VENV_NAME
    fi
    
    source $VENV_NAME/bin/activate
    pip install --upgrade pip setuptools wheel
    
    print_success "Virtual environment ready"
}

# Install dependencies
install_dependencies() {
    print_status "Installing dependencies..."
    
    # Activate virtual environment
    source $VENV_NAME/bin/activate
    
    # Install PyTorch with CUDA support (if available)
    if command -v nvidia-smi &> /dev/null; then
        print_status "Installing PyTorch with CUDA support..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    else
        print_status "Installing PyTorch CPU version..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    fi
    
    # Install other requirements
    pip install -r requirements.txt
    
    print_success "Dependencies installed"
}

# Setup configuration
setup_config() {
    print_status "Setting up configuration..."
    
    if [ ! -f ".env" ]; then
        cp .env.example .env
        print_warning "Created .env file from template. Please customize it!"
    fi
    
    # Create necessary directories
    mkdir -p logs model_cache static/uploads huggingface_cache
    
    print_success "Configuration setup completed"
}

# Development deployment
deploy_development() {
    print_status "Deploying for development..."
    
    check_requirements
    setup_venv
    install_dependencies
    setup_config
    
    print_success "Development deployment completed!"
    print_status "To start the application:"
    echo -e "  ${GREEN}source $VENV_NAME/bin/activate${NC}"
    echo -e "  ${GREEN}python app.py${NC}"
}

# Production deployment
deploy_production() {
    print_status "Deploying for production..."
    
    check_requirements
    setup_venv
    install_dependencies
    setup_config
    
    # Install production server
    source $VENV_NAME/bin/activate
    pip install gunicorn
    
    # Create systemd service file
    create_systemd_service
    
    print_success "Production deployment completed!"
    print_status "To start the service:"
    echo -e "  ${GREEN}sudo systemctl start medbot${NC}"
    echo -e "  ${GREEN}sudo systemctl enable medbot${NC}"
}

# Docker deployment
deploy_docker() {
    print_status "Deploying with Docker..."
    
    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed"
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        print_error "Docker Compose is not installed"
        exit 1
    fi
    
    print_status "Building Docker image..."
    docker-compose build
    
    print_success "Docker deployment completed!"
    print_status "To start the application:"
    echo -e "  ${GREEN}docker-compose up -d${NC}"
}

# Create systemd service
create_systemd_service() {
    print_status "Creating systemd service..."
    
    SERVICE_FILE="/tmp/medbot.service"
    USER=$(whoami)
    WORK_DIR=$(pwd)
    
    cat > $SERVICE_FILE << EOF
[Unit]
Description=MedBot Medical AI Assistant
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$WORK_DIR
Environment=PATH=$WORK_DIR/$VENV_NAME/bin
ExecStart=$WORK_DIR/$VENV_NAME/bin/gunicorn --bind 0.0.0.0:5000 --workers 2 --threads 4 --timeout 120 app:app
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
    
    print_status "Service file created at $SERVICE_FILE"
    print_status "To install, run: sudo cp $SERVICE_FILE /etc/systemd/system/"
    print_status "Then run: sudo systemctl daemon-reload"
}

# Health check
health_check() {
    print_status "Running health check..."
    
    if curl -f http://localhost:5000/health 2>/dev/null; then
        print_success "Application is healthy!"
    else
        print_error "Health check failed"
        return 1
    fi
}

# Main deployment logic
case $DEPLOYMENT_TYPE in
    "development"|"dev")
        deploy_development
        ;;
    "production"|"prod")
        deploy_production
        ;;
    "docker")
        deploy_docker
        ;;
    "health"|"check")
        health_check
        ;;
    *)
        echo "Usage: $0 [development|production|docker|health]"
        echo ""
        echo "Options:"
        echo "  development  - Setup for local development"
        echo "  production   - Setup for production deployment"
        echo "  docker       - Deploy using Docker"
        echo "  health       - Run health check"
        exit 1
        ;;
esac

print_success "Deployment script completed!"
