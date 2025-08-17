"""
GPT-NeoX-20B Optimized Model Configuration Module
=================================================
This module handles the optimized loading of GPT-NeoX-20B with 4-bit quantization,
device mapping, and memory management for maximum performance with minimal VRAM usage.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import os

class GPTNeoXOptimizedConfig:
    """Optimized configuration for GPT-NeoX-20B model."""
    
    def __init__(self, model_id="EleutherAI/gpt-neox-20b"):
        self.model_id = model_id
        self.use_gpu = torch.cuda.is_available()
        
        # Memory limits - adjust based on your system
        self.max_memory = {
            0: "14GiB",      # GPU memory limit
            "cpu": "48GiB"   # CPU memory limit
        }
        
        self.offload_dir = "./model_offload"
        
        # Create offload directory if it doesn't exist
        os.makedirs(self.offload_dir, exist_ok=True)
        
        print(f"🔧 GPU Available: {self.use_gpu}")
        if self.use_gpu:
            print(f"🔧 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    def get_quantization_config(self):
        """Get 4-bit quantization configuration."""
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if self.use_gpu else torch.float32,
        )
    
    def load_model_and_tokenizer(self):
        """Load optimized model and tokenizer."""
        print(f"🚀 Loading {self.model_id} with optimizations...")
        
        # Load tokenizer
        print("📝 Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        tokenizer.pad_token = tokenizer.eos_token
        
        # Load model with optimizations
        print("🧠 Loading model with 4-bit quantization...")
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=self.get_quantization_config(),
            device_map="auto",
            max_memory=self.max_memory,
            offload_folder=self.offload_dir,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if self.use_gpu else torch.float32,
        )
        
        # Optimize for inference
        model.config.use_cache = True
        model.eval()
        
        print("✅ Model loaded successfully!")
        self._print_memory_usage()
        
        return model, tokenizer
    
    def _print_memory_usage(self):
        """Print current memory usage."""
        if self.use_gpu:
            allocated = torch.cuda.memory_allocated(0) / 1e9
            reserved = torch.cuda.memory_reserved(0) / 1e9
            print(f"📊 GPU Memory - Allocated: {allocated:.1f} GB, Reserved: {reserved:.1f} GB")

# Utility functions for memory management
def clear_cache():
    """Clear GPU cache to free memory."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("🧹 GPU cache cleared")

def get_memory_usage():
    """Get current memory usage statistics."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1e9
        reserved = torch.cuda.memory_reserved(0) / 1e9
        return {
            "allocated_gb": allocated,
            "reserved_gb": reserved,
            "available_gb": torch.cuda.get_device_properties(0).total_memory / 1e9 - reserved
        }
    return {"message": "GPU not available"}

if __name__ == "__main__":
    # Test the configuration
    config = GPTNeoXOptimizedConfig()
    print("Configuration created successfully!")
    print(f"Quantization config: {config.get_quantization_config()}")
