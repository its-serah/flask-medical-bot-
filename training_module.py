"""
GPT-NeoX-20B Micro-LoRA Training Module
=======================================
This module provides optional micro-LoRA training capabilities for fine-tuning
GPT-NeoX-20B on custom medical datasets with minimal VRAM usage.
"""

import torch
import transformers
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling
from datasets import Dataset
import json
from typing import List, Dict, Any, Optional
import warnings

# Suppress some warnings during training
warnings.filterwarnings("ignore", category=UserWarning)

class MicroLoRATrainer:
    """Micro-LoRA trainer for GPT-NeoX-20B fine-tuning."""
    
    def __init__(self, model, tokenizer, use_gpu=True):
        self.base_model = model
        self.tokenizer = tokenizer
        self.use_gpu = use_gpu
        self.peft_model = None
        self.trainer = None
        
        print("🎓 Micro-LoRA trainer initialized")
        print("⚠️  Warning: Training will use minimal steps to avoid memory issues")
    
    def prepare_model_for_training(self, 
                                 lora_r: int = 4,
                                 lora_alpha: int = 16,
                                 lora_dropout: float = 0.05,
                                 target_modules: Optional[List[str]] = None):
        """
        Prepare model for LoRA training.
        
        Args:
            lora_r: LoRA rank (keep low for 20B model)
            lora_alpha: LoRA alpha parameter
            lora_dropout: LoRA dropout rate
            target_modules: Target modules for LoRA (None for auto-detection)
        """
        print("🔧 Preparing model for LoRA training...")
        
        # Enable gradient checkpointing to save memory
        self.base_model.gradient_checkpointing_enable()
        
        # Prepare model for k-bit training
        self.base_model = prepare_model_for_kbit_training(self.base_model)
        
        # Auto-detect target modules if not specified
        if target_modules is None:
            # For GPT-NeoX, common target modules
            target_modules = ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]
            print(f"🎯 Auto-detected target modules: {target_modules}")
        
        # Configure LoRA
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        
        # Apply LoRA
        self.peft_model = get_peft_model(self.base_model, lora_config)
        
        # Print trainable parameters
        self.print_trainable_parameters()
        
        print("✅ Model prepared for LoRA training")
    
    def print_trainable_parameters(self):
        """Print information about trainable parameters."""
        if self.peft_model is None:
            print("❌ Model not prepared for training yet")
            return
        
        trainable_params = 0
        all_params = 0
        
        for _, param in self.peft_model.named_parameters():
            all_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        
        print(f"📊 Trainable params: {trainable_params:,} || "
              f"All params: {all_params:,} || "
              f"Trainable%: {100 * trainable_params / all_params:.2f}%")
    
    def prepare_medical_dataset(self, qa_pairs: List[Dict[str, str]]) -> Dataset:
        """
        Prepare medical Q&A dataset for training.
        
        Args:
            qa_pairs: List of {"question": "...", "answer": "..."} dictionaries
        
        Returns:
            Prepared dataset
        """
        print(f"📚 Preparing dataset with {len(qa_pairs)} Q&A pairs...")
        
        # Format data as instruction-following prompts
        formatted_texts = []
        
        for qa in qa_pairs:
            prompt = f"""You are MedBot, a medical AI assistant. Answer the following question accurately and concisely.

Question: {qa['question']}

Answer: {qa['answer']}<|endoftext|>"""
            formatted_texts.append(prompt)
        
        # Tokenize the data
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                padding=False,
                truncation=True,
                max_length=512,  # Keep context short for 20B model
                return_tensors=None
            )
        
        # Create dataset
        dataset = Dataset.from_dict({"text": formatted_texts})
        tokenized_dataset = dataset.map(tokenize_function, batched=True)
        
        print(f"✅ Dataset prepared: {len(tokenized_dataset)} samples")
        return tokenized_dataset
    
    def create_sample_medical_data(self) -> List[Dict[str, str]]:
        """Create sample medical training data."""
        sample_data = [
            {
                "question": "What should I do if I have a fever over 101°F?",
                "answer": "For fever over 101°F (38.3°C): Stay hydrated, rest, and consider fever reducers like acetaminophen or ibuprofen. Seek medical care if fever persists over 3 days, reaches 103°F+, or if you have concerning symptoms like difficulty breathing, severe headache, or persistent vomiting."
            },
            {
                "question": "When should chest pain be considered an emergency?",
                "answer": "Chest pain requires emergency care if accompanied by: crushing/squeezing sensation, pain radiating to arm/jaw/neck, shortness of breath, sweating, nausea, or lightheadedness. Also seek immediate care for sudden, severe chest pain or pain after injury. Call 911 immediately for these symptoms."
            },
            {
                "question": "What are early signs of diabetes?",
                "answer": "Early diabetes signs include: increased thirst and urination, unexplained weight loss, fatigue, blurred vision, slow-healing wounds, and frequent infections. These symptoms can develop gradually. If you experience multiple symptoms, consult your healthcare provider for proper testing and evaluation."
            },
            {
                "question": "How can I manage high blood pressure naturally?",
                "answer": "Natural blood pressure management includes: regular exercise (30+ minutes daily), DASH diet rich in fruits/vegetables, reducing sodium intake, maintaining healthy weight, limiting alcohol, managing stress, and getting adequate sleep. However, always work with your doctor and don't stop prescribed medications without medical guidance."
            },
            {
                "question": "What are the warning signs of a heart attack?",
                "answer": "Heart attack warning signs: chest discomfort (pressure, squeezing, pain), pain in arms, back, neck, jaw, or stomach, shortness of breath, cold sweat, nausea, or lightheadedness. Women may experience less typical symptoms. Call 911 immediately if these symptoms occur - time is critical for heart attack treatment."
            }
        ]
        
        print(f"📝 Created {len(sample_data)} sample medical Q&A pairs")
        return sample_data
    
    def setup_training(self, 
                      train_dataset: Dataset,
                      output_dir: str = "./medbot_lora",
                      num_train_epochs: int = 1,
                      max_steps: int = 20,
                      learning_rate: float = 2e-4,
                      per_device_train_batch_size: int = 1,
                      gradient_accumulation_steps: int = 4) -> TrainingArguments:
        """
        Setup training configuration.
        
        Args:
            train_dataset: Prepared training dataset
            output_dir: Directory to save model
            num_train_epochs: Number of training epochs (keep low)
            max_steps: Maximum training steps (overrides epochs)
            learning_rate: Learning rate
            per_device_train_batch_size: Batch size per device
            gradient_accumulation_steps: Gradient accumulation steps
        
        Returns:
            Training arguments
        """
        if self.peft_model is None:
            raise ValueError("Model not prepared for training. Call prepare_model_for_training() first.")
        
        print("⚙️  Setting up training configuration...")
        
        # Training arguments optimized for large models
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_train_epochs,
            max_steps=max_steps,
            per_device_train_batch_size=per_device_train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            warmup_steps=5,
            logging_steps=5,
            save_steps=max_steps,
            evaluation_strategy="no",
            save_strategy="steps",
            fp16=self.use_gpu and torch.cuda.is_available(),
            bf16=False,
            dataloader_drop_last=True,
            remove_unused_columns=False,
            report_to="none",  # Disable wandb/tensorboard
            load_best_model_at_end=False,
            ddp_find_unused_parameters=False,
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,  # Causal LM, not masked LM
            pad_to_multiple_of=8,
        )
        
        # Create trainer
        self.trainer = Trainer(
            model=self.peft_model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer,
        )
        
        print("✅ Training setup complete")
        return training_args
    
    def train(self) -> Dict[str, Any]:
        """
        Execute the micro training.
        
        Returns:
            Training results
        """
        if self.trainer is None:
            raise ValueError("Training not setup. Call setup_training() first.")
        
        print("🚀 Starting micro-LoRA training...")
        print("⚠️  This is a minimal training run for demonstration purposes")
        
        # Clear cache before training
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        try:
            # Train the model
            train_result = self.trainer.train()
            
            # Save the LoRA adapters
            self.trainer.model.save_pretrained(self.trainer.args.output_dir)
            self.tokenizer.save_pretrained(self.trainer.args.output_dir)
            
            print("✅ Training completed successfully!")
            print(f"📁 LoRA adapters saved to: {self.trainer.args.output_dir}")
            
            return train_result.metrics
            
        except Exception as e:
            print(f"❌ Training failed: {str(e)}")
            print("💡 Try reducing batch size, max_steps, or LoRA rank")
            raise e
    
    def load_lora_adapters(self, adapter_path: str):
        """
        Load previously trained LoRA adapters.
        
        Args:
            adapter_path: Path to saved LoRA adapters
        """
        from peft import PeftModel
        
        print(f"📂 Loading LoRA adapters from: {adapter_path}")
        
        # Load adapters onto base model
        self.peft_model = PeftModel.from_pretrained(
            self.base_model,
            adapter_path,
            torch_dtype=torch.bfloat16 if self.use_gpu else torch.float32,
        )
        
        print("✅ LoRA adapters loaded successfully")

def quick_training_demo(model, tokenizer):
    """
    Run a quick training demonstration.
    
    Args:
        model: Base model
        tokenizer: Tokenizer
    
    Returns:
        Training results
    """
    print("🎯 Starting Quick Training Demo")
    print("=" * 50)
    
    # Initialize trainer
    trainer = MicroLoRATrainer(model, tokenizer)
    
    # Prepare model
    trainer.prepare_model_for_training(
        lora_r=4,           # Very small rank
        lora_alpha=16,
        lora_dropout=0.05
    )
    
    # Create sample data
    sample_data = trainer.create_sample_medical_data()
    
    # Prepare dataset
    train_dataset = trainer.prepare_medical_dataset(sample_data)
    
    # Setup training with minimal steps
    trainer.setup_training(
        train_dataset=train_dataset,
        max_steps=10,  # Very few steps for demo
        learning_rate=5e-4,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2
    )
    
    # Train
    results = trainer.train()
    
    print("🎉 Demo completed!")
    return results, trainer

if __name__ == "__main__":
    print("Micro-LoRA Training Module loaded successfully!")
    print("Use quick_training_demo(model, tokenizer) to run a demonstration")
