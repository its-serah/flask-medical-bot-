"""
GPT-NeoX-20B Optimized Inference Engine
========================================
This module provides optimized inference functions for GPT-NeoX-20B with context
management, memory optimization, and medical Q&A capabilities.
"""

import torch
from typing import Optional, Dict, Any
import time

class MedBotInferenceEngine:
    """Optimized inference engine for medical Q&A with GPT-NeoX-20B."""
    
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        
        # Default medical prompt template
        self.medical_system_prompt = """You are MedBot, a knowledgeable medical AI assistant. Your role is to provide accurate, helpful medical information while being careful to:

1. Provide general medical information and education
2. Suggest when to seek professional medical care
3. Never provide specific diagnoses or replace professional medical advice
4. Always recommend consulting healthcare professionals for serious concerns
5. Be concise but thorough in your explanations

Please answer the following medical question:"""

        print(f"🤖 MedBot inference engine initialized on device: {self.device}")
    
    def prepare_medical_prompt(self, question: str, context: Optional[str] = None) -> str:
        """Prepare a medical prompt with proper formatting."""
        if context:
            prompt = f"{self.medical_system_prompt}\n\nContext: {context}\n\nQuestion: {question}\n\nAnswer:"
        else:
            prompt = f"{self.medical_system_prompt}\n\nQuestion: {question}\n\nAnswer:"
        return prompt
    
    @torch.inference_mode()
    def chat(self, 
             prompt: str, 
             max_new_tokens: int = 128, 
             temperature: float = 0.7, 
             top_p: float = 0.9,
             context_length: int = 512,
             is_medical: bool = True) -> str:
        """
        Generate a response from the model with optimized parameters.
        
        Args:
            prompt: Input prompt or question
            max_new_tokens: Maximum new tokens to generate (keep small for 20B)
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            context_length: Maximum context length to keep
            is_medical: Whether to use medical prompt formatting
        
        Returns:
            Generated response text
        """
        try:
            # Prepare prompt
            if is_medical:
                full_prompt = self.prepare_medical_prompt(prompt)
            else:
                full_prompt = prompt
            
            # Tokenize with context length limitation
            inputs = self.tokenizer(full_prompt, return_tensors="pt")
            
            # Truncate context if too long (keep last N tokens for better context)
            if inputs.input_ids.shape[1] > context_length:
                inputs.input_ids = inputs.input_ids[:, -context_length:]
                if 'attention_mask' in inputs:
                    inputs.attention_mask = inputs.attention_mask[:, -context_length:]
                print(f"⚠️  Context truncated to {context_length} tokens")
            
            # Move to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate
            start_time = time.time()
            
            with torch.cuda.amp.autocast() if torch.cuda.is_available() else torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                    no_repeat_ngram_size=3,
                )
            
            generation_time = time.time() - start_time
            
            # Decode response (only new tokens)
            input_length = inputs.input_ids.shape[1]
            response = self.tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
            
            # Performance info
            tokens_generated = len(outputs[0]) - input_length
            speed = tokens_generated / generation_time if generation_time > 0 else 0
            
            print(f"⚡ Generated {tokens_generated} tokens in {generation_time:.1f}s ({speed:.1f} tok/s)")
            
            return response.strip()
            
        except Exception as e:
            error_msg = f"Generation error: {str(e)}"
            print(f"❌ {error_msg}")
            return error_msg
    
    def quick_medical_qa(self, question: str, max_tokens: int = 64) -> str:
        """Quick medical Q&A with minimal token usage."""
        return self.chat(
            prompt=question,
            max_new_tokens=max_tokens,
            temperature=0.3,  # Lower temperature for more focused medical answers
            context_length=256,  # Shorter context for speed
            is_medical=True
        )
    
    def detailed_medical_explanation(self, question: str, max_tokens: int = 256) -> str:
        """Detailed medical explanation with more tokens."""
        return self.chat(
            prompt=question,
            max_new_tokens=max_tokens,
            temperature=0.5,
            context_length=512,
            is_medical=True
        )
    
    def general_chat(self, prompt: str, max_tokens: int = 128) -> str:
        """General purpose chat without medical formatting."""
        return self.chat(
            prompt=prompt,
            max_new_tokens=max_tokens,
            temperature=0.7,
            context_length=512,
            is_medical=False
        )

class ConversationManager:
    """Manage conversation history with context length limits."""
    
    def __init__(self, max_history: int = 5):
        self.history = []
        self.max_history = max_history
    
    def add_exchange(self, question: str, answer: str):
        """Add a Q&A exchange to history."""
        self.history.append({"question": question, "answer": answer})
        
        # Keep only recent history
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
    
    def get_context(self) -> str:
        """Get conversation context as a string."""
        if not self.history:
            return ""
        
        context_parts = []
        for exchange in self.history:
            context_parts.append(f"Previous Q: {exchange['question']}")
            context_parts.append(f"Previous A: {exchange['answer']}")
        
        return "\n".join(context_parts)
    
    def clear_history(self):
        """Clear conversation history."""
        self.history = []
        print("🧹 Conversation history cleared")

# Utility functions
def estimate_tokens(text: str, tokenizer) -> int:
    """Estimate token count for a given text."""
    return len(tokenizer.encode(text))

def optimize_prompt_length(prompt: str, tokenizer, max_length: int = 400) -> str:
    """Optimize prompt length to fit within token limits."""
    tokens = tokenizer.encode(prompt)
    if len(tokens) <= max_length:
        return prompt
    
    # Truncate from the beginning, keeping the most recent context
    truncated_tokens = tokens[-max_length:]
    return tokenizer.decode(truncated_tokens, skip_special_tokens=True)

# Pre-defined medical templates
MEDICAL_TEMPLATES = {
    "symptom_checker": """You are a medical symptom information assistant. For the symptom described, provide:
1. Possible common causes
2. When to seek immediate medical care
3. General recommendations

Remember: This is for information only, not diagnosis.

Symptom: {question}

Response:""",

    "medication_info": """You are a medication information assistant. For the medication asked about, provide:
1. General purpose/use
2. Common side effects to be aware of
3. Important safety reminders

Always advise consulting healthcare providers for specific medical advice.

Question: {question}

Response:""",

    "health_education": """You are a health education assistant. Provide clear, accurate information about:
{question}

Include practical tips and when to consult healthcare professionals.

Response:"""
}

if __name__ == "__main__":
    print("MedBot Inference Engine module loaded successfully!")
    print("Available templates:", list(MEDICAL_TEMPLATES.keys()))
