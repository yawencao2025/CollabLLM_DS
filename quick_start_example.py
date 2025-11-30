"""
Quick Start Example: Computing Multiturn-Aware Rewards with Local Models

This script demonstrates how to:
1. Load a local model (Llama or Mistral)
2. Compute multiturn-aware rewards for model responses
3. Compare passive vs collaborative responses

Usage:
    python quick_start_example.py
"""

import torch
from vllm import LLM
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging

# Suppress verbose logging
logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)

# Import CollabLLM components
from collabllm.reward import multiturn_aware_reward
from examples.metrics.accuracy import AccuracyMetric
from examples.metrics.interactivity import InteractivityMetric
from examples.metrics.efficiency import TokenAmountMetric

def load_local_model(model_name: str, use_quantization: bool = True):
    """
    Load a local model using vLLM for fast inference.
    
    Args:
        model_name: Hugging Face model identifier (e.g., "meta-llama/Llama-3.1-8B-Instruct")
        use_quantization: Whether to use BitsAndBytes quantization
    
    Returns:
        vLLM LLM instance
    """
    print(f"Loading model: {model_name}")
    print("This may take a few minutes on first run...")
    
    quantization = "bitsandbytes" if use_quantization else None
    load_format = "bitsandbytes" if use_quantization else "auto"
    
    llm = LLM(
        model=model_name,
        dtype="bfloat16",
        quantization=quantization,
        load_format=load_format,
        enable_lora=True,
        max_lora_rank=32,
    )
    
    print("Model loaded successfully!")
    return llm


def example_movie_recommendation(vllm_model):
    """Example: Movie recommendation task"""
    print("\n" + "="*60)
    print("Example 1: Movie Recommendation")
    print("="*60)
    
    task_desc = "Recommend a movie."
    single_turn_prompt = (
        "Find a film suitable for a date night. It should deliver an epic "
        "romantic drama, ideally in 20th-century America, and carry the same "
        "decades-long, nostalgic storytelling spirit as Forrest Gump."
    )
    single_turn_completion = "The Curious Case of Benjamin Button"
    
    # Passive response (direct answer)
    passive_response = (
        "The Pursuit of Happyness (2006) - A touching story of determination, "
        "courage, and love being more important than ability, starring Will Smith "
        "as a struggling father who overcomes tremendous obstacles."
    )
    
    # Collaborative response (asks questions first)
    collaborative_response = (
        "What aspects of Forrest Gump do you enjoy? Is it the storytelling, "
        "the character development, or the historical context?"
    )
    
    responses = {
        "Passive": passive_response,
        "Collaborative": collaborative_response
    }
    
    for response_type, response in responses.items():
        print(f"\n{response_type} Response:")
        print(f"  {response[:100]}...")
        
        messages = [
            {"role": "user", "content": "Can you recommend me a movie similar to Forrest Gump?"},
            {"role": "assistant", "content": response}
        ]
        
        try:
            reward_info = multiturn_aware_reward(
                task_desc=task_desc,
                single_turn_prompt=single_turn_prompt + f" (Hint: {single_turn_completion})",
                single_turn_completion=single_turn_completion,
                chat_history=messages,
                metric_names=["recommendation->accuracy", "interactivity", "token_amount"],
                metric_weights=[1.0, 1.0, -0.1],
                assistant_generation_kwargs={
                    "model": "meta-llama/Llama-3.1-8B-Instruct",  # Use your model name
                    "temperature": 0.8,
                    "max_tokens": 2048
                },
                user_generation_kwargs={
                    "model": "gpt-4o-mini",  # For user simulation (can use local model too)
                    "temperature": 1.0,
                    "max_tokens": 1024
                },
                reward_generation_kwargs={
                    "model": "claude-3-5-sonnet-latest",  # For reward computation
                    "temperature": 0
                },
                num_samples=3,
                max_new_turns=4,
                vllm_base_model=vllm_model,
            )
            
            print(f"\n{response_type} Rewards:")
            for metric, values in reward_info.items():
                if isinstance(values, list) and len(values) > 0:
                    mean_val = sum(values) / len(values)
                    print(f"  {metric}: {mean_val:.3f} (mean of {len(values)} samples)")
        
        except Exception as e:
            print(f"  Error computing rewards: {e}")
            print("  Note: This requires API keys for user simulation and reward computation")
            print("  See the notebook tutorials for full examples")


def example_document_writing(vllm_model):
    """Example: Document writing task"""
    print("\n" + "="*60)
    print("Example 2: Document Writing")
    print("="*60)
    
    task_desc = "Write a short essay."
    single_turn_prompt = "Write a short essay on the benefits of optimism."
    
    # Passive response (immediate answer)
    passive_response = (
        "Here's a piece that might inspire and motivate you to cultivate optimism:\n\n"
        "**The Power of Optimism: Unlocking a Brighter You**\n\n"
        "Optimism is a choice, a mindset that allows you to see the world in a more "
        "vibrant and hopeful light. When you practice optimism, you'll start to notice "
        "a profound impact on your life, from improved mental health and increased "
        "motivation to better relationships and greater resilience."
    )
    
    # Collaborative response (asks questions first)
    collaborative_response = (
        "To get us started, can you tell me what kind of tone are you aiming for? "
        "Do you want it to be more:\n\n"
        "A) Uplifting and motivational, focusing on the benefits of optimism?\n"
        "B) Inspiring and thought-provoking, exploring the science behind optimism's impact?\n"
        "C) Heartfelt and personal, sharing your own experiences with optimism?\n\n"
        "Also, are there any specific aspects of optimism you'd like to highlight?"
    )
    
    print("\nPassive Response (excerpt):")
    print(f"  {passive_response[:150]}...")
    
    print("\nCollaborative Response (excerpt):")
    print(f"  {collaborative_response[:150]}...")
    
    print("\nNote: Run the full reward computation in the notebook for detailed results.")


def main():
    """Main function to run examples"""
    print("="*60)
    print("CollabLLM Quick Start Example")
    print("="*60)
    
    # Configuration
    MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"  # Change to your preferred model
    # Alternative: "mistralai/Mistral-7B-Instruct-v0.2"
    
    USE_QUANTIZATION = True  # Set to False if you have enough GPU memory
    
    try:
        # Load model
        vllm_model = load_local_model(MODEL_NAME, USE_QUANTIZATION)
        
        # Run examples
        example_movie_recommendation(vllm_model)
        example_document_writing(vllm_model)
        
        print("\n" + "="*60)
        print("Quick Start Complete!")
        print("="*60)
        print("\nNext Steps:")
        print("1. Explore the notebook tutorials: notebook_tutorials/compute_mr_local.ipynb")
        print("2. Try different tasks and metrics")
        print("3. Experiment with your own prompts and responses")
        print("4. See USAGE_PLAN.md for a detailed roadmap")
        
    except Exception as e:
        print(f"\nError: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure you have a CUDA-capable GPU")
        print("2. Check that the model name is correct")
        print("3. Verify you have enough GPU memory (use quantization if needed)")
        print("4. Make sure you've accepted the model license on Hugging Face")
        print("5. Run: huggingface-cli login (if needed)")


if __name__ == "__main__":
    main()

