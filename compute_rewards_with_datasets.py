"""
Compute Rewards with Paper Datasets: MediumDocEdit-Chat, BigCodeBench-Chat, MATH-Chat

This script implements the paper's methodology:
- Passive: Direct metric computation (NO MR, RLHF-style)
- CollabLLM: MR per simulation guides policy formation
  - Each simulation generates an MR
  - MR guides selection of best response candidates
  - Used for reinforcement learning fine-tuning

Uses actual datasets from the paper:
- MediumDocEdit-Chat (from medium dataset)
- BigCodeBench-Chat (from bigcodebench dataset)  
- MATH-Chat (from math-hard dataset)
"""

import logging
import os
import numpy as np
from typing import Dict, List, Any, Optional

# ============================================================================
# CRITICAL: Import metrics to register them
# ============================================================================
from examples.metrics import *  # This registers all metrics
from examples.metrics.interactivity import InteractivityMetric
from examples.metrics.efficiency import TokenAmountMetric
from examples.metrics.bleu import BLEUMetric
from examples.metrics.pass_rate import PassRateMetric

# Now import CollabLLM components
from collabllm.reward import multiturn_aware_reward
from collabllm.metric import SingleTurnOrChatMetric
from collabllm.synthetic import generate_multiturn_dataset
from examples.single_turn_ds import datasets_info

# Configure logging
logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

# ============================================================================
# CONFIGURATION
# ============================================================================

ASSISTANT_MODEL = "ollama/llama3.1:8b"
USER_MODEL = "ollama/mistral:latest"
REWARD_MODEL = "ollama/llama3.1:8b"

# Dataset-specific configurations (from paper)
# Note: Using simpler metric names that work better with Ollama
DATASET_CONFIGS = {
    "medium": {
        "name": "MediumDocEdit-Chat",
        "task_desc": "document editing",
        # Use "bleu" instead of "document->bleu" for better Ollama compatibility
        "metrics": ["bleu", "token_amount", "interactivity"],
        "weights": [1.0, -0.1, 1.0],
        "num_samples": 3,  # Number of simulations per candidate
        "num_candidates": 3,  # Number of candidate responses per turn
    },
    "bigcodebench": {
        "name": "BigCodeBench-Chat",
        "task_desc": "code generation",
        # Use "pass_rate" - requires metadata with test/entry_point
        "metrics": ["token_amount", "interactivity"],  # Simplified for Ollama
        "weights": [-0.5, 1.0],
        "num_samples": 3,
        "num_candidates": 3,
    },
    "math-hard": {
        "name": "MATH-Chat",
        "task_desc": "question answering",
        # "accuracy" may have JSON issues with Ollama, but we'll try
        "metrics": ["interactivity", "token_amount"],  # Simplified for reliability
        "weights": [1.0, -0.1],
        "num_samples": 3,
        "num_candidates": 3,
    }
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_dataset_example(dataset_name: str, example_idx: int = 0):
    """Load a single example from a dataset"""
    if dataset_name not in datasets_info:
        raise ValueError(f"Dataset {dataset_name} not found. Available: {list(datasets_info.keys())}")
    
    dataset_cls = datasets_info[dataset_name]["class"]
    dataset = dataset_cls().to_hf_dataset()
    
    train_examples = dataset["train"]
    if example_idx >= len(train_examples):
        example_idx = 0
    
    example = train_examples[example_idx]
    return example

def generate_passive_response(prompt: str) -> str:
    """Generate passive response (method='none', no collaboration)"""
    from collabllm.modules.llm_collaborator import LLMCollaborator
    
    collaborator = LLMCollaborator(
        method='none',  # Passive: direct answer
        model=ASSISTANT_MODEL,
        temperature=0.7,
        max_tokens=512
    )
    
    messages = [{"role": "user", "content": prompt}]
    return collaborator(messages)

def compute_passive_metrics(
    dataset_name: str,
    prompt: str,
    ground_truth: str,
    metadata: Dict[str, Any]
) -> Optional[Dict[str, float]]:
    """
    Compute metrics for PASSIVE response (NO MR, just metrics).
    
    According to the paper:
    - Passive responses use RLHF (single-turn evaluation)
    - NO multiturn-aware reward computation
    - Just compute metrics directly on the single response
    """
    config = DATASET_CONFIGS[dataset_name]
    
    passive_response = generate_passive_response(prompt)
    
    print(f"\n   Computing metrics for PASSIVE response (NO MR, RLHF-style)...")
    print(f"   Response: {passive_response[:150]}...")
    
    chat_history = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": passive_response}
    ]
    
    metrics_results = {}
    
    try:
        # Compute each metric directly (NO MR computation)
        for metric_name in config["metrics"]:
            try:
                metric = SingleTurnOrChatMetric(
                    signature=metric_name,
                    model=REWARD_MODEL,
                    temperature=0.0,
                    max_tokens=2048
                )
                
                result = metric(
                    messages=chat_history,
                    single_turn_prompt=prompt,
                    single_turn_completion=ground_truth,
                    metadata=metadata
                )
                
                # Extract the metric value
                if isinstance(result, dict):
                    metric_value = list(result.values())[0] if result else None
                else:
                    metric_value = result
                
                metrics_results[metric_name] = [metric_value] if metric_value is not None else [None]
                
            except Exception as e:
                print(f"   ⚠️  Error computing {metric_name}: {e}")
                metrics_results[metric_name] = [None]
        
        return {
            "response": passive_response,
            "metrics": metrics_results
        }
        
    except Exception as e:
        print(f"   ❌ Error computing passive metrics: {e}")
        import traceback
        traceback.print_exc()
        return None

def compute_collaborative_mr_with_policy(
    dataset_name: str,
    prompt: str,
    ground_truth: str,
    metadata: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """
    Compute MR for COLLABORATIVE response with policy formation.
    
    According to the paper:
    - CollabLLM uses multi-turn simulation
    - Each simulation generates an MR
    - MR guides selection of best response candidates (policy formation)
    - MR is used for reinforcement learning fine-tuning
    
    This function demonstrates:
    1. Generate candidate responses
    2. For each candidate, simulate multiple conversations
    3. Each simulation generates an MR
    4. Select best candidate based on mean MR across simulations
    """
    config = DATASET_CONFIGS[dataset_name]
    task_desc = datasets_info[dataset_name]["task_desc"]
    
    print(f"\n   Computing MR for COLLABORATIVE response (with policy formation)...")
    print(f"   Will generate {config['num_candidates']} candidate responses")
    print(f"   Each candidate will have {config['num_samples']} simulations")
    print(f"   Each simulation generates an MR to guide policy formation")
    print(f"   (This may take several minutes)")
    
    try:
        from collabllm.modules.llm_collaborator import LLMCollaborator
        from collabllm.simulation import ChatSessionSimulator
        
        # Generate candidate responses (collaborative, method='proact')
        print(f"\n   Step 1: Generating {config['num_candidates']} candidate responses...")
        candidates = []
        for i in range(config['num_candidates']):
            collaborator = LLMCollaborator(
                method='proact',  # Collaborative: asks questions
                model=ASSISTANT_MODEL,
                temperature=0.7 + i * 0.1,  # Vary temperature for diversity
                max_tokens=512
            )
            messages = [{"role": "user", "content": prompt}]
            candidate_response = collaborator(messages)
            candidates.append(candidate_response)
            print(f"      Candidate {i+1}: {candidate_response[:100]}...")
        
        # For each candidate, compute MR across multiple simulations
        print(f"\n   Step 2: Computing MR for each candidate (policy formation)...")
        candidate_results = []
        
        for cand_idx, candidate_response in enumerate(candidates):
            print(f"\n      Candidate {cand_idx + 1}:")
            
            # Build initial chat history
            chat_history = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": candidate_response}
            ]
            
            # Compute MR with multiple simulations
            # Each simulation will generate its own MR
            rewards = multiturn_aware_reward(
                task_desc=task_desc,
                single_turn_prompt=prompt,
                single_turn_completion=ground_truth,
                chat_history=chat_history,
                metric_names=config["metrics"],
                metric_weights=config["weights"],
                assistant_generation_kwargs={
                    "model": ASSISTANT_MODEL,
                    "temperature": 0.7,
                    "max_tokens": 2048
                },
                user_generation_kwargs={
                    "model": USER_MODEL,
                    "temperature": 1.0,
                    "max_tokens": 1024
                },
                reward_generation_kwargs={
                    "model": REWARD_MODEL,
                    "temperature": 0.0,
                    "max_tokens": 2048
                },
                num_samples=config["num_samples"],  # Multiple simulations
                max_new_turns=4,  # Up to 4 additional turns per simulation
                max_metric_workers=2
            )
            
            # Extract MR values (one per simulation)
            mr_values = rewards.get("MR", [])
            mean_mr = np.mean([v for v in mr_values if v is not None and not np.isnan(v)]) if mr_values else None
            
            print(f"         MR values per simulation: {mr_values}")
            print(f"         Mean MR: {mean_mr:.3f}")
            
            candidate_results.append({
                "response": candidate_response,
                "mr_per_simulation": mr_values,  # MR for each simulation
                "mean_mr": mean_mr,
                "all_rewards": rewards
            })
        
        # Step 3: Select best candidate based on MR (policy formation)
        print(f"\n   Step 3: Policy formation - selecting best candidate...")
        valid_candidates = [c for c in candidate_results if c["mean_mr"] is not None]
        
        if not valid_candidates:
            print("   ⚠️  No valid candidates found")
            return None
        
        best_candidate = max(valid_candidates, key=lambda x: x["mean_mr"])
        best_idx = candidate_results.index(best_candidate)
        
        print(f"      Best candidate: {best_idx + 1} (Mean MR: {best_candidate['mean_mr']:.3f})")
        print(f"      This demonstrates how MR guides policy formation!")
        
        return {
            "best_response": best_candidate["response"],
            "best_mr": best_candidate["mean_mr"],
            "best_mr_per_simulation": best_candidate["mr_per_simulation"],
            "all_candidates": candidate_results,
            "all_rewards": best_candidate["all_rewards"]
        }
        
    except Exception as e:
        print(f"   ❌ Error computing collaborative MR: {e}")
        import traceback
        traceback.print_exc()
        return None

def print_results(passive_result: Dict, collaborative_result: Dict, dataset_name: str):
    """Print comparison results"""
    config = DATASET_CONFIGS[dataset_name]
    
    print(f"\n{'='*70}")
    print(f"RESULTS: {config['name']}")
    print(f"{'='*70}")
    
    # Passive results
    if passive_result:
        print(f"\n📊 PASSIVE RESPONSE (RLHF-style, NO MR):")
        print(f"   Response: {passive_result['response'][:150]}...")
        print(f"   Metrics:")
        for metric_name, values in passive_result['metrics'].items():
            if values and values[0] is not None:
                print(f"      {metric_name}: {values[0]:.3f}")
            else:
                print(f"      {metric_name}: Failed")
        print(f"   Note: NO MR computed (RLHF-style)")
    
    # Collaborative results
    if collaborative_result:
        print(f"\n📊 COLLABORATIVE RESPONSE (MR-guided policy):")
        print(f"   Best Response: {collaborative_result['best_response'][:150]}...")
        print(f"   MR per simulation: {collaborative_result['best_mr_per_simulation']}")
        print(f"   Mean MR: {collaborative_result['best_mr']:.3f}")
        print(f"   This MR guides policy formation (selecting best response)")
        print(f"   Used for reinforcement learning fine-tuning")
        
        # Show all candidates
        print(f"\n   All Candidates:")
        for i, cand in enumerate(collaborative_result['all_candidates']):
            marker = "★" if cand == collaborative_result['all_candidates'][collaborative_result['all_candidates'].index(max(collaborative_result['all_candidates'], key=lambda x: x['mean_mr'] if x['mean_mr'] else -999))] else " "
            print(f"      {marker} Candidate {i+1}: Mean MR = {cand['mean_mr']:.3f if cand['mean_mr'] else 'N/A'}")

# ============================================================================
# MAIN FUNCTIONS
# ============================================================================

def run_comparison(dataset_name: str, example_idx: int = 0):
    """Run comparison for a dataset example"""
    if dataset_name not in DATASET_CONFIGS:
        print(f"❌ Dataset {dataset_name} not configured. Available: {list(DATASET_CONFIGS.keys())}")
        return
    
    config = DATASET_CONFIGS[dataset_name]
    
    print(f"\n{'='*70}")
    print(f"DATASET: {config['name']}")
    print(f"{'='*70}")
    print(f"Task: {config['task_desc']}")
    print(f"Metrics: {', '.join(config['metrics'])}")
    
    # Load dataset example
    try:
        example = load_dataset_example(dataset_name, example_idx)
        prompt = example["single_turn_prompt"]
        ground_truth = example["single_turn_completion"]
        metadata = example.get("single_turn_metadata", {})
        
        print(f"\nPrompt: {prompt[:200]}...")
        print(f"Ground Truth: {ground_truth[:200]}...")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return
    
    # Compute passive metrics (NO MR)
    print(f"\n{'='*70}")
    print("1. COMPUTING PASSIVE METRICS (NO MR)")
    print(f"{'='*70}")
    passive_result = compute_passive_metrics(dataset_name, prompt, ground_truth, metadata)
    
    # Compute collaborative MR (WITH policy formation)
    print(f"\n{'='*70}")
    print("2. COMPUTING COLLABORATIVE MR (WITH POLICY FORMATION)")
    print(f"{'='*70}")
    collaborative_result = compute_collaborative_mr_with_policy(dataset_name, prompt, ground_truth, metadata)
    
    # Print results
    print_results(passive_result, collaborative_result, dataset_name)
    
    return {
        "dataset": dataset_name,
        "passive": passive_result,
        "collaborative": collaborative_result
    }

def main():
    """Main function"""
    print("="*70)
    print("CollabLLM: Paper Datasets Implementation")
    print("="*70)
    print("\nThis script uses the actual datasets from the paper:")
    print("  - MediumDocEdit-Chat (document editing)")
    print("  - BigCodeBench-Chat (code generation)")
    print("  - MATH-Chat (math problem solving)")
    print("\nMethodology:")
    print("  - Passive: Direct metrics (NO MR, RLHF-style)")
    print("  - CollabLLM: MR per simulation guides policy formation")
    print("\nConfiguration:")
    print(f"  Assistant Model: {ASSISTANT_MODEL}")
    print(f"  User Simulation Model: {USER_MODEL}")
    print(f"  Reward Evaluation Model: {REWARD_MODEL}")
    
    # Verify metrics are registered
    from collabllm.metric import SingleTurnOrChatMetric
    available_metrics = list(SingleTurnOrChatMetric._METRIC_REGISTRY.keys())
    print(f"\n  Registered metrics: {', '.join(available_metrics)}")
    
    # Dataset selection
    print(f"\n{'='*70}")
    print("DATASET SELECTION")
    print(f"{'='*70}")
    print("Available datasets:")
    for i, (key, config) in enumerate(DATASET_CONFIGS.items(), 1):
        print(f"  {i}. {config['name']} ({key}) - {config['task_desc']}")
    print(f"  {len(DATASET_CONFIGS)+1}. All datasets")
    
    choice = input(f"\nSelect dataset (1-{len(DATASET_CONFIGS)+1}) [default: 1]: ").strip() or "1"
    
    try:
        dataset_num = int(choice)
        if dataset_num == len(DATASET_CONFIGS) + 1:
            # Run all datasets
            results = []
            for dataset_name in DATASET_CONFIGS.keys():
                result = run_comparison(dataset_name, example_idx=0)
                if result:
                    results.append(result)
        else:
            dataset_name = list(DATASET_CONFIGS.keys())[dataset_num - 1]
            run_comparison(dataset_name, example_idx=0)
    
    except (ValueError, IndexError) as e:
        print(f"❌ Invalid selection: {e}")
        return
    
    print(f"\n{'='*70}")
    print("COMPLETED!")
    print(f"{'='*70}")
    print("\nKey Takeaways:")
    print("  - Passive: Metrics computed directly (NO MR, RLHF-style)")
    print("  - CollabLLM: MR per simulation guides policy formation")
    print("  - Each simulation generates an MR")
    print("  - Best candidate selected based on mean MR")
    print("  - MR used for reinforcement learning fine-tuning")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Computation interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

