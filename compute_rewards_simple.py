"""
Compute Multiturn-Aware Rewards: Simple Version (Works Better with Ollama)

This version:
- Uses metrics that work reliably with Ollama (interactivity, token_amount, bleu)
- Avoids accuracy metric (requires JSON parsing that Ollama struggles with)
- Correct methodology: passive=no sim, collabLLM=with sim
- Better error handling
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

# Now import CollabLLM components
from collabllm.reward import multiturn_aware_reward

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

# ============================================================================
# TASK DEFINITIONS (Using metrics that work well with Ollama)
# ============================================================================

TASKS = {
    "question_answering": {
        "task_desc": "Answer questions accurately and helpfully",
        "prompt": "What is machine learning? Explain it in simple terms.",
        "ground_truth": "Machine learning is a subset of AI that enables computers to learn from data without explicit programming.",
        # Using metrics that work reliably with Ollama
        "metrics": ["interactivity", "token_amount"],  # Removed accuracy (JSON issues)
        "weights": [1.0, -0.1]
    },
    "document_writing": {
        "task_desc": "Help write and edit documents collaboratively",
        "prompt": "Help me write a short essay about the benefits of exercise.",
        "ground_truth": "Exercise provides numerous benefits including improved physical health, mental well-being, and increased energy levels.",
        "metrics": ["interactivity", "token_amount", "bleu"],
        "weights": [1.0, -0.1, 1.0]
    },
    "movie_recommendation": {
        "task_desc": "Recommend movies based on user preferences",
        "prompt": "Can you recommend a movie similar to The Matrix?",
        "ground_truth": "Movies similar to The Matrix include: Inception, Blade Runner 2049, Ex Machina, and The Terminator.",
        "metrics": ["interactivity", "token_amount"],  # Removed accuracy (JSON issues)
        "weights": [1.0, -0.1]
    }
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def generate_initial_response(prompt: str, method: str = 'none') -> str:
    """Generate initial response (passive or collaborative)"""
    from collabllm.modules.llm_collaborator import LLMCollaborator
    
    collaborator = LLMCollaborator(
        method=method,
        model=ASSISTANT_MODEL,
        temperature=0.7,
        max_tokens=300
    )
    
    messages = [{"role": "user", "content": prompt}]
    return collaborator(messages)

def compute_passive_rewards(
    task_key: str,
    passive_response: str
) -> Optional[Dict[str, Any]]:
    """
    Compute rewards for PASSIVE response (single-turn, no simulation).
    Methodology: RLHF-style, direct evaluation.
    """
    task = TASKS[task_key]
    
    chat_history = [
        {"role": "user", "content": task["prompt"]},
        {"role": "assistant", "content": passive_response}
    ]
    
    print(f"\n   Computing rewards for PASSIVE response...")
    print(f"   Methodology: Single-turn evaluation (no simulation)")
    print(f"   Response: {passive_response[:100]}...")
    
    try:
        rewards = multiturn_aware_reward(
            task_desc=task["task_desc"],
            single_turn_prompt=task["prompt"],
            single_turn_completion=task["ground_truth"],
            chat_history=chat_history,
            metric_names=task["metrics"],
            metric_weights=task["weights"],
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
            num_samples=1,  # Single evaluation (no simulation)
            max_new_turns=0,  # NO simulation - just evaluate existing chat
            max_metric_workers=2
        )
        
        return rewards
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None

def compute_collaborative_rewards(
    task_key: str,
    collaborative_response: str
) -> Optional[Dict[str, Any]]:
    """
    Compute rewards for COLLABORATIVE response (multi-turn simulation with MR).
    Methodology: Multi-turn simulation, MR computation.
    """
    task = TASKS[task_key]
    
    chat_history = [
        {"role": "user", "content": task["prompt"]},
        {"role": "assistant", "content": collaborative_response}
    ]
    
    print(f"\n   Computing rewards for COLLABORATIVE response...")
    print(f"   Methodology: Multi-turn simulation with MR")
    print(f"   Will simulate {3} conversations with up to {4} turns each")
    print(f"   Initial response: {collaborative_response[:100]}...")
    print(f"   (This may take a few minutes)")
    
    try:
        rewards = multiturn_aware_reward(
            task_desc=task["task_desc"],
            single_turn_prompt=task["prompt"],
            single_turn_completion=task["ground_truth"],
            chat_history=chat_history,
            metric_names=task["metrics"],
            metric_weights=task["weights"],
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
            num_samples=3,  # Simulate 3 conversations
            max_new_turns=4,  # Up to 4 additional turns
            max_metric_workers=2
        )
        
        return rewards
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None

def print_reward_summary(rewards: Dict[str, List[float]], response_type: str):
    """Print a formatted summary of rewards"""
    if rewards is None:
        print(f"\n   ❌ Could not compute rewards for {response_type}")
        return
    
    print(f"\n   📊 {response_type.upper()} RESPONSE METRICS:")
    print(f"   {'-'*60}")
    
    for metric_name, values in rewards.items():
        if isinstance(values, list) and len(values) > 0:
            valid_values = [v for v in values if v is not None and not np.isnan(v)]
            if len(valid_values) > 0:
                mean_val = np.mean(valid_values)
                std_val = np.std(valid_values) if len(valid_values) > 1 else 0.0
                print(f"   {metric_name:25s}: {mean_val:6.3f} ± {std_val:.3f} (n={len(valid_values)})")
            else:
                print(f"   {metric_name:25s}: ⚠️  All values invalid")
        else:
            print(f"   {metric_name:25s}: ❌ Failed")
    
    print(f"   {'-'*60}")

def compare_rewards(passive_rewards: Dict, collaborative_rewards: Dict):
    """Compare passive and collaborative rewards"""
    print(f"\n{'='*70}")
    print("COMPARISON: Passive (RLHF) vs CollabLLM (MR)")
    print(f"{'='*70}")
    print("\nMethodology:")
    print("  - Passive: Single-turn evaluation (no simulation)")
    print("  - CollabLLM: Multi-turn simulation with MR computation")
    
    if passive_rewards is None or collaborative_rewards is None:
        print("\n⚠️  Cannot compare - one or both failed")
        return
    
    print(f"\n{'Metric':<25} {'Passive (RLHF)':<18} {'CollabLLM (MR)':<18} {'Difference':<15}")
    print(f"{'-'*76}")
    
    all_metrics = set(passive_rewards.keys()) | set(collaborative_rewards.keys())
    all_metrics.discard("MR")
    
    for metric in sorted(all_metrics):
        if metric in passive_rewards and metric in collaborative_rewards:
            passive_vals = passive_rewards[metric]
            collab_vals = collaborative_rewards[metric]
            
            if isinstance(passive_vals, list) and isinstance(collab_vals, list):
                passive_valid = [v for v in passive_vals if v is not None and not np.isnan(v)]
                collab_valid = [v for v in collab_vals if v is not None and not np.isnan(v)]
                
                if len(passive_valid) > 0 and len(collab_valid) > 0:
                    passive_mean = np.mean(passive_valid)
                    collab_mean = np.mean(collab_valid)
                    diff = collab_mean - passive_mean
                    
                    print(f"{metric:<25} {passive_mean:7.3f}            {collab_mean:7.3f}            {diff:+7.3f}")
    
    # Compare MR
    if "MR" in passive_rewards and "MR" in collaborative_rewards:
        passive_mr_vals = [v for v in passive_rewards["MR"] if v is not None and not np.isnan(v)]
        collab_mr_vals = [v for v in collaborative_rewards["MR"] if v is not None and not np.isnan(v)]
        
        if len(passive_mr_vals) > 0 and len(collab_mr_vals) > 0:
            passive_mr = np.mean(passive_mr_vals)
            collab_mr = np.mean(collab_mr_vals)
            improvement = collab_mr - passive_mr
            
            print(f"\n{'MR (Multiturn-aware Reward)':<25} {passive_mr:7.3f}            {collab_mr:7.3f}            {improvement:+7.3f}")
            
            if improvement > 0:
                print(f"\n✅ CollabLLM has HIGHER MR by {improvement:.3f}")
                print(f"   CollabLLM's collaborative approach is better for this task!")
            elif improvement < 0:
                print(f"\n⚠️  Passive has HIGHER MR by {abs(improvement):.3f}")
            else:
                print(f"\n➖ Both have similar MR")

# ============================================================================
# MAIN FUNCTIONS
# ============================================================================

def run_full_comparison(task_key: str):
    """Run full comparison for a task"""
    task = TASKS[task_key]
    
    print(f"\n{'='*70}")
    print(f"TASK: {task_key.replace('_', ' ').title()}")
    print(f"{'='*70}")
    print(f"Task Description: {task['task_desc']}")
    print(f"Prompt: {task['prompt']}")
    print(f"Ground Truth: {task['ground_truth']}")
    print(f"Metrics: {', '.join(task['metrics'])}")
    print(f"\nNote: Using metrics that work reliably with Ollama")
    print(f"      (interactivity, token_amount, bleu)")
    
    # Generate passive response
    print(f"\n{'='*70}")
    print("1. GENERATING PASSIVE RESPONSE")
    print(f"{'='*70}")
    
    try:
        passive_response = generate_initial_response(task["prompt"], method='none')
        print(f"   ✅ Generated passive response")
        print(f"   Response: {passive_response[:200]}...")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return
    
    # Generate collaborative response
    print(f"\n{'='*70}")
    print("2. GENERATING COLLABORATIVE RESPONSE (CollabLLM)")
    print(f"{'='*70}")
    
    try:
        collaborative_response = generate_initial_response(task["prompt"], method='proact')
        print(f"   ✅ Generated collaborative response")
        print(f"   Response: {collaborative_response[:200]}...")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return
    
    # Compute rewards for passive (NO simulation)
    print(f"\n{'='*70}")
    print("3. COMPUTING REWARDS FOR PASSIVE RESPONSE")
    print(f"{'='*70}")
    print("   Methodology: Single-turn evaluation (RLHF-style)")
    print("   - NO multi-turn simulation")
    print("   - Direct evaluation of the single response")
    
    passive_rewards = compute_passive_rewards(task_key, passive_response)
    print_reward_summary(passive_rewards, "passive")
    
    # Compute rewards for collaborative (WITH simulation)
    print(f"\n{'='*70}")
    print("4. COMPUTING REWARDS FOR COLLABORATIVE RESPONSE (CollabLLM)")
    print(f"{'='*70}")
    print("   Methodology: Multi-turn simulation with MR")
    print("   - Simulates 3 conversation continuations")
    print("   - Up to 4 additional turns per conversation")
    print("   - (This may take a few minutes)")
    
    collaborative_rewards = compute_collaborative_rewards(task_key, collaborative_response)
    print_reward_summary(collaborative_rewards, "collaborative")
    
    # Compare results
    compare_rewards(passive_rewards, collaborative_rewards)
    
    return {
        "task": task_key,
        "passive_response": passive_response,
        "collaborative_response": collaborative_response,
        "passive_rewards": passive_rewards,
        "collaborative_rewards": collaborative_rewards
    }

def main():
    """Main function"""
    print("="*70)
    print("CollabLLM: Passive vs Collaborative Comparison")
    print("="*70)
    print("\nMethodology (based on paper):")
    print("  - Passive: Single-turn evaluation (RLHF-style, no simulation)")
    print("  - CollabLLM: Multi-turn simulation with MR computation")
    print("\nConfiguration:")
    print(f"  Assistant Model: {ASSISTANT_MODEL}")
    print(f"  User Simulation Model: {USER_MODEL}")
    print(f"  Reward Evaluation Model: {REWARD_MODEL}")
    print(f"\n  Note: Using metrics that work reliably with Ollama")
    print(f"        (interactivity, token_amount, bleu)")
    print(f"        Accuracy metric skipped due to JSON parsing issues")
    
    # Verify metrics are registered
    from collabllm.metric import SingleTurnOrChatMetric
    available_metrics = list(SingleTurnOrChatMetric._METRIC_REGISTRY.keys())
    print(f"\n  Registered metrics: {', '.join(available_metrics)}")
    
    if not available_metrics:
        print("\n❌ ERROR: No metrics registered!")
        return
    
    # Task selection
    print(f"\n{'='*70}")
    print("TASK SELECTION")
    print(f"{'='*70}")
    print("Available tasks:")
    for i, (key, task) in enumerate(TASKS.items(), 1):
        print(f"  {i}. {key.replace('_', ' ').title()} - {task['task_desc']}")
    print(f"  {len(TASKS)+1}. All tasks")
    
    choice = input(f"\nSelect task (1-{len(TASKS)+1}) [default: 1]: ").strip() or "1"
    
    try:
        task_num = int(choice)
        if task_num == len(TASKS) + 1:
            results = []
            for task_key in TASKS.keys():
                result = run_full_comparison(task_key)
                if result:
                    results.append(result)
            
            # Final summary
            print(f"\n{'='*70}")
            print("FINAL SUMMARY ACROSS ALL TASKS")
            print(f"{'='*70}")
            
            for result in results:
                task_name = result['task'].replace('_', ' ').title()
                if result['passive_rewards'] and result['collaborative_rewards']:
                    passive_mr_vals = [v for v in result['passive_rewards']['MR'] if v is not None and not np.isnan(v)]
                    collab_mr_vals = [v for v in result['collaborative_rewards']['MR'] if v is not None and not np.isnan(v)]
                    
                    if len(passive_mr_vals) > 0 and len(collab_mr_vals) > 0:
                        passive_mr = np.mean(passive_mr_vals)
                        collab_mr = np.mean(collab_mr_vals)
                        improvement = collab_mr - passive_mr
                        
                        print(f"\n{task_name}:")
                        print(f"  Passive MR (RLHF): {passive_mr:.3f}")
                        print(f"  CollabLLM MR: {collab_mr:.3f}")
                        print(f"  Improvement: {improvement:+.3f}")
        
        else:
            task_key = list(TASKS.keys())[task_num - 1]
            run_full_comparison(task_key)
    
    except (ValueError, IndexError) as e:
        print(f"❌ Invalid selection: {e}")
        return
    
    print(f"\n{'='*70}")
    print("COMPLETED!")
    print(f"{'='*70}")
    print("\nNote: Some metrics (like accuracy) may fail due to JSON parsing")
    print("      issues with Ollama. The metrics that succeeded (interactivity,")
    print("      token_amount, bleu) still provide meaningful comparisons.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Computation interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

