"""
Compute Rewards: Paper Methodology Implementation

Based on CollabLLM paper:
- Passive responses: Compute metrics directly (NO MR, RLHF-style)
- CollabLLM responses: Compute MR (multiturn-aware reward) for reinforcement learning

Tasks included:
- Question Answering
- Document Writing
- Movie Recommendation
- Math Problem Solving (from paper)
- Programming/Coding Help (from paper)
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
# TASK DEFINITIONS (Including tasks from the paper)
# ============================================================================

TASKS = {
    "question_answering": {
        "task_desc": "Answer questions accurately and helpfully",
        "prompt": "What is machine learning? Explain it in simple terms.",
        "ground_truth": "Machine learning is a subset of AI that enables computers to learn from data without explicit programming.",
        "metrics": ["interactivity", "token_amount"],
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
        "metrics": ["interactivity", "token_amount"],
        "weights": [1.0, -0.1]
    },
    "math_problem": {
        "task_desc": "Solve mathematical problems step by step",
        "prompt": "Solve for x: 2x + 5 = 13. Show your work step by step.",
        "ground_truth": "2x + 5 = 13\nSubtract 5 from both sides: 2x = 8\nDivide both sides by 2: x = 4",
        "metrics": ["interactivity", "token_amount"],
        "weights": [1.0, -0.1]
    },
    "programming_help": {
        "task_desc": "Help with programming and coding tasks",
        "prompt": "Write a Python function to calculate the factorial of a number.",
        "ground_truth": "def factorial(n):\n    if n == 0 or n == 1:\n        return 1\n    return n * factorial(n - 1)",
        "metrics": ["interactivity", "token_amount"],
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

def compute_passive_metrics(
    task_key: str,
    passive_response: str
) -> Optional[Dict[str, float]]:
    """
    Compute metrics for PASSIVE response (NO MR, just metrics).
    
    According to the paper:
    - Passive responses use RLHF (single-turn evaluation)
    - NO multiturn-aware reward computation
    - Just compute metrics directly on the single response
    """
    task = TASKS[task_key]
    
    # Build single-turn chat history
    chat_history = [
        {"role": "user", "content": task["prompt"]},
        {"role": "assistant", "content": passive_response}
    ]
    
    print(f"\n   Computing metrics for PASSIVE response (NO MR, RLHF-style)...")
    print(f"   Response: {passive_response[:100]}...")
    
    metrics_results = {}
    
    try:
        # Compute each metric directly (NO MR computation)
        for metric_name in task["metrics"]:
            try:
                metric = SingleTurnOrChatMetric(
                    signature=metric_name,
                    model=REWARD_MODEL,
                    temperature=0.0,
                    max_tokens=2048
                )
                
                result = metric(
                    messages=chat_history,
                    single_turn_prompt=task["prompt"],
                    single_turn_completion=task["ground_truth"],
                    metadata=None
                )
                
                # Extract the metric value
                if isinstance(result, dict):
                    # Get the first value (metric name might be in the dict)
                    metric_value = list(result.values())[0] if result else None
                else:
                    metric_value = result
                
                metrics_results[metric_name] = [metric_value] if metric_value is not None else [None]
                
            except Exception as e:
                print(f"   ⚠️  Error computing {metric_name}: {e}")
                metrics_results[metric_name] = [None]
        
        return metrics_results
        
    except Exception as e:
        print(f"   ❌ Error computing passive metrics: {e}")
        import traceback
        traceback.print_exc()
        return None

def compute_collaborative_mr(
    task_key: str,
    collaborative_response: str
) -> Optional[Dict[str, Any]]:
    """
    Compute MR (Multiturn-aware Reward) for COLLABORATIVE response.
    
    According to the paper:
    - CollabLLM uses multi-turn simulation
    - Computes MR for reinforcement learning fine-tuning
    - MR is the weighted sum of metrics across simulated conversations
    """
    task = TASKS[task_key]
    
    # Build initial chat history with collaborative response
    chat_history = [
        {"role": "user", "content": task["prompt"]},
        {"role": "assistant", "content": collaborative_response}
    ]
    
    print(f"\n   Computing MR for COLLABORATIVE response (with simulation)...")
    print(f"   Initial response: {collaborative_response[:100]}...")
    print(f"   Will simulate {3} conversation continuations with up to {4} additional turns each...")
    print(f"   (This may take a few minutes)")
    
    try:
        # Use multiturn_aware_reward which computes MR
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
        print(f"   ❌ Error computing collaborative MR: {e}")
        import traceback
        traceback.print_exc()
        return None

def print_metrics_summary(metrics: Dict[str, List[float]], response_type: str):
    """Print a formatted summary of metrics (for passive)"""
    if metrics is None:
        print(f"\n   ❌ Could not compute metrics for {response_type}")
        return
    
    print(f"\n   📊 {response_type.upper()} RESPONSE METRICS (NO MR):")
    print(f"   {'-'*60}")
    
    for metric_name, values in metrics.items():
        if isinstance(values, list) and len(values) > 0:
            valid_values = [v for v in values if v is not None and not np.isnan(v)]
            if len(valid_values) > 0:
                mean_val = np.mean(valid_values)
                print(f"   {metric_name:25s}: {mean_val:6.3f}")
            else:
                print(f"   {metric_name:25s}: ⚠️  Invalid")
        else:
            print(f"   {metric_name:25s}: ❌ Failed")
    
    print(f"   {'-'*60}")
    print(f"   Note: Passive responses do NOT compute MR (RLHF-style)")

def print_mr_summary(rewards: Dict[str, List[float]], response_type: str):
    """Print a formatted summary of MR (for collaborative)"""
    if rewards is None:
        print(f"\n   ❌ Could not compute MR for {response_type}")
        return
    
    print(f"\n   📊 {response_type.upper()} RESPONSE METRICS & MR:")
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

def compare_results(passive_metrics: Dict, collaborative_mr: Dict):
    """Compare passive metrics vs collaborative MR"""
    print(f"\n{'='*70}")
    print("COMPARISON: Passive (RLHF) vs CollabLLM (MR)")
    print(f"{'='*70}")
    print("\nMethodology (from paper):")
    print("  - Passive: Direct metric computation (NO MR, RLHF-style)")
    print("  - CollabLLM: MR computation (multiturn-aware reward for RL fine-tuning)")
    
    if passive_metrics is None or collaborative_mr is None:
        print("\n⚠️  Cannot compare - one or both computations failed")
        if passive_metrics is None:
            print("   - Passive metrics: Failed")
        if collaborative_mr is None:
            print("   - Collaborative MR: Failed")
        return
    
    # Compare individual metrics
    print(f"\n{'Metric':<25} {'Passive (RLHF)':<18} {'CollabLLM (MR)':<18} {'Difference':<15}")
    print(f"{'-'*76}")
    
    all_metrics = set(passive_metrics.keys()) | set(collaborative_mr.keys())
    all_metrics.discard("MR")  # Handle MR separately
    
    for metric in sorted(all_metrics):
        if metric in passive_metrics and metric in collaborative_mr:
            passive_vals = passive_metrics[metric]
            collab_vals = collaborative_mr[metric]
            
            if isinstance(passive_vals, list) and isinstance(collab_vals, list):
                passive_valid = [v for v in passive_vals if v is not None and not np.isnan(v)]
                collab_valid = [v for v in collab_vals if v is not None and not np.isnan(v)]
                
                if len(passive_valid) > 0 and len(collab_valid) > 0:
                    passive_mean = np.mean(passive_valid)
                    collab_mean = np.mean(collab_valid)
                    diff = collab_mean - passive_mean
                    
                    print(f"{metric:<25} {passive_mean:7.3f}            {collab_mean:7.3f}            {diff:+7.3f}")
    
    # Show MR (only for CollabLLM)
    if "MR" in collaborative_mr:
        collab_mr_vals = [v for v in collaborative_mr["MR"] if v is not None and not np.isnan(v)]
        
        if len(collab_mr_vals) > 0:
            collab_mr = np.mean(collab_mr_vals)
            print(f"\n{'MR (Multiturn-aware Reward)':<25} {'N/A (RLHF)':<18} {collab_mr:7.3f}            {'N/A':<15}")
            print(f"\n✅ CollabLLM MR: {collab_mr:.3f}")
            print(f"   This MR is used for reinforcement learning fine-tuning")
            print(f"   (Passive responses don't use MR - they use RLHF instead)")

# ============================================================================
# MAIN FUNCTIONS
# ============================================================================

def run_full_comparison(task_key: str):
    """Run full comparison for a task following paper methodology"""
    task = TASKS[task_key]
    
    print(f"\n{'='*70}")
    print(f"TASK: {task_key.replace('_', ' ').title()}")
    print(f"{'='*70}")
    print(f"Task Description: {task['task_desc']}")
    print(f"Prompt: {task['prompt']}")
    print(f"Ground Truth: {task['ground_truth']}")
    print(f"Metrics: {', '.join(task['metrics'])}")
    
    # Generate passive response
    print(f"\n{'='*70}")
    print("1. GENERATING PASSIVE RESPONSE")
    print(f"{'='*70}")
    print("   (Method: 'none' - Direct answer, RLHF-style)")
    
    try:
        passive_response = generate_initial_response(task["prompt"], method='none')
        print(f"   ✅ Generated passive response")
        print(f"   Response: {passive_response[:200]}...")
    except Exception as e:
        print(f"   ❌ Error generating passive response: {e}")
        return
    
    # Generate collaborative response
    print(f"\n{'='*70}")
    print("2. GENERATING COLLABORATIVE RESPONSE (CollabLLM)")
    print(f"{'='*70}")
    print("   (Method: 'proact' - Asks questions, uses MR)")
    
    try:
        collaborative_response = generate_initial_response(task["prompt"], method='proact')
        print(f"   ✅ Generated collaborative response")
        print(f"   Response: {collaborative_response[:200]}...")
    except Exception as e:
        print(f"   ❌ Error generating collaborative response: {e}")
        return
    
    # Compute metrics for passive (NO MR)
    print(f"\n{'='*70}")
    print("3. COMPUTING METRICS FOR PASSIVE RESPONSE")
    print(f"{'='*70}")
    print("   Methodology: Direct metric computation (RLHF-style)")
    print("   - NO multiturn-aware reward (MR)")
    print("   - Just compute metrics on the single response")
    print("   - Used for RLHF fine-tuning")
    
    passive_metrics = compute_passive_metrics(task_key, passive_response)
    print_metrics_summary(passive_metrics, "passive")
    
    # Compute MR for collaborative (WITH simulation)
    print(f"\n{'='*70}")
    print("4. COMPUTING MR FOR COLLABORATIVE RESPONSE (CollabLLM)")
    print(f"{'='*70}")
    print("   Methodology: Multiturn-aware reward (MR) computation")
    print("   - Simulates 3 conversation continuations")
    print("   - Up to 4 additional turns per conversation")
    print("   - Computes MR for reinforcement learning fine-tuning")
    print("   - (This may take a few minutes)")
    
    collaborative_mr = compute_collaborative_mr(task_key, collaborative_response)
    print_mr_summary(collaborative_mr, "collaborative")
    
    # Compare results
    compare_results(passive_metrics, collaborative_mr)
    
    return {
        "task": task_key,
        "passive_response": passive_response,
        "collaborative_response": collaborative_response,
        "passive_metrics": passive_metrics,
        "collaborative_mr": collaborative_mr
    }

def main():
    """Main function"""
    print("="*70)
    print("CollabLLM: Passive vs Collaborative Comparison")
    print("Paper Methodology Implementation")
    print("="*70)
    print("\nMethodology (from paper):")
    print("  - Passive: Direct metric computation (NO MR, RLHF-style)")
    print("  - CollabLLM: MR computation (multiturn-aware reward for RL)")
    print("\nConfiguration:")
    print(f"  Assistant Model: {ASSISTANT_MODEL}")
    print(f"  User Simulation Model: {USER_MODEL}")
    print(f"  Reward Evaluation Model: {REWARD_MODEL}")
    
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
                if result['collaborative_mr'] and "MR" in result['collaborative_mr']:
                    collab_mr_vals = [v for v in result['collaborative_mr']['MR'] if v is not None and not np.isnan(v)]
                    
                    if len(collab_mr_vals) > 0:
                        collab_mr = np.mean(collab_mr_vals)
                        print(f"\n{task_name}:")
                        print(f"  CollabLLM MR: {collab_mr:.3f} (used for RL fine-tuning)")
        
        else:
            task_key = list(TASKS.keys())[task_num - 1]
            run_full_comparison(task_key)
    
    except (ValueError, IndexError) as e:
        print(f"❌ Invalid selection: {e}")
        return
    
    print(f"\n{'='*70}")
    print("COMPLETED!")
    print(f"{'='*70}")
    print("\nKey Takeaways:")
    print("  - Passive: Metrics computed directly (NO MR, RLHF-style)")
    print("  - CollabLLM: MR computed (multiturn-aware reward for RL fine-tuning)")
    print("  - MR is only used for CollabLLM reinforcement learning")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Computation interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

