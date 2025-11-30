# Full Multiturn-Aware Rewards with Ollama

## Overview

This guide shows you how to compute **full multiturn-aware rewards (MR)** using only Ollama models:
- ✅ Assistant generation (Ollama)
- ✅ User simulation (Ollama)
- ✅ Reward evaluation/metrics (Ollama)

## Quick Start

### Run the Full Comparison

```bash
python compute_full_rewards_ollama.py
```

This script will:
1. Generate passive and collaborative responses
2. Simulate multi-turn conversations
3. Compute all metrics (interactivity, accuracy, token_amount, etc.)
4. Calculate MR (Multiturn-aware Reward)
5. Compare passive vs collaborative responses

## What Gets Computed

### 1. Conversation Simulation
- Simulates multiple conversation continuations (default: 3)
- Each conversation can have up to 4 additional turns
- User simulator generates follow-up questions/responses
- Assistant responds based on the conversation context

### 2. Metrics Computed

**Interactivity** (0.0 to 1.0)
- Measures how well the assistant engages and asks questions
- Uses Ollama model for evaluation

**Token Amount** (0.0+)
- Measures token usage efficiency
- Lower is better

**Accuracy** (0.0 to 1.0)
- Measures factual correctness vs ground truth
- Uses Ollama model for evaluation

**BLEU Score** (0.0 to 1.0)
- Measures text similarity to reference
- For document writing tasks

**MR (Multiturn-aware Reward)**
- **Combined metric** = weighted sum of all metrics
- Higher MR = better collaborative performance
- Formula: `MR = Σ(metric_i × weight_i)`

### 3. Comparison

The script compares:
- Passive response metrics vs Collaborative response metrics
- Shows which style performs better
- Highlights improvements/differences

## Configuration

### Models

Edit the configuration in `compute_full_rewards_ollama.py`:

```python
ASSISTANT_MODEL = "ollama/llama3.1:8b"  # For assistant responses
USER_MODEL = "ollama/mistral:latest"     # For user simulation
REWARD_MODEL = "ollama/llama3.1:8b"      # For reward evaluation
```

### Metrics and Weights

Each task has configurable metrics and weights:

```python
"metrics": ["interactivity", "token_amount", "accuracy"],
"weights": [1.0, -0.1, 1.0]  # Positive = higher is better, Negative = lower is better
```

### Simulation Parameters

```python
num_samples=3,        # Number of conversation simulations
max_new_turns=4,      # Maximum additional turns per conversation
max_metric_workers=4 # Parallel workers for metric computation
```

## Understanding Results

### Example Output

```
COMPARISON: Passive vs Collaborative
======================================================================

Metric                    Passive         Collaborative    Difference
----------------------------------------------------------------------
interactivity             0.300           0.850            +0.550
token_amount              1.200           1.500            +0.300
accuracy                  0.800           0.900            +0.100

MR (Multiturn-aware Reward) 1.880           2.635            +0.755

✅ Collaborative response has HIGHER MR by 0.755
   This means collaborative responses are better for this task!
```

### Interpreting MR

- **MR > 0**: Positive reward (good performance)
- **Higher MR = Better**: More collaborative, accurate, efficient
- **Comparison**: If collaborative MR > passive MR, collaboration helps

### Metric Breakdown

- **Interactivity**: How engaging the response is
- **Token Amount**: Efficiency (lower is better, so negative weight)
- **Accuracy**: Correctness vs ground truth
- **MR**: Overall quality score

## Available Tasks

### 1. Question Answering
- Tests: interactivity, token_amount, accuracy
- Good for: Understanding how collaboration helps with Q&A

### 2. Document Writing
- Tests: interactivity, token_amount, bleu
- Good for: Collaborative writing tasks

### 3. Movie Recommendation
- Tests: recommendation->accuracy, interactivity, token_amount
- Good for: Recommendation systems

## Tips for Best Results

### 1. Model Selection
- **Assistant**: Use your best model (llama3.1:8b or mistral:latest)
- **User Simulation**: Can use same or different model
- **Reward Evaluation**: Sometimes better models give better evaluations

### 2. Number of Samples
- **More samples** (5-10): More reliable but slower
- **Fewer samples** (2-3): Faster but less reliable
- **Default (3)**: Good balance

### 3. Metric Weights
- Adjust weights based on what matters most
- Example: If efficiency is critical, increase token_amount weight (more negative)
- Example: If engagement is key, increase interactivity weight

### 4. Task Selection
- Start with question answering (simplest)
- Try document writing for collaborative benefits
- Experiment with your own tasks

## Troubleshooting

### Slow Computation
- Reduce `num_samples` (e.g., 2 instead of 3)
- Reduce `max_new_turns` (e.g., 2 instead of 4)
- Use faster models

### Errors
- **Model not found**: Check Ollama is running (`ollama list`)
- **Timeout**: Increase timeout or reduce samples
- **Memory issues**: Use smaller models or reduce parallelism

### Unexpected Results
- **Low MR**: Check if metrics are appropriate for task
- **Negative differences**: Some tasks may not benefit from collaboration
- **High variance**: Increase `num_samples` for more stable results

## Advanced Usage

### Custom Tasks

Add your own task to `TASKS` dictionary:

```python
"my_task": {
    "task_desc": "Your task description",
    "prompt": "Your prompt",
    "ground_truth": "Expected answer",
    "metrics": ["interactivity", "token_amount"],
    "weights": [1.0, -0.1]
}
```

### Custom Metrics

You can use any registered metric:
- `"interactivity"`
- `"token_amount"`
- `"accuracy"`
- `"bleu"`
- `"document->bleu"` (task-specific)
- `"recommendation->accuracy"` (task-specific)

### Batch Processing

Modify the script to process multiple tasks automatically:

```python
for task_key in TASKS.keys():
    result = run_full_comparison(task_key)
    # Save results, analyze, etc.
```

## Next Steps

After computing full rewards:

1. ✅ **Understand MR**: Know what makes responses collaborative
2. ✅ **Compare styles**: See when collaboration helps
3. ✅ **Optimize**: Adjust weights and parameters
4. ✅ **Create custom tasks**: Apply to your domain
5. ✅ **Train models**: Use high-MR examples for training

## Files

- **`compute_full_rewards_ollama.py`**: Main script for full reward computation
- **`FULL_REWARDS_GUIDE.md`**: This guide
- **`explore_tasks_and_metrics.py`**: Exploration without full rewards
- **`compute_metrics_example.py`**: Example code snippets

## Example Workflow

1. **Run exploration**: `python explore_tasks_and_metrics.py`
   - Understand tasks and response styles
   
2. **Compute full rewards**: `python compute_full_rewards_ollama.py`
   - Get complete metric breakdowns
   - Compare passive vs collaborative
   
3. **Analyze results**: Look at MR differences
   - Which tasks benefit from collaboration?
   - What metrics matter most?
   
4. **Optimize**: Adjust weights and parameters
   - Fine-tune for your use case
   
5. **Apply**: Use insights for custom tasks

Happy computing! 🚀

