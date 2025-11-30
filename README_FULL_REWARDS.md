# Full Multiturn-Aware Rewards - Quick Reference

## What You Have Now

✅ **Complete script** to compute full multiturn-aware rewards using **only Ollama models**

## Quick Start

```bash
python compute_full_rewards_ollama.py
```

## What It Does

1. **Generates** passive and collaborative responses
2. **Simulates** multi-turn conversations (3 samples, 4 turns each)
3. **Computes** all metrics (interactivity, accuracy, token_amount, etc.)
4. **Calculates** MR (Multiturn-aware Reward) - the combined score
5. **Compares** passive vs collaborative to show which is better

## Configuration

All models use Ollama (no API keys needed):

```python
ASSISTANT_MODEL = "ollama/llama3.1:8b"  # Your assistant
USER_MODEL = "ollama/mistral:latest"     # User simulation
REWARD_MODEL = "ollama/llama3.1:8b"      # Reward evaluation
```

## Example Output

```
COMPARISON: Passive vs Collaborative
======================================================================
Metric                    Passive    Collaborative    Difference
----------------------------------------------------------------------
interactivity             0.300      0.850           +0.550
token_amount              1.200      1.500           +0.300
accuracy                  0.800      0.900           +0.100

MR (Multiturn-aware Reward) 1.880      2.635           +0.755

✅ Collaborative response has HIGHER MR by 0.755
```

## Understanding MR

- **MR = Multiturn-aware Reward** = weighted sum of all metrics
- **Higher MR = Better** collaborative performance
- **Compare MR values** to see which style works better

## Available Tasks

1. **Question Answering** - Tests Q&A with collaboration
2. **Document Writing** - Tests collaborative writing
3. **Movie Recommendation** - Tests recommendation systems

## Metrics Explained

- **Interactivity** (0-1): How engaging, asks questions
- **Token Amount** (0+): Efficiency (lower is better)
- **Accuracy** (0-1): Correctness vs ground truth
- **MR**: Overall quality score (weighted combination)

## Tips

- **Start simple**: Use question answering task first
- **Be patient**: Full computation takes a few minutes
- **Compare carefully**: Look at MR differences
- **Experiment**: Try different models and weights

## Files

- **`compute_full_rewards_ollama.py`** - Main script ⭐
- **`FULL_REWARDS_GUIDE.md`** - Detailed guide
- **`README_FULL_REWARDS.md`** - This quick reference

## Next Steps

1. Run the script: `python compute_full_rewards_ollama.py`
2. Analyze results: Compare MR values
3. Experiment: Try different tasks and models
4. Customize: Add your own tasks

Ready to compute full rewards! 🚀

