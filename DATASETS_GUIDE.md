# Paper Datasets Implementation Guide

## Overview

This guide explains how to use the actual datasets from the CollabLLM paper:
- **MediumDocEdit-Chat** (from `medium` dataset)
- **BigCodeBench-Chat** (from `bigcodebench` dataset)
- **MATH-Chat** (from `math-hard` dataset)

## Key Mechanism: MR Per Simulation Guides Policy Formation

### How It Works

1. **Generate Candidate Responses**: Create multiple candidate responses (collaborative, method='proact')

2. **Simulate Multiple Conversations**: For each candidate:
   - Simulate `num_samples` conversations (default: 3)
   - Each simulation generates its own MR (Multiturn-aware Reward)
   - MR = weighted sum of metrics across the simulated conversation

3. **Policy Formation**: 
   - Compute mean MR across all simulations for each candidate
   - Select the candidate with highest mean MR
   - This demonstrates how MR guides policy formation

4. **Reinforcement Learning**:
   - The selected response (highest MR) is used for RL fine-tuning
   - MR values from all simulations inform the training process

## Usage

```bash
python compute_rewards_with_datasets.py
```

### What It Does

1. **Loads dataset example** from the paper's datasets
2. **Passive Response**: 
   - Generates passive response (method='none')
   - Computes metrics directly (NO MR, RLHF-style)
3. **CollabLLM Response**:
   - Generates multiple candidate responses (method='proact')
   - For each candidate, simulates multiple conversations
   - Each simulation generates an MR
   - Selects best candidate based on mean MR (policy formation)
   - Shows how MR guides response selection

## Output Format

### Passive Response:
```
📊 PASSIVE RESPONSE (RLHF-style, NO MR):
   Response: ...
   Metrics:
      interactivity: 0.300
      token_amount: 1.200
   Note: NO MR computed (RLHF-style)
```

### CollabLLM Response:
```
📊 COLLABORATIVE RESPONSE (MR-guided policy):
   Best Response: ...
   MR per simulation: [2.1, 2.3, 2.0]
   Mean MR: 2.133
   This MR guides policy formation (selecting best response)
   Used for reinforcement learning fine-tuning

   All Candidates:
      Candidate 1: Mean MR = 1.800
      ★ Candidate 2: Mean MR = 2.133  (selected)
      Candidate 3: Mean MR = 1.950
```

## Understanding MR Per Simulation

### Example Flow:

1. **Candidate 1**:
   - Simulation 1: MR = 1.8
   - Simulation 2: MR = 1.9
   - Simulation 3: MR = 1.7
   - **Mean MR = 1.8**

2. **Candidate 2**:
   - Simulation 1: MR = 2.1
   - Simulation 2: MR = 2.3
   - Simulation 3: MR = 2.0
   - **Mean MR = 2.133** ← Selected (highest)

3. **Candidate 3**:
   - Simulation 1: MR = 1.9
   - Simulation 2: MR = 2.0
   - Simulation 3: MR = 1.9
   - **Mean MR = 1.933**

**Result**: Candidate 2 is selected because it has the highest mean MR. This demonstrates how MR guides policy formation.

## Dataset Details

### MediumDocEdit-Chat
- **Source**: `medium` dataset
- **Task**: Document editing and writing
- **Metrics**: bleu, token_amount, interactivity
- **Purpose**: Test collaborative document creation

### BigCodeBench-Chat
- **Source**: `bigcodebench` dataset
- **Task**: Code generation and debugging
- **Metrics**: token_amount, interactivity
- **Purpose**: Test collaborative coding assistance
- **Note**: pass_rate requires test execution, simplified for Ollama

### MATH-Chat
- **Source**: `math-hard` dataset
- **Task**: Mathematical problem solving
- **Metrics**: interactivity, token_amount
- **Purpose**: Test collaborative problem-solving
- **Note**: accuracy may have JSON issues with Ollama, simplified for reliability

## Configuration

Edit `DATASET_CONFIGS` in the script to customize:

```python
DATASET_CONFIGS = {
    "medium": {
        "num_samples": 3,      # Simulations per candidate
        "num_candidates": 3,   # Candidate responses
        "metrics": [...],
        "weights": [...]
    }
}
```

## Key Differences from Previous Versions

| Aspect | Previous | Paper Implementation |
|--------|----------|---------------------|
| **MR Computation** | Single MR | MR per simulation |
| **Policy Formation** | Not shown | MR guides candidate selection |
| **Datasets** | Custom tasks | Paper's actual datasets |
| **Mechanism** | Basic | Full policy formation process |

## Summary

**This implementation:**
- ✅ Uses paper's actual datasets (MediumDocEdit-Chat, BigCodeBench-Chat, MATH-Chat)
- ✅ Shows MR per simulation (each simulation generates its own MR)
- ✅ Demonstrates policy formation (MR guides response selection)
- ✅ Matches paper's methodology
- ✅ Ready for reinforcement learning fine-tuning

**The key insight**: Each simulation generates an MR, and the mean MR across simulations guides which response candidate to select. This is how MR guides policy formation in CollabLLM! 🚀

