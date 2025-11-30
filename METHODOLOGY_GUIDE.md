# Correct Methodology: Passive vs CollabLLM Comparison

## Based on the CollabLLM Paper

This guide explains the **correct methodology** for comparing passive responses vs CollabLLM responses, as described in the paper.

## Key Differences

### Passive Responses (RLHF-style)

**Methodology:**
- ✅ **Single-turn evaluation** - No multi-turn simulation
- ✅ **Direct metric computation** on the single response
- ✅ **Traditional RLHF approach** - Evaluate the response as-is

**Implementation:**
```python
multiturn_aware_reward(
    chat_history=[user_prompt, passive_response],  # Single turn
    num_samples=1,      # Single evaluation
    max_new_turns=0,    # NO simulation
    ...
)
```

**What happens:**
1. Generate passive response (direct answer)
2. Evaluate metrics on the single-turn conversation
3. Compute MR from metrics
4. **No conversation simulation**

### CollabLLM Responses (MR-based)

**Methodology:**
- ✅ **Multi-turn simulation** - Simulates conversation continuations
- ✅ **Multiturn-aware rewards (MR)** - Considers full conversation
- ✅ **Collaborative approach** - Asks questions, adapts

**Implementation:**
```python
multiturn_aware_reward(
    chat_history=[user_prompt, collaborative_response],  # Starting point
    num_samples=3,      # Simulate 3 conversations
    max_new_turns=4,    # Up to 4 additional turns each
    ...
)
```

**What happens:**
1. Generate collaborative response (asks questions)
2. **Simulate 3 conversation continuations** from that response
3. User simulator generates follow-up questions
4. Assistant responds in each simulated conversation
5. Evaluate metrics on **full multi-turn conversations**
6. Compute MR from metrics across all conversations

## Why This Matters

### Passive (RLHF):
- Measures: How good is the **single response**?
- Evaluation: Direct, immediate
- Use case: Traditional chatbot evaluation

### CollabLLM (MR):
- Measures: How good is the **collaborative process**?
- Evaluation: Multi-turn, considers adaptation
- Use case: Collaborative AI systems

## Correct Script Usage

### Use the Corrected Script:

```bash
python compute_rewards_correct.py
```

### What It Does:

1. **Generates passive response** (method='none')
2. **Evaluates passive** with `num_samples=1, max_new_turns=0` (no simulation)
3. **Generates collaborative response** (method='proact')
4. **Evaluates collaborative** with `num_samples=3, max_new_turns=4` (with simulation)
5. **Compares results** showing MR differences

## Metric Computation

### All Metrics Work For Both:

- **Interactivity (ITR)**: How engaging (works for both)
- **Token Amount**: Efficiency (works for both)
- **Accuracy**: Correctness (works for both)
- **BLEU**: Similarity (works for both)
- **MR**: Combined score (computed for both)

### Key Difference:

- **Passive**: Metrics computed on single-turn conversation
- **CollabLLM**: Metrics computed on **simulated multi-turn conversations**

## Example Output

```
COMPARISON: Passive (RLHF) vs CollabLLM (MR)
======================================================================

Methodology:
  - Passive: Single-turn evaluation (no simulation)
  - CollabLLM: Multi-turn simulation with MR computation

Metric                    Passive (RLHF)    CollabLLM (MR)    Difference
--------------------------------------------------------------------------------------
interactivity             0.300             0.850            +0.550
token_amount              1.200             1.500            +0.300
accuracy                  0.800             0.900            +0.100

MR (Multiturn-aware Reward) 1.880             2.635            +0.755

✅ CollabLLM has HIGHER MR by 0.755
   This means CollabLLM's collaborative approach is better for this task!
```

## Important Notes

### 1. Metrics Must Be Imported

**Critical**: Import metrics BEFORE using them:

```python
from examples.metrics import *  # Registers all metrics
from examples.metrics.accuracy import AccuracyMetric
from examples.metrics.interactivity import InteractivityMetric
from examples.metrics.efficiency import TokenAmountMetric
from examples.metrics.bleu import BLEUMetric
```

### 2. Passive = No Simulation

- `num_samples=1`: Single evaluation
- `max_new_turns=0`: No additional turns
- Just evaluates the existing `chat_history`

### 3. CollabLLM = With Simulation

- `num_samples=3`: Multiple conversation simulations
- `max_new_turns=4`: Additional turns per conversation
- Simulates realistic multi-turn interactions

### 4. Both Compute MR

- Both compute Multiturn-aware Reward (MR)
- But the **process** is different:
  - Passive: MR from single-turn metrics
  - CollabLLM: MR from multi-turn simulated metrics

## Troubleshooting

### Issue: "Metric 'X' is not registered"

**Fix**: Import metrics at the start:
```python
from examples.metrics import *
```

### Issue: Passive still simulates

**Fix**: Ensure `max_new_turns=0` for passive:
```python
max_new_turns=0  # NO simulation for passive
```

### Issue: Metrics return None

**Fix**: 
- Check Ollama is running
- Increase `max_tokens` in `reward_generation_kwargs`
- Use simple metric names (e.g., `bleu` not `document->bleu`)

## Summary

**Correct Approach:**
1. ✅ Passive: `num_samples=1, max_new_turns=0` (no simulation)
2. ✅ CollabLLM: `num_samples=3, max_new_turns=4` (with simulation)
3. ✅ Import metrics: `from examples.metrics import *`
4. ✅ Compare MR values to see which is better

**This matches the paper's methodology!** 🚀

