# CollabLLM Usage Plan & Next Steps

## What is CollabLLM?

CollabLLM is a framework for training and evaluating collaborative language models that can:
- **Actively collaborate** in multi-turn conversations (not just respond)
- **Ask clarifying questions** to better understand user needs
- **Adapt responses** based on user feedback
- **Compute multiturn-aware rewards (MR)** that measure collaboration quality

## Available Tasks

CollabLLM comes with several pre-built tasks you can use:

### 1. **Question Answering**
- **Math Hard** (`math-hard`): Complex mathematical problem solving
- **AbgCoQA** (`abg-coqa`): Conversational question answering

### 2. **Document Editing**
- **Medium** (`medium`): Document writing and editing tasks

### 3. **Code Generation**
- **BigCodeBench** (`bigcodebench`): Code generation and debugging

## Available Metrics

You can evaluate models using these metrics:

1. **Accuracy** (`accuracy`): Task-specific correctness
2. **BLEU** (`bleu`): Text similarity to reference
3. **Interactivity** (`interactivity`): How well the model engages in dialogue
4. **Efficiency** (`token_amount`): Token usage efficiency
5. **Pass Rate** (`pass_rate`): Task completion rate
6. **Reward Model** (`reward_model`): Learned reward scoring

## Step-by-Step Usage Plan

### Phase 1: Basic Setup & Testing (Week 1)

#### Step 1.1: Install and Verify
- ✅ Complete installation (see `INSTALLATION_GUIDE.md`)
- ✅ Download a local model (start with Llama-3.1-8B-Instruct or Mistral-7B-Instruct)
- ✅ Run a simple test to verify model loading

#### Step 1.2: Run Your First Reward Computation
- Use the notebook: `notebook_tutorials/compute_mr_local.ipynb`
- Start with a simple example (movie recommendation or document writing)
- Understand how multiturn-aware rewards are computed

**Example Task:**
```python
from collabllm.reward import multiturn_aware_reward
from vllm import LLM

# Load your local model
vllm_model = LLM(
    model="meta-llama/Llama-3.1-8B-Instruct",
    dtype="bfloat16",
    quantization="bitsandbytes"
)

# Compute rewards
rewards = multiturn_aware_reward(
    task_desc="Recommend a movie",
    single_turn_prompt="Find a romantic drama...",
    single_turn_completion="The Curious Case of Benjamin Button",
    metric_names=["recommendation->accuracy", "interactivity", "token_amount"],
    vllm_base_model=vllm_model,
    # ... other parameters
)
```

### Phase 2: Explore Different Tasks (Week 2)

#### Step 2.1: Try Different Task Types
1. **Question Answering**: Test with math problems
2. **Document Writing**: Test collaborative essay writing
3. **Code Generation**: Test programming assistance

#### Step 2.2: Compare Passive vs Collaborative Responses
- Generate passive responses (direct answers)
- Generate collaborative responses (asking questions first)
- Compare their multiturn-aware rewards

#### Step 2.3: Experiment with Metrics
- Try different metric combinations
- Adjust metric weights
- Understand what each metric measures

### Phase 3: Custom Tasks & Datasets (Week 3-4)

#### Step 3.1: Create Your Own Task
1. Create a new file in `examples/single_turn_ds/your_task.py`
2. Implement the `SingleTurnDataset` interface
3. Register it in `examples/single_turn_ds/__init__.py`

#### Step 3.2: Create Custom Metrics (Optional)
1. Create a new file in `examples/metrics/your_metric.py`
2. Implement the metric evaluation logic
3. Register it in `examples/metrics/__init__.py`

### Phase 4: Model Training (Week 5+)

#### Step 4.1: Generate Training Data
- Use `scripts/engine/build_dataset.py` to generate synthetic conversations
- Collect high-quality collaborative examples

#### Step 4.2: Train Your Model
Choose a training method:
- **SFT (Supervised Fine-Tuning)**: `scripts/train/sft.py`
- **DPO (Direct Preference Optimization)**: `scripts/train/offline_dpo.py` or `online_dpo.py`
- **PPO (Proximal Policy Optimization)**: `scripts/train/ppo.py`

#### Step 4.3: Evaluate Trained Model
- Compare before/after training
- Measure improvement in multiturn-aware rewards
- Test on held-out examples

## Example Workflows

### Workflow 1: Evaluate Existing Model
```python
# 1. Load model
# 2. Generate responses (passive and collaborative)
# 3. Compute MR for both
# 4. Compare results
```

### Workflow 2: Train Collaborative Model
```python
# 1. Generate training data with high MR
# 2. Fine-tune model using SFT/DPO/PPO
# 3. Evaluate on test set
# 4. Iterate
```

### Workflow 3: Custom Task Development
```python
# 1. Define your task dataset
# 2. Define relevant metrics
# 3. Generate and evaluate responses
# 4. Train if needed
```

## Recommended Next Steps

### Immediate (Today)
1. ✅ Complete installation
2. ✅ Download a model (Llama-3.1-8B-Instruct recommended)
3. ✅ Run `compute_mr_local.ipynb` with a simple example

### This Week
1. Experiment with different tasks (math, writing, code)
2. Understand how metrics work
3. Compare passive vs collaborative responses

### Next Week
1. Create a custom task relevant to your interests
2. Generate evaluation data
3. Start thinking about training objectives

### Future
1. Train a collaborative model
2. Evaluate on your custom task
3. Compare with baseline models

## Tips for Success

1. **Start Small**: Begin with 8B models before trying larger ones
2. **Use Quantization**: BitsAndBytes helps reduce memory usage
3. **Monitor GPU Memory**: Use `nvidia-smi` to track usage
4. **Iterate Gradually**: Make small changes and test frequently
5. **Read the Notebooks**: The tutorials are excellent learning resources

## Resources

- **Tutorials**: `notebook_tutorials/`
- **Examples**: `examples/`
- **Training Scripts**: `scripts/train/`
- **Paper**: See README.md for citation

## Questions to Explore

1. How do collaborative responses compare to passive ones in different tasks?
2. Which metrics matter most for your use case?
3. Can you improve collaboration through training?
4. How do different models (Llama vs Mistral) compare?
5. What makes a response "collaborative"?

Good luck with your CollabLLM journey! 🚀

