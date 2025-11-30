# Getting Started with CollabLLM

Welcome! This guide will help you get started with CollabLLM using local models (Llama and Mistral).

## Quick Navigation

- **Installation**: See [INSTALLATION_GUIDE.md](INSTALLATION_GUIDE.md)
- **Usage Plan**: See [USAGE_PLAN.md](USAGE_PLAN.md)
- **Quick Example**: Run `python quick_start_example.py`

## What You Can Do with CollabLLM

### 1. Evaluate Model Responses
Compute **multiturn-aware rewards (MR)** that measure how well a model collaborates in conversations, not just how accurate it is.

### 2. Compare Response Styles
- **Passive responses**: Direct answers without asking questions
- **Collaborative responses**: Asking clarifying questions, adapting to user needs

### 3. Work with Multiple Tasks
- **Question Answering**: Math problems, conversational QA
- **Document Writing**: Collaborative essay writing
- **Code Generation**: Programming assistance

### 4. Train Collaborative Models
Fine-tune models to be better collaborators using SFT, DPO, or PPO.

## Recommended Models for Local Use

### Llama Models
- **Llama-3.1-8B-Instruct** (Recommended for beginners)
  - Size: ~16GB
  - Good balance of quality and resource usage
  - Model ID: `meta-llama/Llama-3.1-8B-Instruct`

- **Llama-3.1-70B-Instruct** (For advanced users)
  - Size: ~140GB
  - Requires multiple GPUs or high-end hardware

### Mistral Models
- **Mistral-7B-Instruct-v0.2** (Recommended alternative)
  - Size: ~14GB
  - Excellent performance for its size
  - Model ID: `mistralai/Mistral-7B-Instruct-v0.2`

- **Mixtral-8x7B-Instruct** (For advanced users)
  - Size: ~94GB
  - Requires significant resources

## Installation Checklist

- [ ] Create conda environment: `conda create -n collabllm python=3.10`
- [ ] Activate environment: `conda activate collabllm`
- [ ] Install CollabLLM: `pip install -e .`
- [ ] Install vLLM: `pip install vllm>=0.9.0`
- [ ] Install BitsAndBytes: `pip install bitsandbytes`
- [ ] Set up Hugging Face: `huggingface-cli login`
- [ ] Download a model (accept license on Hugging Face first)
- [ ] Test installation: `python quick_start_example.py`

## First Steps

### 1. Install Everything
Follow the [INSTALLATION_GUIDE.md](INSTALLATION_GUIDE.md) step by step.

### 2. Run Quick Example
```bash
python quick_start_example.py
```

This will:
- Load a local model
- Show examples of passive vs collaborative responses
- Demonstrate reward computation (if API keys are set)

### 3. Explore Notebooks
Open and run:
- `notebook_tutorials/compute_mr_local.ipynb` - Full local model examples
- `notebook_tutorials/build_datasets.ipynb` - Create custom datasets

### 4. Read Usage Plan
See [USAGE_PLAN.md](USAGE_PLAN.md) for a detailed roadmap of what to do next.

## Common Use Cases

### Use Case 1: Evaluate Your Model
```python
from collabllm.reward import multiturn_aware_reward
from vllm import LLM

# Load model
model = LLM(model="meta-llama/Llama-3.1-8B-Instruct", 
            quantization="bitsandbytes")

# Evaluate response
rewards = multiturn_aware_reward(
    task_desc="Your task",
    single_turn_prompt="Your prompt",
    single_turn_completion="Expected answer",
    metric_names=["accuracy", "interactivity"],
    vllm_base_model=model,
    # ... other parameters
)
```

### Use Case 2: Compare Response Styles
Test whether asking questions (collaborative) leads to better outcomes than direct answers (passive).

### Use Case 3: Train a Collaborative Model
1. Generate training data with high MR scores
2. Fine-tune using SFT/DPO/PPO
3. Evaluate improvements

## Tips for Success

1. **Start with 8B models** - They're easier to work with and still very capable
2. **Use quantization** - BitsAndBytes reduces memory usage significantly
3. **Monitor GPU memory** - Use `nvidia-smi` to track usage
4. **Read the tutorials** - The notebooks are excellent learning resources
5. **Experiment gradually** - Make small changes and test frequently

## Getting Help

- **Documentation**: Check the README.md and tutorial notebooks
- **Examples**: See `examples/` directory for task and metric implementations
- **Code**: Explore `collabllm/` for core functionality

## Next Steps

1. ✅ Complete installation
2. ✅ Run quick start example
3. ✅ Explore notebook tutorials
4. ✅ Try different tasks
5. ✅ Create your own custom task (optional)
6. ✅ Train a collaborative model (advanced)

Good luck! 🚀

