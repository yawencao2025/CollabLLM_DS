# Using Ollama Models with CollabLLM

## ✅ Verification Complete!

Your Ollama models have been tested and are working:
- **llama3.1:8b** ✅
- **mistral:latest** ✅

## Quick Start

### 1. Basic Usage with CollabLLM

```python
from collabllm.modules.llm_collaborator import LLMCollaborator

# Use your Ollama model
collaborator = LLMCollaborator(
    method='none',  # or 'proact' for collaborative mode
    model='ollama/llama3.1:8b',  # or 'ollama/mistral:latest'
    temperature=0.7,
    max_tokens=200
)

# Generate response
messages = [{"role": "user", "content": "Your prompt here"}]
response = collaborator(messages)
print(response)
```

### 2. Using in Reward Computation

For full multiturn-aware reward computation, you can use Ollama models for the assistant:

```python
from collabllm.reward import multiturn_aware_reward

rewards = multiturn_aware_reward(
    task_desc="Your task description",
    single_turn_prompt="Your prompt",
    single_turn_completion="Expected answer",
    chat_history=[...],
    metric_names=["accuracy", "interactivity"],
    assistant_generation_kwargs={
        "model": "ollama/llama3.1:8b",  # Your Ollama model
        "temperature": 0.7,
        "max_tokens": 2048
    },
    user_generation_kwargs={
        "model": "ollama/mistral:latest",  # Can also use Ollama for user sim
        # or use API: "model": "gpt-4o-mini"
    },
    reward_generation_kwargs={
        "model": "claude-3-5-sonnet-latest",  # Typically needs API
    },
    num_samples=3,
    max_new_turns=4,
)
```

## Model Names

Use these exact formats:
- `ollama/llama3.1:8b` - Your Llama 3.1 8B model
- `ollama/mistral:latest` - Your Mistral model

## Important Notes

### What Works with Ollama:
✅ **Assistant generation** - Your Ollama models work perfectly  
✅ **User simulation** - Can use Ollama models (or API models)  
✅ **Basic text generation** - Fully supported via litellm  

### What Typically Needs API:
⚠️ **Reward evaluation** - Usually uses API models (Claude, GPT-4) for scoring  
⚠️ **Advanced metrics** - Some metrics may require API access  

## Testing Your Models

Run the test scripts:

```bash
# Full test suite
python test_ollama_models.py

# Quick CollabLLM integration test
python test_ollama_collabllm.py
```

## Example: Comparing Models

```python
from collabllm.modules.llm_collaborator import LLMCollaborator

models = {
    "Llama": "ollama/llama3.1:8b",
    "Mistral": "ollama/mistral:latest"
}

prompt = "Explain machine learning in simple terms."

for name, model_id in models.items():
    collaborator = LLMCollaborator(
        method='none',
        model=model_id,
        temperature=0.7
    )
    response = collaborator([{"role": "user", "content": prompt}])
    print(f"\n{name}:\n{response}\n")
```

## Troubleshooting

### Ollama Not Running
```bash
# Start Ollama
ollama serve

# Check available models
ollama list
```

### Model Not Found
- Verify model name: `ollama list`
- Use exact format: `ollama/model_name:tag`
- Common formats:
  - `ollama/llama3.1:8b`
  - `ollama/mistral:latest`

### Connection Errors
- Ensure Ollama is running on `localhost:11434`
- Check: `curl http://localhost:11434/api/tags`

## Next Steps

1. ✅ Models verified and working
2. Try different prompts and tasks
3. Experiment with collaborative vs passive responses
4. Use in reward computation (may need API keys for evaluation)

## Resources

- **Test Scripts**: `test_ollama_models.py`, `test_ollama_collabllm.py`
- **Ollama Docs**: https://ollama.ai/docs
- **CollabLLM Tutorials**: `notebook_tutorials/`

Happy collaborating! 🚀

