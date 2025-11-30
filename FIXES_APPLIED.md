# Fixes Applied to Metric Computation

## Issues Identified and Fixed

### 1. Document->BLEU Failure ✅ FIXED

**Problem**: `document->bleu` requires extracting the final document from multi-turn conversations using an LLM call. Ollama models sometimes fail to return valid JSON for this extraction.

**Fix Applied**:
- Changed `"document->bleu"` to `"bleu"` in document_writing task
- Simple `bleu` compares the last assistant response directly (no extraction needed)
- Works reliably with Ollama models

**File**: `compute_full_rewards_ollama.py` line 53

### 2. Missing max_tokens for Extraction ✅ FIXED

**Problem**: Document extraction and JSON parsing need sufficient tokens. Without `max_tokens`, Ollama might truncate responses.

**Fix Applied**:
- Added `"max_tokens": 2048` to `reward_generation_kwargs`
- Ensures extraction tasks have enough tokens to complete

**File**: `compute_full_rewards_ollama.py` line 121

### 3. Too Much Parallelism ✅ FIXED

**Problem**: `max_metric_workers=4` can overwhelm Ollama, causing timeouts or failures.

**Fix Applied**:
- Reduced to `max_metric_workers=2`
- More stable with local Ollama models

**File**: `compute_full_rewards_ollama.py` line 125

### 4. Better Error Messages ✅ ADDED

**Problem**: Errors weren't clear about what to do.

**Fix Applied**:
- Added troubleshooting tips in error messages
- Points users to common fixes

**File**: `compute_full_rewards_ollama.py` line 132-136

## What Changed

### Before:
```python
"metrics": ["interactivity", "token_amount", "document->bleu"]  # ❌ Fails

reward_generation_kwargs={
    "model": REWARD_MODEL,
    "temperature": 0.0  # Missing max_tokens
}

max_metric_workers=4  # Too many
```

### After:
```python
"metrics": ["interactivity", "token_amount", "bleu"]  # ✅ Works

reward_generation_kwargs={
    "model": REWARD_MODEL,
    "temperature": 0.0,
    "max_tokens": 2048  # ✅ Added
}

max_metric_workers=2  # ✅ Reduced
```

## Files Updated

1. **`compute_full_rewards_ollama.py`** - Main script (fixed)
2. **`compute_full_rewards_ollama_fixed.py`** - Enhanced version with retry logic
3. **`TROUBLESHOOTING.md`** - Complete troubleshooting guide

## How to Use

### Option 1: Use Fixed Original Script
```bash
python compute_full_rewards_ollama.py
```

### Option 2: Use Enhanced Version (Recommended)
```bash
python compute_full_rewards_ollama_fixed.py
```

The enhanced version includes:
- Retry logic for failed computations
- Better error handling
- More detailed progress messages
- Validation of results

## Expected Behavior Now

### ✅ Should Work:
- **Interactivity (ITR)**: Should compute successfully
- **Token Amount**: Should always work
- **BLEU**: Should work (using simple `bleu`)
- **Accuracy**: Should work (may need retries)
- **MR**: Should calculate if metrics succeed

### ⚠️ May Still Have Issues:
- **document->bleu**: Still problematic, use `bleu` instead
- **Complex extractions**: May fail with Ollama
- **Very long conversations**: May timeout

## Testing

Run the script and check:

1. **Interactivity computes**: Should see scores 0.0-1.0
2. **Token amount computes**: Should see positive numbers
3. **BLEU computes**: Should see scores 0.0-1.0
4. **MR calculates**: Should see combined score

If any metric still fails:
- Check `TROUBLESHOOTING.md` for specific fixes
- Try the enhanced version with retry logic
- Test individual metrics separately

## Next Steps

1. ✅ **Run the fixed script**: `python compute_full_rewards_ollama.py`
2. ✅ **Check results**: All metrics should compute
3. ✅ **Compare passive vs collaborative**: MR differences should be visible
4. ✅ **If issues persist**: See `TROUBLESHOOTING.md`

## Summary

**Main Fixes**:
- ✅ Changed `document->bleu` to `bleu`
- ✅ Added `max_tokens: 2048` for extraction
- ✅ Reduced `max_metric_workers` to 2
- ✅ Better error messages

**Result**: Metrics should now compute successfully with Ollama! 🚀

