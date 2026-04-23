---
marp: true
theme: default
class: lead
pagination: true
---

# **Lecture 8: Fine-tuning LLMs in Practice**
## From Theory to Implementation: Hands-On Fine-Tuning

---

## Recap: The Decision Framework from Lecture 7

**What We Learned:**
- **RAG**: Add knowledge (80% of use cases)
- **Fine-tuning**: Change behavior (15% of use cases)  
- **Hybrid**: Best of both worlds (5% of use cases)

**Today's Focus**: When you've decided on fine-tuning, *how do you actually do it?*

### The Fine-tuning Economics:
- **99.9% cost reduction** vs training from scratch
- **Small data, big impact**: 500-2000 examples = domain expert
- **Multiple approaches** with different trade-offs

---

## The Importance of Custom Datasets

### **Data Quality = Fine-tuning Success**

**🎯 High-Quality, Domain-Specific Data is Crucial:**
- Fine-tuning success depends heavily on dataset quality and relevance
- Your dataset should accurately represent your specific use case
- Better to have 100 perfect examples than 1000 noisy ones

**📊 Key Dataset Principles:**
✅ **Quality > Quantity**: 500 high-quality examples often outperform 5000 poor ones  
✅ **Domain Relevance**: Data must match your target application's language and style  
✅ **Consistent Formatting**: Use standardized instruction-response pairs  
✅ **Representative Coverage**: Include diverse scenarios your model will encounter  

**🔗 Next Steps**: We'll cover detailed dataset creation strategies in advanced workshops!

---

## Today's Learning Journey

### We'll Build Together:
1. **Understand the three fine-tuning approaches**
2. **See live code demonstrations** for each method
3. **Compare results** and resource requirements
4. **Hands-on lab** - implement all three approaches
5. **Decision framework** for choosing the right approach

### By the End:
✅ You can fine-tune any LLM using three different methods  
✅ You understand the trade-offs and when to use each  
✅ You have working code you can adapt to your projects  

---

## The Three Fine-tuning Approaches

### **Analogy: Learning a New Skill**

**Full Fine-tuning**: Like getting a PhD - completely retraining your brain for the new domain
- **Result**: Deep expertise, but expensive and time-consuming

**Partial Fine-tuning**: Like focused practice for a specific test
- **Result**: Good performance with moderate effort

**PEFT/LoRA**: Like learning skill modules or "plugins"
- **Result**: Efficient specialization without changing your core knowledge

---

## Approach 1: Full Fine-tuning - The PhD Expert

### **What It Does:**
- Updates **ALL** parameters in the model
- Complete adaptation to your domain
- Like retraining the entire "brain" of the LLM

### **When to Use:**
✅ You have powerful hardware (multiple GPUs)  
✅ You need maximum possible performance  
✅ You have a large, high-quality dataset (10K+ examples)  
✅ You can afford weeks of training time  

### **Pros:**
✅ **Maximum Performance Potential**: Entire model optimized for your task  
✅ **Deep Domain Integration**: Can fundamentally alter model behavior  
✅ **Best for Complex Tasks**: Handles sophisticated domain-specific reasoning  

### **Cons:**
❌ **Extremely Resource-Intensive**: Requires high-end GPUs and large VRAM  
❌ **Catastrophic Forgetting Risk**: May lose some general knowledge  
❌ **Large Storage Requirements**: Creates new complete model file  
❌ **Longest Training Time**: Days to weeks of training  

### **Resource Requirements:**
- **Memory**: Very High (full model in GPU memory)
- **Time**: Slowest (days to weeks)
- **Storage**: Large (new complete model file)
- **Cost**: Highest ($500-2000)

---

## Live Demo 1: Full Fine-tuning Setup

```python
# Full Fine-tuning Demo
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer

# Load model and tokenizer
model_name = "microsoft/DialoGPT-small"  # Small model for demo
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Check what we're training
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"🧠 Model: {model_name}")
print(f"📊 Total parameters: {total_params:,}")
print(f"🎯 Trainable parameters: {trainable_params:,}")
print(f"📈 Training: 100% of all parameters")

# For full fine-tuning, ALL parameters are trainable by default
# This means we update every weight in the model
```

### **Key Insight**: Every single parameter gets updated - maximum adaptation but maximum cost!

---

## Approach 2: Partial Fine-tuning - The Focused Learner

### **What It Does:**
- Freezes some layers, trains others
- Usually train the last few layers, freeze the earlier ones
- Like keeping your foundational knowledge but updating your specialized skills

### **When to Use:**
✅ Medium-sized datasets (1K-10K examples)  
✅ Good balance of performance and efficiency  
✅ Want faster training than full fine-tuning  
✅ Have moderate hardware (single GPU)  

### **Pros:**
✅ **Fast Training**: Much quicker than full fine-tuning  
✅ **Lower Memory Usage**: ~50% of full fine-tuning requirements  
✅ **Good Transfer Learning**: Effective when base features are relevant  
✅ **Reduced Catastrophic Forgetting**: Core knowledge stays intact  
✅ **Balanced Performance**: Good results with reasonable resources  

### **Cons:**
❌ **Limited Adaptation**: Constrained by frozen layer representations  
❌ **May Underperform**: Not ideal for tasks requiring deep changes  
❌ **Layer Selection Complexity**: Choosing which layers to freeze requires expertise  

### **Resource Requirements:**
- **Memory**: Medium (~50% of full model)
- **Time**: Medium (hours to days)
- **Storage**: Medium (partial model updates)
- **Cost**: Medium ($100-500)

---

## Live Demo 2: Partial Fine-tuning Setup

```python
# Partial Fine-tuning Demo
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "microsoft/DialoGPT-small"
model = AutoModelForCausalLM.from_pretrained(model_name)

# Strategy: Freeze early layers, train later layers
print("🧠 Partial Fine-tuning Strategy:")
print("   ❄️  Freeze: Early layers (general language understanding)")
print("   🔥 Train:  Later layers (task-specific adaptation)")

# Freeze first 6 layers (out of 12 total)
layers_to_freeze = 6
for i in range(layers_to_freeze):
    for param in model.transformer.h[i].parameters():
        param.requires_grad = False
        
print(f"\n❄️  Frozen layers: {layers_to_freeze}")
print(f"🔥 Training layers: {12 - layers_to_freeze}")

# Check parameter counts
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\n📊 Total parameters: {total_params:,}")
print(f"🎯 Trainable parameters: {trainable_params:,}")
print(f"📈 Training: {100 * trainable_params / total_params:.1f}% of parameters")
```

### **Sweet Spot**: Good performance with reasonable resource requirements!

---

## Approach 3: PEFT/LoRA - The Skill Module Expert

### **What It Does:**
- Adds small "adapter" layers to the frozen model
- Trains only these tiny adapters (~0.1% of parameters)
- Like adding specialized skill modules to your existing knowledge

### **When to Use:**
✅ Limited hardware (single consumer GPU)  
✅ Quick experiments and prototyping  
✅ Multiple domain specializations  
✅ Small datasets (100-5K examples)  
✅ Want to share/distribute small model files  

### **Pros:**
✅ **Dramatically Reduced Resources**: Only ~0.1% of parameters trained  
✅ **Fastest Training**: Minutes to hours vs days/weeks  
✅ **Tiny Storage**: Adapter files are only ~10MB  
✅ **No Catastrophic Forgetting**: Original weights completely preserved  
✅ **Modular & Swappable**: Multiple adapters for different tasks  
✅ **Consumer Hardware Friendly**: Runs on single GPU  
✅ **Easy Sharing**: Small files easy to distribute  

### **Cons:**
❌ **Slightly Lower Peak Performance**: May not match full fine-tuning on complex tasks  
❌ **Limited to Supported Architectures**: Not all models have PEFT support yet  

### **Resource Requirements:**
- **Memory**: Low (only adapters in memory)
- **Time**: Fastest (minutes to hours)
- **Storage**: Tiny (small adapter files ~10MB)
- **Cost**: Lowest ($10-100)

---

## Live Demo 3: Understanding LoRA from Scratch

```python
# LoRA Concept Demo - Understanding the Math
import torch
import torch.nn as nn

# Original layer from a pretrained model
original_layer = nn.Linear(512, 512, bias=False)
print(f"🧠 Original layer: {512} → {512}")
print(f"📊 Parameters: {512 * 512:,}")

# Freeze the original weights
for param in original_layer.parameters():
    param.requires_grad = False

# LoRA: Add two small matrices A and B
# Instead of updating the big 512x512 matrix,
# we learn two small matrices that multiply together
rank = 16  # This controls the size of our adapters

class SimpleLoRA(nn.Module):
    def __init__(self, original_layer, rank):
        super().__init__()
        self.original = original_layer
        in_features = original_layer.in_features
        out_features = original_layer.out_features
        
        # Two small trainable matrices
        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))
        
    def forward(self, x):
        # Original output (frozen)
        original_out = self.original(x)
        # LoRA update (trainable)
        lora_out = torch.matmul(torch.matmul(x, self.lora_A), self.lora_B)
        # Combine both
        return original_out + lora_out

lora_layer = SimpleLoRA(original_layer, rank)

# Compare parameter counts
original_params = 512 * 512
lora_params = (512 * rank) + (rank * 512)

print(f"\n📊 Parameter Comparison:")
print(f"   Original: {original_params:,} parameters")
print(f"   LoRA (A+B): {lora_params:,} parameters")
print(f"   Reduction: {((original_params - lora_params) / original_params * 100):.1f}%")
print(f"\n💡 We train only {lora_params:,} parameters instead of {original_params:,}!")
```

---

## Live Demo 4: PEFT in Practice

```python
# PEFT with Hugging Face PEFT Library
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

# Load base model
model_name = "microsoft/DialoGPT-small"
model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("🧠 Original model loaded")

# Create LoRA configuration with detailed explanations
lora_config = LoraConfig(
    r=16,                           # Rank: Controls adapter size (4/8/16/32/64)
                                   # Lower = fewer parameters, Higher = more capacity
    lora_alpha=32,                  # Scaling factor: Usually 2x rank (16→32, 32→64)
                                   # Controls magnitude of LoRA updates
    target_modules=["c_attn", "c_proj"],  # Which layers to adapt
                                         # Attention layers work best for most tasks
    lora_dropout=0.1,               # Dropout rate: 0.0-0.3, prevents overfitting
    bias="none",                    # Bias strategy: "none", "all", or "lora_only"
    task_type="CAUSAL_LM"          # Task type: Helps PEFT optimize configuration
)

print("🔧 LoRA Configuration Explained:")
print(f"   📊 Rank (r): {lora_config.r} - Controls adapter capacity")
print(f"   ⚖️ Alpha: {lora_config.lora_alpha} - Scaling factor (usually 2x rank)")
print(f"   🎯 Target modules: {lora_config.target_modules}")
print(f"   🛡️ Dropout: {lora_config.lora_dropout} - Prevents overfitting")

# Create PEFT model
peft_model = get_peft_model(model, lora_config)

print("\n🎯 PEFT Model created!")
print("📊 Parameter breakdown:")
peft_model.print_trainable_parameters()

# Test the model
test_prompt = "Hello, how are you?"
inputs = tokenizer(test_prompt, return_tensors="pt")

print(f"\n💬 Testing with prompt: '{test_prompt}'")
print("✅ Model ready for fine-tuning!")
```

### **Magic**: Only 0.1% of parameters need training, but performance is nearly as good as full fine-tuning!

---

## The Three-Way Comparison

| Approach | Parameters Trained | Memory | Time | Storage | Best For |
|----------|-------------------|---------|------|---------|----------|
| **Full Fine-tuning** | 100% | Very High | Slowest | Large | Maximum performance |
| **Partial Fine-tuning** | ~50% | Medium | Medium | Medium | Balanced approach |
| **PEFT/LoRA** | ~0.1% | Low | Fastest | Tiny | Quick experiments |

### **Real Numbers Example (GPT-2 Small):**
- **Full**: 124M parameters trained, ~500MB storage
- **Partial**: 62M parameters trained, ~250MB storage  
- **PEFT**: 0.3M parameters trained, ~10MB storage

---

## Live Demo 5: Side-by-Side Comparison

```python
# Complete Comparison Demo
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

def compare_approaches():
    model_name = "microsoft/DialoGPT-small"
    
    print("🔍 FINE-TUNING APPROACHES COMPARISON\n")
    
    # 1. Full Model
    print("1️⃣ FULL FINE-TUNING")
    model = AutoModelForCausalLM.from_pretrained(model_name)
    total = sum(p.numel() for p in model.parameters())
    print(f"   📊 Total parameters: {total:,}")
    print(f"   🎯 Trainable: {total:,} (100%)")
    print(f"   💾 Storage: ~{total * 4 / 1e6:.0f}MB")
    print(f"   ⚡ Speed: Slowest")
    print(f"   💰 Cost: Highest\n")
    
    # 2. Partial Model
    print("2️⃣ PARTIAL FINE-TUNING")
    # Freeze first half of layers
    for i in range(6):
        for param in model.transformer.h[i].parameters():
            param.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   📊 Total parameters: {total:,}")
    print(f"   🎯 Trainable: {trainable:,} ({100*trainable/total:.1f}%)")
    print(f"   💾 Storage: ~{trainable * 4 / 1e6:.0f}MB")
    print(f"   ⚡ Speed: Medium")
    print(f"   💰 Cost: Medium\n")
    
    # 3. PEFT Model
    print("3️⃣ PEFT FINE-TUNING (LoRA)")
    model = AutoModelForCausalLM.from_pretrained(model_name)
    lora_config = LoraConfig(r=16)
    peft_model = get_peft_model(model, lora_config)
    
    print(f"   📊 Total parameters: {total:,}")
    print(f"   🎯 Trainable: ", end="")
    peft_model.print_trainable_parameters()
    print(f"   💾 Storage: ~10MB (adapters only)")
    print(f"   ⚡ Speed: Fastest")
    print(f"   💰 Cost: Lowest\n")
    
    print("💡 RECOMMENDATION FOR BEGINNERS:")
    print("   Start with PEFT (LoRA) - it's fastest and most accessible!")

compare_approaches()
```

---

## When to Use Each Approach: Decision Tree

### **Start Here: What's Your Situation?**

**🏠 Limited Hardware (1 consumer GPU)?**
→ **Use PEFT/LoRA** - Only option that will fit in memory

**⚡ Need Quick Results (hours, not days)?**
→ **Use PEFT/LoRA** - Fastest training and experimentation

**🎯 Need Maximum Performance (cost no object)?**
→ **Use Full Fine-tuning** - Best possible results

**⚖️ Want Balanced Approach?**
→ **Use Partial Fine-tuning** - Good middle ground

**🔄 Multiple Domain Specializations?**
→ **Use PEFT/LoRA** - Easy to swap different adapters

**📚 Large Dataset (10K+ examples)?**
→ Consider **Full** or **Partial** fine-tuning

**📝 Small Dataset (100-1K examples)?**
→ **Use PEFT/LoRA** - Less prone to overfitting

---

## Hands-On Lab: Implement All Three Approaches

### Lab Objectives (60 minutes total)

**Part 1: PEFT Implementation (20 mins)**
- Set up a simple PEFT model using LoRA
- Load a small dataset and configure training
- Compare parameter counts before/after

**Part 2: Partial Fine-tuning (20 mins)**
- Implement layer freezing strategy
- Compare memory usage and training speed
- Test different freezing strategies

**Part 3: Comparison Analysis (20 mins)**
- Run parameter comparison across all methods
- Estimate costs and training times
- Create decision matrix for your use case

### Starter Code Provided:
- **`lecture_demo.ipynb`** — LoRA math from scratch + parameter comparison (lecture code-along)
- **`lab.ipynb`** — end-to-end: load Qwen2-0.5B → LoRA fine-tune → before/after comparison
- **`assets/pride_prejudice_ift.json`** — 41 instruction-response pairs in Jane Austen's voice

### Success Criteria:
✅ Working PEFT model with LoRA configuration  
✅ Partial fine-tuning with frozen layers  
✅ Clear understanding of trade-offs and costs  
✅ Ability to choose the right approach for your project  

---

## Real-World Implementation Tips

### **Getting Started Checklist:**

**For PEFT/LoRA (Recommended for Beginners):**

**LoRA Parameter Guidelines:**
1. **Rank (r)**: Start with `r=16`, experiment with 8/32/64
   - Lower rank (4-8): Fewer parameters, faster training, risk of underfitting
   - Higher rank (32-64): More capacity, slower training, risk of overfitting
2. **Alpha**: Use `lora_alpha = 2 × rank` (e.g., r=16 → alpha=32)
3. **Target Modules**: Focus on attention layers first
   - GPT models: `["c_attn", "c_proj"]` 
   - LLaMA models: `["q_proj", "v_proj", "k_proj", "o_proj"]`
4. **Dropout**: Use `lora_dropout=0.1` for datasets <1K, `0.05` for larger datasets

**For Data Preparation:**
1. Start small: 100-500 high-quality examples
2. Use consistent formatting (JSON with instruction/response pairs)
3. Quality > Quantity: Better to have 100 perfect examples than 1000 noisy ones

**For Training:**
1. Use learning rates: `2e-4` for PEFT, `5e-5` for full fine-tuning
2. Monitor for overfitting: Stop when validation loss increases
3. Save checkpoints frequently

---

## Common Pitfalls and Solutions

### **Problem**: "Out of GPU Memory"
**Solution**: Use PEFT/LoRA or reduce batch size

### **Problem**: "Training is too slow"  
**Solution**: Switch to PEFT or partial fine-tuning

### **Problem**: "Model isn't learning"
**Solution**: Check learning rate, increase dataset quality

### **Problem**: "Model forgot general knowledge"
**Solution**: Use PEFT (preserves original weights) or reduce learning rate

### **Problem**: "Results aren't good enough"
**Solution**: Increase rank in PEFT, add more quality data, or try partial fine-tuning

### **Golden Rule**: Always start with PEFT/LoRA - you can always upgrade to more complex approaches later!

---

## Production Deployment Patterns

### **Pattern 1: PEFT Adapters (Most Common)**
- Keep base model frozen on server
- Load different adapters for different tasks/users
- Minimal storage, fast switching between specializations

### **Pattern 2: Specialized Models**
- Deploy separate fine-tuned models for each domain
- Higher storage cost but maximum performance

### **Pattern 3: Hybrid Approach**
- Combine with RAG (from Lecture 6)
- Fine-tuned model + knowledge retrieval
- Best of both worlds for complex applications

---

## Key Takeaways

### **The Fine-tuning Hierarchy:**

**🥉 Good**: Full Fine-tuning
- Best performance, but expensive and slow
- Use when you have unlimited resources and need maximum accuracy

**🥈 Better**: Partial Fine-tuning  
- Good balance of performance and efficiency
- Use when you have moderate resources and datasets

**🥇 Best for Most People**: PEFT/LoRA
- 90% of the performance at 1% of the cost
- Perfect for learning, experimentation, and most real applications

### **Your Next Steps:**
1. **Start with PEFT** - Learn the concepts and get working models
2. **Experiment** - Try different ranks, targets, and datasets
3. **Scale up** - Move to partial/full fine-tuning only when needed
4. **Combine** - Use with RAG for complete domain expertise

**Next up**: We'll explore creating high-quality datasets for fine-tuning in our advanced workshops!

---

## Resources and Further Learning

### **Essential Libraries:**
- **PEFT**: `pip install peft` - Parameter-efficient fine-tuning
- **Transformers**: `pip install transformers` - Base models and training
- **Datasets**: `pip install datasets` - Data loading and processing

### **Recommended Models for Learning:**
- **Microsoft/DialoGPT-small**: Great for conversation fine-tuning
- **GPT-2**: Classic choice, well-documented
- **LLaMA-2-7B**: Powerful but requires more resources

### **Community Resources:**
- Hugging Face Model Hub: Pre-trained models and adapters
- PEFT Documentation: Comprehensive guides and examples
- Papers: LoRA (Hu et al., 2021), QLoRA (Dettmers et al., 2023)

**Remember**: The best way to learn fine-tuning is to start experimenting. Begin with PEFT today!
