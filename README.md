# Simple Maverick Script - Fine-tuning Llama 4 Maverick with LoRA

NOTE: This readme is AI generated!

This repository contains a training script for fine-tuning the Llama 4 Maverick model using LoRA (Low-Rank Adaptation) adapters. The script enables efficient fine-tuning with reduced memory requirements while maintaining model performance.

## Features

- **LoRA Fine-tuning**: Efficient parameter-efficient fine-tuning using LoRA adapters
- **Automatic Model Management**: Handles model loading, tokenization, and dataset formatting
- **Hugging Face Integration**: Automatic pushing of trained adapters to Hugging Face Hub
- **Flexible Configuration**: Configurable hyperparameters via command-line arguments
- **Memory Optimization**: Uses gradient checkpointing and optimized memory allocation

## Setup

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- Sufficient disk space for model weights and dataset

### Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd maverick-script
```

2. Run the setup script to install dependencies:
```bash
chmod +x setup.sh
./setup.sh
```

This will install:
- PyTorch with CUDA support
- Transformers library
- PEFT (Parameter-Efficient Fine-Tuning)
- Other required dependencies

## Usage

### Basic Usage

```bash
python main.py --dataset_path /path/to/your/dataset.jsonl
```

### Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--base_model` | str | `meta-llama/Llama-4-Maverick-17B-128E` | Base model path or Hugging Face model name |
| `--hub_repo` | str | Auto-generated | Hugging Face Hub repository for pushing adapters |
| `--dataset_path` | str | None (Required) | Path to your training dataset file |
| `--lora_r` | int | 8 | LoRA rank parameter |
| `--lora_alpha` | int | 16 | LoRA alpha scaling parameter |
| `--lora_dropout` | float | 0.1 | LoRA dropout rate |
| `--learning_rate` | float | 5e-3 | Learning rate for training |
| `--batch_size` | int | 1 | Per-device training batch size |
| `--gradient_accumulation_steps` | int | 8 | Number of gradient accumulation steps |
| `--num_train_epochs` | int | 5 | Number of training epochs |
| `--max_length` | int | 32 | Maximum sequence length for tokenization |
| `--logging_steps` | int | 10 | Number of steps between logging outputs |
| `--save_strategy` | str | `epoch` | When to save checkpoints (`epoch`, `steps`, etc.) |

### Example Commands

**Basic training with custom dataset:**
```bash
python main.py --dataset_path ./data/conversations.jsonl
```

**Training with custom hyperparameters:**
```bash
python main.py \
    --dataset_path ./data/conversations.jsonl \
    --learning_rate 1e-4 \
    --batch_size 2 \
    --num_train_epochs 3 \
    --lora_r 16 \
    --max_length 512
```

**Training with custom Hub repository:**
```bash
python main.py \
    --dataset_path ./data/conversations.jsonl \
    --hub_repo "your-username/custom-maverick-adapters"
```

## Dataset Format

The script expects a JSONL (JSON Lines) file where each line contains a conversation in the following format:

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant."
    },
    {
      "role": "user", 
      "content": "Hello, how are you?"
    },
    {
      "role": "assistant",
      "content": "I'm doing well, thank you for asking! How can I help you today?"
    }
  ]
}
```

### Dataset Requirements

- Each line must be valid JSON
- The `messages` field should contain a list of message objects
- Each message should have `role` and `content` fields
- Supported roles: `system`, `user`, `assistant`
- Conversations with less than 10 characters will be filtered out

## Memory Requirements

- **GPU Memory**: Minimum 16GB VRAM recommended for the 17B model
- **System RAM**: 32GB+ recommended
- **Storage**: 50GB+ free space for model weights and checkpoints

## Environment Variables

The script automatically sets:
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

You can also set this manually before running:
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python main.py --dataset_path ./data/conversations.jsonl
```

## Output

After successful training, the script will:

1. **Save LoRA Adapters**: Upload trained adapters to the specified Hugging Face Hub repository
2. **Save Tokenizer**: Upload the tokenizer configuration
3. **Generate Usage Instructions**: Provide commands for loading the trained model

### Loading Trained Model

After training, you can load your fine-tuned model as follows:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load base model
base_model = AutoModelForCausalLM.from_pretrained('meta-llama/Llama-4-Maverick-17B-128E')

# Load your trained LoRA adapters
model = PeftModel.from_pretrained(base_model, 'your-username/your-adapter-repo')

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained('your-username/your-adapter-repo')
```

## Troubleshooting

### Common Issues

**Out of Memory Error:**
- Reduce `--batch_size` to 1
- Increase `--gradient_accumulation_steps`
- Reduce `--max_length`

**Dataset Loading Error:**
- Ensure your dataset file exists and is in valid JSONL format
- Check that each line contains valid JSON with the expected structure

**Model Loading Error:**
- Verify you have access to the base model (may require Hugging Face authentication)
- Ensure sufficient disk space and memory

### Performance Tips

- Use `--batch_size 1` with higher `--gradient_accumulation_steps` for memory efficiency
- Adjust `--max_length` based on your dataset's typical conversation length
- Monitor GPU memory usage and adjust parameters accordingly

## License

This script is provided as-is for educational and research purposes. Please ensure compliance with the Llama 4 Maverick model license and terms of use.

## Contributing

Feel free to submit issues and enhancement requests!
