import time as T
import torch
import os
import json
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
import logging
from datasets import Dataset

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def enable_input_require_grads(model):
    """Enable gradient computation for input embeddings when using LoRA with gradient checkpointing"""
    def make_inputs_require_grads(module, input, output):
        output.requires_grad_(True)
    model.get_input_embeddings().register_forward_hook(make_inputs_require_grads)

class MaverickTrainer:
    def __init__(self, base_model_path: str, hub_repo: str):
        self.base_model_path = base_model_path
        self.hub_repo = hub_repo
        
    def load_base_maverick(self, args):
        logger.info(f"Loading base maverick from {self.base_model_path}")
        
        model = AutoModelForCausalLM.from_pretrained(
            self.base_model_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )

        config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=args.lora_dropout,
            bias="none",
        )

        enable_input_require_grads(model)
        
        model = get_peft_model(model, config)
        model.print_trainable_parameters()

        return model
    
    def load_tokenizer(self):
        """Load the base Llama 4 Maverick model"""
        logger.info(f"Loading tokenizer from {self.base_model_path}")
        
        tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_path,
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        return tokenizer
    
    def load_and_format_dataset(self, tokenizer, args):
        logger.info("📖 Loading and formatting dataset")
        
        if args.dataset_path:
            DATASET_PATH = args.dataset_path
        else:
            raise FileNotFoundError(f"Dataset not found.")
        
        logger.info(f"Loading dataset from: {DATASET_PATH}")
        data = []
        
        with open(DATASET_PATH, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if line.strip():
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        logger.warning(f"Error parsing line {line_num}: {e}")
                        continue
        
        if not data:
            raise ValueError("No valid data found in dataset")
        
        dataset = Dataset.from_list(data)
        logger.info(f"📊 Loaded {len(dataset)} conversations")
        
        def format_conversation(example):
            messages = example['messages']
            
            try:
                formatted_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False
                )
            except Exception as e:
                logger.warning(f"Chat template failed, using manual formatting: {e}")
                conversation = []
                for msg in messages:
                    if msg['role'] == 'system':
                        conversation.append(f"System: {msg['content']}")
                    elif msg['role'] == 'user':
                        conversation.append(f"User: {msg['content']}")
                    elif msg['role'] == 'assistant':
                        conversation.append(f"Assistant: {msg['content']}")
                
                formatted_text = "\n".join(conversation)
            
            return {"text": formatted_text}
        
        logger.info("Formatting conversations for Maverick training...")
        formatted_dataset = dataset.map(
            format_conversation,
            num_proc=4,
            desc="Formatting conversations",
            load_from_cache_file=False,
        )
        
        initial_count = len(formatted_dataset)
        formatted_dataset = formatted_dataset.filter(
            lambda x: len(x['text'].strip()) > 10,
            desc="Filtering valid conversations"
        )
        final_count = len(formatted_dataset)
        
        logger.info(f"✅ Formatted {final_count} valid conversations (filtered {initial_count - final_count} invalid)")
        
        if len(formatted_dataset) > 0:
            sample_text = formatted_dataset[0]['text'][:200] + "..." if len(formatted_dataset[0]['text']) > 200 else formatted_dataset[0]['text']
            logger.info(f"Sample formatted text: {sample_text}")
        
        return formatted_dataset
    
    def create_trainer(self, model, tokenizer, args):
        print("creating trainer")

        formatted_dataset = self.load_and_format_dataset(tokenizer, args)
        
        def tokenize_function(examples):
            tokenized = tokenizer(
                examples["text"],
                truncation=True,
                padding=False,
                max_length=args.max_length,
                return_overflowing_tokens=False,
            )
            tokenized["labels"] = tokenized["input_ids"].copy()
            return tokenized
        
        tokenized_dataset = formatted_dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=formatted_dataset.column_names,
            desc="Tokenizing"
        )

        training_args = TrainingArguments(
            self.base_model_path,
            remove_unused_columns=False,
            eval_strategy="no",
            save_strategy=args.save_strategy,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            per_device_eval_batch_size=args.batch_size,
            bf16=True,
            fp16=False,
            num_train_epochs=args.num_train_epochs,
            logging_steps=args.logging_steps,
            load_best_model_at_end=False,
            label_names=["labels"],
            dataloader_pin_memory=False,
            gradient_checkpointing=True,
        )

        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
            pad_to_multiple_of=8,
        )

        trainer = Trainer(
            model,
            training_args,
            train_dataset=tokenized_dataset,
            data_collator=data_collator,
            processing_class=tokenizer,
        )

        return trainer
        
        
    
    def save_lora_adapters(self, model, tokenizer=None):
        logger.info(f"Saving LoRA adapters to {self.hub_repo}")

        if self.hub_repo:
            logger.info(f"Pushing LoRA adapters to Hugging Face Hub: {self.hub_repo}")
            try:
                model.push_to_hub(
                    self.hub_repo,
                    safe_serialization=True,
                    private=True,
                    commit_message="Upload LoRA adapters for fine-tuned model"
                )
                
                if tokenizer:
                    tokenizer.push_to_hub(
                        self.hub_repo,
                        commit_message="Upload tokenizer for LoRA model"
                    )
                
                logger.info(f"Successfully pushed LoRA adapters and tokenizer to {self.hub_repo}")
                logger.info("Users can load with: AutoModelForCausalLM.from_pretrained('meta-llama/Llama-4-Maverick-17B-128E')")
                logger.info(f"Then apply LoRA: PeftModel.from_pretrained(model, '{self.hub_repo}')")
                
            except Exception as e:
                logger.error(f"Failed to push LoRA adapters to hub: {str(e)}")
                logger.info("LoRA adapters are saved locally in checkpoints")
                raise e
        else:
            print("skipped pushing to hub")
    
    def train_and_save(self, args):
        try:
            model = self.load_base_maverick(args)
            tokenizer = self.load_tokenizer()
            trainer = self.create_trainer(model, tokenizer, args)

            trainer.train()
            
            logger.info("Saving LoRA adapters...")
            self.save_lora_adapters(model, tokenizer)
            
            return True
            
        except Exception as e:
            logger.error(f"Error during training and model saving: {str(e)}")
            raise e

# Run: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python ./scripts/maverick_tune.py
def main():
    parser = argparse.ArgumentParser(description='Train Maverick model with adjustable parameters')
    
    parser.add_argument('--base_model', type=str, default='meta-llama/Llama-4-Maverick-17B-128E',
                       help='Base model path or name')
    parser.add_argument('--hub_repo', type=str, 
                       default=f'bravehead/LoRA-Adapters-Llama-4-Maverick-17B-128E-dummy-{T.strftime("%Y%m%d-%H%M%S")}',
                       help='Hub repository name for pushing adapters')
    
    parser.add_argument('--lora_r', type=int, default=8, help='LoRA rank')
    parser.add_argument('--lora_alpha', type=int, default=16, help='LoRA alpha parameter')
    parser.add_argument('--lora_dropout', type=float, default=0.1, help='LoRA dropout rate')
    
    parser.add_argument('--learning_rate', type=float, default=5e-3, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=1, help='Per device train batch size')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=8, help='Gradient accumulation steps')
    parser.add_argument('--num_train_epochs', type=int, default=5, help='Number of training epochs')
    parser.add_argument('--max_length', type=int, default=32, help='Maximum sequence length')
    parser.add_argument('--logging_steps', type=int, default=10, help='Logging steps')
    parser.add_argument('--save_strategy', type=str, default='epoch', help='Save strategy')
    
    parser.add_argument('--dataset_path', type=str, default=None, help='Path to dataset file')
    
    args = parser.parse_args()
    
    trainer = MaverickTrainer(
        base_model_path=args.base_model,
        hub_repo=args.hub_repo
    )
    
    trainer.train_and_save(args)

if __name__ == "__main__":
    main()