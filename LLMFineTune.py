from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from unsloth import is_bfloat16_supported
# from transformers import TrainingArguments

max_seq_length = 512
dtype = None 
load_in_4bit = True

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0, 
    bias = "none",    
    use_gradient_checkpointing = "unsloth",
    random_state = 42,
)

dataset = load_dataset("json", data_files="devesh_sft_final.jsonl", split="train")


def formatting_prompts_func(examples):
    convos = examples["messages"]
    texts = []
    for convo in convos:
        text = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{convo[0]['content']}<|eot_id|>"
        text += f"<|start_header_id|>user<|end_header_id|>\n\n{convo[1]['content']}<|eot_id|>"
        text += f"<|start_header_id|>assistant<|end_header_id|>\n\n{convo[2]['content']}<|eot_id|>"
        texts.append(text)
    return { "text" : texts, }

dataset = dataset.map(formatting_prompts_func, batched = True)

# Use SFTConfig instead of TrainingArguments to avoid internal conversion errors
training_args = SFTConfig(
    per_device_train_batch_size = 1, # Minimal footprint
    gradient_accumulation_steps = 16, # High accumulation for stability
    warmup_steps = 5,
    max_steps = 60,
    learning_rate = 2e-4,
    fp16 = True,
    logging_steps = 1,
    optim = "adamw_8bit", # Mandatory for 4GB-8GB VRAM
    output_dir = "outputs",
    dataset_text_field = "text",
    max_seq_length = 512, # Drastically reduced
    push_to_hub = False,
)

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_num_proc = 1, # Save System RAM
    args = training_args,
)
trainer_stats = trainer.train()

model.save_pretrained_gguf("devesh_model", tokenizer, quantization_method = "q4_k_m")