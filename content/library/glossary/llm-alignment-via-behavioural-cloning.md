---
title: LLM alignment via behavioural cloning
description: Learn how behavioural cloning fine‑tunes LLMs to imitate human responses, with formulas, code, interview relevance, and related terms.
track: llm-genai
updated: 2026-12-12
review: flagged
---
Behavioural cloning for large language models (LLMs) is a supervised fine‑tuning method that trains the model to reproduce human‑generated text given the same prompts, treating each human reply as a ground‑truth label. The objective is to minimise the cross‑entropy loss between the model’s predicted token distribution and the target token sequence.  

## Explanation  
Behavioural cloning uses a standard language‑model objective: for a prompt‑response pair \((x, y)\) the loss is  
`loss = - sum_i log P_theta(y_i | x, y_{<i})`.  
During fine‑tuning, the model parameters \(\theta\) are updated to reduce this loss over a curated dataset of human responses. Because the training data consists of high‑quality, human‑written completions, the resulting model learns to generate outputs that mirror human style, tone, and factuality, effectively aligning its behaviour with human expectations.  

The process is fully supervised: no reward signals or policy gradients are required. It contrasts with reinforcement learning approaches that optimise a reward model; behavioural cloning relies solely on the quality of the training corpus.  

## Example  
Suppose we have 1 000 prompt‑response pairs. We fine‑tune a 7 B‑parameter GPT‑style model for 3 epochs with a learning rate of \(1\times10^{-5}\).  
```python
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

train_enc = tokenizer(["Prompt 1"], return_tensors="pt")  # dummy example
train_labels = tokenizer(["Human reply 1"], return_tensors="pt")["input_ids"]

training_args = TrainingArguments(
    output_dir="/tmp/behav_clone",
    per_device_train_batch_size=8,
    learning_rate=1e-5,
    num_train_epochs=3,
    logging_steps=100,
)

trainer = Trainer(model=model, args=training_args, train_dataset=train_enc, tokenizer=tokenizer)
trainer.train()
```  
After training, the model’s next‑token probabilities for a new prompt will closely match the distribution seen in the human replies.  

## Why it matters in interviews  
Interviewers ask about behavioural cloning to gauge familiarity with supervised fine‑tuning pipelines, loss functions, and data curation. Understanding its limitations—such as exposure bias and lack of reward optimisation—shows depth in alignment strategies. Demonstrating how to evaluate alignment with metrics like perplexity or human‑judged fidelity is often expected.  

## Related terms  
- **Prompt engineering fundamentals** – designing prompts to elicit desired model behaviour.  
- **RAG vs fine‑tuning** – comparing retrieval‑augmented generation with supervised fine‑tuning.  
- **Parameter‑efficient fine‑tuning techniques** – adapters, LoRA, and prompt tuning that reduce trainable parameters.  
- **LLM bias mitigation strategies** – methods to reduce undesirable biases during fine‑tuning.  
- **Reinforcement learning for dialogue agents** – policy‑gradient approaches that refine behaviour post‑cloning.  
- **Prompt‑based few‑shot evaluation metrics** – scoring model outputs against few‑shot prompts.  

### Frequently asked questions  
#### What is the main difference between behavioural cloning and instruction tuning?  
Behavioural cloning trains on direct human responses to prompts, while instruction tuning trains on instruction–response pairs that emphasise following explicit instructions. The former focuses on mimicking style, the latter on task compliance.  

#### How does behavioural cloning handle out‑of‑distribution prompts?  
Because it learns only from seen prompt–response pairs, it may hallucinate or produce irrelevant text for unseen prompts. Techniques like data augmentation or combining with RLHF can mitigate this.  

#### Can behavioural cloning be combined with RLHF?  
Yes, a common pipeline fine‑tunes with behavioural cloning first, then applies reinforcement learning with a reward model to further align outputs and correct systematic errors.
