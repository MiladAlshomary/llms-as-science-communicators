### Synthesizing conversation dataset


### Processing conversation dataset for SFT training

For LLAMA-3:

python prepare_dataset.py /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-deepseek-final-conv-ds-cleaned/ /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-deepseek-final-conv-ds-preprocessed-for-llama3/ meta-llama/Meta-Llama-3-8B-Instruct --max_num_turns=20

For Qwen:

python prepare_dataset.py /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-deepseek-final-conv-ds-cleaned/ /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-deepseek-final-conv-ds-preprocessed-for-qwen/ Qwen/Qwen2.5-7B-Instruct --max_num_turns=20


### Training

CUDA_VISIBLE_DEVICES=2 python /mnt/swordfish-pool2/milad/code/llms-as-science-communicators/src-py/training_llm_on_conversations.py train /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-deepseek-final-conv-ds-preprocessed-for-qwen/train_journalist_ds /mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/ --training_epochs 1 --run_name new-qwen-trained-journalist-on-deepseek-1epochs-final --model_name Qwen/Qwen2.5-7B-Instruct --eval_steps 100 --lora_rank 16 --lora_alpha 32


CUDA_VISIBLE_DEVICES=4 python /mnt/swordfish-pool2/milad/code/llms-as-science-communicators/src-py/training_llm_on_conversations.py train /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-deepseek-final-conv-ds-preprocessed-for-llama3/train_journalist_ds /mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/ --training_epochs 1 --run_name new-llama3-trained-journalist-on-deepseek-1epochs-final --model_name meta-llama/Meta-Llama-3-8B-Instruct --eval_steps 100 --lora_rank 16 --lora_alpha 32


### Generating Conversations

CUDA_VISIBLE_DEVICES=1,5 python generate_conversations.py /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/processed_test_ds_sample/ /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/baseline_qwen_gen_conv --journalist_base_model_name Qwen/Qwen2.5-7B-Instruct --researcher_base_model_name Qwen/Qwen2.5-7B-Instruct

CUDA_VISIBLE_DEVICES=2,6 python generate_conversations.py /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/processed_test_ds_sample/ /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/baseline_llama3_gen_conv --journalist_base_model_name meta-llama/Meta-Llama-3-8B-Instruct --researcher_base_model_name meta-llama/Meta-Llama-3-8B-Instruct

CUDA_VISIBLE_DEVICES=4,7 python generate_conversations.py /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/processed_test_ds_sample/ /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/ft_llama3_gen_conv --journalist_base_model_name meta-llama/Meta-Llama-3-8B-Instruct --journalist_adapter_name /mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/new-llama3-trained-journalist-on-deepseek/  --researcher_base_model_name meta-llama/Meta-Llama-3-8B-Instruct --researcher_adapter_name /mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/new-llama3-trained-researcher-on-deepseek/

CUDA_VISIBLE_DEVICES=1,5 python generate_conversations.py /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/processed_test_ds_sample/ /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/ft_qwen_gen_conv --journalist_base_model_name Qwen/Qwen2.5-7B-Instruct --journalist_adapter_name /mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/new-qwen-trained-journalist-on-deepseek-3epochs/  --researcher_base_model_name Qwen/Qwen2.5-7B-Instruct --researcher_adapter_name /mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/new-qwen-trained-researcher-on-deepseek-3epochs/


### Generating Conversations with fixed researcher

### GPT-4o baseline 
CUDA_VISIBLE_DEVICES=2,3 python generate_conversations.py /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/processed_test_ds_sample/ /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/gpt_4o_mini_conv --researcher_base_model_name meta-llama/Meta-Llama-3-8B-Instruct --journalist_base_model_name gpt-4o-mini --baseline_researcher

// Simple prompt (changing the code to simple prompt)
CUDA_VISIBLE_DEVICES=0,7 python generate_conversations.py /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/processed_test_ds_sample/ /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/gpt_4o_mini_conv_simple_prompt --researcher_base_model_name meta-llama/Meta-Llama-3-8B-Instruct --journalist_base_model_name gpt-4o-mini --baseline_researcher

### Qwen baseline
CUDA_VISIBLE_DEVICES=0,1 python generate_conversations.py /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/processed_test_ds_sample/ /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/baseline_qwen_gen_conv_fixed_researcher --researcher_base_model_name meta-llama/Meta-Llama-3-8B-Instruct --journalist_base_model_name Qwen/Qwen2.5-7B-Instruct --baseline_researcher

### Qwen fine-tuned

CUDA_VISIBLE_DEVICES=1,2 python generate_conversations.py /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/processed_test_ds_sample/ /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/ft_llama3_gen_conv_fixed_researcher/ --researcher_base_model_name meta-llama/Meta-Llama-3-8B-Instruct --journalist_base_model_name Qwen/Qwen2.5-7B-Instruct --journalist_adapter_name /mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/new-qwen-trained-journalist-on-deepseek-3epochs-final --baseline_researcher

### Qwen DPO
CUDA_VISIBLE_DEVICES=2,3 python generate_conversations.py /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/processed_test_ds_sample/ /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/dpo_qwen_gen_conv_fixed_researcher/ --researcher_base_model_name meta-llama/Meta-Llama-3-8B-Instruct --journalist_base_model_name /mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/new-qwen-trained-journalist-on-deepseek-3epochs-full-model/ --journalist_adapter_name /mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/qwen-dpo-journalist-7b-lora/ --baseline_researcher

### llama3 baseline

CUDA_VISIBLE_DEVICES=0,1 python generate_conversations.py /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/processed_test_ds_sample/ /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/ft_llama3_gen_conv_fixed_researcher --researcher_base_model_name meta-llama/Meta-Llama-3-8B-Instruct --journalist_base_model_name meta-llama/Meta-Llama-3-8B-Instruct --baseline_researcher

### llama3 fine-tuned

CUDA_VISIBLE_DEVICES=1,2 python generate_conversations.py /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/processed_test_ds_sample/ /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/ft_llama3_gen_conv_fixed_researcher/ --researcher_base_model_name meta-llama/Meta-Llama-3-8B-Instruct --journalist_base_model_name meta-llama/Meta-Llama-3-8B-Instruct --journalist_adapter_name /mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/new-llama3-trained-journalist-on-deepseek-3epochs-final --baseline_researcher

### llama3 DPO

CUDA_VISIBLE_DEVICES=2,4 python generate_conversations.py /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/processed_test_ds_sample/ /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/dpo_llama3_gen_conv_fixed_researcher/ --researcher_base_model_name meta-llama/Meta-Llama-3-8B-Instruct --journalist_base_model_name meta-llama/Meta-Llama-3-8B-Instruct --journalist_adapter_name /mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/ --baseline_researcher


### Running VLLM server

Running the vllm server:

#### Finte-tuned Llama-3 journalist
CUDA_VISIBLE_DEVICES=2 vllm serve meta-llama/Meta-Llama-3-8B-Instruct --max-model-len 3000 --enable-lora --lora-modules 'llm_journalist'="/mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/llama3-trained-journalist-on-deepseek/" --port 7777

#### Baseline Llama-3 journalist
CUDA_VISIBLE_DEVICES=3 vllm serve meta-llama/Meta-Llama-3-8B-Instruct --max-model-len 3000 --port 7789

#### Baseline DeepSeek journalist
CUDA_VISIBLE_DEVICES=4 vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-14B --max-model-len 3000 --port 7790


## DPO training

### Generating preference data

python synthesize_dpo_conversational_pref.py --num_samples 20000  --output_dir /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-deepseek-final-conv-ds-with-preference-data-20k/

### Training

Training Llama-3

CUDA_VISIBLE_DEVICES=3 python dpo_training.py --model_name /mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/new-llama3-trained-journalist-on-deepseek-3epochs-final-full-model/ --tokenizer_name meta-llama/Meta-Llama-3-8B-Instruct --dataset_path /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-deepseek-final-conv-ds-with-preference-data-20k/ --output_dir /mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/llama3-dpo-journalist-7b-lora --run_name llama3-dpo-journalist-7b-lora

Training Qwen

CUDA_VISIBLE_DEVICES=3 python dpo_training.py --model_name /mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/new-llama3-trained-journalist-on-deepseek-3epochs-final-full-model/ --tokenizer_name Qwen/Qwen2.5-7B-Instruct --dataset_path /mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-deepseek-final-conv-ds-with-preference-data-20k/ --output_dir /mnt/swordfish-pool2/milad/communicating-science-to-the-public/models/qwen-dpo-journalist-7b-lora --run_name qwen-dpo-journalist-7b-lora
