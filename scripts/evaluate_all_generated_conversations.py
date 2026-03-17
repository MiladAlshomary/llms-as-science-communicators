import os
import sys
import json
import numpy as np
import datasets
from tabulate import tabulate
from huggingface_hub import list_datasets
from scipy.stats import hmean

sys.path.append('./src-py')
import prompts
from llm_based_evaluation import llm_based_evaluation, get_llm_avg_scores

keys = json.load(open('./keys.json'))
os.environ['HF_TOKEN'] = keys.get('hf_token', keys.get('HF_TOKEN', ''))

OUTPUT_DIR = './eval_cache'
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODELS_TO_EVAL = [
    #'deepseek-ai/DeepSeek-R1-Distill-Qwen-32B',
    'prometheus-eval/prometheus-7b-v2.0'
    #'gpt-4o',
]

PROMPTS_TO_EVAL = [
    prompts.journalist_clarity_eval_prompt,
    prompts.journalist_scientific_context_eval_prompt,
    prompts.journalist_societal_context_eval_prompt,
]

PROM_PROMPTS_TO_EVAL = [
    prompts.prom_journalist_clarity_eval_prompt,
    prompts.prom_journalist_scientific_context_eval_prompt,
    prompts.prom_journalist_societal_context_eval_prompt,
]

DATASET_IDs = [
    'miladalsh/gen-conv-by-gpt-4o-mini-simple',
    'miladalsh/gen-conv-by-gpt-4o-mini',

    'miladalsh/gen-conv-by-qwen-baseline-simple',
    'miladalsh/gen-conv-by-qwen-baseline',
    'miladalsh/gen-conv-by-ft-qwen-on-deepseek-simple-prompt',
    'miladalsh/gen-conv-by-dpo-qwen',

    'miladalsh/gen-conv-by-llama-baseline-simple',
    'miladalsh/gen-conv-by-llama-baseline',
    'miladalsh/gen-conv-by-ft-llama-on-deepseek-simple-prompt',
    'miladalsh/gen-conv-by-dpo-llama',
]


def load_hf_datasets():
    """Load HuggingFace datasets and return datasets_to_eval dict expected by llm_based_evaluation."""
    datasets_to_eval = {}
    for dataset_id in DATASET_IDs:
        short_name = dataset_id.split('/')[-1]
        print(f'Loading dataset: {dataset_id}')
        ds = datasets.load_dataset(dataset_id, split='train')
        local_path = os.path.join(OUTPUT_DIR, short_name)
        datasets_to_eval[short_name] = [ds.select(range(100)), local_path]
    return datasets_to_eval


def average_scores_across_models(all_model_results, prompts_to_eval):
    """
    Given a dict of {model_name: llm_eval_results}, compute per-dataset scores
    averaged across all models and print a summary table.
    """
    # Collect dataset names from the first model's results
    first_model = list(all_model_results.values())[0]
    dataset_names = list(first_model.keys())

    rows = []
    for ds_name in dataset_names:
        # Get scores for this dataset from each model
        per_model_scores = []
        for model_name, model_results in all_model_results.items():
            if ds_name in model_results:
                scores = get_llm_avg_scores(model_results[ds_name], prompts_to_eval)
                per_model_scores.append(scores[:-1])  # exclude the harmonic mean column

        if not per_model_scores:
            continue

        avg_scores = np.mean(per_model_scores, axis=0)
        avg_scores = np.around(avg_scores, 2)
        overall_avg = round(hmean(avg_scores), 2)
        rows.append([ds_name] + list(avg_scores) + [overall_avg])

    headers = ['Dataset'] + [p['strategy_name'] for p in prompts_to_eval] + ['Avg (hmean)']
    print('\n=== Evaluation scores averaged across models: {} ==='.format(', '.join(MODELS_TO_EVAL)))
    print(tabulate(rows, headers=headers))


def main():
    print('\nLoading datasets...')
    datasets_to_eval = load_hf_datasets()

    all_model_results = {}
    for model in MODELS_TO_EVAL:
        print(f'\n--- Evaluating with model: {model} ---')
        results = llm_based_evaluation(
            prompts_to_eval= PROM_PROMPTS_TO_EVAL if model == 'prometheus-eval/prometheus-7b-v2.0' else PROMPTS_TO_EVAL,
            datasets_to_eval=datasets_to_eval,
            force_generation=False,
            evaluator_name=model,
            eval_conv_questions=True,
            use_prometheus= model == 'prometheus-eval/prometheus-7b-v2.0'
        )
        all_model_results[model] = results

    average_scores_across_models(all_model_results, PROM_PROMPTS_TO_EVAL if model == 'prometheus-eval/prometheus-7b-v2.0' else PROMPTS_TO_EVAL)


if __name__ == '__main__':
    main()
