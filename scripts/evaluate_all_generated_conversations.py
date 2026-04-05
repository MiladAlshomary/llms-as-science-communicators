import os
import sys
import json
import numpy as np
import datasets
from tabulate import tabulate
from huggingface_hub import list_datasets
from scipy.stats import hmean, mannwhitneyu, spearmanr, pearsonr

sys.path.append('./src-py')
import prompts
from llm_based_evaluation import llm_based_evaluation, get_llm_avg_scores

keys = json.load(open('./keys.json'))
os.environ['HF_TOKEN'] = keys.get('hf_token', keys.get('HF_TOKEN', ''))

OUTPUT_DIR = '/mnt/swordfish-pool2/milad/communicating-science-to-the-public/new-eval_experiment_500/ds_evals'

os.makedirs(OUTPUT_DIR, exist_ok=True)

MODELS_TO_EVAL = [
    'deepseek-ai/DeepSeek-R1-Distill-Qwen-32B',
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

# DATASET_IDs = [
#     'miladalsh/gen-conv-by-llama-baseline',
#     'miladalsh/gen-conv-by-ft-llama-on-deepseek-simple-prompt',
#     'miladalsh/gen-conv-by-dpo-llama',
# ]

SIGNIFICANCE_TEST = [
    ['miladalsh/gen-conv-by-gpt-4o-mini', 'miladalsh/gen-conv-by-gpt-4o-mini-simple'],

    ['miladalsh/gen-conv-by-qwen-baseline', 'miladalsh/gen-conv-by-qwen-baseline-simple'],
    ['miladalsh/gen-conv-by-ft-qwen-on-deepseek-simple-prompt', 'miladalsh/gen-conv-by-qwen-baseline'],
    ['miladalsh/gen-conv-by-dpo-qwen','miladalsh/gen-conv-by-ft-qwen-on-deepseek-simple-prompt'],
    ['miladalsh/gen-conv-by-dpo-qwen', 'miladalsh/gen-conv-by-qwen-baseline'],
    

    ['miladalsh/gen-conv-by-llama-baseline', 'miladalsh/gen-conv-by-llama-baseline-simple'],
    ['miladalsh/gen-conv-by-ft-llama-on-deepseek-simple-prompt', 'miladalsh/gen-conv-by-llama-baseline'],
    ['miladalsh/gen-conv-by-dpo-llama', 'miladalsh/gen-conv-by-ft-llama-on-deepseek-simple-prompt'],
    ['miladalsh/gen-conv-by-dpo-llama',  'miladalsh/gen-conv-by-llama-baseline'],
]

def load_hf_datasets():
    """Load HuggingFace datasets and return datasets_to_eval dict expected by llm_based_evaluation."""
    datasets_to_eval = {}
    for dataset_id in DATASET_IDs:
        short_name = dataset_id.split('/')[-1]
        print(f'Loading dataset: {dataset_id}')
        ds = datasets.load_dataset(dataset_id, split='train')
        local_path = os.path.join(OUTPUT_DIR, short_name)
        datasets_to_eval[short_name] = [ds, local_path]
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


def run_significance_tests(all_model_results, prompts_to_eval):
    """
    For each pair in SIGNIFICANCE_TEST, run a one-sided Mann-Whitney U test
    to check whether dataset A scores are significantly higher than dataset B,
    for each prompt in prompts_to_eval. Scores are averaged across models per item.
    """
    def get_per_item_scores(ds_short_name, prompt):
        col = '{}_scoring_parsed'.format(prompt['strategy_name'])
        per_model = []
        for model_results in all_model_results.values():
            if ds_short_name in model_results:
                ds = model_results[ds_short_name]
                scores = [item[col]['score'] for item in ds]
                per_model.append(scores)
        if not per_model:
            return None
        return np.mean(per_model, axis=0).tolist()

    headers = ['Dataset A', 'Dataset B'] + [p['strategy_name'] for p in prompts_to_eval]
    rows = []
    for pair in SIGNIFICANCE_TEST:
        ds_a_id, ds_b_id = pair
        ds_a = ds_a_id.split('/')[-1]
        ds_b = ds_b_id.split('/')[-1]
        row = [ds_a, ds_b]
        for prompt in prompts_to_eval:
            scores_a = get_per_item_scores(ds_a, prompt)
            scores_b = get_per_item_scores(ds_b, prompt)
            if scores_a is None or scores_b is None:
                row.append('N/A')
                continue
            _, p_val = mannwhitneyu(scores_a, scores_b, alternative='greater')
            sig = ' *' if p_val < 0.05 else ''
            row.append('p={:.3f}{}'.format(p_val, sig))
        rows.append(row)

    print('\n=== Significance Tests (H1: A > B, one-sided Mann-Whitney U) ===')
    print(tabulate(rows, headers=headers))


def compute_inter_annotator_agreement(all_model_results):
    """
    Compute inter-annotator agreement (Spearman and Pearson correlation)
    between DeepSeek and Prometheus per dataset and overall.

    Both models use the same strategy_name keys, so scores are matched directly.
    """
    deepseek_model = 'deepseek-ai/DeepSeek-R1-Distill-Qwen-32B'
    prometheus_model = 'prometheus-eval/prometheus-7b-v2.0'

    if deepseek_model not in all_model_results or prometheus_model not in all_model_results:
        print('\nSkipping IAA: both models must be present in results.')
        return

    deepseek_results = all_model_results[deepseek_model]
    prometheus_results = all_model_results[prometheus_model]

    # strategy names are the same for both models
    strategy_names = [p['strategy_name'] for p in PROMPTS_TO_EVAL]

    rows = []
    all_deepseek_scores = {s: [] for s in strategy_names}
    all_prometheus_scores = {s: [] for s in strategy_names}

    for ds_name in deepseek_results:
        if ds_name not in prometheus_results:
            continue
        ds_deepseek = deepseek_results[ds_name]
        ds_prometheus = prometheus_results[ds_name]
        row = [ds_name]
        for strategy in strategy_names:
            col = f'{strategy}_scoring_parsed'
            try:
                scores_d = [item[col]['score'] for item in ds_deepseek]
                scores_p = [item[col]['score'] for item in ds_prometheus]
                rho, _ = spearmanr(scores_d, scores_p)
                r, _   = pearsonr(scores_d, scores_p)
                row.append(f'ρ={rho:.2f} r={r:.2f}')
                all_deepseek_scores[strategy].extend(scores_d)
                all_prometheus_scores[strategy].extend(scores_p)
            except Exception as e:
                row.append(f'err: {e}')
        rows.append(row)

    # Overall row across all datasets
    overall_row = ['OVERALL']
    for strategy in strategy_names:
        scores_d = all_deepseek_scores[strategy]
        scores_p = all_prometheus_scores[strategy]
        if scores_d and scores_p:
            rho, _ = spearmanr(scores_d, scores_p)
            r, _   = pearsonr(scores_d, scores_p)
            overall_row.append(f'ρ={rho:.2f} r={r:.2f}')
        else:
            overall_row.append('N/A')
    rows.append(overall_row)

    headers = ['Dataset'] + strategy_names
    print(f'\n=== Inter-Annotator Agreement ({deepseek_model.split("/")[-1]} vs {prometheus_model.split("/")[-1]}) ===')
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

    prompts_used = PROM_PROMPTS_TO_EVAL if model == 'prometheus-eval/prometheus-7b-v2.0' else PROMPTS_TO_EVAL
    average_scores_across_models(all_model_results, prompts_used)
    run_significance_tests(all_model_results, prompts_used)
    compute_inter_annotator_agreement(all_model_results)


if __name__ == '__main__':
    main()
