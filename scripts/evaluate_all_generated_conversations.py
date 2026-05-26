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
    'prometheus-eval/prometheus-13b-v1.0',
    'gpt-4o-mini',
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

deepseek_model = 'deepseek-ai/DeepSeek-R1-Distill-Qwen-32B'
prometheus_model = 'prometheus-eval/prometheus-13b-v1.0'
gpt = 'gpt-4o-mini'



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
    Given a dict of {model_name: llm_eval_results}, print one scores table per
    model and then a final table averaged across all models.
    """
    headers = ['Dataset'] + [p['strategy_name'] for p in prompts_to_eval] + ['Avg (hmean)']
    first_model = list(all_model_results.values())[0]
    dataset_names = list(first_model.keys())

    # Per-model tables
    for model_name, model_results in all_model_results.items():
        rows = []
        for ds_name in dataset_names:
            if ds_name not in model_results:
                continue
            scores = get_llm_avg_scores(model_results[ds_name], prompts_to_eval)
            per_criterion = np.around(scores[:-1], 2)
            overall_avg = round(hmean(per_criterion), 2)
            rows.append([ds_name] + list(per_criterion) + [overall_avg])
        print(f'\n=== Evaluation scores — {model_name} ===')
        print(tabulate(rows, headers=headers))

    # Averaged table
    rows = []
    for ds_name in dataset_names:
        per_model_scores = []
        for model_results in all_model_results.values():
            if ds_name in model_results:
                scores = get_llm_avg_scores(model_results[ds_name], prompts_to_eval)
                per_model_scores.append(scores[:-1])
        if not per_model_scores:
            continue
        avg_scores = np.around(np.mean(per_model_scores, axis=0), 2)
        overall_avg = round(hmean(avg_scores), 2)
        rows.append([ds_name] + list(avg_scores) + [overall_avg])

    print('\n=== Evaluation scores averaged across models: {} ==='.format(', '.join(all_model_results.keys())))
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


def _binary_labels_for_row(item, col):
    """Return (all_questions, binary_labels) for one row and one strategy column.

    good_questions is a list of (question, output) tuples; all_questions is the
    full list of question strings. A question gets label 1 if it appears as the
    first element of any good_questions entry.
    """
    reasons = item[col]['reasons']
    all_questions = reasons['all_questions']
    good_set = {q[0] if isinstance(q, (list, tuple)) else q for q in reasons['good_questions']}
    labels = [1 if q in good_set else 0 for q in all_questions]
    return all_questions, labels


def compute_inter_annotator_agreement(all_model_results):
    """
    Compute pairwise inter-annotator agreement based on binary question labels.

    For each row, extract all_questions and label each 1 (in good_questions) or 0.
    Agreement is measured with Cohen's kappa and percent agreement per dataset and overall.
    """
    from itertools import combinations
    from sklearn.metrics import cohen_kappa_score

    present_models = [m for m in [deepseek_model, prometheus_model, gpt] if m in all_model_results]
    if len(present_models) < 2:
        print('\nSkipping IAA: at least two models must be present in results.')
        return

    strategy_names = [p['strategy_name'] for p in PROMPTS_TO_EVAL]

    # accumulate per-strategy kappa and agreement across all pairs for the final summary
    pair_kappas = {s: [] for s in strategy_names}
    pair_agrees = {s: [] for s in strategy_names}

    for model_a, model_b in combinations(present_models, 2):
        results_a = all_model_results[model_a]
        results_b = all_model_results[model_b]
        label_a = model_a.split('/')[-1]
        label_b = model_b.split('/')[-1]

        rows = []
        all_labels_a = {s: [] for s in strategy_names}
        all_labels_b = {s: [] for s in strategy_names}

        for ds_name in results_a:
            if ds_name not in results_b:
                continue
            ds_a = results_a[ds_name]
            ds_b = results_b[ds_name]
            row = [ds_name]
            for strategy in strategy_names:
                col = f'{strategy}_scoring_parsed'
                try:
                    labels_a, labels_b = [], []
                    for item_a, item_b in zip(ds_a, ds_b):
                        qs_a, la = _binary_labels_for_row(item_a, col)
                        qs_b, lb = _binary_labels_for_row(item_b, col)
                        idx_b = {q: i for i, q in enumerate(qs_b)}
                        idx_a = {q: i for i, q in enumerate(qs_a)}
                        shared = [q for q in qs_a if q in idx_b]
                        labels_a.extend([la[idx_a[q]] for q in shared])
                        labels_b.extend([lb[idx_b[q]] for q in shared])
                    if not labels_a:
                        row.append('N/A')
                        continue
                    kappa = cohen_kappa_score(labels_a, labels_b)
                    agree = np.mean(np.array(labels_a) == np.array(labels_b))
                    row.append(f'k={kappa:.2f} a={agree:.2f}')
                    all_labels_a[strategy].extend(labels_a)
                    all_labels_b[strategy].extend(labels_b)
                except Exception as e:
                    print(e)
                    row.append(f'err: {e}')
            rows.append(row)

        overall_row = ['OVERALL']
        for strategy in strategy_names:
            la = all_labels_a[strategy]
            lb = all_labels_b[strategy]
            if la and lb:
                kappa = cohen_kappa_score(la, lb)
                agree = np.mean(np.array(la) == np.array(lb))
                overall_row.append(f'k={kappa:.2f} a={agree:.2f}')
                pair_kappas[strategy].append(kappa)
                pair_agrees[strategy].append(agree)
            else:
                overall_row.append('N/A')
        rows.append(overall_row)

        headers = ['Dataset'] + strategy_names
        print(f'\n=== Inter-Annotator Agreement ({label_a} vs {label_b}) ===')
        print(tabulate(rows, headers=headers))

    # Summary: average kappa and agreement across all annotator pairs per criterion
    summary_row = ['AVG ACROSS PAIRS']
    for strategy in strategy_names:
        ks = pair_kappas[strategy]
        ag = pair_agrees[strategy]
        if ks:
            summary_row.append(f'k={np.mean(ks):.2f} a={np.mean(ag):.2f}')
        else:
            summary_row.append('N/A')
    print(f'\n=== Average Agreement Across All Annotator Pairs ===')
    print(tabulate([summary_row], headers=[''] + strategy_names))


def main():
    print('\nLoading datasets...')
    datasets_to_eval = load_hf_datasets()

    all_model_results = {}
    for model in MODELS_TO_EVAL:
        print(f'\n--- Evaluating with model: {model} ---')
        results = llm_based_evaluation(
            prompts_to_eval= PROM_PROMPTS_TO_EVAL if model.startswith('prometheus') else PROMPTS_TO_EVAL,
            datasets_to_eval=datasets_to_eval,
            force_generation=False,
            evaluator_name=model,
            eval_conv_questions=True,
            use_prometheus= model.startswith('prometheus')
        )
        all_model_results[model] = results

    prompts_used = PROM_PROMPTS_TO_EVAL if model.startswith('prometheus') else PROMPTS_TO_EVAL
    average_scores_across_models(all_model_results, prompts_used)
    run_significance_tests(all_model_results, prompts_used)
    compute_inter_annotator_agreement(all_model_results)


if __name__ == '__main__':
    main()
