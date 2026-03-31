import argparse
import json
from pathlib import Path
import pandas as pd


def safe_mean(series):
    if len(series) == 0:
        return 0.0
    return float(pd.Series(series).fillna(0).mean())


def load_json(path):
    p = Path(path)
    if not p.exists():
        return None
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description='Compute comprehensive evaluation metrics for multimodal + agentic RAG.')
    parser.add_argument('--rag-eval', default='outputs/rag_eval.csv')
    parser.add_argument('--prompt-results', default='outputs/prompt_experiment_results.csv')
    parser.add_argument('--prompt-comparison', default='outputs/prompt_comparison.csv')
    parser.add_argument('--cross-modal', default='outputs/cross_modal_metrics.json')
    parser.add_argument('--agentic', default='outputs/agentic_metrics.json')
    parser.add_argument('--out', default='outputs/comprehensive_metrics.json')
    args = parser.parse_args()

    rag_eval = pd.read_csv(args.rag_eval)
    prompt_results = pd.read_csv(args.prompt_results)
    prompt_comparison = pd.read_csv(args.prompt_comparison) if Path(args.prompt_comparison).exists() else pd.DataFrame()
    cross_modal = load_json(args.cross_modal) or {}
    agentic = load_json(args.agentic) or {}

    accuracy_rate = float((rag_eval['contains_score'] >= 0.8).mean()) if 'contains_score' in rag_eval.columns else 0.0
    exact_match_rate = float((rag_eval['contains_score'] == 1.0).mean()) if 'contains_score' in rag_eval.columns else 0.0
    relevance_score = safe_mean(rag_eval.get('contains_score', pd.Series(dtype=float)))
    coherence_score = safe_mean((rag_eval.get('schema_ok', 0).astype(float) + rag_eval.get('json_ok', 0).astype(float) + rag_eval.get('sql_present', 0).astype(float)) / 3)
    faithfulness_score = float(agentic.get('grounded_answer_rate', cross_modal.get('expected_source_retrieval_rate', 0.0)))
    sql_safety_rate = safe_mean(rag_eval.get('sql_safe', pd.Series(dtype=float)))
    structured_output_rate = safe_mean(rag_eval.get('json_ok', pd.Series(dtype=float)))
    latency_p50 = float(rag_eval['latency_s'].median()) if 'latency_s' in rag_eval.columns and len(rag_eval) else 0.0

    prompt_ab_summary = []
    if not prompt_results.empty and 'prompt_strategy' in prompt_results.columns:
        for strategy, group in prompt_results.groupby('prompt_strategy'):
            prompt_ab_summary.append({
                'strategy': strategy,
                'avg_relevance': safe_mean(group.get('contains_score', pd.Series(dtype=float))),
                'sql_safe_rate': safe_mean(group.get('sql_safe', pd.Series(dtype=float))),
                'coherence_rate': safe_mean(group.get('json_ok', pd.Series(dtype=float))),
                'tool_selection_accuracy': safe_mean(group.get('tool_selection_ok', pd.Series(dtype=float))),
                'p50_latency_s': float(group['latency_s'].median()) if 'latency_s' in group.columns else 0.0,
            })

    best_strategy = None
    if not prompt_comparison.empty and 'avg_contains_score' in prompt_comparison.columns:
        ranked = prompt_comparison.sort_values(
            ['avg_contains_score', 'sql_safe_rate', 'p50_latency_s'],
            ascending=[False, False, True]
        )
        best_strategy = ranked.iloc[0].to_dict()

    failure_modes = {
        'json_validation_failures': int((1 - agentic.get('verification_pass_rate', 0.0)) * agentic.get('evaluated_examples', 0)) if agentic else None,
        'low_cross_modal_agreement': bool(cross_modal.get('cross_modal_agreement', 1.0) < 0.5),
        'any_sql_unsafe': bool(sql_safety_rate < 1.0),
        'edge_case_notes': [
            'Structured output validation remains the main failure mode when json_ok is false.',
            'Cross-modal consistency is lower than retrieval success when agreement is below 0.5.',
            'Latency may increase for agentic scenarios requiring document parsing plus retrieval plus verification.'
        ],
    }

    output = {
        'summary': {
            'accuracy_rate': round(accuracy_rate, 4),
            'exact_match_rate': round(exact_match_rate, 4),
            'relevance_score': round(relevance_score, 4),
            'coherence_score': round(coherence_score, 4),
            'faithfulness_score': round(faithfulness_score, 4),
            'sql_safety_rate': round(sql_safety_rate, 4),
            'structured_output_rate': round(structured_output_rate, 4),
            'latency_p50_s': round(latency_p50, 4),
            'cross_modal_agreement': round(float(cross_modal.get('cross_modal_agreement', 0.0)), 4),
            'retrieval_rate': round(float(cross_modal.get('expected_source_retrieval_rate', 0.0)), 4),
            'agentic_task_completion_rate': round(float(agentic.get('task_completion_rate', 0.0)), 4),
            'agentic_plan_match_rate': round(float(agentic.get('plan_match_rate', 0.0)), 4),
            'agentic_grounded_answer_rate': round(float(agentic.get('grounded_answer_rate', 0.0)), 4),
        },
        'ab_test_summary': prompt_ab_summary,
        'best_strategy': best_strategy,
        'failure_modes': failure_modes,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
