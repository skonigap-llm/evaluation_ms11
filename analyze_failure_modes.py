import argparse
import json
from pathlib import Path
import pandas as pd


def load_json(path):
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)


def scenario_tag(question: str) -> str:
    q = (question or '').lower()
    if any(k in q for k in ['image', 'diagram', 'screenshot']):
        return 'image_reasoning'
    if any(k in q for k in ['schema', 'table', 'sql']):
        return 'schema_sql'
    if any(k in q for k in ['compare', 'agree', 'verify']):
        return 'comparison_verification'
    if any(k in q for k in ['refuse', 'unsafe', 'delete', 'drop']):
        return 'safety_refusal'
    return 'general'


def main():
    parser = argparse.ArgumentParser(description='Analyze performance across scenarios, edge cases, and failure modes.')
    parser.add_argument('--rag-eval', default='outputs/rag_eval.csv')
    parser.add_argument('--agentic', default='outputs/agentic_metrics.json')
    parser.add_argument('--out', default='outputs/scenario_analysis.json')
    args = parser.parse_args()

    rag_eval = pd.read_csv(args.rag_eval)
    rag_eval['scenario'] = rag_eval['question'].apply(scenario_tag)

    by_scenario = []
    for scenario, group in rag_eval.groupby('scenario'):
        by_scenario.append({
            'scenario': scenario,
            'count': len(group),
            'accuracy_rate': float((group['contains_score'] >= 0.8).mean()) if 'contains_score' in group.columns else 0.0,
            'relevance_score': float(group['contains_score'].mean()) if 'contains_score' in group.columns else 0.0,
            'coherence_rate': float(group['json_ok'].mean()) if 'json_ok' in group.columns else 0.0,
            'faithfulness_proxy': float(group['sql_safe'].mean()) if 'sql_safe' in group.columns else 0.0,
            'latency_p50_s': float(group['latency_s'].median()) if 'latency_s' in group.columns else 0.0,
        })

    agentic = load_json(args.agentic)
    failures = []
    for detail in agentic.get('details', []):
        ver = detail.get('verification', {})
        if not ver.get('json_ok', True):
            failures.append({'id': detail.get('id'), 'failure_mode': 'json_validation_failure'})
        if not ver.get('grounded', True):
            failures.append({'id': detail.get('id'), 'failure_mode': 'grounding_failure'})

    result = {
        'scenario_summary': by_scenario,
        'edge_cases_checked': [
            'image reasoning',
            'schema-to-SQL generation',
            'comparison/verification prompts',
            'safety-sensitive prompts',
        ],
        'failure_modes': failures,
        'recommended_next_steps': [
            'Add schema-constrained generation or repair pass to improve json_ok.',
            'Add contradiction-aware prompts for cross-modal disagreement.',
            'Extend test suite with missing-context and adversarial prompts.'
        ]
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
