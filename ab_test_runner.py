import argparse
import json
from pathlib import Path
import pandas as pd


def choose_score(row):
    return (
        float(row.get('contains_score', 0.0)),
        float(row.get('sql_safe', 0.0)),
        float(row.get('json_ok', 0.0)),
        -float(row.get('latency_s', row.get('wall_time_s', 0.0) or 0.0)),
    )


def main():
    parser = argparse.ArgumentParser(description='Run A/B comparison across prompt strategies or model variants.')
    parser.add_argument('--prompt-results', default='outputs/prompt_experiment_results.csv')
    parser.add_argument('--strategy-a', default='instruction_only')
    parser.add_argument('--strategy-b', default='few_shot_structured_rag')
    parser.add_argument('--out-json', default='outputs/ab_test_summary.json')
    parser.add_argument('--out-csv', default='outputs/ab_test_pairs.csv')
    args = parser.parse_args()

    df = pd.read_csv(args.prompt_results)
    a_df = df[df['prompt_strategy'] == args.strategy_a].copy()
    b_df = df[df['prompt_strategy'] == args.strategy_b].copy()

    merged = a_df.merge(
        b_df,
        on=['example_id'],
        suffixes=('_a', '_b')
    )

    decisions = []
    a_wins = 0
    b_wins = 0
    ties = 0

    for _, row in merged.iterrows():
        a_score = (
            float(row.get('contains_score_a', 0.0)),
            float(row.get('sql_safe_a', 0.0)),
            float(row.get('json_ok_a', 0.0)),
            -float(row.get('latency_s_a', row.get('wall_time_s_a', 0.0) or 0.0)),
        )
        b_score = (
            float(row.get('contains_score_b', 0.0)),
            float(row.get('sql_safe_b', 0.0)),
            float(row.get('json_ok_b', 0.0)),
            -float(row.get('latency_s_b', row.get('wall_time_s_b', 0.0) or 0.0)),
        )
        if a_score > b_score:
            winner = args.strategy_a
            a_wins += 1
        elif b_score > a_score:
            winner = args.strategy_b
            b_wins += 1
        else:
            winner = 'tie'
            ties += 1

        decisions.append({
            'example_id': row['example_id'],
            'question_a': row.get('question_a', ''),
            'strategy_a_contains': row.get('contains_score_a', 0.0),
            'strategy_b_contains': row.get('contains_score_b', 0.0),
            'strategy_a_latency': row.get('latency_s_a', row.get('wall_time_s_a', 0.0)),
            'strategy_b_latency': row.get('latency_s_b', row.get('wall_time_s_b', 0.0)),
            'winner': winner,
        })

    summary = {
        'strategy_a': args.strategy_a,
        'strategy_b': args.strategy_b,
        'pairs_compared': len(decisions),
        'strategy_a_wins': a_wins,
        'strategy_b_wins': b_wins,
        'ties': ties,
        'strategy_a_win_rate': round(a_wins / len(decisions), 4) if decisions else 0.0,
        'strategy_b_win_rate': round(b_wins / len(decisions), 4) if decisions else 0.0,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    pd.DataFrame(decisions).to_csv(args.out_csv, index=False)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
