import argparse
import random
from pathlib import Path
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description='Prepare a blinded human evaluation sheet for A/B review.')
    parser.add_argument('--prompt-results', default='outputs/prompt_experiment_results.csv')
    parser.add_argument('--strategy-a', default='instruction_only')
    parser.add_argument('--strategy-b', default='few_shot_structured_rag')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--out', default='outputs/human_eval_packet.csv')
    args = parser.parse_args()

    random.seed(args.seed)
    df = pd.read_csv(args.prompt_results)
    a_df = df[df['prompt_strategy'] == args.strategy_a].copy()
    b_df = df[df['prompt_strategy'] == args.strategy_b].copy()
    merged = a_df.merge(b_df, on='example_id', suffixes=('_a', '_b'))

    rows = []
    for _, row in merged.iterrows():
        swap = random.choice([True, False])
        if swap:
            response_a = row.get('raw_text_b', '')
            response_b = row.get('raw_text_a', '')
            mapping = f"A={args.strategy_b}; B={args.strategy_a}"
        else:
            response_a = row.get('raw_text_a', '')
            response_b = row.get('raw_text_b', '')
            mapping = f"A={args.strategy_a}; B={args.strategy_b}"

        rows.append({
            'example_id': row['example_id'],
            'question': row.get('question_a', ''),
            'response_a': response_a,
            'response_b': response_b,
            'score_relevance_a_1to5': '',
            'score_relevance_b_1to5': '',
            'score_coherence_a_1to5': '',
            'score_coherence_b_1to5': '',
            'score_faithfulness_a_1to5': '',
            'score_faithfulness_b_1to5': '',
            'preferred_response': '',
            'reviewer_notes': '',
            'hidden_mapping': mapping,
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f'Wrote human evaluation packet to {out_path}')


if __name__ == '__main__':
    main()
