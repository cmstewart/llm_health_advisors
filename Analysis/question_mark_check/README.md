# Question-mark check on the Explorations gap

This folder contains the analysis from aa classifier-independent robustness check for the paper.

## Why

The EPITOME classifiers read only the first 64 tokens of a reply, and GPT-5's replies
(median 81 words) run well past that. If the models tended to put follow-up questions at
the end of a reply, the classifier would miss them and the Explorations gap would be partly
a truncation artifact.

The script in this folder counts question marks on the **full, untruncated** text and 
asks whether the real-vs-AI gap in question-asking still holds, and how many questions 
sit beyond the truncation point.

## Result

The gap is not a truncation artifact. Full output is in `results.txt`.

| | Asks a question, full text | Within first ~45 words | Only after the cutoff |
|---|---|---|---|
| Real clinicians | 21.8% | 18.0% | 3.8% |
| Gemini | 5.1% | 5.0% | 0.1% |
| GPT-5 | 1.0% | 0.7% | 0.3% |
| Grok | 1.2% | 1.2% | 0.05% |

- Nearly all GPT-5 replies exceed the cutoff, yet only 0.2 to 0.4% contain a question that
  appears only after it.
- Truncation hides more questions in real replies (3.8 points) than in AI replies, so the
  classifier-based gap is, if anything, conservative.
- Full-text odds ratios of asking a question (AI vs. real): Gemini 0.19, GPT-5 0.035,
  Grok 0.044, pooled 0.089. Same ordering as the paper's classifier-based Explorations gaps
  (0.16, 0.023, 0.030, pooled 0.053).
- Cutoffs of 35 and 55 words give the same picture.

## Method

- **Sample** matches the paper: replies with layperson or unverified flairs are dropped,
  then threads left without a real reply. 6,453 threads, 8,248 real replies, 126,259 AI
  replies.
- **Weights** as in the paper's models: an AI reply gets `min(1, r / n)`, where `r` is the
  thread's real replies and `n` the AI replies in its thread-model-strategy cell.
- **Pooling** is the equal-weight mean over model-by-strategy groups.
- **Intervals** are 95% percentile intervals from a thread-level bootstrap (2,000 draws).

## Caveats

- The cutoff is approximated in words (45 words for 64 RoBERTa tokens). No tokenizer is used.
- The odds ratios are marginal weighted ratios, not the paper's within-thread,
  length-adjusted estimates, so the two sets of numbers are comparable in direction and
  ordering but not in exact size.
- A question mark is a obviously crude proxy for an Exploration. It catches rhetorical questions and
  misses indirect probes.

## Running

```bash
python question_mark_check.py --data path/to/analysis_dataset_6600.jsonl
python question_mark_check.py --data path/to/analysis_dataset_6600.jsonl --cutoff-words 55
```

Requires `numpy`. The input is the merged dataset built by `build_analysis_dataset.py`.
