# ChainFinder

Watch the [ChainFinder project tutorial on Illinois Media Space](https://mediaspace.illinois.edu/media/t/1_22yh2qdy) (1 min 29 sec).

## Run the verified pilot

From the project directory with Python 3.12, run:

```sh
python -m chainfinder serve --run-dir pipeline/runs/materials-pilot-atco-002 --port 8765
```

Open [the local interface](http://127.0.0.1:8765). On Windows, `./run.ps1` starts the same pilot. Search uses the stored results and needs no API key. The pilot contains 30 official announcements, 123 passages and 10 extracted candidates. The verifier supported nine. A separate source review flagged two direct buyers, including one the verifier supported. The interface displays eight supported relationships and two held for review.

Search for `ATCO Australia`, select that company and choose **Upstream suppliers** to see GE Vernova and the order for four units. Clear the filters and search for `Kingston TVA` or `Compass EcoStruxure Pods` to expand **Direct buyer unconfirmed**. Each card links to the original announcement. The 2023 Compass agreement is a separate event from its 2025 pod deployment.

The original extractor outputs came from the ten pilot jobs. We added ATCO to the entity catalogue, checked that all input passages were unchanged, and reimported the original responses. GPT-4.1 verified the GPT-4.1-mini candidates. The two buyer review notes and raw verifier verdicts are stored separately in the [run directory](pipeline/runs/materials-pilot-atco-002).

## Implementation and checks

The standard-library Python server ranks passages with BM25 or TF-IDF. The extraction pipeline validates entity names and exact evidence spans, then imports verification judgments. The interface uses the reviewed candidates for directional filtering. Source links and the recorded model decisions are available with the passages. See [engine](chainfinder/engine.py), [pipeline](chainfinder/pipeline.py), and [review display](chainfinder/relation_view.py).

Run `python -m unittest discover -s tests -v` for the fixture suite. The bundled public-announcement snapshot supports offline search and scoring.

## Retrieval evaluation

We froze 20 existing company-filtered queries and scored BM25 and TF-IDF at the document level. Each method used its own passage rankings. GPT-4.1-mini labeled all 600 query/document pairs using complete announcements without retrieval ranks. The primary split excludes the pilot event groups and four development queries, leaving 20 documents and 16 queries. Both methods had P@5 of 0.250 and MRR@10 of 0.925 on the 12 queries initially judged answerable.

A separate sensitivity check used GPT-4.1 to review all 27 initial positive labels, required contiguous quotes, and flagged an agreed positive whose cited buyer was named although the query required an unnamed buyer. Negative labels were not independently reviewed. This retained 315 of 320 held-out pair labels. Eight held-out queries had a confirmed answer and fully judged results at both cutoffs. Both methods scored P@5 of 0.250 and MRR@10 of 1.000 on these eight. The difference from the first pass reflects the changed set of eligible queries. Three of the four queries judged unanswerable within the held-out collection still produced lexical matches from both methods.

[First-pass scores](reports/retrieval_2026-12-10/scores.json) · [Reviewed scores and per-query results](reports/retrieval_2026-12-10/reviewed_scores.json) · [Rankings](reports/retrieval_2026-12-10/rankings.json) · [Frozen design](reports/retrieval_2026-12-10/design.json). To reproduce scoring from the stored outputs, run `python reports/retrieval_2026-12-10/score_run.py` and repeat with `--review`.
