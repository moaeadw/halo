# IronClad review

- Verify the selected model, base model, data and training commands against [the method](WRITEUP.md).
- Run `python3 ironclad/verify_scores.py` from the checkout root to recalculate stored three-seed results. This does not run inference.
- Compare the matched base and selected commands on an H200 with the serving image named in the writeup.
- Confirm all referenced weights, data, cards, writeup and video are readable without signing in.
- Confirm the competition GitHub App has access to the fork. Check the branch named in the description against the published head.
- Match the public post to the Space link and check the final manifest. Keep published artifacts available for the judges.
