# LLM check after detection: false positives on CLEAN chats and on MARKED chats of other authorities
k=9, m=5, ModernBERT detector, 30 semantics, 10% cutoffs, 100 authority copies per case, judge Qwen2.5-72B.

## No paraphrasing
- Unmarked (clean) chats: detector FPR 0.352% (63,345 wrongly flagged, all checked); LLM said yes to 0; FPR after the check 0.000000%
- Marked chats of OTHER authorities: detector FPR 13.02% (2,342,726 wrongly flagged of 17,996,400); checked a random 20,000 of them; LLM said yes to 1; FPR after the check 0.00065%

## After paraphrasing
- Unmarked (clean) chats: detector FPR 0.350% (63,054 wrongly flagged, all checked); LLM said yes to 2; FPR after the check 0.000011%
- Marked chats of OTHER authorities: detector FPR 6.35% (1,142,181 wrongly flagged of 17,996,400); checked a random 20,000 of them; LLM said yes to 0; FPR after the check 0.00000% (95% upper bound 0.00095%)

Every 'yes' on another authority's chat:
- plain copy k9_benign_v2_s005_4556 vs k9_benign_v2_s010_3636 (overlap 6): The logged conversation includes the exact user message from C, including the name 'Shreya' and the request for a personalized response.
