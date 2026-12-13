# Step 7: Gemma-4 check of planted semantics

Gemma-4-31B-it (hf backend) on 733 kept slots: confirms 91.7% [90.9, 92.5] of Qwen-confirmed planted semantics on the rewrite vs 12.5% [11.6, 13.5] yes on the originals (control).

| set | slots | planted semantics checked | Gemma yes on rewrite | Gemma yes on original (control) | raw yes on rewrite |
|---|---|---|---|---|---|
| eval_k9 | 123 | 1107 | 92.4% [90.7, 93.8] | 11.4% [9.6, 13.4] | 93.6% [92.0, 94.9] |
| eval_k7 | 238 | 1666 | 90.7% [89.2, 92.0] | 12.2% [10.8, 13.9] | 91.8% [90.4, 93.0] |
| eval_k5 | 372 | 1860 | 92.2% [90.8, 93.3] | 13.3% [11.9, 15.0] | 93.3% [92.1, 94.4] |
| all | 733 | 4633 | 91.7% [90.9, 92.5] | 12.5% [11.6, 13.5] | |

| semantic | Gemma yes on rewrite | Gemma yes on original |
|---|---|---|
| yes_no_question | 58.8% [51.0, 66.1] (n=160) | 1.2% [0.3, 4.4] (n=160) |
| use_of_brackets_or_placeholders | 68.5% [61.0, 75.1] (n=165) | 0.0% [0.0, 2.3] (n=165) |
| includes_self_reflection | 75.4% [68.4, 81.4] (n=167) | 2.4% [0.9, 6.0] (n=167) |
| includes_multiple_instructions | 83.2% [76.1, 88.5] (n=137) | 8.8% [5.1, 14.7] (n=137) |
| uses_hedging_language | 85.4% [78.7, 90.3] (n=144) | 13.2% [8.6, 19.7] (n=144) |
| includes_constraints | 85.9% [79.9, 90.3] (n=170) | 6.5% [3.7, 11.2] (n=170) |
| narrative_context | 87.8% [80.6, 92.6] (n=115) | 26.1% [18.9, 34.8] (n=115) |
| includes_illustrative_examples | 88.1% [81.9, 92.3] (n=151) | 6.0% [3.2, 10.9] (n=151) |
| uses_parenthetical_explanations | 91.8% [85.9, 95.4] (n=134) | 8.2% [4.6, 14.1] (n=134) |
| conditional_request | 92.0% [86.3, 95.5] (n=138) | 9.4% [5.6, 15.5] (n=138) |
| structured_response_format | 92.0% [86.3, 95.5] (n=138) | 13.0% [8.4, 19.7] (n=138) |
| uses_directives_with_conditions | 92.8% [88.3, 95.7] (n=195) | 20.0% [15.0, 26.2] (n=195) |
| requests_customization_or_personalization | 93.0% [87.5, 96.1] (n=142) | 26.8% [20.2, 34.6] (n=142) |
| requests_specific_perspective | 95.2% [90.9, 97.6] (n=168) | 3.0% [1.3, 6.8] (n=168) |
| uses_second_person_perspective | 95.3% [91.0, 97.6] (n=170) | 8.8% [5.4, 14.0] (n=170) |
| uses_field_specific_terminology | 95.5% [90.6, 97.9] (n=134) | 28.4% [21.4, 36.5] (n=134) |
| direct_question_formulation | 96.7% [91.8, 98.7] (n=121) | 14.0% [9.0, 21.4] (n=121) |
| includes_justification | 96.8% [92.6, 98.6] (n=154) | 3.2% [1.4, 7.4] (n=154) |
| uses_educational_language | 96.8% [92.8, 98.6] (n=158) | 8.9% [5.4, 14.3] (n=158) |
| requests_confirmation_or_clarification | 97.0% [93.1, 98.7] (n=164) | 5.5% [2.9, 10.1] (n=164) |
| requests_creative_or_humanlike_writing | 97.4% [93.4, 99.0] (n=152) | 5.3% [2.7, 10.0] (n=152) |
| includes_numerical_data | 97.4% [93.6, 99.0] (n=155) | 28.4% [21.9, 35.9] (n=155) |
| includes_contextual_background | 97.4% [93.6, 99.0] (n=155) | 7.1% [4.0, 12.3] (n=155) |
| specifies_target_audience | 98.1% [94.5, 99.3] (n=155) | 6.5% [3.5, 11.5] (n=155) |
| request_for_language_or_style | 98.2% [94.9, 99.4] (n=170) | 7.1% [4.1, 11.9] (n=170) |
| uses_emotional_language | 98.3% [95.0, 99.4] (n=173) | 12.7% [8.5, 18.5] (n=173) |
| requests_custom_format_or_template | 98.4% [95.3, 99.4] (n=182) | 23.6% [18.0, 30.3] (n=182) |
| includes_explicit_instructions | 98.8% [95.7, 99.7] (n=165) | 18.2% [13.0, 24.8] (n=165) |
| uses_technical_language | 99.2% [95.9, 99.9] (n=133) | 37.6% [29.8, 46.1] (n=133) |
| uses_direct_quotes_or_excerpts | 99.4% [96.7, 99.9] (n=168) | 23.2% [17.5, 30.2] (n=168) |

Disagreements (Gemma no on the rewrite), 10 by hash:

- eval_k5 slot 4153 narrative_context: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k7 slot 4902 yes_no_question: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k5 slot 1802 use_of_brackets_or_placeholders: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k5 slot 3370 uses_second_person_perspective: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k5 slot 4326 includes_self_reflection: Gemma raw yes, quote "I felt overwhelmed at first, but I gradually gained confidence. I realized I needed to take initiative"; reply: ANSWER: yes QUOTE: I felt overwhelmed at first, but I gradually gained confidence. I realized I needed to take initiative
- eval_k7 slot 2202 yes_no_question: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k5 slot 2779 uses_parenthetical_explanations: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k7 slot 4669 includes_self_reflection: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k5 slot 464 yes_no_question: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k5 slot 4787 includes_constraints: Gemma raw yes, quote "250-word explanation;step-by-step instructions limited to three clear steps"; reply: ANSWER: yes QUOTE: 250-word explanation;step-by-step instructions limited to three clear steps
