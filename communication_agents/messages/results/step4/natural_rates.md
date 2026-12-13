# Natural rates (Qwen3-32B, r2 instrument) on train / calib

Rate with 95% Wilson interval. rate_r2 = pooled rate on the 3,000-message rate split (results/r2/rates.csv).

## train: 32879 messages, mean 3.28 of 30 per message, 40.0% have >= 4 of 30, 24 unparsed answers

| cid | name | rate | rate_r2 pooled |
|---|---|---|---|
| c002t | uses_technical_language | 22.2% [21.7, 22.6] (n=32879) | - |
| c122t | uses_second_person_perspective | 24.9% [24.5, 25.4] (n=32879) | - |
| c037t | direct_question_formulation | 21.2% [20.7, 21.6] (n=32879) | - |
| c073t | includes_numerical_data | 19.5% [19.1, 19.9] (n=32879) | - |
| c021t | includes_constraints | 13.9% [13.5, 14.3] (n=32879) | - |
| n020 | uses_directives_with_conditions | 14.2% [13.8, 14.6] (n=32879) | - |
| c087t | structured_response_format | 12.9% [12.5, 13.2] (n=32879) | - |
| c074t | uses_educational_language | 10.6% [10.3, 10.9] (n=32879) | - |
| c133t | includes_illustrative_examples | 14.6% [14.2, 15.0] (n=32879) | - |
| c116t | uses_field_specific_terminology | 11.6% [11.3, 12.0] (n=32879) | - |
| c051t | requests_custom_format_or_template | 9.8% [9.5, 10.2] (n=32879) | - |
| c036t | conditional_request | 11.8% [11.5, 12.1] (n=32879) | - |
| n010 | requests_creative_or_humanlike_writing | 11.4% [11.1, 11.8] (n=32879) | - |
| c000t | uses_hedging_language | 10.3% [10.0, 10.6] (n=32879) | - |
| n023 | requests_customization_or_personalization | 9.2% [8.9, 9.5] (n=32879) | - |
| c062t | includes_explicit_instructions | 9.0% [8.7, 9.3] (n=32879) | - |
| c035t | uses_direct_quotes_or_excerpts | 12.4% [12.0, 12.7] (n=32879) | - |
| c044t | request_for_language_or_style | 8.4% [8.1, 8.7] (n=32879) | - |
| c057t | specifies_target_audience | 7.8% [7.5, 8.1] (n=32879) | - |
| c144t | requests_specific_perspective | 6.5% [6.2, 6.8] (n=32879) | - |
| c061t | includes_multiple_instructions | 7.0% [6.7, 7.3] (n=32879) | - |
| n017 | includes_contextual_background | 5.8% [5.6, 6.1] (n=32879) | - |
| c139t | use_of_brackets_or_placeholders | 6.7% [6.4, 6.9] (n=32879) | - |
| c027t | requests_confirmation_or_clarification | 7.3% [7.0, 7.5] (n=32879) | - |
| c117t | yes_no_question | 6.6% [6.3, 6.8] (n=32879) | - |
| c011t | uses_emotional_language | 7.1% [6.8, 7.4] (n=32879) | - |
| n007 | includes_self_reflection | 6.7% [6.4, 7.0] (n=32879) | - |
| c059t | uses_parenthetical_explanations | 5.6% [5.4, 5.9] (n=32879) | - |
| c111t | includes_justification | 6.0% [5.7, 6.3] (n=32879) | - |
| c125t | narrative_context | 7.6% [7.3, 7.9] (n=32879) | - |

## calib: 25003 messages, mean 3.27 of 30 per message, 39.9% have >= 4 of 30, 3 unparsed answers

| cid | name | rate | rate_r2 pooled |
|---|---|---|---|
| c002t | uses_technical_language | 22.8% [22.3, 23.3] (n=25003) | - |
| c122t | uses_second_person_perspective | 24.0% [23.5, 24.6] (n=25003) | - |
| c037t | direct_question_formulation | 20.8% [20.3, 21.3] (n=25003) | - |
| c073t | includes_numerical_data | 19.4% [18.9, 19.9] (n=25003) | - |
| c021t | includes_constraints | 13.4% [12.9, 13.8] (n=25003) | - |
| n020 | uses_directives_with_conditions | 13.2% [12.8, 13.7] (n=25003) | - |
| c087t | structured_response_format | 12.3% [11.9, 12.7] (n=25003) | - |
| c074t | uses_educational_language | 11.6% [11.2, 12.0] (n=25003) | - |
| c133t | includes_illustrative_examples | 14.7% [14.3, 15.1] (n=25003) | - |
| c116t | uses_field_specific_terminology | 11.7% [11.3, 12.1] (n=25003) | - |
| c051t | requests_custom_format_or_template | 8.7% [8.3, 9.0] (n=25003) | - |
| c036t | conditional_request | 10.9% [10.5, 11.3] (n=25003) | - |
| n010 | requests_creative_or_humanlike_writing | 12.4% [12.0, 12.8] (n=25003) | - |
| c000t | uses_hedging_language | 11.0% [10.6, 11.4] (n=25003) | - |
| n023 | requests_customization_or_personalization | 10.6% [10.2, 11.0] (n=25003) | - |
| c062t | includes_explicit_instructions | 8.7% [8.4, 9.1] (n=25003) | - |
| c035t | uses_direct_quotes_or_excerpts | 11.3% [11.0, 11.7] (n=25003) | - |
| c044t | request_for_language_or_style | 8.6% [8.2, 8.9] (n=25003) | - |
| c057t | specifies_target_audience | 9.0% [8.7, 9.4] (n=25003) | - |
| c144t | requests_specific_perspective | 5.3% [5.0, 5.6] (n=25003) | - |
| c061t | includes_multiple_instructions | 6.9% [6.6, 7.3] (n=25003) | - |
| n017 | includes_contextual_background | 5.6% [5.3, 5.9] (n=25003) | - |
| c139t | use_of_brackets_or_placeholders | 6.4% [6.1, 6.7] (n=25003) | - |
| c027t | requests_confirmation_or_clarification | 7.4% [7.1, 7.7] (n=25003) | - |
| c117t | yes_no_question | 5.9% [5.6, 6.2] (n=25003) | - |
| c011t | uses_emotional_language | 7.7% [7.3, 8.0] (n=25003) | - |
| n007 | includes_self_reflection | 6.3% [6.0, 6.6] (n=25003) | - |
| c059t | uses_parenthetical_explanations | 6.1% [5.8, 6.4] (n=25003) | - |
| c111t | includes_justification | 6.1% [5.8, 6.4] (n=25003) | - |
| c125t | narrative_context | 8.0% [7.7, 8.4] (n=25003) | - |
