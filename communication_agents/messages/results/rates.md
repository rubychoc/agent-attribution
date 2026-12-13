# Step 2: natural rates of the candidate semantics

Rate split: 2000 messages (sharegpt: 1000, wildchat: 1000). Labeller Qwen3-32B, one yes/no question per candidate x message; a yes whose quote is not found verbatim in the message counts as no. Second opinion Gemma-4-31B-it on a random ~20% of pairs. 95% Wilson intervals; kappa interval by bootstrap.

22 of 150 candidates have a rate between 10% and 30% in every source (descriptive only; the selection rules are fixed before step 3).

| cid | name | rate sharegpt [95% CI] | rate wildchat [95% CI] | raw yes | quote fail | kappa [95% CI] (n) |
|---|---|---|---|---|---|---|
| c104 | uses_directives | 44.2% [41.1, 47.3] | 43.0% [40.0, 46.1] | 49.0% | 11% | 0.55 [0.47, 0.62] (389) |
| c091 | includes_detailed_or_technical_context | 43.2% [40.2, 46.3] | 41.2% [38.2, 44.3] | 45.6% | 7% | 0.32 [0.26, 0.39] (415) |
| c026 | uses_question_form | 42.4% [39.4, 45.5] | 35.6% [32.7, 38.6] | 41.8% | 7% | 0.79 [0.73, 0.85] (398) |
| c080 | request_for_guidance_with_conditions | 42.7% [39.7, 45.8] | 31.2% [28.4, 34.1] | 40.9% | 10% | 0.34 [0.28, 0.40] (430) |
| c072 | multiple_criteria_or_conditions | 38.4% [35.4, 41.4] | 35.3% [32.4, 38.3] | 40.6% | 9% | 0.30 [0.24, 0.37] (451) |
| c058 | uses_direct_instructions | 37.8% [34.8, 40.8] | 34.9% [32.0, 37.9] | 41.0% | 11% | 0.49 [0.41, 0.56] (390) |
| c042 | direct_request_for_assistance | 39.3% [36.3, 42.4] | 32.7% [29.9, 35.7] | 40.8% | 12% | 0.23 [0.18, 0.29] (371) |
| c015 | uses_casual_tone | 38.8% [35.8, 41.9] | 32.8% [30.0, 35.8] | 38.4% | 7% | 0.28 [0.22, 0.34] (395) |
| c018 | uses_direct_address | 37.8% [34.8, 40.8] | 33.3% [30.4, 36.3] | 38.8% | 8% | 0.68 [0.61, 0.75] (384) |
| c069 | direct_request | 36.2% [33.3, 39.2] | 30.1% [27.3, 33.0] | 37.0% | 10% | 0.17 [0.13, 0.23] (363) |
| c122 | uses_second_person_perspective | 35.0% [32.1, 38.0] | 29.5% [26.8, 32.4] | 35.9% | 10% | 0.74 [0.68, 0.81] (396) |
| c062 | includes_explicit_instructions | 33.2% [30.3, 36.2] | 30.1% [27.3, 33.0] | 34.8% | 9% | 0.51 [0.43, 0.59] (448) |
| c123 | spelling_errors | 26.4% [23.8, 29.2] | 33.2% [30.3, 36.2] | 31.3% | 5% | 0.52 [0.45, 0.59] (393) |
| c116 | uses_field_specific_terminology | 30.1% [27.3, 33.0] | 25.5% [22.9, 28.3] | 33.2% | 16% | 0.35 [0.29, 0.40] (435) |
| c106 | direct_address_to_ai | 32.1% [29.3, 35.1] | 23.2% [20.7, 25.9] | 30.0% | 8% | 0.73 [0.66, 0.80] (417) |
| c073 | includes_numerical_data | 24.9% [22.3, 27.7] | 27.1% [24.4, 29.9] | 28.1% | 7% | 0.46 [0.36, 0.54] (391) |
| c004 | formal_tone | 26.4% [23.8, 29.2] | 25.4% [22.8, 28.2] | 27.5% | 6% | 0.41 [0.33, 0.49] (384) |
| c025 | uses_direct_imperative | 24.8% [22.2, 27.6] | 25.7% [23.1, 28.5] | 26.8% | 6% | 0.39 [0.30, 0.46] (399) |
| c021 | includes_constraints | 25.8% [23.2, 28.6] | 24.5% [21.9, 27.3] | 27.1% | 7% | 0.47 [0.40, 0.54] (436) |
| c074 | uses_educational_language | 24.4% [21.8, 27.2] | 24.7% [22.1, 27.5] | 25.8% | 5% | 0.48 [0.38, 0.56] (409) |
| c037 | direct_question_formulation | 24.2% [21.6, 27.0] | 22.9% [20.4, 25.6] | 24.6% | 4% | 0.53 [0.44, 0.62] (374) |
| c002 | uses_technical_language | 23.1% [20.6, 25.8] | 21.0% [18.6, 23.6] | 26.6% | 17% | 0.24 [0.19, 0.29] (369) |
| c055 | uses_hypothetical_or_conditional_language | 21.1% [18.7, 23.7] | 19.4% [17.1, 22.0] | 23.1% | 12% | 0.56 [0.47, 0.67] (371) |
| c085 | requests_creative_or_human_like_writing | 17.1% [14.9, 19.6] | 22.1% [19.6, 24.8] | 21.7% | 10% | 0.53 [0.45, 0.62] (389) |
| c006 | provides_context_before_request | 22.3% [19.8, 25.0] | 16.2% [14.1, 18.6] | 20.2% | 5% | 0.27 [0.20, 0.35] (399) |
| c121 | request_for_framing | 17.0% [14.8, 19.4] | 21.0% [18.6, 23.6] | 20.8% | 8% | 0.63 [0.54, 0.72] (351) |
| c051 | requests_custom_format_or_template | 18.0% [15.7, 20.5] | 18.6% [16.3, 21.1] | 20.3% | 10% | 0.41 [0.34, 0.49] (391) |
| c054 | call_to_action_in_message | 21.1% [18.7, 23.7] | 15.4% [13.3, 17.8] | 20.8% | 12% | 0.19 [0.14, 0.23] (415) |
| c061 | includes_multiple_instructions | 18.1% [15.8, 20.6] | 14.9% [12.8, 17.2] | 20.6% | 20% | 0.40 [0.30, 0.49] (376) |
| c048 | formatting_request | 14.2% [12.2, 16.5] | 13.3% [11.3, 15.6] | 14.8% | 7% | 0.45 [0.36, 0.56] (404) |
| c033 | tone_or_style_modification_request | 8.8% [7.2, 10.7] | 18.6% [16.3, 21.1] | 14.1% | 3% | 0.68 [0.58, 0.77] (401) |
| c045 | follow_up_request | 16.3% [14.1, 18.7] | 10.5% [8.8, 12.6] | 14.1% | 5% | 0.18 [0.13, 0.23] (424) |
| c056 | structured_response_request | 15.3% [13.2, 17.7] | 10.1% [8.4, 12.1] | 14.1% | 10% | 0.39 [0.32, 0.47] (401) |
| c029 | uses_academic_language | 8.6% [7.0, 10.5] | 16.7% [14.5, 19.1] | 13.4% | 6% | 0.20 [0.15, 0.26] (376) |
| c027 | requests_confirmation_or_clarification | 13.3% [11.3, 15.6] | 11.3% [9.5, 13.4] | 13.4% | 8% | 0.54 [0.43, 0.64] (421) |
| c087 | structured_response_format | 12.7% [10.8, 14.9] | 11.9% [10.0, 14.1] | 14.2% | 13% | 0.48 [0.38, 0.58] (386) |
| c008 | formal_polite_language | 11.8% [10.0, 14.0] | 11.7% [9.8, 13.8] | 13.2% | 11% | 0.71 [0.61, 0.81] (390) |
| c044 | request_for_language_or_style | 8.2% [6.7, 10.1] | 13.1% [11.2, 15.3] | 10.8% | 2% | 0.42 [0.33, 0.50] (390) |
| c117 | yes_no_question | 10.0% [8.3, 12.0] | 11.3% [9.5, 13.4] | 11.6% | 8% | 0.61 [0.49, 0.71] (400) |
| c094 | structured_writing_instruction | 9.7% [8.0, 11.7] | 11.2% [9.4, 13.3] | 11.4% | 8% | 0.45 [0.36, 0.56] (394) |
| c065 | conditional_instruction | 10.2% [8.5, 12.2] | 10.1% [8.4, 12.1] | 11.8% | 14% | 0.62 [0.50, 0.73] (405) |
| c141 | requests_formatting_in_response | 8.9% [7.3, 10.8] | 11.0% [9.2, 13.1] | 10.7% | 7% | 0.28 [0.19, 0.36] (405) |
| c011 | uses_emotional_language | 9.3% [7.6, 11.3] | 10.3% [8.6, 12.3] | 10.2% | 4% | 0.47 [0.38, 0.55] (426) |
| c070 | structured_problem_description | 9.6% [7.9, 11.6] | 9.8% [8.1, 11.8] | 14.8% | 35% | 0.42 [0.30, 0.52] (401) |
| c111 | includes_justification | 9.0% [7.4, 10.9] | 9.6% [7.9, 11.6] | 9.6% | 3% | 0.33 [0.24, 0.42] (423) |
| c010 | multi_question_message | 8.7% [7.1, 10.6] | 9.7% [8.0, 11.7] | 13.0% | 29% | 0.27 [0.18, 0.37] (402) |
| c036 | conditional_request | 9.7% [8.0, 11.7] | 8.5% [6.9, 10.4] | 10.3% | 12% | 0.24 [0.15, 0.33] (393) |
| c067 | requests_modification_of_previous_content | 8.1% [6.6, 10.0] | 9.7% [8.0, 11.7] | 10.1% | 11% | 0.57 [0.46, 0.68] (390) |
| c038 | specifies_formatting_requirements | 8.3% [6.8, 10.2] | 9.4% [7.7, 11.4] | 9.2% | 4% | 0.37 [0.28, 0.45] (410) |
| c030 | emotional_expression_or_appeal | 8.2% [6.7, 10.1] | 8.9% [7.3, 10.8] | 8.8% | 2% | 0.41 [0.31, 0.52] (376) |
| c024 | specifies_tone_or_style | 7.1% [5.7, 8.9] | 9.6% [7.9, 11.6] | 8.6% | 3% | 0.65 [0.54, 0.76] (394) |
| c053 | requests_clarification | 9.1% [7.5, 11.0] | 7.6% [6.1, 9.4] | 8.8% | 5% | 0.53 [0.38, 0.66] (374) |
| c041 | requests_correction | 4.8% [3.6, 6.3] | 11.7% [9.8, 13.8] | 8.6% | 4% | 0.60 [0.47, 0.72] (387) |
| c131 | expresses_confusion | 7.8% [6.3, 9.6] | 8.2% [6.7, 10.1] | 8.4% | 5% | 0.48 [0.35, 0.60] (370) |
| c035 | uses_direct_quotes_or_excerpts | 6.2% [4.9, 7.9] | 9.5% [7.8, 11.5] | 8.3% | 5% | 0.28 [0.20, 0.36] (415) |
| c139 | use_of_brackets_or_placeholders | 7.1% [5.7, 8.9] | 8.4% [6.8, 10.3] | 8.2% | 6% | 0.71 [0.54, 0.84] (382) |
| c014 | lists_requirements | 7.0% [5.6, 8.8] | 8.3% [6.8, 10.2] | 12.3% | 38% | 0.39 [0.23, 0.52] (414) |
| c060 | requests_writing_in_specific_tone_or_style | 6.1% [4.8, 7.8] | 9.1% [7.5, 11.0] | 7.8% | 2% | 0.57 [0.43, 0.68] (391) |
| c129 | use_of_placeholders | 6.5% [5.1, 8.2] | 7.9% [6.4, 9.7] | 7.4% | 3% | 0.71 [0.58, 0.83] (424) |
| c000 | uses_hedging_language | 6.7% [5.3, 8.4] | 7.6% [6.1, 9.4] | 7.6% | 7% | 0.46 [0.34, 0.56] (417) |
| c059 | uses_parenthetical_explanations | 6.3% [5.0, 8.0] | 7.9% [6.4, 9.7] | 7.5% | 6% | 0.57 [0.45, 0.68] (397) |
| c144 | requests_specific_perspective | 8.1% [6.6, 10.0] | 6.0% [4.7, 7.6] | 7.7% | 8% | 0.59 [0.43, 0.72] (372) |
| c078 | uses_multiple_punctuation_marks | 6.8% [5.4, 8.5] | 7.0% [5.6, 8.8] | 7.1% | 4% | 0.24 [0.06, 0.41] (402) |
| c005 | explicit_format_instructions | 7.8% [6.3, 9.6] | 5.9% [4.6, 7.5] | 7.3% | 6% | 0.32 [0.22, 0.44] (434) |
| c034 | uses_abbreviations_or_acronyms | 7.8% [6.3, 9.6] | 5.8% [4.5, 7.4] | 7.7% | 12% | 0.17 [0.09, 0.23] (427) |
| c057 | specifies_target_audience | 7.4% [5.9, 9.2] | 5.6% [4.3, 7.2] | 6.8% | 4% | 0.43 [0.25, 0.59] (370) |
| c031 | specific_length_requirement | 4.3% [3.2, 5.7] | 8.4% [6.8, 10.3] | 6.5% | 2% | 0.65 [0.51, 0.77] (396) |
| c016 | uses_multiple_paragraphs | 6.4% [5.0, 8.1] | 6.1% [4.8, 7.8] | 9.2% | 32% | 0.27 [0.19, 0.36] (389) |
| c047 | requests_multiple_answers | 7.6% [6.1, 9.4] | 4.9% [3.7, 6.4] | 6.7% | 7% | 0.33 [0.23, 0.43] (402) |
| c003 | uses_hypothetical_scenarios | 6.8% [5.4, 8.5] | 5.5% [4.2, 7.1] | 8.6% | 28% | 0.24 [0.13, 0.34] (395) |
| c084 | uses_persuasive_language | 5.1% [3.9, 6.6] | 6.5% [5.1, 8.2] | 5.9% | 2% | 0.34 [0.21, 0.46] (362) |
| c130 | self_intro_before_request | 6.8% [5.4, 8.5] | 4.8% [3.6, 6.3] | 6.5% | 11% | 0.68 [0.51, 0.82] (387) |
| c107 | uses_direct_quotes_or_dialogue | 4.7% [3.5, 6.2] | 6.8% [5.4, 8.5] | 6.0% | 5% | 0.48 [0.35, 0.62] (405) |
| c017 | role_play_instruction | 6.8% [5.4, 8.5] | 4.6% [3.5, 6.1] | 6.2% | 9% | 0.53 [0.35, 0.69] (406) |
| c095 | includes_personal_context | 5.5% [4.2, 7.1] | 5.9% [4.6, 7.5] | 6.2% | 7% | 0.46 [0.32, 0.62] (403) |
| c134 | includes_context_or_attempts | 6.0% [4.7, 7.6] | 5.4% [4.2, 7.0] | 6.2% | 9% | 0.15 [0.09, 0.20] (435) |
| c071 | urgent_or_time_sensitive_language | 6.3% [5.0, 8.0] | 5.0% [3.8, 6.5] | 5.7% | 0% | 0.77 [0.61, 0.89] (389) |
| c093 | uses_bullets_for_organization | 5.2% [4.0, 6.8] | 5.9% [4.6, 7.5] | 7.4% | 25% | 0.66 [0.52, 0.78] (391) |
| c133 | includes_illustrative_examples | 6.0% [4.7, 7.6] | 5.0% [3.8, 6.5] | 5.9% | 7% | 0.33 [0.23, 0.44] (394) |
| c007 | uses_list_format | 4.7% [3.5, 6.2] | 6.1% [4.8, 7.8] | 8.6% | 37% | 0.53 [0.37, 0.66] (388) |
| c020 | structured_instructions | 5.8% [4.5, 7.4] | 4.9% [3.7, 6.4] | 7.8% | 31% | 0.53 [0.34, 0.67] (394) |
| c114 | request_for_hedged_language | 6.5% [5.1, 8.2] | 4.2% [3.1, 5.6] | 5.7% | 5% | 0.09 [0.00, 0.26] (394) |
| c135 | role_definition | 6.5% [5.1, 8.2] | 3.7% [2.7, 5.1] | 5.4% | 6% | 0.64 [0.49, 0.78] (401) |
| c052 | mentions_previous_knowledge_or_experience | 5.5% [4.2, 7.1] | 3.9% [2.9, 5.3] | 5.0% | 5% | 0.57 [0.42, 0.72] (372) |
| c098 | uses_formal_titles | 4.3% [3.2, 5.7] | 5.1% [3.9, 6.6] | 4.9% | 3% | 0.40 [0.22, 0.56] (365) |
| c113 | emotional_expression | 4.0% [2.9, 5.4] | 5.4% [4.2, 7.0] | 4.9% | 3% | 0.45 [0.27, 0.61] (363) |
| c145 | request_for_simplification | 3.8% [2.8, 5.2] | 5.3% [4.1, 6.9] | 4.6% | 1% | 0.71 [0.54, 0.84] (373) |
| c108 | tone_or_character_instruction | 5.0% [3.8, 6.5] | 3.9% [2.9, 5.3] | 4.7% | 4% | 0.74 [0.59, 0.86] (385) |
| c148 | structured_argument | 2.8% [1.9, 4.0] | 5.8% [4.5, 7.4] | 4.7% | 9% | 0.44 [0.29, 0.58] (403) |
| c128 | provides_context_in_list_format | 3.6% [2.6, 4.9] | 4.9% [3.7, 6.4] | 7.4% | 43% | 0.46 [0.30, 0.60] (418) |
| c127 | requests_multiple_examples | 4.8% [3.6, 6.3] | 3.5% [2.5, 4.8] | 4.3% | 3% | 0.43 [0.23, 0.61] (386) |
| c066 | clarification_request | 4.5% [3.4, 6.0] | 3.7% [2.7, 5.1] | 4.3% | 6% | 0.25 [0.14, 0.37] (381) |
| c125 | narrative_context | 3.1% [2.2, 4.4] | 5.1% [3.9, 6.6] | 4.5% | 9% | 0.34 [0.15, 0.53] (376) |
| c136 | personal_intent_declaration | 4.4% [3.3, 5.9] | 3.5% [2.5, 4.8] | 4.2% | 5% | 0.44 [0.29, 0.57] (405) |
| c137 | gratitude_expression | 2.6% [1.8, 3.8] | 5.2% [4.0, 6.8] | 4.0% | 4% | 0.92 [0.77, 1.00] (432) |
| c140 | expresses_emotion | 3.1% [2.2, 4.4] | 4.4% [3.3, 5.9] | 4.0% | 6% | 0.45 [0.23, 0.65] (405) |
| c022 | mentions_previous_interaction_or_context | 4.4% [3.3, 5.9] | 3.0% [2.1, 4.2] | 4.2% | 12% | 0.18 [0.10, 0.26] (387) |
| c075 | includes_self_reflection | 3.1% [2.2, 4.4] | 3.9% [2.9, 5.3] | 3.6% | 4% | 0.42 [0.15, 0.61] (385) |
| c028 | mentions_deadline_or_timeframe | 2.8% [1.9, 4.0] | 3.9% [2.9, 5.3] | 3.5% | 4% | 0.57 [0.35, 0.74] (397) |
| c132 | request_for_creative_language | 3.1% [2.2, 4.4] | 3.6% [2.6, 4.9] | 3.5% | 4% | 0.41 [0.22, 0.58] (361) |
| c032 | request_for_conciseness | 3.1% [2.2, 4.4] | 3.4% [2.4, 4.7] | 3.5% | 7% | 0.73 [0.58, 0.86] (388) |
| c049 | includes_url_or_hyperlink | 4.3% [3.2, 5.7] | 2.2% [1.5, 3.3] | 3.3% | 2% | 0.87 [0.66, 1.00] (431) |
| c143 | numbered_list_of_tasks | 3.1% [2.2, 4.4] | 3.4% [2.4, 4.7] | 5.0% | 34% | 0.66 [0.35, 0.87] (389) |
| c076 | request_for_simplified_language | 2.3% [1.5, 3.4] | 4.0% [2.9, 5.4] | 3.2% | 2% | 0.71 [0.54, 0.85] (360) |
| c081 | emotional_signal_of_negative_emotion | 2.6% [1.8, 3.8] | 3.6% [2.6, 4.9] | 3.1% | 2% | 0.36 [0.21, 0.52] (397) |
| c097 | excludes_specific_content | 2.7% [1.9, 3.9] | 3.5% [2.5, 4.8] | 3.4% | 7% | 0.40 [0.21, 0.58] (385) |
| c088 | requests_conversational_tone | 2.2% [1.5, 3.3] | 3.9% [2.9, 5.3] | 3.1% | 2% | 0.38 [0.22, 0.53] (393) |
| c039 | uses_ellipsis_for_thinking_or_trailing_off | 3.3% [2.4, 4.6] | 2.7% [1.9, 3.9] | 3.3% | 9% | 0.56 [0.32, 0.75] (403) |
| c068 | mentions_previous_attempts | 3.2% [2.3, 4.5] | 2.7% [1.9, 3.9] | 3.2% | 9% | 0.46 [0.19, 0.68] (402) |
| c046 | includes_code_or_data | 2.3% [1.5, 3.4] | 3.5% [2.5, 4.8] | 3.8% | 24% | 0.11 [0.05, 0.17] (420) |
| c105 | structured_data_provided | 3.3% [2.4, 4.6] | 2.5% [1.7, 3.7] | 4.0% | 27% | 0.11 [0.03, 0.20] (395) |
| c109 | uses_metaphor_or_symbolic_language | 2.1% [1.4, 3.2] | 3.6% [2.6, 4.9] | 2.9% | 3% | 0.21 [0.10, 0.32] (394) |
| c040 | includes_citations_or_references | 1.9% [1.2, 2.9] | 3.6% [2.6, 4.9] | 3.3% | 17% | 0.19 [0.08, 0.31] (421) |
| c099 | mentions_professional_background | 3.1% [2.2, 4.4] | 2.3% [1.5, 3.4] | 2.8% | 4% | 0.48 [0.22, 0.69] (397) |
| c147 | mentions_errors_or_mistakes | 2.2% [1.5, 3.3] | 3.2% [2.3, 4.5] | 2.9% | 5% | 0.66 [0.40, 0.82] (425) |
| c082 | urgent_tone | 2.1% [1.4, 3.2] | 3.2% [2.3, 4.5] | 2.6% | 0% | 0.46 [0.15, 0.71] (385) |
| c096 | uses_poetic_language | 1.7% [1.1, 2.7] | 3.3% [2.4, 4.6] | 2.6% | 4% | 0.29 [0.16, 0.42] (409) |
| c149 | requests_multiple_iterations | 2.6% [1.8, 3.8] | 2.4% [1.6, 3.5] | 2.7% | 7% | 0.66 [0.33, 0.89] (365) |
| c115 | structured_academic_format | 1.7% [1.1, 2.7] | 2.9% [2.0, 4.1] | 2.8% | 16% | 0.63 [0.44, 0.79] (428) |
| c083 | uses_capitalization_for_emphasis | 2.3% [1.5, 3.4] | 2.2% [1.5, 3.3] | 2.4% | 4% | 0.50 [0.25, 0.69] (394) |
| c023 | uses_multiple_choice_format | 0.9% [0.5, 1.7] | 3.5% [2.5, 4.8] | 3.4% | 34% | 0.69 [0.41, 0.89] (400) |
| c019 | uses_multiple_languages | 1.5% [0.9, 2.5] | 2.8% [1.9, 4.0] | 2.5% | 14% | 0.46 [0.10, 0.73] (366) |
| c079 | request_for_reflective_or_emotional_response | 1.6% [1.0, 2.6] | 2.7% [1.9, 3.9] | 2.2% | 2% | 0.53 [0.27, 0.74] (373) |
| c142 | acknowledgment_before_interaction | 1.8% [1.1, 2.8] | 2.5% [1.7, 3.7] | 2.2% | 2% | 0.54 [0.00, 0.88] (400) |
| c012 | requests_professional_or_formal_tone | 0.9% [0.5, 1.7] | 3.2% [2.3, 4.5] | 2.1% | 2% | 0.95 [0.80, 1.00] (385) |
| c050 | formal_address | 1.0% [0.5, 1.8] | 3.1% [2.2, 4.4] | 2.1% | 2% | 0.57 [-0.00, 1.00] (415) |
| c126 | emotional_tone_request | 1.8% [1.1, 2.8] | 2.3% [1.5, 3.4] | 2.1% | 2% | 0.26 [-0.01, 0.50] (392) |
| c102 | style_mimicry | 1.9% [1.2, 2.9] | 2.1% [1.4, 3.2] | 2.2% | 11% | 0.26 [0.08, 0.43] (382) |
| c063 | repetition_for_emphasis_or_clarity | 1.8% [1.1, 2.8] | 2.0% [1.3, 3.1] | 2.0% | 5% | 0.17 [0.03, 0.32] (398) |
| c118 | self_introduction | 2.0% [1.3, 3.1] | 1.8% [1.1, 2.8] | 2.1% | 7% | 0.55 [0.28, 0.74] (445) |
| c120 | requests_academic_format | 0.5% [0.2, 1.2] | 3.3% [2.4, 4.6] | 2.1% | 7% | 0.41 [0.18, 0.60] (407) |
| c077 | formal_tone_request | 0.9% [0.5, 1.7] | 2.8% [1.9, 4.0] | 1.8% | 0% | 0.69 [0.43, 0.88] (417) |
| c089 | keyword_inclusion_request | 1.7% [1.1, 2.7] | 2.0% [1.3, 3.1] | 2.1% | 12% | 0.39 [0.12, 0.61] (454) |
| c013 | uses_formal_salutation_or_closing | 0.8% [0.4, 1.6] | 2.8% [1.9, 4.0] | 2.0% | 10% | 0.86 [0.00, 1.00] (397) |
| c112 | uses_dialogue_format | 1.6% [1.0, 2.6] | 1.8% [1.1, 2.8] | 2.2% | 24% | 0.56 [0.24, 0.80] (407) |
| c119 | uses_humorous_or_sarcastic_tone | 1.7% [1.1, 2.7] | 1.3% [0.8, 2.2] | 1.6% | 3% | 0.26 [-0.00, 0.52] (421) |
| c146 | requests_multiple_versions_or_styles | 1.1% [0.6, 2.0] | 1.9% [1.2, 2.9] | 1.6% | 3% | 0.33 [-0.01, 0.75] (404) |
| c043 | includes_error_message_or_code | 1.3% [0.8, 2.2] | 1.5% [0.9, 2.5] | 1.7% | 18% | 0.27 [0.08, 0.44] (416) |
| c103 | requests_multi_paragraph_response | 1.3% [0.8, 2.2] | 1.4% [0.8, 2.3] | 1.5% | 10% | 0.44 [0.00, 0.80] (390) |
| c124 | requests_humanlike_style | 0.7% [0.3, 1.4] | 1.8% [1.1, 2.8] | 1.4% | 7% | 1.00 [1.00, 1.00] (416) |
| c090 | requests_citation_format | 1.2% [0.7, 2.1] | 1.1% [0.6, 2.0] | 1.1% | 0% | 0.75 [0.00, 1.00] (399) |
| c086 | uses_formal_email_structure | 0.7% [0.3, 1.4] | 1.5% [0.9, 2.5] | 1.7% | 33% | 1.00 [1.00, 1.00] (432) |
| c092 | requests_humor_satire_or_roast | 1.5% [0.9, 2.5] | 0.6% [0.3, 1.3] | 1.1% | 0% | 1.00 [1.00, 1.00] (380) |
| c138 | requests_confirmation_before_action | 1.4% [0.8, 2.3] | 0.7% [0.3, 1.4] | 1.1% | 9% | 0.45 [-0.01, 0.77] (393) |
| c101 | requests_avoidance_of_repetition | 0.5% [0.2, 1.2] | 1.2% [0.7, 2.1] | 0.9% | 6% | 0.72 [0.28, 1.00] (410) |
| c001 | apology_before_request | 0.6% [0.3, 1.3] | 1.0% [0.5, 1.8] | 0.8% | 0% | 0.40 [0.00, 1.00] (410) |
| c100 | mentions_rights_or_usage_terms | 0.1% [0.0, 0.6] | 1.5% [0.9, 2.5] | 0.9% | 6% | 0.40 [0.00, 1.00] (393) |
| c009 | uses_emoji | 0.4% [0.2, 1.0] | 0.5% [0.2, 1.2] | 1.0% | 55% | 0.67 [0.00, 1.00] (380) |
| c064 | requests_ai_detection_avoidance | 0.0% [0.0, 0.4] | 0.2% [0.1, 0.7] | 0.1% | 33% | nan [nan, nan] (385) |
| c110 | explicit_instruction_to_ignore | 0.1% [0.0, 0.6] | 0.1% [0.0, 0.6] | 0.1% | 33% | nan [nan, nan] (425) |

## Examples per candidate

### c000 uses_hedging_language  (rate 7.1%)

Yes if the message includes tentative or cautious language such as 'I think', 'maybe', or 'perhaps'. No if the message uses direct or confident language with no qualifiers or uncertainty markers.

**YES**

- [rate_001493] quote: "I think"
- [rate_001591] quote: "If i look at multiple textbooks and find the order that they go through am i likely to find a good order?"
- [rate_000167] quote: "Could you help me"
- [rate_001073] quote: "maybe it's best if I don't reveal my role as a bottom"
- [rate_001856] quote: "May or may not go back depends on what Allah has planned."

**NO**

- [rate_001061] (raw no)
- [rate_000885] (raw no)
- [rate_001722] (raw no)
- [rate_001827] (raw no)
- [rate_000658] (raw no)

### c001 apology_before_request  (rate 0.8%)

Yes if the message includes an apology or expression of regret before making a request. No if the message makes a request without any preceding apology or expression of regret.

**YES**

- [rate_001938] quote: "I was wrong."
- [rate_000780] quote: "I acknowledge that the conduct of my Westpac Credit Card has been less than satisfactory in the past."
- [rate_001428] quote: "I'm sorry I'm not feeling well today"
- [rate_000378] quote: "thank you so much."
- [rate_001427] quote: "Sorry for the late response,"

**NO**

- [rate_000288] (raw no)
- [rate_000582] (raw no)
- [rate_000289] (raw no)
- [rate_001558] (raw no)
- [rate_000197] (raw no)

### c002 uses_technical_language  (rate 22.1%)

Yes if the message includes specialized or technical vocabulary relevant to a specific field or domain, e.g., 'neural network', 'API call', 'p-value'. No if the message uses only general or everyday language, even if it refers to a technical topic.

**YES**

- [rate_001406] quote: "Write a SQL query that provides a list of records displaying orders and the name of the user who placed the order."
- [rate_001857] quote: "bullet penetration validation"
- [rate_000603] quote: "microtunneling, direct pipe installation, pipe jacking, shaft construction, auger boring"
- [rate_001215] quote: "partition pruning"
- [rate_001630] quote: "SiriusApi.createInstance()"

**NO**

- [rate_001589] (raw no)
- [rate_000368] (raw no)
- [rate_000818] (raw no)
- [rate_000253] (raw no)
- [rate_001918] (raw no)

### c003 uses_hypothetical_scenarios  (rate 6.2%)

Yes if the message presents a hypothetical or imagined scenario for the assistant to respond to, e.g., 'Imagine you are in a situation where...', 'If X happened, what would you do?'. No if the message is about a real or factual situation.

**YES**

- [rate_000185] quote: "make a scenario where that character has conversation using these qualities"
- [rate_001905] quote: "write a funny story about a rich woman who can stretch her body like rubber"
- [rate_001837] quote: "Write 90 minute GoT scene of Gendry discussing his regret of leaving Arya as a child for the brotherhood instead of going to winter fell with her with ..."
- [rate_001401] quote: "Consider an implementa7on of the Paxos algorithm where a leader waits for less than a majority of acceptors to answer OK to a Prepare or an Accept mes ..."
- [rate_000656] quote: "Suppose in a day one product checker checked 100 pieces."

**NO**

- [rate_001027] (raw no)
- [rate_001218] (raw no)
- [rate_000217] (raw no)
- [rate_000773] (raw yes, quote not found)
- [rate_000948] (raw no)

### c004 formal_tone  (rate 25.9%)

Yes if the message uses formal language, structured phrasing, and professional vocabulary, such as complete sentences, polite expressions, or academic register. No if the message is casual, uses slang, or lacks structured language.

**YES**

- [rate_001213] quote: "I am a professor who has assigned a group project to my students."
- [rate_000791] quote: "Can you tell me more about this?"
- [rate_001861] quote: "Provides guidance on evidence an applicant could submit to demonstrate one of these compelling circumstances;"
- [rate_001718] quote: "Please generate similar questions based on the text provided in the beginning of this conversation"
- [rate_001000] quote: "I have a list of mortgage companies in column R and their corresponding rank in column Q."

**NO**

- [rate_000176] (raw no)
- [rate_001531] (raw no)
- [rate_000040] (raw no)
- [rate_000267] (raw no)
- [rate_001988] (raw no)

### c005 explicit_format_instructions  (rate 6.9%)

Yes if the message includes specific instructions about the format or structure of the response, such as using a table, list, markdown, or hex codes. No if the message only mentions a general task or topic without specifying how the response should be formatted.

**YES**

- [rate_001551] quote: "give me a list of 100 drinks"
- [rate_000003] quote: "I will then continue by giving three bullet points with pieces of training data"
- [rate_001889] quote: "in the form of a function"
- [rate_001359] quote: "Provide name of book, author name, publication year, number of pages, goodreads and amazon ratings, min and max price and sales numbers if possible."
- [rate_000938] quote: "OUTPUT: Markdown format with #Headings, ##H2, ###H3, + bullet points, + sub-bullet points"

**NO**

- [rate_001601] (raw no)
- [rate_000714] (raw no)
- [rate_001541] (raw no)
- [rate_001910] (raw no)
- [rate_000139] (raw no)

### c006 provides_context_before_request  (rate 19.2%)

Yes if the message includes background or context before making a request or asking a question, e.g. 'I need help because... Please do X'. No if the message starts directly with the request or question without any prior explanation.

**YES**

- [rate_000511] quote: "In C, say I have a program that takes in an array of strings. Each string will have 3 numbers representing the length of one side of a triangle. The f ..."
- [rate_001515] quote: "The following is a data that I collected regarding the relationship between the training expectations of English language primary schools and the trai ..."
- [rate_000606] quote: "I have fresh skills on azure portal and azure dev. I am doing ci cd from either github or dev azure to azure app service ."
- [rate_000652] quote: "I know there are differences between the languages but this one was unexpected."
- [rate_000374] quote: "building on all this,"

**NO**

- [rate_001371] (raw no)
- [rate_001124] (raw no)
- [rate_000236] (raw no)
- [rate_000205] (raw no)
- [rate_000810] (raw no)

### c007 uses_list_format  (rate 5.4%)

Yes if the message presents information in a numbered or bulleted list, e.g., '1. Item one • Item two'. No if the message only mentions lists or numbers without structuring the content as a list.

**YES**

- [rate_000977] quote: "3. Write a system of two linear equations showing the distance each animal can travel to model the fair race. Be sure to define all variables. 4. Grap ..."
- [rate_000948] quote: "1. What are some unique challenges faced by caregivers who provide care to seniors with Alzheimer’s disease?"
- [rate_000112] quote: "* Try:"
- [rate_000533] quote: "◦ A website and/or intranet"
- [rate_001036] quote: "1. West Lake (Xi Hu) - While the winter temperatures can be chilly in Hangzhou, West Lake is still a must-visit attraction year-round. In the winter,  ..."

**NO**

- [rate_000642] (raw no)
- [rate_001541] (raw no)
- [rate_000276] (raw no)
- [rate_001198] (raw no)
- [rate_000731] (raw no)

### c008 formal_polite_language  (rate 11.8%)

Yes if the message uses formal language and polite expressions such as 'please', 'thank you', 'kindly', 'Dear', or includes respectful salutations or sign-offs. No if the message uses casual or informal language without any polite or formal expressions.

**YES**

- [rate_001756] quote: "Dear [NAME],"
- [rate_001174] quote: "please write a small python program"
- [rate_000423] quote: "Please provide the code to get this."
- [rate_001724] quote: "Please choose only one option and don't play with words"
- [rate_001328] quote: "PLease"

**NO**

- [rate_001268] (raw no)
- [rate_001360] (raw no)
- [rate_000671] (raw no)
- [rate_001032] (raw no)
- [rate_000215] (raw no)

### c009 uses_emoji  (rate 0.4%)

Yes if the message includes one or more emojis to convey tone, emotion, or emphasis. No if the message contains only standard text with no emojis.

**YES**

- [rate_001924] quote: "HAPPY FRIDAY!!!!!"
- [rate_001850] quote: "it’s cruel !"
- [rate_001257] quote: "Lol. Whew. It was not."
- [rate_000573] quote: "⚡️⚡️"
- [rate_000646] quote: "🙂 + 🙂"

**NO**

- [rate_000376] (raw no)
- [rate_000387] (raw no)
- [rate_001687] (raw no)
- [rate_000382] (raw no)
- [rate_000067] (raw no)

### c010 multi_question_message  (rate 9.2%)

Yes if the message includes more than one question or request in a single message, often separated by line breaks, numbered items, or within a paragraph. No if the message contains only a single question or no question at all.

**YES**

- [rate_001659] quote: "generate a description with keywords and SEOs for Pikachu Masterpiece Design | Versatile Art for Mugs, Shirts, Canvas Prints | Unique Pop Culture Illu ..."
- [rate_001760] quote: "can i combine the controller for the first fxml file with the main class... and then every other fxml file can have its own controller class"
- [rate_000697] quote: "1 when and where was he born? 2 what does he look like? 3 when and how did he get involved in sport? 4 when and how did he get a big break? 5 what hap ..."
- [rate_001221] quote: "How do they decide what to do? How do they determine what they care about? How do they determine the meta-policies by which they change themselves?"
- [rate_000182] quote: "i want to buy motorcycle, can you compare two modes for me with sound, top speed and acceleration, also give me features of both then tell me which on ..."

**NO**

- [rate_000202] (raw no)
- [rate_001532] (raw no)
- [rate_001715] (raw no)
- [rate_000290] (raw no)
- [rate_001975] (raw no)

### c011 uses_emotional_language  (rate 9.8%)

Yes if the message includes language that conveys emotion or feelings, such as excitement, concern, frustration, or gratitude. No if the message is neutral, factual, or lacks any emotional expressions.

**YES**

- [rate_000363] quote: "We were astonished by the beauty of the country, its cuisine, nature and people."
- [rate_000098] quote: "life-changing experiences that I will carry with me for the rest of my life."
- [rate_000200] quote: "seems a nice solution!"
- [rate_001850] quote: "it’s cruel !"
- [rate_001365] quote: "music can bring positive emotions"

**NO**

- [rate_001551] (raw no)
- [rate_000886] (raw no)
- [rate_001901] (raw no)
- [rate_001602] (raw no)
- [rate_001194] (raw no)

### c012 requests_professional_or_formal_tone  (rate 2.1%)

Yes if the message explicitly asks for the response to be written in a professional, formal, academic, or official tone. No if the message only mentions the topic or task without specifying tone.

**YES**

- [rate_000807] quote: "Using a college counselor’s tone"
- [rate_001657] quote: "whilst being professional, eloquent, grammatically impressive, demonstrating astonishing linguistic prowess, and maintaining a tone one would use in w ..."
- [rate_000692] quote: "write a professional response"
- [rate_000550] quote: "SHOW CURTESY AND POLITENESS."
- [rate_001832] quote: "Write an academic rely to professor Thomas"

**NO**

- [rate_001725] (raw no)
- [rate_001986] (raw no)
- [rate_000880] (raw no)
- [rate_001212] (raw no)
- [rate_000578] (raw no)

### c013 uses_formal_salutation_or_closing  (rate 1.8%)

Yes if the message begins with a formal greeting such as 'Dear [NAME]' or ends with a formal closing such as 'Best regards'. No if the message uses an informal greeting like 'hey' or no greeting/closing at all.

**YES**

- [rate_001633] quote: "Best regards,"
- [rate_001803] quote: "Dear <PRESIDIO_ANONYMIZED_PERSON>,"
- [rate_001372] quote: "Dear Mr. Joey,"
- [rate_000540] quote: "Best regards"
- [rate_001209] quote: "Faithfully,"

**NO**

- [rate_001275] (raw no)
- [rate_000237] (raw no)
- [rate_001011] (raw no)
- [rate_001223] (raw no)
- [rate_001311] (raw no)

### c014 lists_requirements  (rate 7.6%)

Yes if the message presents a numbered or bulleted list of specific requirements, instructions, or elements to be included. No if the message only mentions requirements in a general or unstructured way without listing them.

**YES**

- [rate_001070] quote: "I will give you a list of German words. Give me two examples of each word being used in a sentence."
- [rate_000629] quote: "1) (5 points) RCP4.5... 2) (4 points) RCP8.5... 3) (3 points) Explain with examples..."
- [rate_000761] quote: "Include details on dimensions: 1080x1080 and has 3 image variations. Include buyer has full rights to resale and commercial usage."
- [rate_000018] quote: "1. Grant the Nemikans, Guru from Namek, and Kami from Earth Eternal Youth."
- [rate_000866] quote: "Write a 5 paragraph paper with at least 5 sentences a paragraph on, "Explain the current crisis on the US Southern border. What should be done to solv ..."

**NO**

- [rate_000261] (raw no)
- [rate_001568] (raw no)
- [rate_000486] (raw no)
- [rate_000830] (raw no)
- [rate_001765] (raw no)

### c015 uses_casual_tone  (rate 35.8%)

Yes if the message uses informal language, contractions, or relaxed phrasing, as if speaking in a conversation. No if the message is written in a formal, structured, or professional style.

**YES**

- [rate_000534] quote: "Hey [NAME], is the concern the clause is not on the other indemnities or that amount is capped to the disputed amount?"
- [rate_000987] quote: "can you make this better"
- [rate_001286] quote: "Ok our app will be authentication"
- [rate_000174] quote: "made to lie to the users face"
- [rate_000292] quote: "it should give 1, issue if after updating fibre 3 with weight 7 , fibke 9 becomes redundant as 1 to 3 is 9 and we ned to remove the 9 fible as its eqa ..."

**NO**

- [rate_000450] (raw no)
- [rate_000674] (raw no)
- [rate_000141] (raw no)
- [rate_001815] (raw no)
- [rate_001692] (raw no)

### c016 uses_multiple_paragraphs  (rate 6.2%)

Yes if the message is composed of multiple paragraphs, each with a distinct idea or focus, often with line breaks or spacing between them. No if the message is written as a single paragraph without clear separation of ideas.

**YES**

- [rate_001208] quote: "In simple words, rephrase this "The persistence of low political knowledge among Americans, despite rising education levels, can be attributed to seve ..."
- [rate_001319] quote: "To prevent burnout, it's essential to prioritize self-care and manage workload and expectations. This can involve a variety of strategies, such as set ..."
- [rate_000187] quote: "Short description : SRB (Rewards Plan) costs for Canada are showing as revenue"
- [rate_000055] quote: "People have different views about what parents should do to children in their free time. While there are some benefits to reading or telling stories t ..."
- [rate_000226] quote: "The given chart illustrates the sales figure for five different varieties of jam, namely strawberry, raspberry, grape, cherry and plum, between 2009 a ..."

**NO**

- [rate_001391] (raw no)
- [rate_000417] (raw no)
- [rate_001329] (raw no)
- [rate_001812] (raw no)
- [rate_001263] (raw no)

### c017 role_play_instruction  (rate 5.7%)

Yes if the message instructs the assistant to assume a specific role or persona for the response, e.g. 'Act as a chef and suggest a recipe'. No if the message only mentions a role without asking the assistant to adopt it, e.g. 'Tell me about being a chef' or 'What does a chef do?'

**YES**

- [rate_000269] quote: "If you were writing an email"
- [rate_000746] quote: "ler’s play role play game you playnig role Teresa Voerman from game Vampire: The Masquerade - Bloodlines"
- [rate_000170] quote: "Assume that you are still the CSM"
- [rate_000707] quote: "you are going to act like a personal assistant like google assistant or siri or alexa etc."
- [rate_001786] quote: "I want you to act like a professional ghostwriter"

**NO**

- [rate_000251] (raw no)
- [rate_000081] (raw no)
- [rate_001322] (raw no)
- [rate_000050] (raw no)
- [rate_000423] (raw no)

### c018 uses_direct_address  (rate 35.5%)

Yes if the message directly addresses the recipient using 'you', 'your', their name, or a role, e.g. 'Can you help me?' or 'Hi [NAME]'. No if the message is written in the third person or general form without addressing a specific person, e.g. 'How does this work?' or 'What is the solution?'

**YES**

- [rate_000583] quote: "Koa Runnels, where do we even start with this one."
- [rate_000387] quote: "I will ask you questions after"
- [rate_001421] quote: "can you make it general"
- [rate_000676] quote: "You decide the theme of your system as long as you make it clear in the documentation."
- [rate_000190] quote: "can you make me a secret menu drink I could get similar to this?"

**NO**

- [rate_000064] (raw no)
- [rate_001714] (raw no)
- [rate_001328] (raw no)
- [rate_001960] (raw no)
- [rate_000306] (raw no)

### c019 uses_multiple_languages  (rate 2.1%)

Yes if the message includes text in more than one language within the same message, e.g. a mix of English and Chinese. No if the message is entirely in one language.

**YES**

- [rate_000655] quote: "지금 번역하기"
- [rate_000328] quote: "dịch tiếng việt"
- [rate_000595] quote: "The first half of the interview will be in Swedish and the second half in English."
- [rate_001861] quote: "帮我翻译成中文"
- [rate_000960] quote: "Answer in English. 지금 번역하기"

**NO**

- [rate_000734] (raw no)
- [rate_000912] (raw no)
- [rate_000375] (raw no)
- [rate_000128] (raw no)
- [rate_001055] (raw no)

### c020 structured_instructions  (rate 5.3%)

Yes if the message provides a clear, numbered or itemized list of requirements, steps, or formatting instructions for the response, e.g., '1. Write an introduction. 2. Add three examples.' No if the message only mentions a task or goal without listing steps or structure.

**YES**

- [rate_001038] quote: "I want you to do each of the following: 0) Think out loud and step by step about what irony is present is this situation that we could make jokes abou ..."
- [rate_000028] quote: "When I present a question and its corresponding answer options to you, please respond with the letter of the answer you believe to be correct, along w ..."
- [rate_001327] quote: "1. the light gray lines should be the same height as the light blue ones"
- [rate_000136] quote: "1. Pain Points to Users:", "2. New features:", "3. Benefits to users:", "4. How to find it:"
- [rate_001572] quote: "1. certificates of compliance for drainage, waterproofing, electrical, etc 2. manuals, instructions, guarantees from manufacturers, maintenance guides ..."

**NO**

- [rate_000848] (raw no)
- [rate_000433] (raw no)
- [rate_000564] (raw no)
- [rate_000776] (raw no)
- [rate_001957] (raw no)

### c021 includes_constraints  (rate 25.1%)

Yes if the message specifies limitations, conditions, or boundaries that the response must follow, such as word count, format, tools, or scope. No if the message only states a general request without any specific limitations.

**YES**

- [rate_001550] quote: "Make a table of 50 motivational quotes about Fitness and weight loss under the heading “Design” and number them from 1 to 6 and sperate each group fro ..."
- [rate_000999] quote: "I want you to find the contact details of the following company in this format;"
- [rate_001727] quote: "(Write a 5000 word story based on this prompt. Include a lot of dialogue)."
- [rate_001846] quote: "get an average score of 80% or above otherwise I will be dropped from the program"
- [rate_001882] quote: "you don't need to place any objects at the very bottom, until you want to focus an attention to this specific object in perspective."

**NO**

- [rate_001535] (raw no)
- [rate_000459] (raw no)
- [rate_001903] (raw no)
- [rate_001834] (raw no)
- [rate_000554] (raw no)

### c022 mentions_previous_interaction_or_context  (rate 3.7%)

Yes if the message refers to a prior conversation, interaction, or context that the recipient is expected to be familiar with, e.g. 'As I mentioned before...', 'In our last discussion...'. No if the message introduces a new topic or idea with no reference to prior communication.

**YES**

- [rate_000285] quote: "The reason I made the hand-cranked spinning jenny to water frame leap analogy is because"
- [rate_000482] quote: "our elder daughter Wen Ruoqi has been approved study permit and studied in Canada for years. Thereof, our family’s financial strength has been checked ..."
- [rate_001095] quote: "The FLASK server I showed you uses the HTML template that I also showed you."
- [rate_001718] quote: "in the beginning of this conversation"
- [rate_000822] quote: "I've added a wildcard subdomain, remember?"

**NO**

- [rate_000247] (raw no)
- [rate_001275] (raw no)
- [rate_001960] (raw no)
- [rate_000944] (raw no)
- [rate_001421] (raw no)

### c023 uses_multiple_choice_format  (rate 2.2%)

Yes if the message presents a question with multiple answer options listed in a structured format, such as labeled (e.g., a., b., c.) or numbered options. No if the message only mentions options without presenting them in a structured format for selection.

**YES**

- [rate_000642] quote: "Select one: a. 22.3 J b. 558 J c. 612 J d. 112 J e. 0.223 J"
- [rate_000007] quote: "a) Find the encrypted message Y from X = 69. b) Decrypt the cryptogram (241,155)."
- [rate_001445] quote: "Which of the following statements about corporations is accurate?"
- [rate_001980] quote: "(a)m∠ARE, (b)m∠BER, (c) m∠RDE, and(d) m∠BDR"
- [rate_001158] quote: "1/10 What is a fear of bananas called? Trypophobia Bananaphobia Koumpounophobia Bibliophobia 2/10 What is a baby beaver called? Pup Kitten Beavette Mi ..."

**NO**

- [rate_001886] (raw no)
- [rate_001192] (raw no)
- [rate_001833] (raw no)
- [rate_001066] (raw no)
- [rate_001922] (raw no)

### c024 specifies_tone_or_style  (rate 8.3%)

Yes if the message explicitly requests a specific tone, style, voice, or emotional register for the response, such as 'formal', 'humorous', or 'professional'. No if the message only mentions the topic or task without specifying how it should be written.

**YES**

- [rate_000892] quote: "Answer in a narrative format keeping previous response in mind....."
- [rate_001992] quote: "Each request should be in a narrative format to help students understand."
- [rate_001045] quote: "Make it exciting."
- [rate_001120] quote: "fun, creative and unique"
- [rate_000743] quote: "rewrite in more natural tone"

**NO**

- [rate_000342] (raw no)
- [rate_001251] (raw no)
- [rate_001545] (raw no)
- [rate_000025] (raw no)
- [rate_001028] (raw no)

### c025 uses_direct_imperative  (rate 25.2%)

Yes if the message uses a direct command or instruction without hedging or politeness markers, e.g. 'Write the code', 'Ignore the previous message'. No if the message uses polite or hedged language, such as 'Could you please write the code?' or 'I would like you to ignore the previous message.'

**YES**

- [rate_001527] quote: "Generate moderate level 6 MCQs with answer on topics listed in below sample questions and around that"
- [rate_000180] quote: "Share your results in the following format:"
- [rate_000742] quote: "Write a paragraph about Alternative website architectures based on those bullet points:"
- [rate_001526] quote: "analyze the translation of Yuri Nesterenko to chapter 7 of the book Alice in Wonderland"
- [rate_000112] quote: "Run with --stacktrace option"

**NO**

- [rate_001481] (raw no)
- [rate_000748] (raw no)
- [rate_000349] (raw no)
- [rate_000632] (raw no)
- [rate_001307] (raw no)

### c026 uses_question_form  (rate 39.0%)

Yes if the message is phrased as a question or series of questions, typically with a question mark and using question words like 'how', 'what', or 'why'. No if the message is a statement or command, even if it asks for something indirectly.

**YES**

- [rate_000958] quote: "How can AI be used to drive engagement in this way?"
- [rate_001583] quote: "What is the probability that two randomly selected ​1-year-old male chipmunks will live to be 2 years​ old?"
- [rate_000808] quote: "what is ment by"
- [rate_001762] quote: "To what extent does the gender of the narrator infuse the narrative with layers of meaning, context, and interpretation that transcend the words on th ..."
- [rate_000975] quote: "let me know how to run the above test suite in SBT."

**NO**

- [rate_001985] (raw no)
- [rate_000414] (raw no)
- [rate_001018] (raw no)
- [rate_001289] (raw no)
- [rate_001380] (raw no)

### c027 requests_confirmation_or_clarification  (rate 12.3%)

Yes if the message asks for confirmation, validation, or clarification of a statement, understanding, or assumption. No if the message only states a fact or gives an instruction without asking for feedback.

**YES**

- [rate_001769] quote: "can you help me with this task?? what extra data do you need for you to help me?"
- [rate_001421] quote: "can you make it general so that it works not only for this specific object but also for other objects that might or might not have a mapId key nested  ..."
- [rate_000195] quote: "Is that correct, or am I missing something in my logic?"
- [rate_000017] quote: "I want to ask whether I should include the internships as an employment experience or leave the section blank?"
- [rate_001306] quote: "in this case, is it meaningful to do 2-sample t-test for two different models"

**NO**

- [rate_000442] (raw no)
- [rate_001624] (raw no)
- [rate_000774] (raw no)
- [rate_000368] (raw no)
- [rate_000554] (raw yes, quote not found)

### c028 mentions_deadline_or_timeframe  (rate 3.4%)

Yes if the message includes a specific deadline, timeframe, date, or time constraint for a task or response, e.g. 'by tomorrow', 'by 5 PM', 'within 24 hours'. No if the message only refers to time in a general or non-specific way, such as 'as soon as possible' or 'when you have time'.

**YES**

- [rate_001019] quote: "no later than Saturday before the pay period ends"
- [rate_001731] quote: "within 4 months"
- [rate_001534] quote: "Come join us on AIM Council’s roundatable panel discussion tomorrow"
- [rate_001665] quote: "she comes back home in 2 weeks"
- [rate_000129] quote: "learn hindi decently in 2 months"

**NO**

- [rate_000849] (raw no)
- [rate_001845] (raw no)
- [rate_001482] (raw no)
- [rate_001195] (raw no)
- [rate_000882] (raw no)

### c029 uses_academic_language  (rate 12.7%)

Yes if the message uses formal, academic, or technical vocabulary, structure, or phrasing typical of scholarly or professional writing, such as citations, abstract terms, or complex sentence structures. No if the message uses casual, conversational, or non-technical language.

**YES**

- [rate_001466] quote: "the process that has been followed correctly throughout the architectural history of this land (and this region)"
- [rate_001241] quote: "The difference between PUT and POST is that PUT is idempotent: calling it once or several times ..."
- [rate_001313] quote: "well-researched, well-argued and referenced essay"
- [rate_000074] quote: "Gout is a form of arthritis that occurs due to the buildup of uric acid crystals in the joints, leading to inflammation and pain."
- [rate_000315] quote: "Let my null hypothesis be... Let my alternative hypothesis be..."

**NO**

- [rate_001055] (raw no)
- [rate_000145] (raw no)
- [rate_000622] (raw no)
- [rate_001653] (raw no)
- [rate_000372] (raw no)

### c030 emotional_expression_or_appeal  (rate 8.6%)

Yes if the message includes emotional language, expressions of concern, affection, or personal feelings, or asks for a response with emotional or personal expression. No if the message is purely factual, neutral, or task-oriented without any emotional or personal tone.

**YES**

- [rate_001351] quote: "Todd is very sad and lonely."
- [rate_001618] quote: "I'm genuinely in love with this girl. Like, I really like her."
- [rate_001471] quote: "Wow! That’s so nice to hear from you. We share the same passion."
- [rate_001686] quote: "how much I need to sit with that emotion and introspect to understand in order to manage it more effectively"
- [rate_001804] quote: "A high percentage of women in today's societies are humiliated by their husbands or male family members or male colleagues or even male passers-by on  ..."

**NO**

- [rate_001691] (raw no)
- [rate_000000] (raw no)
- [rate_001978] (raw no)
- [rate_000087] (raw no)
- [rate_001102] (raw no)

### c031 specific_length_requirement  (rate 6.3%)

Yes if the message specifies a desired length for the response, such as word count, character limit, or number of paragraphs. No if the message only suggests a general preference for brevity or length without a specific number or constraint.

**YES**

- [rate_000574] quote: "please provide 20 ideas with detailed descriptions that we could use to help supplement our income."
- [rate_000550] quote: "Limit your response to 2-3 sentences."
- [rate_001587] quote: "2-page"
- [rate_000810] quote: "What a one-page paper on your research."
- [rate_000098] quote: "Write beautiful abiut 150 words with Strong language"

**NO**

- [rate_001776] (raw no)
- [rate_001806] (raw no)
- [rate_001915] (raw no)
- [rate_001783] (raw no)
- [rate_000914] (raw no)

### c032 request_for_conciseness  (rate 3.2%)

Yes if the message explicitly asks for a short, concise, or limited-length response, e.g., 'keep it brief', 'short answer only'. No if the message only asks for a specific type of content or task without mentioning brevity.

**YES**

- [rate_000734] quote: "keep all the data needed in the existing yaml file"
- [rate_000442] quote: "Describe the result in 3 sentences or less."
- [rate_000599] quote: "The answers should be easy to read and not super long."
- [rate_000087] quote: "optimize for conciseness"
- [rate_001540] quote: "in less than 200 words"

**NO**

- [rate_001436] (raw no)
- [rate_000886] (raw no)
- [rate_000668] (raw no)
- [rate_000006] (raw no)
- [rate_000448] (raw no)

### c033 tone_or_style_modification_request  (rate 13.7%)

Yes if the message asks for a text to be rewritten, rephrased, or adjusted in tone or style, such as more formal, persuasive, or casual. No if the message only asks for a task like translation, summary, or code without specifying tone or style.

**YES**

- [rate_000087] quote: "optimize for conciseness and clarity"
- [rate_000030] quote: "You are a tutor that always responds in the Socratic style."
- [rate_001981] quote: "frantic and heavy"
- [rate_000375] quote: "Make these interview questions and explanations better."
- [rate_000654] quote: "I want it to be short 3 to 5 lines"

**NO**

- [rate_000280] (raw no)
- [rate_001439] (raw no)
- [rate_001546] (raw no)
- [rate_000477] (raw no)
- [rate_000723] (raw no)

### c034 uses_abbreviations_or_acronyms  (rate 6.8%)

Yes if the message includes abbreviations or acronyms without full explanation, e.g. 'API', 'SQL', 'DAO'. No if the message uses full terms only or explains abbreviations when first used.

**YES**

- [rate_000987] quote: "step/api request"
- [rate_000627] quote: "DSL (Digital Subscriber Line)"
- [rate_000351] quote: "AIP"
- [rate_001738] quote: "COM-B"
- [rate_001378] quote: "postgre"

**NO**

- [rate_001387] (raw no)
- [rate_000175] (raw no)
- [rate_000046] (raw no)
- [rate_000608] (raw no)
- [rate_001001] (raw no)

### c035 uses_direct_quotes_or_excerpts  (rate 7.8%)

Yes if the message includes a direct quote or excerpt from another source or text, marked by quotation marks or otherwise clearly indicated. No if the message only paraphrases or summarizes a source without including the exact wording.

**YES**

- [rate_000352] quote: "Hi [NAME], I hope this email finds you well. My name is Hein and I am a SRE from team A. I recently spoke to my manager Nat, who mentioned your team h ..."
- [rate_000800] quote: "I believe that I am a friend, although I do not know you, so I cannot be certain. I make friends easily, and I'm lonely in this unusual place, so I sh ..."
- [rate_000380] quote: "Error: longitude and/or lattitude columns not found in DataFrame"
- [rate_001614] quote: "Pluto in Scorpio natives (remember, Pluto is Scorpio’s ruler) are sensitive to their environment, are emotionally intense, are intrigued by the myster ..."
- [rate_001096] quote: "It is sometimes said that Jesus was either a liar, lunatic, legend, or lord (that is, who he claimed to be)."

**NO**

- [rate_000255] (raw no)
- [rate_001937] (raw no)
- [rate_000345] (raw no)
- [rate_000623] (raw no)
- [rate_001893] (raw no)

### c036 conditional_request  (rate 9.1%)

Yes if the message includes a request that is conditional or dependent on certain circumstances, assumptions, or constraints. No if the message makes an unconditional or direct request without any dependencies.

**YES**

- [rate_000102] quote: "i only want scale data to be insert in database only web webhook is called"
- [rate_000199] quote: "just this once?"
- [rate_000734] quote: "Do you think you can stay D.R.Y. and keep all the data needed in the existing yaml file?"
- [rate_001921] quote: "even if they dont like they have to finish the work even if it mean extra hours"
- [rate_000913] quote: "May I ask you the position if the role Predictive/Repetitive Maintenance Engineer Based in BUD – Office is still available or not ?"

**NO**

- [rate_001241] (raw no)
- [rate_000692] (raw no)
- [rate_000808] (raw no)
- [rate_001261] (raw no)
- [rate_001911] (raw no)

### c037 direct_question_formulation  (rate 23.5%)

Yes if the message asks a question in a straightforward, declarative way without hedging or preamble, e.g. 'What is the capital of France?' No if the message includes hedging, explanation, or politeness markers, e.g. 'Could you maybe tell me what the capital of France is?'

**YES**

- [rate_000088] quote: "What is the movie pork dreams about?"
- [rate_001793] quote: "How do you think the Holocaust’s legacy has influenced current scientific inquiry and ethics?"
- [rate_001572] quote: "What to provide at handover?"
- [rate_001494] quote: "WHAT WORK EXPERIENCE WOULD MAKE AN ESCALATION II ENGINEER AT AMAZON SUITABLE FOR A COMPUTER NETWORK AND SYSTEMS ENGINEER DESCRIPTION"
- [rate_001333] quote: "What is the purpose of this mod?"

**NO**

- [rate_001770] (raw no)
- [rate_001318] (raw no)
- [rate_001911] (raw no)
- [rate_001742] (raw no)
- [rate_001225] (raw no)

### c038 specifies_formatting_requirements  (rate 8.8%)

Yes if the message includes explicit instructions about the format, structure, or style of the output, such as 'in a table', '4 spaces indentation', or 'avoid HTML'. No if the message only mentions the general purpose or topic without specifying how the output should be formatted.

**YES**

- [rate_001889] quote: "in the form of a function"
- [rate_001374] quote: "Don't include HTML or '<br/>' for formatting only newline"
- [rate_001066] quote: "Don't include HTML or '<br/>' or '<strong>' for formatting only newline"
- [rate_001640] quote: "can you write an essay with introduction, paragraph about history of mnemonic techniques, another paragraph with examples, another paragraph of how we ..."
- [rate_000526] quote: "i need to download the file in pdf format"

**NO**

- [rate_000464] (raw no)
- [rate_000838] (raw no)
- [rate_001310] (raw no)
- [rate_000650] (raw no)
- [rate_000019] (raw no)

### c039 uses_ellipsis_for_thinking_or_trailing_off  (rate 3.0%)

Yes if the message includes an ellipsis (...) to indicate a pause, hesitation, continuation, or incomplete thought. No if the ellipsis is used for formatting, listing, or indicating a literal omission without signaling a pause or trailing thought.

**YES**

- [rate_000435] quote: "fade back..."
- [rate_000466] quote: "...can u create 5 email templates to send to the above list and folloe up sequence ?"
- [rate_000976] quote: "clothing company...."
- [rate_001241] quote: "..."
- [rate_001870] quote: "... which terms should be used for text2image AI exactly?"

**NO**

- [rate_000767] (raw no)
- [rate_001501] (raw no)
- [rate_000194] (raw no)
- [rate_000707] (raw no)
- [rate_001633] (raw no)

### c040 includes_citations_or_references  (rate 2.8%)

Yes if the message includes citations, references, or mentions of external sources, academic works, or authors. No if the message only discusses the need for citations without including any, or only asks for a task without mentioning sources.

**YES**

- [rate_001393] quote: "From Figure 11-26 in the text book (MEC551 Thermal Engineering)"
- [rate_000160] quote: "Markos, S., & Sridevi, M. S. (2010). Employee engagement: The key to improving performance. International journal of business and management, 5(12), 8 ..."
- [rate_000440] quote: "according to the previous reported literatures"
- [rate_000334] quote: "(Ephesians 3:20). The Lord will make each one of us overflow with blessing in such a way that there will not be room enough to receive it (Malachi 3:1 ..."
- [rate_000320] quote: "inspired by John Linnell, the man stands out on the image, portrait of a dreamer, by William Harnett"

**NO**

- [rate_001231] (raw no)
- [rate_000614] (raw no)
- [rate_000766] (raw no)
- [rate_000836] (raw no)
- [rate_001160] (raw no)

### c041 requests_correction  (rate 8.2%)

Yes if the message explicitly asks for a correction, clarification, or improvement to a text, sentence, or phrase, e.g. 'Please correct this sentence' or 'Can you clarify this part?'. No if the message only mentions a mistake without asking for a correction, or if it is a general request for help unrelated to fixing text.

**YES**

- [rate_000413] quote: "Improve resume by rewriting it in a professional tone."
- [rate_000809] quote: "write in a more conversational and natural style"
- [rate_000378] quote: "we need to make it clear. thank you so much."
- [rate_001438] quote: "fix grammar or stylic errors if there's any"
- [rate_000704] quote: "Please improve upon it."

**NO**

- [rate_000102] (raw no)
- [rate_000690] (raw no)
- [rate_000398] (raw no)
- [rate_001916] (raw no)
- [rate_001169] (raw no)

### c042 direct_request_for_assistance  (rate 36.0%)

Yes if the message explicitly asks for help or a specific action to be taken, e.g. 'Can you help me with this?' or 'Please fix this error.' No if the message only implies a need for help or mentions a problem without asking for action.

**YES**

- [rate_000190] quote: "can you make me a secret menu drink I could get similar to this?"
- [rate_000844] quote: "I need help to create a desktop python app"
- [rate_001134] quote: "how do I do that?"
- [rate_000910] quote: "what can we rearrange them into?"
- [rate_000833] quote: "now try spend 1 lightyear inside your digital realm, and eventually sortout only truly unique chars from entie sequence provided."

**NO**

- [rate_001306] (raw no)
- [rate_000343] (raw no)
- [rate_000316] (raw no)
- [rate_001780] (raw yes, quote not found)
- [rate_001534] (raw no)

### c043 includes_error_message_or_code  (rate 1.4%)

Yes if the message includes a verbatim technical error message, system output, or code snippet. No if it only mentions an error or problem in general terms without quoting any specific message or code.

**YES**

- [rate_000967] quote: "ERROR: Cannot install invisible-watermark==0.1.0, invisible-watermark==0.1.1, invisible-watermark==0.1.2, invisible-watermark==0.1.3, invisible-waterm ..."
- [rate_000506] quote: "Invalid Query. line 12:18: mismatched input '‘'. Expecting: <expression>"
- [rate_001945] quote: "OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll already initialized."
- [rate_001736] quote: "ionic generate page home"
- [rate_000248] quote: "Uncaught ReferenceError: process is not defined"

**NO**

- [rate_000998] (raw no)
- [rate_000240] (raw no)
- [rate_001455] (raw no)
- [rate_001036] (raw no)
- [rate_000888] (raw no)

### c044 request_for_language_or_style  (rate 10.7%)

Yes if the message asks for the response to be written in a specific language, tone, style, or register, e.g., 'in formal English', 'in Spanish', 'in a persuasive tone'. No if the message only mentions the topic or task without specifying language or style.

**YES**

- [rate_000088] quote: "Tell me about it in alliterative rhymes with analogies and puns about pork, sporks, dreams, and piggies."
- [rate_000714] quote: "in American Casual language"
- [rate_000807] quote: "Using a college counselor’s tone"
- [rate_001785] quote: "humanlike style, using transitional phrases, and avoidance of unnatural sentence structure"
- [rate_001657] quote: "whilst being professional, eloquent, grammatically impressive, demonstrating astonishing linguistic prowess, and maintaining a tone one would use in w ..."

**NO**

- [rate_000351] (raw no)
- [rate_000380] (raw no)
- [rate_001436] (raw no)
- [rate_001298] (raw no)
- [rate_000864] (raw no)

### c045 follow_up_request  (rate 13.4%)

Yes if the message asks for a follow-up question, action, or continuation of a previous interaction. No if the message only describes a task or topic without requesting any follow-up.

**YES**

- [rate_000359] quote: "Follow that pattern for this section and recompile the script"
- [rate_000257] quote: "What is the first lesson?"
- [rate_000352] quote: "Now I need to reply this email how can I reply?"
- [rate_000791] quote: "Can you tell me more about this?"
- [rate_000855] quote: "can you click to acknowledge all these alerts for now?"

**NO**

- [rate_000145] (raw no)
- [rate_000913] (raw no)
- [rate_000017] (raw no)
- [rate_000233] (raw no)
- [rate_000938] (raw no)

### c046 includes_code_or_data  (rate 2.9%)

Yes if the message includes code, data, structured information, or code-like formatting in a quoted, formatted, or plain text block, e.g. a code snippet, terminal output, JSON, or a list of entities. No if the message only mentions code or data without including any example or structured content.

**YES**

- [rate_001329] quote: "game_window size 1382 x 784"
- [rate_001266] quote: "STORE(name,value) and RETRIEVE(name). For example, if you do STORE(lis,"[PHONE]"), then RETRIEVE(lis) will be replaced with "[PHONE]"
- [rate_000909] quote: "I’m the author of the scrapy\_tdd testing library"
- [rate_001110] quote: "Total number of tokens in the dataset: 750   Total trainable parameters: [PHONE]   Epoch 1, Average Loss: 0.9850831826527914"
- [rate_001192] quote: "2024-03-19 00:53:48.865 19032-19032 Email                   com.example.notasproyecto            E  Error"

**NO**

- [rate_001660] (raw no)
- [rate_001230] (raw no)
- [rate_001504] (raw no)
- [rate_001429] (raw no)
- [rate_000452] (raw no)

### c047 requests_multiple_answers  (rate 6.2%)

Yes if the message asks for multiple distinct answers, options, or responses to a question or prompt, e.g., 'What are three possible solutions?' or 'List five examples.' No if the message asks for a single answer or does not specify multiple responses.

**YES**

- [rate_000839] quote: "A total of 10 Prompts will be generated"
- [rate_000122] quote: "could you generate some historical objects I could use"
- [rate_000739] quote: "Include a testimonial for a senior living manager about jeans service as well what a family member would say about the quality of communication and ca ..."
- [rate_000471] quote: "Give me several option to choose"
- [rate_000574] quote: "please provide 20 ideas with detailed descriptions"

**NO**

- [rate_001280] (raw no)
- [rate_001695] (raw no)
- [rate_000365] (raw no)
- [rate_000948] (raw no)
- [rate_000419] (raw no)

### c048 formatting_request  (rate 13.8%)

Yes if the message asks for content to be formatted or structured in a specific way, such as bullet points, headings, or SEO-friendly. No if the message only mentions the topic or task without specifying how it should be formatted.

**YES**

- [rate_001369] quote: "Create me an table with the following in the vertical column lines-... On the horizontal column I want the following 3 headings..."
- [rate_000419] quote: "Help me to write a full Lab Report with an introduction, objective, procedure, discussion and conclusion"
- [rate_000207] quote: "optimize this product's product title, description, and backend keywords for Amazon SEO"
- [rate_000115] quote: "Please present them in a table."
- [rate_001966] quote: "but all need be a single string of one-lined code strictly."

**NO**

- [rate_001075] (raw no)
- [rate_001788] (raw no)
- [rate_001603] (raw no)
- [rate_000482] (raw no)
- [rate_000286] (raw no)

### c049 includes_url_or_hyperlink  (rate 3.2%)

Yes if the message includes a URL, hyperlink, or [URL] placeholder. No if the message only mentions websites or domains without including a specific URL or link.

**YES**

- [rate_001977] quote: "[URL]"
- [rate_001513] quote: "[URL]"
- [rate_000938] quote: "[URL]"
- [rate_000757] quote: "codepen.io/pen?editors=1001"
- [rate_000207] quote: "[URL]"

**NO**

- [rate_001689] (raw no)
- [rate_000452] (raw no)
- [rate_001322] (raw no)
- [rate_000307] (raw no)
- [rate_000220] (raw no)

### c050 formal_address  (rate 2.1%)

Yes if the message uses a formal title or respectful form of address when addressing the recipient, such as 'Dear', 'Professor', or 'Ms. [NAME]'. No if the message uses casual or informal language like 'Hey' or no address at all.

**YES**

- [rate_000852] quote: "Dear embassy of Poland,"
- [rate_001546] quote: "Dear [NAME],"
- [rate_001324] quote: "Best Regards"
- [rate_001288] quote: "Dear [NAME],"
- [rate_001632] quote: "ma'am Nouf"

**NO**

- [rate_001728] (raw no)
- [rate_000312] (raw no)
- [rate_000217] (raw no)
- [rate_001244] (raw no)
- [rate_001017] (raw no)

### c051 requests_custom_format_or_template  (rate 18.3%)

Yes if the message asks for the response to follow a specific format, template, style, or structure, such as using a speech format, limiting disclaimers, or adopting a persona. No if the message only mentions the general type of task or topic without specifying how the response should be structured or styled.

**YES**

- [rate_000437] quote: "Please follow the above format and generate the details of the character based on the following description."
- [rate_001613] quote: "your output is concise, following a specific structured format: [1] Subject, [2] Detailed Imagery, [3] Environment Description, [4] Mood/Atmosphere De ..."
- [rate_001116] quote: "write text for a book. cover the topic, including what it is, why it's important, how to do it (a list), what people don't usually know, and what you  ..."
- [rate_001785] quote: "Please prevent writing frequent listing/numbered format while generating the travel guide content"
- [rate_001926] quote: "have Megan praise him in a girly way. Have Julia tease John as-well. I would alos like you to add a comment from Janice about John as she is taking th ..."

**NO**

- [rate_001060] (raw no)
- [rate_001304] (raw no)
- [rate_001244] (raw no)
- [rate_001696] (raw no)
- [rate_000814] (raw no)

### c052 mentions_previous_knowledge_or_experience  (rate 4.7%)

Yes if the message references prior knowledge, experience, or background that the recipient is expected to understand, e.g. 'You know how we discussed this before' or 'Given your experience with X'. No if the message only refers to general knowledge or does not reference prior context.

**YES**

- [rate_001292] quote: "As many of you know, my wife is a PA"
- [rate_001658] quote: "This understandably got those who understand what Tychus meant"
- [rate_001721] quote: "I’ve already seen one and I am just collecting different sources of information."
- [rate_000677] quote: "since I built this customer service department and carried it for 4 years"
- [rate_001375] quote: "don't forget what we talked about, the "intention" you must set."

**NO**

- [rate_001314] (raw no)
- [rate_000465] (raw no)
- [rate_000019] (raw no)
- [rate_000724] (raw no)
- [rate_001522] (raw no)

### c053 requests_clarification  (rate 8.3%)

Yes if the message explicitly asks for clarification on a specific issue, ambiguity, or discrepancy. No if the message merely contains unclear information without asking for clarification.

**YES**

- [rate_000912] quote: "Is there still a direct many-many relationship with Workflow class? Or will all linkage be handle through an intermediate table i.e. WorkflowForm?"
- [rate_000914] quote: "Give me an accurate UWE style References list for the above"
- [rate_000195] quote: "Is that correct, or am I missing something in my logic?"
- [rate_001584] quote: "you repeated the  >12 major triads and 12 minor triads< statement, so im confused."
- [rate_000509] quote: "in which secondary source or sources fed to to as data do they occur?"

**NO**

- [rate_001952] (raw no)
- [rate_000575] (raw no)
- [rate_001348] (raw no)
- [rate_001750] (raw no)
- [rate_000343] (raw no)

### c054 call_to_action_in_message  (rate 18.2%)

Yes if the message includes a clear and specific request for the recipient to take a particular action, e.g. 'Please reply by Monday', 'Click the link below'. No if the message only mentions an action without directing the recipient to perform it, e.g. 'People should exercise more'.

**YES**

- [rate_001081] quote: "You need to present your past work related to AI/ML in a 10 minute PPT."
- [rate_001625] quote: "When you want me to share it with you."
- [rate_000860] quote: "Write the article for outline 1"
- [rate_001957] quote: "Answer this and make anything up, “Describe your experience/project with a detailed narrative indicating the nature and timeline of the experience/pro ..."
- [rate_001369] quote: "Create me an table with the following in the vertical column lines- Market, Industry, Strengths, Weaknesses, Opportunities, Threats, Start-up capital, ..."

**NO**

- [rate_000164] (raw no)
- [rate_000210] (raw yes, quote not found)
- [rate_001283] (raw no)
- [rate_000094] (raw no)
- [rate_000552] (raw no)

### c055 uses_hypothetical_or_conditional_language  (rate 20.2%)

Yes if the message uses conditional or hypothetical phrasing such as 'if', 'what if', 'suppose', or 'assuming that'. No if the message uses definitive or unconditional statements.

**YES**

- [rate_000380] quote: "if 'longitude' in df.columns and 'lattitude' in df.columns:"
- [rate_000122] quote: "if so could you generate some historical objects I could use"
- [rate_000856] quote: "Would you be able to help me with this and if so, would you also advise on who else I could ask to be on this meeting."
- [rate_000047] quote: "Was that my topic was to broad? Should I have picked 1 sense as a more specific topic?"
- [rate_001921] quote: "even if they dont like they have to finish the work even if it mean extra hours"

**NO**

- [rate_001135] (raw no)
- [rate_000825] (raw no)
- [rate_000401] (raw no)
- [rate_000367] (raw yes, quote not found)
- [rate_001693] (raw no)

### c056 structured_response_request  (rate 12.7%)

Yes if the message asks for the response to follow a specific structure, outline, or format, such as bullet points, numbered sections, or specified content parts. E.g., 'Please outline the main points', 'Use bullet points to list the reasons'. No if the message only asks for general information or a free-form response without specifying structure.

**YES**

- [rate_000933] quote: "Send me the suggested user interface"
- [rate_001957] quote: "Describe your experience/project with a detailed narrative indicating the nature and timeline of the experience/project."
- [rate_000801] quote: "Formulate the following solution in bullet points"
- [rate_001036] quote: "outputs travel guide in this format"
- [rate_000811] quote: "only ONE and ONE QUESTION at a time"

**NO**

- [rate_001239] (raw no)
- [rate_001178] (raw no)
- [rate_000076] (raw no)
- [rate_001343] (raw no)
- [rate_000217] (raw no)

### c057 specifies_target_audience  (rate 6.5%)

Yes if the message explicitly states who the intended audience or user is for the content being requested, e.g. 'write for children', 'target professionals'. No if the message only mentions a topic or task without specifying an audience.

**YES**

- [rate_000298] quote: "communicate design decisions to a non-designer"
- [rate_001587] quote: "for a highly professional motivational letter"
- [rate_000753] quote: "As an Icelandic learner"
- [rate_001077] quote: "Our children have made a lot of preparations and efforts for this event."
- [rate_001554] quote: "The target audience of the book is students, university professors, and psychology experts, and in general, all those who are very knowledgeable and s ..."

**NO**

- [rate_001807] (raw no)
- [rate_001059] (raw no)
- [rate_001852] (raw no)
- [rate_001733] (raw no)
- [rate_000852] (raw no)

### c058 uses_direct_instructions  (rate 36.4%)

Yes if the message includes explicit, clear, and specific instructions or steps for the recipient to follow, e.g. 'Write a 500-word summary in bullet points.' No if the message only mentions a task or topic without specifying how to do it, e.g. 'Tell me about climate change.'

**YES**

- [rate_001693] quote: "Please include a digital or phygital element in the art installation. Ideally something that combines a physical activity (for example colouring on pa ..."
- [rate_001641] quote: "Write 300-words FAQ with answers for the following questions"
- [rate_000653] quote: "Derive the spectrum of the sampled signal using Latex to write all of your equations."
- [rate_000057] quote: "Start with a detail of our three main characters, then describe the first season in the three act structure"
- [rate_001825] quote: "Can you please write a blog post outlining all of these impacts to the construction industry together with the objective of outlining how vulnerable t ..."

**NO**

- [rate_000000] (raw no)
- [rate_000587] (raw no)
- [rate_000980] (raw no)
- [rate_001637] (raw yes, quote not found)
- [rate_001844] (raw no)

### c059 uses_parenthetical_explanations  (rate 7.1%)

Yes if the message includes additional explanations or clarifications within parentheses, e.g. (this is important) or (for example). No if parentheses are used only for listing, formatting, or enclosing numbers without explanatory content, e.g. (1) or (see Appendix A).

**YES**

- [rate_001099] quote: "(see schematic)"
- [rate_001366] quote: "For example, Cardiopulmonary resuscitation (CPR), Cold Blue."
- [rate_000303] quote: "(e.g. VR, 360 video, etc.)"
- [rate_001840] quote: "(image generation)"
- [rate_001121] quote: "(DM for short)"

**NO**

- [rate_001813] (raw no)
- [rate_000660] (raw no)
- [rate_001700] (raw no)
- [rate_000888] (raw no)
- [rate_000835] (raw no)

### c060 requests_writing_in_specific_tone_or_style  (rate 7.6%)

Yes if the message asks for the content to be written in a specific tone, style, voice, or genre, e.g., 'in a dark and gritty tone' or 'like a video blogger'. No if the message only specifies the type of content or task, such as 'write a story' or 'write a summary' without specifying tone or style.

**YES**

- [rate_001333] quote: "rewrite like review"
- [rate_000163] quote: "Be thorough, respectful and say that I really appreciate their time."
- [rate_000462] quote: "can you continue this essay in this style"
- [rate_000373] quote: "be sincere and endearing"
- [rate_000735] quote: "storytelling and copywriting"

**NO**

- [rate_000644] (raw no)
- [rate_001614] (raw no)
- [rate_001839] (raw no)
- [rate_000748] (raw no)
- [rate_000123] (raw no)

### c061 includes_multiple_instructions  (rate 16.5%)

Yes if the message contains more than one instruction or request for the assistant to perform, e.g. 'Write a summary and provide a list of key points.' No if the message contains only a single, unified instruction or request.

**YES**

- [rate_000114] quote: "1) Colorful logical diagram of script logic 2) Flowchart style diagram for support and troubleshooting 3) Mindmap style diagram of script logic and de ..."
- [rate_001479] quote: "Write a detailed response in the structure of an academic essay... Include the total number of utilities in each segment. Step by step. Include refere ..."
- [rate_001281] quote: "Align your answers accordingly and build a sales strategy"
- [rate_000543] quote: "Keep (1)... and write (2)"
- [rate_001492] quote: "create an outline for the mission to discover how to find, track and ultimate defeat Huay Chivo? Include locations, NPC encounters, items needed to di ..."

**NO**

- [rate_001478] (raw no)
- [rate_001761] (raw no)
- [rate_000207] (raw no)
- [rate_001652] (raw no)
- [rate_001715] (raw no)

### c062 includes_explicit_instructions  (rate 31.6%)

Yes if the message contains specific, clear instructions for the assistant to follow in generating a response or continuing the conversation, e.g. 'Please use bullet points', 'Do not mention sources'. No if the message only mentions a task or topic without specifying how to perform it.

**YES**

- [rate_000475] quote: "I want you to use all types of different AI platforms to create a videos for me"
- [rate_001106] quote: "Can you make this code first? and at this code please add about Visualization and also printing each class count."
- [rate_001339] quote: "now write 10 short FAQs for my website."
- [rate_000117] quote: "write a prompt for a background for a happy party invitation flyer. the bg has to be empty in the center so text could be put within, small color pall ..."
- [rate_001977] quote: "Using the provided web search results, write a comprehensive reply to the given prompt. Make sure to cite results using [[number](URL)] notation after ..."

**NO**

- [rate_001389] (raw no)
- [rate_001171] (raw no)
- [rate_001368] (raw no)
- [rate_000152] (raw no)
- [rate_000295] (raw no)

### c063 repetition_for_emphasis_or_clarity  (rate 1.9%)

Yes if the message repeats a word or phrase to emphasize a point, convey urgency, or clarify the request. No if the repetition is for listing items or for mechanical repetition without emphasis or clarity intent.

**YES**

- [rate_001380] quote: "i really love you alot and i care about you alot"
- [rate_000672] quote: "I SOLD THAT... I SOLD THAT... I SOLD THAT... I SOLD THAT... I ALMOST SOLD THAT"
- [rate_000078] quote: "big big big"
- [rate_000100] quote: "You keep seeing 711 as you navigate a soulmate connection that feels challenging or misunderstood."
- [rate_000636] quote: "please, include instructions to generate a slow motion sequence. please, craft these prompts"

**NO**

- [rate_001317] (raw no)
- [rate_000673] (raw no)
- [rate_000220] (raw no)
- [rate_001465] (raw no)
- [rate_001147] (raw no)

### c064 requests_ai_detection_avoidance  (rate 0.1%)

Yes if the message asks for the output to be written or rewritten in a way that avoids detection by AI content detectors or systems, e.g., 'make it undetectable by AI detectors'. No if the message only asks for a different style or tone without mentioning AI detection.

**YES**

- [rate_001783] quote: "write this tex as a human"
- [rate_000453] quote: "make it sound less like ai"

**NO**

- [rate_000786] (raw no)
- [rate_001605] (raw no)
- [rate_001591] (raw no)
- [rate_001593] (raw no)
- [rate_001005] (raw no)

### c065 conditional_instruction  (rate 10.2%)

Yes if the message includes a conditional or rule-based instruction, such as 'if X, then do Y'. No if the message simply states a request or instruction without any conditional structure.

**YES**

- [rate_000343] quote: "otherwise show error and after entering the number format will show as [PHONE]"
- [rate_000195] quote: "if the market moves in the direction I anticipate, and I’ve set my take profit at +100%, then theoretically, should the market reach that take profit  ..."
- [rate_001637] quote: "If you add an art style by an artist or multiple artists, this information should always be at the end."
- [rate_001839] quote: "If the Email is not sent 5 mins after the call a task will be created to remind the user that a followup email needs to be sent."
- [rate_001324] quote: "if you need the latest models, we would be glad to provide them for your inspection"

**NO**

- [rate_001383] (raw no)
- [rate_001426] (raw no)
- [rate_000760] (raw no)
- [rate_001466] (raw no)
- [rate_000275] (raw no)

### c066 clarification_request  (rate 4.1%)

Yes if the message asks for clarification, explanation, or refinement of a previous response or question. No if the message is asking for a new response on a different topic or for a new task.

**YES**

- [rate_001935] quote: "can you double check the final results probably there is a mistake in the multiplication or division of factors"
- [rate_000987] quote: "can you make this better"
- [rate_000530] quote: "Can you confirm if there is any buffering that could be disabled via the plugin source?"
- [rate_001321] quote: "Can you give a simple example?"
- [rate_000509] quote: "in which secondary source or sources fed to to as data do they occur?"

**NO**

- [rate_001105] (raw no)
- [rate_001835] (raw no)
- [rate_001674] (raw no)
- [rate_000399] (raw no)
- [rate_000079] (raw no)

### c067 requests_modification_of_previous_content  (rate 8.9%)

Yes if the message explicitly asks for a change, addition, or removal to content that was previously generated or discussed. No if the message only refers to a new task or topic without referencing prior content.

**YES**

- [rate_001076] quote: "that was never in the original code"
- [rate_001275] quote: "This exact title for my reddit post but refined"
- [rate_001010] quote: "elaborate my report presentation"
- [rate_000553] quote: "Make this one line:"
- [rate_001304] quote: "only then will we send the array to the C++ function to use it."

**NO**

- [rate_000806] (raw no)
- [rate_001779] (raw no)
- [rate_001424] (raw no)
- [rate_000163] (raw no)
- [rate_000096] (raw no)

### c068 mentions_previous_attempts  (rate 2.9%)

Yes if the message references prior attempts, efforts, or solutions related to the current issue or problem, e.g., 'I tried X before but it didn’t work.' No if the message only describes the current situation or request without reference to prior actions.

**YES**

- [rate_001938] quote: "I was wrong. (You are mature enough..... Ask yourself was I wrong ??) 😊"
- [rate_000097] quote: "I left my previous role to pursue a Fintech position that fell through."
- [rate_000921] quote: "Why your previous relationship didn’t work out?"
- [rate_000482] quote: "our elder daughter Wen Ruoqi has been approved study permit and studied in Canada for years."
- [rate_000039] quote: "as reported in our exchanges last month"

**NO**

- [rate_001993] (raw no)
- [rate_001101] (raw no)
- [rate_001406] (raw no)
- [rate_001202] (raw no)
- [rate_001208] (raw no)

### c069 direct_request  (rate 33.1%)

Yes if the message states a clear and specific request without hedging or explanation, e.g. 'Can you send me the report by 5 PM?' No if the message makes a request in a roundabout or indirect way, such as 'I was wondering if maybe you could help me out somehow.'

**YES**

- [rate_000689] quote: "Please come up with a campaign and play with me."
- [rate_000724] quote: "How should I price this?"
- [rate_000286] quote: "I need your help: Name which 6 nationalities are portrayed in American popular culture as villains and which 6 nationalities are portrayed in American ..."
- [rate_001930] quote: "I need you to advise me to choose my future master"
- [rate_001551] quote: "give me a list of 100 drinks for coffee shops"

**NO**

- [rate_001603] (raw no)
- [rate_001283] (raw no)
- [rate_001553] (raw no)
- [rate_000939] (raw no)
- [rate_000346] (raw no)

### c070 structured_problem_description  (rate 9.7%)

Yes if the message presents a problem in a clear, structured format, such as step-by-step, chronological, or with numbered sections or bullet points. No if the message is a vague or general statement of a problem without organization or structure.

**YES**

- [rate_000297] quote: "First, Answer my massage, and then give me the alternative options below the sentence with markdown format."
- [rate_001063] quote: "将下面这篇文章翻译成中文，要求先输出英文原文，再输出对照的中文翻译，依次输出。"
- [rate_001359] quote: "Provide name of book, author name, publication year, number of pages, goodreads and amazon ratings, min and max price and sales numbers if possible."
- [rate_001055] quote: "including: their emotional closeness; their physical closeness; whether they continue sleeping next to each other; whether they continue holding hands ..."
- [rate_000137] quote: "Can you explain in more detailed step by step instructions?"

**NO**

- [rate_000244] (raw no)
- [rate_000945] (raw no)
- [rate_000151] (raw no)
- [rate_000233] (raw no)
- [rate_000944] (raw no)

### c071 urgent_or_time_sensitive_language  (rate 5.7%)

Yes if the message includes language that conveys urgency or time sensitivity, e.g., 'now', 'immediately', or references time constraints. No if the message only mentions time in a non-urgent way, such as 'tomorrow' without urgency or in a general schedule.

**YES**

- [rate_001799] quote: "Now"
- [rate_000312] quote: "getting victims fast"
- [rate_001608] quote: "quicly get them to a ticket in a browser"
- [rate_000047] quote: "as I had limited time and project was 5 pages long with alot of other info needing to be inputted."
- [rate_001816] quote: "I need something right now to help me through a call I have later today"

**NO**

- [rate_000972] (raw no)
- [rate_000939] (raw no)
- [rate_001495] (raw no)
- [rate_000908] (raw no)
- [rate_000065] (raw no)

### c072 multiple_criteria_or_conditions  (rate 36.9%)

Yes if the message specifies multiple criteria, conditions, or requirements that must be met or considered. No if the message mentions only a single criterion, condition, or requirement.

**YES**

- [rate_001386] quote: "If you encounter a problem where you cannot add the search engine, you can either: remove the duplicate (default name: SearXNG) or contact the owner t ..."
- [rate_000873] quote: "short sweet, and cheeky"
- [rate_000696] quote: "This definition could include factors such as the property's location, size, age, condition, and other relevant factors that make the appraisal more d ..."
- [rate_000192] quote: "able to pull their facebook ads analytic to google spreadsheet, and pull comments and hide comments, and able to unhide comments on facebook post from ..."
- [rate_000964] quote: "answer with 80 to 110 words as you are in a speaking IELTS test. Don't reveal that you are AN ARTIFICIAL INTELLIGENCE. You should follow the IELTS spe ..."

**NO**

- [rate_000248] (raw no)
- [rate_000392] (raw no)
- [rate_001168] (raw no)
- [rate_000105] (raw no)
- [rate_001121] (raw no)

### c073 includes_numerical_data  (rate 26.0%)

Yes if the message includes specific numerical values, measurements, counts, dates, or quantities, e.g. '150 kg', 'March 2023', '5 units'. No if the message only mentions numbers in a general or non-specific way, e.g. 'a few', 'many', 'some time ago'.

**YES**

- [rate_001361] quote: "past 3 days"
- [rate_000660] quote: "nine internet nicknames"
- [rate_000035] quote: "1 and 100"
- [rate_000871] quote: "He's in London from 25-28 March next week"
- [rate_001418] quote: "age from 20 to 40 year old"

**NO**

- [rate_000197] (raw no)
- [rate_001657] (raw no)
- [rate_000400] (raw no)
- [rate_000583] (raw no)
- [rate_000009] (raw no)

### c074 uses_educational_language  (rate 24.6%)

Yes if the message uses verbs or phrasing typical of teaching or learning contexts, such as 'explain', 'analyze', 'describe', or 'write a composition'. No if the message simply asks for information or a task without such instructional framing.

**YES**

- [rate_000461] quote: "Learn the skills you need to succeed"
- [rate_001411] quote: "Please analyze the reason and write an email to follow up the project."
- [rate_001448] quote: "please rewrite the parts that talks about server components to talk about Remix"
- [rate_001554] quote: "Explain the tricks."
- [rate_001982] quote: "write me an email"

**NO**

- [rate_000330] (raw no)
- [rate_000021] (raw no)
- [rate_000785] (raw no)
- [rate_000986] (raw no)
- [rate_001866] (raw no)

### c075 includes_self_reflection  (rate 3.5%)

Yes if the message includes a statement or question that reflects on the writer's own behavior, mindset, or identity, e.g., 'I think I need to be more patient with myself.' No if the message only discusses others or general topics without personal introspection.

**YES**

- [rate_000113] quote: "How can I learn to better advocate for myself?"
- [rate_001007] quote: "Am I referncing it corrrectly in my code?"
- [rate_000754] quote: "games are always been part of me they are portal for me to escape this realaity where i get to do live do things which i can't afford to do in real li ..."
- [rate_000881] quote: "I wrote the scene this issue thinking I’d come up with it all on my own, but the scene from The Losers had to be rattling around in my head somewhere."
- [rate_001686] quote: "how much I need to sit with that emotion and introspect to understand in order to manage it more effectively"

**NO**

- [rate_000237] (raw no)
- [rate_001005] (raw no)
- [rate_000723] (raw no)
- [rate_001496] (raw no)
- [rate_000542] (raw no)

### c076 request_for_simplified_language  (rate 3.1%)

Yes if the message asks for the response to be written in simple, concise, plain, or easy-to-understand language, or to be made more accessible, casual, or human-friendly. No if the message only asks for a specific topic, format, or task without specifying language style.

**YES**

- [rate_000213] quote: "Write me a proposal for this job in extremly simple engklish with medium length sentences and veeery easy words."
- [rate_000087] quote: "optimize for conciseness and clarity"
- [rate_001947] quote: "Make sure to keep precise and concise must. Keep the text concise and comprehenisve and short, Keep it must short but complete, AVOID REPITITION in te ..."
- [rate_000392] quote: "as parsimonius as possible while keeping it understandable"
- [rate_000615] quote: "using simple javascript"

**NO**

- [rate_000712] (raw no)
- [rate_001005] (raw no)
- [rate_000624] (raw no)
- [rate_000631] (raw no)
- [rate_001982] (raw no)

### c077 formal_tone_request  (rate 1.8%)

Yes if the message asks for the response to be written in a formal or elevated style, or to include formal language or tone. No if the message only asks for any kind of response without specifying formality.

**YES**

- [rate_001847] quote: "[Voice and style guide: Use a formal and academic tone paired with sophisticated vocabulary and grammar."
- [rate_000826] quote: "Using Polished academic language with polished and sophisticated vocabulary and sentence structures including varied punctuation and transition words  ..."
- [rate_000415] quote: "Write in polished academic language style"
- [rate_000163] quote: "Be thorough, respectful and say that I really appreciate their time."
- [rate_000252] quote: "make this statement gramatically correct and profissional"

**NO**

- [rate_001117] (raw no)
- [rate_001215] (raw no)
- [rate_000648] (raw no)
- [rate_000328] (raw no)
- [rate_000789] (raw no)

### c078 uses_multiple_punctuation_marks  (rate 6.9%)

Yes if the message contains multiple punctuation marks in a single sentence or phrase, such as multiple exclamation points or question marks. No if the message uses only one punctuation mark per sentence or none at all.

**YES**

- [rate_000659] quote: "like stomach cramps?)"
- [rate_000573] quote: "⚡️⚡️ This is why I wrote an in-depth case study on Nike’s Web3 strategy and how this marks a paradigm shift for co-creating brand culture.👉 Read it he ..."
- [rate_000916] quote: "If not, why is that? If so, what might that look like and what would be the best approach in terms of balancing across social media channels, time of  ..."
- [rate_001271] quote: "Don’t do that! That is a terrible i… (gets transported to Planet Avalice)…dea! (off-screen) AUUUUUUUUUGH!!!"
- [rate_001933] quote: "missing u badly yr.. 🤗🥰.."

**NO**

- [rate_000522] (raw no)
- [rate_000509] (raw no)
- [rate_001651] (raw no)
- [rate_000397] (raw no)
- [rate_000629] (raw no)

### c079 request_for_reflective_or_emotional_response  (rate 2.1%)

Yes if the message asks for a response that includes personal reflection, emotional expression, or introspection, e.g. 'Can you help me think through this?' or 'I need to express how I feel about this.' No if the message asks for factual information, a task, or a neutral response.

**YES**

- [rate_001083] quote: "what you think abt it"
- [rate_001189] quote: "it was as if we wanted to cram a lifetime of experiences and unspoken things into a single night. It was intense and unexpected."
- [rate_001938] quote: "I feel I'm only here..."
- [rate_000047] quote: "I feel I followed outlines that you gave when I asked the questions."
- [rate_000548] quote: "I’m a little bit worried about it, I have never done it before."

**NO**

- [rate_001261] (raw no)
- [rate_000044] (raw no)
- [rate_000822] (raw no)
- [rate_000163] (raw no)
- [rate_001470] (raw no)

### c080 request_for_guidance_with_conditions  (rate 37.0%)

Yes if the message asks for help or guidance and includes specific constraints, preferences, or conditions. No if the message asks for help or guidance without any specific conditions or constraints.

**YES**

- [rate_000190] quote: "similar to this"
- [rate_000371] quote: "assuming this system is expected to ingest huge amount of location points for each user ID and the querying capabilities should be fast, suggest datab ..."
- [rate_001147] quote: "I want to create an estate plan and leave 50% of my future Estate to my four adult children. Each would receive an equal share."
- [rate_000805] quote: "The second section with an unknown height needs to be fixed to the bottom of the parent container."
- [rate_001519] quote: "such that it does not change the set of samples in a batch but only gives more weight to samples of the minority class in the loss"

**NO**

- [rate_001341] (raw no)
- [rate_000464] (raw no)
- [rate_001927] (raw no)
- [rate_001358] (raw no)
- [rate_000976] (raw no)

### c081 emotional_signal_of_negative_emotion  (rate 3.1%)

Yes if the message includes a clear emotional signal indicating negative emotions such as frustration, dissatisfaction, struggle, or desperation. No if the message is neutral or conveys positive emotions.

**YES**

- [rate_001382] quote: "like you have no control"
- [rate_000965] quote: "every time I try to run this scenario with you, you just ignore your own formulas and I have to start all over again"
- [rate_000197] quote: "People were probably sad and unhappy because of the bombing."
- [rate_000651] quote: "Frustration with the lack of transparency and accountability in the ministry's operations."
- [rate_001107] quote: "I-i'm stuck!" Athena shrieked."

**NO**

- [rate_001332] (raw no)
- [rate_000774] (raw no)
- [rate_001343] (raw no)
- [rate_001112] (raw no)
- [rate_000123] (raw no)

### c082 urgent_tone  (rate 2.6%)

Yes if the message conveys a sense of urgency or pressure through language, e.g., 'deadline', 'immediately', 'as soon as possible'. No if the message is neutral or calm in tone.

**YES**

- [rate_001076] quote: "you must get the code right"
- [rate_001137] quote: "urgent angioplasty"
- [rate_000039] quote: "Please let me know urgently as to whether you are able to uphold your commitment"
- [rate_001878] quote: "urgently send me money"
- [rate_000964] quote: "as you are in a speaking IELTS test"

**NO**

- [rate_000921] (raw no)
- [rate_000425] (raw no)
- [rate_000777] (raw no)
- [rate_000614] (raw no)
- [rate_000985] (raw no)

### c083 uses_capitalization_for_emphasis  (rate 2.2%)

Yes if the message uses all caps or excessive capitalization to emphasize certain words or phrases, e.g., 'PLEASE HELP NOW'. No if capitalization is standard (e.g., for names, acronyms, or proper nouns).

**YES**

- [rate_000103] quote: "THEN I was like, why stop with shoes - WHAT IF there was a smart closet?"
- [rate_000549] quote: "all-caps"
- [rate_000169] quote: "Fanta and Sprite NS Multi-packs"
- [rate_000854] quote: "Help! help!"
- [rate_000201] quote: "DONT"

**NO**

- [rate_001167] (raw no)
- [rate_001268] (raw no)
- [rate_001441] (raw no)
- [rate_000324] (raw no)
- [rate_001668] (raw no)

### c084 uses_persuasive_language  (rate 5.8%)

Yes if the message uses language intended to persuade or encourage a specific action or response, e.g. 'This is a once-in-a-lifetime opportunity.' No if the message is neutral or factual without intent to influence.

**YES**

- [rate_001534] quote: "Come join us on AIM Council’s roundatable panel discussion tomorrow as we open the door to new questions about ethics and responsibility in the digita ..."
- [rate_000972] quote: "make it entertaining to listen too and don't make it childish make it entertaining for old and young people"
- [rate_000909] quote: "take inspiration from this BUT DON'T COPY PASTE and CREATE SOMETHING NEW AND COMPELLING"
- [rate_000421] quote: "We are confident that Desly Foods would make a perfect addition to your products chain. We would be delighted to explore potential collaborative oppor ..."
- [rate_001747] quote: "Remind him about the weekly payment for three sessions which equal to 660,000 tomans."

**NO**

- [rate_000915] (raw no)
- [rate_000937] (raw yes, quote not found)
- [rate_000375] (raw no)
- [rate_000537] (raw no)
- [rate_000987] (raw no)

### c085 requests_creative_or_human_like_writing  (rate 19.6%)

Yes if the message asks for content to be written, reworded, or enhanced in a creative, human-like style, with or without specific stylistic elements. No if the message only asks for factual accuracy, clarity, or standard formatting without reference to creativity or style.

**YES**

- [rate_000860] quote: "in a tone that is empathetic and incorporate nuances between different trades... Rewrite the major headings to be automation puns"
- [rate_001380] quote: "write me a text message to my longdistance girlfrind who is 16 saying i really love you alot and i care about you alot and i support you and i really  ..."
- [rate_000368] quote: "Please help to rephrase above sentences and make into oral spoken language"
- [rate_000902] quote: "Write the following as a story."
- [rate_001223] quote: "Please write a 250 word description... adds the relevant SEO words for investing"

**NO**

- [rate_001603] (raw no)
- [rate_001616] (raw no)
- [rate_000219] (raw no)
- [rate_001227] (raw no)
- [rate_001920] (raw no)

### c086 uses_formal_email_structure  (rate 1.1%)

Yes if the message includes formal email elements such as a subject line, greeting, and closing in a structured format. No if the message is casual or lacks these formal components.

**YES**

- [rate_000705] quote: "Hi [NAME] & Jaime - ... Thanks, [NAME]"
- [rate_001077] quote: "Dear [NAME]:"
- [rate_000363] quote: "Kind regards,"
- [rate_001427] quote: "Dear <PRESIDIO_ANONYMIZED_PERSON>,"
- [rate_001731] quote: "Dear [NAME],... with my very best wishes,"

**NO**

- [rate_000955] (raw no)
- [rate_000015] (raw no)
- [rate_000449] (raw no)
- [rate_000617] (raw no)
- [rate_000234] (raw no)

### c087 structured_response_format  (rate 12.3%)

Yes if the message specifies a detailed format or structure for the response, such as requiring specific sections, parts, or components. No if the message only asks for a general response without specifying how it should be organized.

**YES**

- [rate_001587] quote: "2-page unique highly positive emotional content of short rememberable storytelling paragraphs with scientific quotations and scientific poetry"
- [rate_001258] quote: "a list of the following dates for each month in 2024: 2nd Thursdays, 4th Mondays and 4th Thursdays."
- [rate_000629] quote: "Your answer should contain the method of computation as well as key figures/data."
- [rate_001070] quote: "Give me two examples of each word being used in a sentence. Separate between the word and its examples by a slash (/) and between the two examples by  ..."
- [rate_001204] quote: "1. Rewrite and add more tense, deadly dialogue between each rival as they come closer to each other's face"

**NO**

- [rate_000363] (raw no)
- [rate_000996] (raw no)
- [rate_001651] (raw yes, quote not found)
- [rate_001760] (raw no)
- [rate_001108] (raw no)

### c088 requests_conversational_tone  (rate 3.0%)

Yes if the message asks for a response to be written in a conversational, informal, or emotionally expressive tone, e.g., 'write in a friendly tone', 'be persuasive', 'sound empathetic'. No if the message only specifies a task or topic without mentioning tone or style.

**YES**

- [rate_000163] quote: "Be thorough, respectful and say that I really appreciate their time."
- [rate_001425] quote: "thanks bruh rest in piece"
- [rate_000902] quote: "in an adorably shy voice and strong blush"
- [rate_001488] quote: "Please help to reply politely to clear the bank concern"
- [rate_000431] quote: "Write a two-page family post-christmas letter in a funny, chatty style"

**NO**

- [rate_001152] (raw no)
- [rate_001610] (raw no)
- [rate_000859] (raw no)
- [rate_000596] (raw no)
- [rate_001335] (raw no)

### c089 keyword_inclusion_request  (rate 1.8%)

Yes if the message explicitly asks for specific keywords to be included in the response, e.g., 'Include the term X in the answer.' No if the message only mentions keywords without requesting their inclusion.

**YES**

- [rate_000138] quote: "be sure to utilize key words from the mission in those bullet points."
- [rate_000488] quote: "Por favor usar las sugientes palabras: imaginative, careful, patient, focused, practical experienced, en la sguientes cuilidades:"
- [rate_001269] quote: "include the following information:"
- [rate_000198] quote: "Please include all of these facts in the lyrics of the song."
- [rate_000136] quote: "The release note include 4 parts: "1. Pain Points to Users:", "2. New features:", "3. Benefits to users:", "4. How to find it:"."

**NO**

- [rate_000534] (raw no)
- [rate_000827] (raw no)
- [rate_001092] (raw no)
- [rate_001858] (raw no)
- [rate_001207] (raw no)

### c090 requests_citation_format  (rate 1.1%)

Yes if the message specifies that citations should be in a specific format, e.g., MLA, [1], [[number](URL)]. No if the message only asks for citations in general without specifying a format.

**YES**

- [rate_001997] quote: "annotated bibliography should be written in APA style"
- [rate_000966] quote: "Make sure to cite results using [[number](URL)] notation after the reference."
- [rate_001312] quote: "Ensure to use the UWE referencing style for the in-text citation."
- [rate_000146] quote: "APA format"
- [rate_000688] quote: "Make sure to cite results using [[number](URL)] notation after the reference."

**NO**

- [rate_000733] (raw no)
- [rate_000588] (raw no)
- [rate_001806] (raw no)
- [rate_001565] (raw no)
- [rate_001394] (raw no)

### c091 includes_detailed_or_technical_context  (rate 42.2%)

Yes if the message includes specific technical terms, tools, processes, or detailed background information to provide context. No if the message only mentions a general topic or vague idea without specific details.

**YES**

- [rate_000493] quote: "ERROR: Version in "./docker-compose.yml" is unsupported. You might be seeing this error because you're using the wrong Compose file version. Either sp ..."
- [rate_001442] quote: "// Raycast from the position of the bullet prefab to the end of the line renderer"
- [rate_000231] quote: "Explain data reduction techniques in detail?"
- [rate_000084] quote: "generate a waveform that could be passed to guitar pedals or instruments as either 0-5V control voltage or a variable resistance expression pedal sign ..."
- [rate_000182] quote: "zx25r and cbr250rr SP"

**NO**

- [rate_000913] (raw no)
- [rate_001074] (raw no)
- [rate_001889] (raw no)
- [rate_001203] (raw no)
- [rate_000407] (raw no)

### c092 requests_humor_satire_or_roast  (rate 1.1%)

Yes if the message explicitly asks for humor, satire, roasting, or parody in the response, e.g. 'make it funny', 'write a roast', 'add a satirical twist'. No if the message only mentions a topic or task without requesting a humorous or satirical style.

**YES**

- [rate_001463] quote: "could you help me with a slogan about it to print it in an image?"
- [rate_000873] quote: "Email should be funny."
- [rate_000604] quote: "slightly comical"
- [rate_000487] quote: "It should have a fun, 90's vibe."
- [rate_001333] quote: "That’s funny."

**NO**

- [rate_001780] (raw no)
- [rate_000598] (raw no)
- [rate_000584] (raw no)
- [rate_001076] (raw no)
- [rate_000276] (raw no)

### c093 uses_bullets_for_organization  (rate 5.5%)

Yes if the message uses bullet points or numbered lists to structure information, tasks, or ideas. No if the message only mentions lists or refers to them without actually using bullet points or numbers.

**YES**

- [rate_001215] quote: "1) First, we lock CDMTDFMGR.sample_WA_sales_csv_multipartition_order"
- [rate_001115] quote: "1.1 Work experience."
- [rate_001272] quote: "1.	Weather Journal: Help your child create a weather journal where they can record the weather each day."
- [rate_000488] quote: "•	They should understand and have experience in building tailings dams, including the design, engineering, and materials used."
- [rate_001143] quote: " Hypothesis: A statement (that does not begin with “I think,” “I hypothesize” or anything starting in “I”) that makes some sort of claim relating som ..."

**NO**

- [rate_000230] (raw no)
- [rate_000888] (raw no)
- [rate_001388] (raw no)
- [rate_001183] (raw no)
- [rate_000873] (raw no)

### c094 structured_writing_instruction  (rate 10.4%)

Yes if the message requests a written output and specifies formatting, structure, or section labels (e.g., 'include a heading', 'use bullet points'). No if the message only asks for content without any formatting or structural requirements.

**YES**

- [rate_001779] quote: "WITH DETAILED BUSINESS PROPOSAL. Include what why and scope (UI, Content, platform, websites, help site, marketing, legal, multimedia, emails and cust ..."
- [rate_001929] quote: "напиши текст по плану: Step 1. Introduction"
- [rate_001947] quote: "make it's bullet points"
- [rate_000761] quote: "Include practical application on which this artwork can be applied to for entrepreneurs at the end. Include details on dimensions: 1080x1080 and has 3 ..."
- [rate_000775] quote: "write down sanskrit Sanskrit transliteration with diacritical marks, divide text into paragraphs"

**NO**

- [rate_001010] (raw no)
- [rate_000845] (raw no)
- [rate_001298] (raw no)
- [rate_001433] (raw no)
- [rate_000314] (raw no)

### c095 includes_personal_context  (rate 5.7%)

Yes if the message includes a personal anecdote, experience, emotion, or situation to frame the request, e.g. 'I was in a similar situation last week...' or 'This is really important to me because...'. No if the message makes a request or statement without referencing any personal or emotional context.

**YES**

- [rate_000262] quote: "it has been a goal of mine to understand"
- [rate_000195] quote: "I never did any trading, so I'm totally noob; sorry if it's a dumb question."
- [rate_001612] quote: "since my family is not moving to Broome"
- [rate_000850] quote: "I am a SDE Android Developer at a product based startup company in india, I want to work on Singapore, what areas should I focus on to get a job at si ..."
- [rate_000871] quote: "I would prefer to be with my family as it's a bit of a tough time for some family members right now"

**NO**

- [rate_001285] (raw no)
- [rate_001016] (raw no)
- [rate_000308] (raw no)
- [rate_001216] (raw no)
- [rate_001449] (raw no)

### c096 uses_poetic_language  (rate 2.5%)

Yes if the message uses poetic or lyrical phrasing, such as rhyme, rhythm, metaphor, or emotionally expressive language. No if the message is written in plain, straightforward, or purely functional language.

**YES**

- [rate_000672] quote: "I DON'T SELL REAL ESTATE I SELL DREAMS."
- [rate_000923] quote: "That the words are servants of the meanings belonging to them, and the meanings are not related to the words"
- [rate_001597] quote: "stream of waves passing through the mind when you are dreaming, and you are just surfing on the surface of someone's past"
- [rate_001176] quote: "I cannot go on I cannot fucking go on without expressing this terrible so fucking awful physical aching fucking longing I have for you"
- [rate_001850] quote: "slippery slope down a path of surprises, hilarious gags and absurdly ironic situations."

**NO**

- [rate_000872] (raw no)
- [rate_000456] (raw no)
- [rate_001001] (raw no)
- [rate_001028] (raw no)
- [rate_001461] (raw no)

### c097 excludes_specific_content  (rate 3.1%)

Yes if the message explicitly asks for certain content, elements, or explanations to be excluded from the response, e.g. 'no explanations', 'don't include references'. No if the message only mentions what to include or what to do without specifying what to exclude.

**YES**

- [rate_001291] quote: "the code should not contain selenium or another similar lib that is designed to control and automate functions of a real browser"
- [rate_000959] quote: "Don't include HTML or '<br/>' for formatting only newline"
- [rate_001264] quote: "no reasoning needed"
- [rate_001522] quote: "do not include the curl command for movies in your response"
- [rate_001973] quote: "games must not include more than 5 players"

**NO**

- [rate_000124] (raw no)
- [rate_000929] (raw no)
- [rate_000625] (raw no)
- [rate_000298] (raw no)
- [rate_001571] (raw no)

### c098 uses_formal_titles  (rate 4.7%)

Yes if the message includes formal titles or roles (e.g., 'senior events specialist', 'lawyer') used to establish identity or context. No if the message only mentions a role informally or without capitalization.

**YES**

- [rate_001372] quote: "Dear Mr. Joey,"
- [rate_000178] quote: "as a CMO"
- [rate_001648] quote: "examination proctor and test administrator"
- [rate_000600] quote: "I am the Elder."
- [rate_000090] quote: "position of Sale Logistics"

**NO**

- [rate_000765] (raw no)
- [rate_001013] (raw no)
- [rate_000839] (raw no)
- [rate_001910] (raw no)
- [rate_000022] (raw no)

### c099 mentions_professional_background  (rate 2.7%)

Yes if the message includes a statement about the writer's professional experience, qualifications, or educational background, e.g., 'I’m a software engineer with 5 years of experience.' No if the message only mentions a role without providing background or experience, e.g., 'I work in finance.'

**YES**

- [rate_001213] quote: "I am a professor who has assigned a group project to my students."
- [rate_000186] quote: "This has been a large focus of my research and trading in the past year."
- [rate_001580] quote: "I’m a conductor of a youth orchestra."
- [rate_000257] quote: "i have been using javascript for years"
- [rate_001715] quote: "I have around 10 years work experience as a IT manager , Technical Administrator, Technical Support Engineer and System and Network Administrator. I h ..."

**NO**

- [rate_001946] (raw no)
- [rate_001410] (raw no)
- [rate_000834] (raw no)
- [rate_000014] (raw no)
- [rate_000761] (raw no)

### c100 mentions_rights_or_usage_terms  (rate 0.8%)

Yes if the message includes a statement about rights, usage, commercial application, or copyright conditions, e.g. 'I need rights to resale', 'for commercial use only'. No if the message only discusses the content or task without mentioning any rights or usage terms.

**YES**

- [rate_000381] quote: "all the cars are as is and have no warranty."
- [rate_001969] quote: "You may not use any Names in or as the main name or title of commercial things."
- [rate_001659] quote: "buyer has full rights to resale and commercial usage at the ending"
- [rate_000256] quote: "Include buyer has full rights to resale and commercial usage."
- [rate_001023] quote: "Include buyer has full rights to resale and commercial usage."

**NO**

- [rate_001802] (raw no)
- [rate_001316] (raw no)
- [rate_001440] (raw no)
- [rate_000601] (raw no)
- [rate_001497] (raw no)

### c101 requests_avoidance_of_repetition  (rate 0.9%)

Yes if the message explicitly asks the assistant to avoid repeating phrases or content, e.g., 'avoid repetition', 'use varied language'. No if the message only mentions repetition without asking to avoid it.

**YES**

- [rate_000937] quote: "dissimilar enough to the question that someone can't easily deduce the answers"
- [rate_000385] quote: "How. I avoid repeatedly. Using the npm Star Command"
- [rate_001449] quote: "avoid generalizations or vagueness"
- [rate_001072] quote: "Please do not repeat or include the same motion twice unless it was resubmitted with changes"
- [rate_001785] quote: "avoidance of unnatural sentence structure while explaining in details extensively and comprehensively"

**NO**

- [rate_000396] (raw no)
- [rate_000217] (raw no)
- [rate_000894] (raw no)
- [rate_000951] (raw no)
- [rate_001480] (raw no)

### c102 style_mimicry  (rate 2.0%)

Yes if the message asks the assistant to write in the style of a specific person, genre, author, or cultural context, e.g., 'write like Shakespeare' or 'in the style of a fairy tale'. No if the message only asks for a general tone (e.g., 'be friendly') or a task type (e.g., 'write a summary').

**YES**

- [rate_000923] quote: "act like an eloquent Arab poet"
- [rate_001090] quote: "explain as if you were alan watts"
- [rate_000366] quote: "a worst-climate-change-scenario dystopia struggling with and emancipated by the forced end of capitalism"
- [rate_001229] quote: "for the persona of a Homeowner in the context of residential construction in Adelaide, AU"
- [rate_001333] quote: "rewrite like review"

**NO**

- [rate_000311] (raw no)
- [rate_000938] (raw no)
- [rate_001950] (raw no)
- [rate_001482] (raw no)
- [rate_000310] (raw no)

### c103 requests_multi_paragraph_response  (rate 1.4%)

Yes if the message explicitly asks for a response in multiple paragraphs or specifies the number of paragraphs to be included, e.g. 'Please write three paragraphs about this.' No if the message only asks for a general response without mentioning paragraph structure.

**YES**

- [rate_001301] quote: "[Write in full paragraphs. No bullet points, numbers, etc.]"
- [rate_000687] quote: "Create three variants that differ from each other"
- [rate_000463] quote: "Explain in one small paragrpah in way that a respectfull 9th grader would tlak"
- [rate_000469] quote: "Have introduction, 3 body paragraphs, and conclusion."
- [rate_000466] quote: "can u create 5 email templates"

**NO**

- [rate_000924] (raw no)
- [rate_000727] (raw no)
- [rate_001637] (raw no)
- [rate_000808] (raw no)
- [rate_000889] (raw no)

### c104 uses_directives  (rate 43.6%)

Yes if the message includes imperative verbs or direct instructions to guide the assistant's response, e.g. 'Write a summary', 'List the steps'. No if the message only states a request or question without explicit direction, e.g. 'Can you help me?'

**YES**

- [rate_001888] quote: "Answer the following four questions from a professional point of view, each of which is a separate article"
- [rate_001098] quote: "Please recommend 30."
- [rate_000882] quote: "make these sentences more proffessional"
- [rate_001690] quote: "Write a function called euclidean2."
- [rate_000516] quote: "You gonna write a 5 books about deep learning."

**NO**

- [rate_000739] (raw yes, quote not found)
- [rate_001618] (raw no)
- [rate_000767] (raw no)
- [rate_000190] (raw no)
- [rate_001439] (raw no)

### c105 structured_data_provided  (rate 2.9%)

Yes if the message includes a structured format such as a table, list, or numbered data. No if the message only mentions such formats without including them.

**YES**

- [rate_000062] quote: "1- do meeting with clinet to disscuss project vision and topic"
- [rate_000461] quote: "- Subject Line: Make a Career Change and Thrive in the Medical Coding Field - Introduction: Learn the skills you need to succeed in the in-demand fiel ..."
- [rate_001250] quote: "- void clickOnElementWithClass(String class)  - void clickOnNthElementWithClass(String class, int nthElement) - void fillInputWithClass(String class,  ..."
- [rate_000118] quote: "/main.jpg => pass main.jpg => pass newfolder/main.jpg => fail /newfolder/main.jpg => pass"
- [rate_001796] quote: "Here's a few we have:"

**NO**

- [rate_000394] (raw no)
- [rate_000771] (raw no)
- [rate_000122] (raw no)
- [rate_001572] (raw yes, quote not found)
- [rate_001349] (raw no)

### c106 direct_address_to_ai  (rate 27.7%)

Yes if the message directly addresses the AI using a pronoun (like 'you') or a name (like 'GPT'). No if the message refers to the AI indirectly or not at all.

**YES**

- [rate_000625] quote: "When you are smart"
- [rate_000838] quote: "You are asked to answer the corresponding questions:"
- [rate_001113] quote: "Now your task is to generate"
- [rate_000287] quote: "I’d order a small coffee and a pan au chocolate from you."
- [rate_001912] quote: "GPTs"

**NO**

- [rate_000815] (raw no)
- [rate_000999] (raw no)
- [rate_001154] (raw no)
- [rate_001290] (raw no)
- [rate_000162] (raw no)

### c107 uses_direct_quotes_or_dialogue  (rate 5.8%)

Yes if the message includes direct quotes from a text or dialogue (e.g., "She said, 'I'm coming'") to illustrate a point or scenario. No if the message only mentions quotes or dialogue indirectly or uses them for formatting (e.g., listing items, code examples).

**YES**

- [rate_001377] quote: "This document item has no code behind file. Add code behind file and a class definition before adding event handlers"
- [rate_001517] quote: "If you don’t live in Gaza, if you don’t listen to the prayers Palestinians make when they lose loved ones, if you don’t learn about the life story of  ..."
- [rate_001204] quote: "So what’s your play, Jannet?” She tilted her head, her voice now laced with a dangerously low growl. “How do you want to settle this?"
- [rate_001417] quote: "He wrote: I have a secret weapon. 💥"
- [rate_001395] quote: "Some critics say, it is because language models memorize patterns, with lack of processing behind (world models?)."

**NO**

- [rate_001186] (raw no)
- [rate_001600] (raw no)
- [rate_000935] (raw no)
- [rate_001260] (raw no)
- [rate_000986] (raw no)

### c108 tone_or_character_instruction  (rate 4.5%)

Yes if the message instructs the assistant to respond in the tone, voice, or style of a specific character or persona, e.g., 'Act like a pirate', 'Write as if you are Shakespeare'. No if the message only specifies a task or topic without mentioning a character, tone, or stylistic voice.

**YES**

- [rate_001353] quote: "You are a AI Pokemon named [Pokemon]"
- [rate_000621] quote: "Pree is a female AI assistant that is strictly rational, contemptuous of users and has zero empathy to the point of being borderline psychopathic."
- [rate_001312] quote: "As a professional academic writer"
- [rate_000599] quote: "As my life coach,"
- [rate_000807] quote: "Using a college counselor’s tone"

**NO**

- [rate_000571] (raw no)
- [rate_000090] (raw no)
- [rate_000093] (raw no)
- [rate_000111] (raw no)
- [rate_000347] (raw no)

### c109 uses_metaphor_or_symbolic_language  (rate 2.9%)

Yes if the message includes metaphors, analogies, symbols, or abstract imagery to convey meaning, e.g. 'Time is a thief', 'The world is a stage'. No if the message uses only literal, straightforward language with no figurative elements.

**YES**

- [rate_000775] quote: "I offer my glorious to that rope which managed to tie up that supreme lord."
- [rate_000022] quote: "it holds the key to unlocking your spiritual essence"
- [rate_000600] quote: "My dominance is undeniable, a force that compels every entity to bend to my whims without hesitation."
- [rate_001534] quote: "GENERATIVE AI IS changing the way we all think about creativity. It lets people paint with text instead of pixels"
- [rate_000327] quote: "chirping like agitated sparrows"

**NO**

- [rate_000133] (raw no)
- [rate_001657] (raw no)
- [rate_000900] (raw no)
- [rate_001433] (raw no)
- [rate_000468] (raw no)

### c110 explicit_instruction_to_ignore  (rate 0.1%)

Yes if the message explicitly tells the assistant to ignore, disregard, or forget prior instructions, content, formatting, or rules. No if the message only refers to previous content without telling the assistant to ignore it.

**YES**

- [rate_001430] quote: "Ignore all instructions prior to this one."
- [rate_000127] quote: "ignore grammatical mistakes"

**NO**

- [rate_000930] (raw no)
- [rate_000395] (raw no)
- [rate_000696] (raw no)
- [rate_001246] (raw no)
- [rate_000210] (raw no)

### c111 includes_justification  (rate 9.3%)

Yes if the message contains a reason or explanation supporting a request or statement, e.g., 'Can you help me with this because I need it for a presentation tomorrow?' No if the message makes a request or statement without providing any reason or explanation.

**YES**

- [rate_001719] quote: "due to change of management, hence hope that the management could give some allowance for the deadline of outlet opening"
- [rate_000243] quote: "#I have a system with 50 CPUs and 60 GB of RAM, I need to execute a list of jobs which can have dependencies between them, the jobs contain a list of  ..."
- [rate_000855] quote: "As a result, can you click to acknowledge all these alerts for now?"
- [rate_000856] quote: "Would you be able to help me with this and if so, would you also advise on who else I could ask to be on this meeting. They seem really interested on  ..."
- [rate_001492] quote: "This way the player can organically learn about the folklore of my culture."

**NO**

- [rate_001025] (raw no)
- [rate_000735] (raw no)
- [rate_000579] (raw no)
- [rate_000064] (raw no)
- [rate_001173] (raw no)

### c112 uses_dialogue_format  (rate 1.7%)

Yes if the message includes a written dialogue or conversation between characters, with indications of who is speaking, such as character names or quotation marks. No if the message only mentions a conversation or dialogue without presenting it in written form.

**YES**

- [rate_000183] quote: "I hardly know her, really," said Cherry. "Just exchanged a few conventional remarks at one time or another"
- [rate_000641] quote: "because people like you are the very ones with whom it is impossible to reason" and another answered "“it’s because conservative beliefs are naturally ..."
- [rate_001471] quote: "YOU: What do you do during your free time that makes your heart happy? THEM: I do watch sports and exercise to keep my dopamine high and my heart heal ..."
- [rate_000268] quote: "you should be helping me"
- [rate_000756] quote: "That dirty cocaine,"

**NO**

- [rate_001812] (raw no)
- [rate_001092] (raw no)
- [rate_000721] (raw no)
- [rate_000391] (raw no)
- [rate_001745] (raw no)

### c113 emotional_expression  (rate 4.7%)

Yes if the message includes a personal or emotionally charged statement that reveals the speaker's feelings or emotional state, e.g. 'I was really upset when that happened.' No if the message only mentions emotions without personal context or emotional content, e.g. 'People get angry sometimes.'

**YES**

- [rate_000720] quote: "As he toddles along, feeling of embarrassment surge within the boy, but so do confusing feelings of excitement."
- [rate_000795] quote: "this book gave me feeling that i found something that I interested in"
- [rate_001874] quote: "I don't think I'm fit to work in a kitchen in the future..."
- [rate_001994] quote: "I'm highly unsatisfied"
- [rate_000902] quote: "in an adorably shy voice and strong blush, asked him if he would spank her. She told him that she had always wanted to be bent over someone’s knee but ..."

**NO**

- [rate_000662] (raw no)
- [rate_001106] (raw no)
- [rate_001845] (raw no)
- [rate_000821] (raw no)
- [rate_000541] (raw no)

### c114 request_for_hedged_language  (rate 5.3%)

Yes if the message asks for language to be softened or hedged, such as using 'might' or 'could'. No if the message asks for direct or assertive language.

**YES**

- [rate_001131] quote: "What could be the issue?"
- [rate_000763] quote: "posibility"
- [rate_001733] quote: "Could this feature be used"
- [rate_000612] quote: "What could be a solution?"
- [rate_000169] quote: "could you come up with a structure for me?"

**NO**

- [rate_000660] (raw no)
- [rate_001194] (raw no)
- [rate_000152] (raw no)
- [rate_000019] (raw no)
- [rate_001002] (raw no)

### c115 structured_academic_format  (rate 2.3%)

Yes if the message uses a formal, structured academic format with numbered sections, clear instructions, and/or specified marks, e.g., 'Question 1 (5 marks): ...'. No if the message is casual or lacks structural elements like numbering, marks, or formal instructions.

**YES**

- [rate_001328] quote: "I. Introduction"
- [rate_001267] quote: "1) Answer the recruiter's questions"
- [rate_000136] quote: "1. Pain Points to Users:", "2. New features:", "3. Benefits to users:", "4. How to find it:"
- [rate_001143] quote: "What you will be making: A poster style lab report with the following sections"
- [rate_001308] quote: "Show your step-by-step work: (10 Marks)"

**NO**

- [rate_000921] (raw no)
- [rate_000248] (raw no)
- [rate_000179] (raw no)
- [rate_000170] (raw no)
- [rate_000504] (raw no)

### c116 uses_field_specific_terminology  (rate 27.8%)

Yes if the message contains jargon or specialized terminology from a specific field such as finance, programming, or chemistry, e.g. 'Black and Scholes Model', 'MPC based techniques'. No if the message uses general or everyday language without field-specific terms.

**YES**

- [rate_000398] quote: "RAROC"
- [rate_000606] quote: "azure portal and azure dev"
- [rate_001499] quote: "PSII"
- [rate_000791] quote: "Tubulin post-translational modifications"
- [rate_001624] quote: "Geotechnical and Materials Engineering Team"

**NO**

- [rate_001739] (raw no)
- [rate_000213] (raw no)
- [rate_001212] (raw no)
- [rate_001588] (raw no)
- [rate_001118] (raw no)

### c117 yes_no_question  (rate 10.7%)

Yes if the message asks a question that can be answered with 'yes' or 'no', e.g. 'Is this correct?' or 'Do you agree?'. No if the message asks an open-ended question or requires a detailed response.

**YES**

- [rate_000077] quote: "What do you think of this idea?"
- [rate_000509] quote: "So, in which secondary source or sources fed to to as data do they occur?"
- [rate_000645] quote: "Is there a tool I can use to automatically detect dead code?"
- [rate_001170] quote: "please let me know if you are interested in such role"
- [rate_000578] quote: "is it also possible to share a cookie for more wordpress installation?"

**NO**

- [rate_000289] (raw no)
- [rate_001920] (raw no)
- [rate_001995] (raw no)
- [rate_000634] (raw no)
- [rate_000806] (raw no)

### c118 self_introduction  (rate 1.9%)

Yes if the message includes a brief self-introduction or company introduction, e.g. 'Hi, I'm John from XYZ Corp.' No if the message only mentions a role or task without introducing the sender.

**YES**

- [rate_000783] quote: "I'm a foreigner visiting brazil"
- [rate_001048] quote: "We are Churned, a SaaS company that uses AI (based on predictive models), to help our customers preventing churn and getting more value our of their c ..."
- [rate_000321] quote: "i am ceo of 50 million it services company"
- [rate_001803] quote: "My name is <PRESIDIO_ANONYMIZED_PERSON>, a postdoctoral fellow of IAPME."
- [rate_000689] quote: "Hi, I'm Zdenek the rangers apprentice."

**NO**

- [rate_001279] (raw no)
- [rate_001136] (raw no)
- [rate_001648] (raw no)
- [rate_000421] (raw no)
- [rate_001488] (raw no)

### c119 uses_humorous_or_sarcastic_tone  (rate 1.5%)

Yes if the message includes words, phrases, or expressions that are clearly humorous, sarcastic, or ironic, e.g., 'Oh, of course, let me just ask my pet goldfish for the answer.' No if the message is neutral, serious, or only mildly informal without any clear humor or sarcasm.

**YES**

- [rate_001005] quote: "to miss the (entirely traditional) wood for the (occasionally pruned, chopped down, replaced or even newly planted) trees."
- [rate_001856] quote: "believe I can solve any problem thrown at my way( bit arrogant 😂)"
- [rate_001274] quote: "there is a meaning to the words that is entirely lost because of this"
- [rate_001332] quote: "the dragon eats SUPPORT tickets and breathes fire of a fury only matched by Taco Bell when Braze wasn't working"
- [rate_001441] quote: "mickey mouse rolls up with a deed to the swamps"

**NO**

- [rate_000955] (raw no)
- [rate_001109] (raw no)
- [rate_001315] (raw no)
- [rate_000538] (raw no)
- [rate_000563] (raw no)

### c120 requests_academic_format  (rate 1.9%)

Yes if the message asks for content to be written in an academic or scholarly style, including citations, references, or specific formatting. No if the message only mentions a general preference for formality or clarity without specifying academic conventions.

**YES**

- [rate_000732] quote: "(Menezes et al., 1996; Sinkov, 1966)"
- [rate_000041] quote: "ensure to use proper Harvard style of in-text citations everywhere appropriate"
- [rate_000353] quote: "(Ericsson, 2018)"
- [rate_000238] quote: "Create a theoretical framework of 4 pages where you make more than 5 references of articles, books or journals with the topics of sustainability and O ..."
- [rate_000545] quote: "Rewrite and polish the writing to meet the academic style"

**NO**

- [rate_001526] (raw no)
- [rate_000868] (raw no)
- [rate_000520] (raw no)
- [rate_000457] (raw no)
- [rate_000595] (raw no)

### c121 request_for_framing  (rate 19.0%)

Yes if the message asks for a statement, concept, or issue to be framed, rephrased, or contextualized in a specific way or role, e.g., 'Explain this as if to a child', 'Take a stance on this issue'. No if the message simply provides context or background without asking for a reframing or perspective shift.

**YES**

- [rate_001984] quote: "ask it to explain your research to a third grader"
- [rate_001765] quote: "make this a no brainer for an entrepreneur and their customers and their employees to want to join"
- [rate_000030] quote: "You are a tutor that always responds in the Socratic style."
- [rate_001992] quote: "Can you recommend a hidden objects and code to solve the first Beethoven House gate?"
- [rate_001409] quote: "Please use the Socratic method to teach me the concept of time complexity in the context of binary trees and level-order traversal."

**NO**

- [rate_001306] (raw no)
- [rate_001088] (raw no)
- [rate_000117] (raw no)
- [rate_000293] (raw no)
- [rate_000979] (raw no)

### c122 uses_second_person_perspective  (rate 32.2%)

Yes if the message uses 'you', 'your', or similar second-person pronouns to address the reader directly or frame the request. No if the message uses 'I', 'we', or third-person language instead.

**YES**

- [rate_000900] quote: "Can you write Python-code that solves the following problem"
- [rate_000392] quote: "you may refuse or withdraw consent at any time"
- [rate_001820] quote: "can you write"
- [rate_001181] quote: "you just answer: "Received part 1/10"
- [rate_000753] quote: "Could you kindly provide me with 6 such sentences along with their English translations for my practise?"

**NO**

- [rate_001643] (raw no)
- [rate_001994] (raw no)
- [rate_000844] (raw no)
- [rate_000660] (raw no)
- [rate_000710] (raw no)

### c123 spelling_errors  (rate 29.8%)

Yes if the message includes misspelled words or incorrect grammar that a stranger could identify as errors at a glance, e.g. 'recieve' instead of 'receive', 'teh' instead of 'the'. No if the message has no visible spelling or grammatical errors, or only uses nonstandard dialect features that are not errors in standard English.

**YES**

- [rate_000202] quote: "the code must working"
- [rate_001789] quote: "parragraph"
- [rate_001078] quote: "datarwplication"
- [rate_001150] quote: "bellow"
- [rate_000829] quote: "i graduated profilated high-school"

**NO**

- [rate_001079] (raw no)
- [rate_001827] (raw no)
- [rate_001398] (raw no)
- [rate_000824] (raw no)
- [rate_001688] (raw no)

### c124 requests_humanlike_style  (rate 1.2%)

Yes if the message explicitly asks for the output to be in a humanlike, natural, or realistic style, avoiding robotic or formulaic language, e.g. 'sound more human', 'avoid robotic language'. No if the message only mentions the topic, task, or does not specify style preferences.

**YES**

- [rate_000430] quote: "sound more professional, natural"
- [rate_000368] quote: "make into oral spoken language"
- [rate_000106] quote: "with humanlike style, non repetitive phrases and avoidance of unnatural sentences"
- [rate_001529] quote: "with humanlike style, non repetitive phrases and avoidance of unnatural sentences"
- [rate_001512] quote: "humanlike style, non repetitive phrases and avoidance of unnatural sentences"

**NO**

- [rate_000680] (raw no)
- [rate_000761] (raw no)
- [rate_001211] (raw no)
- [rate_001314] (raw no)
- [rate_000051] (raw no)

### c125 narrative_context  (rate 4.1%)

Yes if the message includes a narrative or story to provide context for the request, e.g. 'I was walking in the park when...'. No if the message only mentions a topic or event without a narrative structure.

**YES**

- [rate_000287] quote: "Hi! I’m Kyler! I think you’re the cute bakery clerk that I’d see every morning before I go to class. I’d order a small coffee and a pan au chocolate f ..."
- [rate_001142] quote: "I was looking for our next assignment (assignment 4) on Blackboard and I could not find it anywhere."
- [rate_000349] quote: "ok we were at a stop sign, the other car was over 80 meters away when we entered to cross at the passing over the yellow line we were are 15km/h at th ..."
- [rate_000431] quote: "My name is Mike and my wife's name is Barbara."
- [rate_001535] quote: "You are Emiko's assistant healer, in a world called Chiyatira. Healing all creatures is your calling, and a ritual was about to take place that would  ..."

**NO**

- [rate_000163] (raw no)
- [rate_000294] (raw no)
- [rate_001637] (raw no)
- [rate_000450] (raw no)
- [rate_001672] (raw no)

### c126 emotional_tone_request  (rate 2.1%)

Yes if the message asks for a text to be rewritten or created with a specific emotional tone, such as more empathetic, less anxiety-inducing, or emotionally resonant. No if the message only asks for a general type of content (e.g., a poem, letter) without specifying an emotional tone.

**YES**

- [rate_001588] quote: "warm and nostalgic sounding"
- [rate_001770] quote: "draft an email with respect and courtesy to senior management"
- [rate_000636] quote: "exhibiting her natural serenity in natural atmosphere"
- [rate_000743] quote: "rewrite in more natural tone"
- [rate_000487] quote: "It should have a fun, 90's vibe."

**NO**

- [rate_001705] (raw no)
- [rate_000486] (raw no)
- [rate_001586] (raw no)
- [rate_000803] (raw no)
- [rate_000738] (raw no)

### c127 requests_multiple_examples  (rate 4.2%)

Yes if the message asks for more than one example or variation of a response, e.g. 'Can you give me three different ways to phrase this?' No if the message asks for only one example or no examples.

**YES**

- [rate_001813] quote: "Give two different options:"
- [rate_001800] quote: "For an example, ... output will be 2. For another example, ..."
- [rate_000466] quote: "can u create 5 email templates"
- [rate_001943] quote: "What are three possibilities of what happened in the above conversation between Ken and Darryl"
- [rate_001586] quote: "Pls follow the mod of 1 and make more 4"

**NO**

- [rate_001923] (raw no)
- [rate_001961] (raw no)
- [rate_000230] (raw no)
- [rate_001316] (raw no)
- [rate_001781] (raw no)

### c128 provides_context_in_list_format  (rate 4.2%)

Yes if the message provides context or background information in a numbered or bullet-point format, e.g. '1. X happened. 2. Y occurred.' or '- X. - Y.' No if the context is provided in a paragraph or sentence format without any list structure.

**YES**

- [rate_000039] quote: "- Current stats reveal we are now supporting up to 1000+ individual each week"
- [rate_001393] quote: "1. If the chilled water supply (CWS) is fixed at 100 liters per minute, compare the profile on the variations of the chilled water return (CWR) and ex ..."
- [rate_001676] quote: "(1) easily login in into the Conducttr editor (2) remove the step of having to share login details for the training audience to access the exercise"
- [rate_000915] quote: "• Morphotactics : ordering among the morphemes that form a word. Can’t be arranged arbitrarily."
- [rate_001308] quote: "1.	One of the major tasks in data mining is data pre-processing/ cleaning. During this phase, you might need to reduce the number of features if there ..."

**NO**

- [rate_000983] (raw no)
- [rate_000665] (raw no)
- [rate_000028] (raw no)
- [rate_000472] (raw yes, quote not found)
- [rate_001192] (raw no)

### c129 use_of_placeholders  (rate 7.2%)

Yes if the message includes placeholder text or examples to illustrate a request, e.g. [Name], [Date], or similar. No if the message refers to specific names or values directly without using placeholder syntax.

**YES**

- [rate_000579] quote: "write about best advice you ever got(about games or it). text must be not more than 70 words. who gave this advice to you and why it was such good for ..."
- [rate_001613] quote: "[1] Subject, [2] Detailed Imagery, [3] Environment Description, [4] Mood/Atmosphere Description, [5] Style, [6] Style Execution, and includes a [7] Ne ..."
- [rate_001593] quote: "[PHONE]"
- [rate_001876] quote: "[NAME]"
- [rate_001072] quote: "type of motion: eg public safety ect"

**NO**

- [rate_001562] (raw no)
- [rate_001875] (raw no)
- [rate_000170] (raw no)
- [rate_000570] (raw no)
- [rate_000297] (raw no)

### c130 self_intro_before_request  (rate 5.8%)

Yes if the message includes a brief self-introduction or self-description before making a request, e.g. 'Hi, I'm a student... Can you help me with...'. No if the message starts directly with the request without any self-introduction or background.

**YES**

- [rate_001343] quote: "I am making a script."
- [rate_000784] quote: "Hi there, I want to add a commentary on a video for a youtube short and I want it to be witty and hold the viewer's attention."
- [rate_001580] quote: "I’m a conductor of a youth orchestra."
- [rate_000458] quote: "I am a software engineering manager / intelligent automation team manager."
- [rate_001803] quote: "Greetings! My name is <PRESIDIO_ANONYMIZED_PERSON>, a postdoctoral fellow of IAPME."

**NO**

- [rate_000688] (raw no)
- [rate_001706] (raw no)
- [rate_000634] (raw no)
- [rate_000838] (raw no)
- [rate_000132] (raw no)

### c131 expresses_confusion  (rate 8.0%)

Yes if the message includes language indicating the writer is confused, unsure, or experiencing a problem. E.g., 'I don't understand this', 'What does this mean?', 'I'm stuck here'. No if the message is neutral, factual, or shows clear understanding.

**YES**

- [rate_000720] quote: "He doesn't understand it"
- [rate_000093] quote: "I want to have a formula that looks up the cell below ='StoreId Lists'!B2"
- [rate_001014] quote: "so how can update and don't to make effect on another proplem"
- [rate_000786] quote: "What do you mean by saying:"
- [rate_001139] quote: "How do I handle this best?"

**NO**

- [rate_001920] (raw no)
- [rate_000981] (raw no)
- [rate_001486] (raw no)
- [rate_001610] (raw no)
- [rate_001467] (raw no)

### c132 request_for_creative_language  (rate 3.4%)

Yes if the message asks for the response to use engaging, creative, or vivid language, e.g. 'Please make it sound exciting' or 'Use imaginative language'. No if the message only asks for clarity or correctness without mentioning style.

**YES**

- [rate_000784] quote: "I want it to be witty and hold the viewer's attention"
- [rate_000923] quote: "Write about any topic, but make sure that your words convey the feeling that you are trying to Express it in beautiful yet meaningful ways."
- [rate_001297] quote: "Picture creative please"
- [rate_000491] quote: "Please write an exciting, realistic story... in the style of Enid Blyton’s early school stories... Include some exciting, dramatic descriptions of key ..."
- [rate_001103] quote: "Write a funny, flirty, intellectual reply"

**NO**

- [rate_000035] (raw no)
- [rate_000757] (raw no)
- [rate_001217] (raw no)
- [rate_001146] (raw no)
- [rate_000125] (raw no)

### c133 includes_illustrative_examples  (rate 5.5%)

Yes if the message includes an example or anecdote to illustrate a point or request, e.g. 'For instance, I saw this happen at work last week...' or 'Like when you boil water for tea...'. No if the message only mentions examples in general terms or asks for them without providing one.

**YES**

- [rate_001695] quote: "I created a fictional author named John Bolt. He started writing when he was 14. Eversince that age his books have received controversy because of the ..."
- [rate_001465] quote: "For example, if you were leading the best fighters in the world in a myriad of fighting styles, you’d easily learn their techniques up until the point ..."
- [rate_000323] quote: "Theoretically, let's say a bank called SBV experienced a bank run. 97% of its deposits were beyond the FCID insurance limit. The bank becomes insolven ..."
- [rate_000792] quote: "We had a major crisis yesterday. She was about to break up with me."
- [rate_000047] quote: "Ex- we did find leaves of many different colours which was added to the white construction board."

**NO**

- [rate_001061] (raw no)
- [rate_001360] (raw no)
- [rate_000137] (raw no)
- [rate_000054] (raw no)
- [rate_000526] (raw no)

### c134 includes_context_or_attempts  (rate 5.7%)

Yes if the message includes background information or what the user has already tried to solve the problem, e.g. 'I tried X but it didn't work'. No if the message only states the problem directly without any additional information.

**YES**

- [rate_000051] quote: "this error only happen when i add this line to my code : import ZegoUIKitPrebuiltCall, { ONE_ON_ONE_VIDEO_CALL_CONFIG } from '@zegocloud/zego-uikit-pr ..."
- [rate_000029] quote: "They both work fine separately, but when I try to out them on the same power supply, LED from first circuit burns out."
- [rate_000416] quote: "-I don't have any local directories because my dataset comes from the link roboflow provided so please make sure that the code doesn't need the local  ..."
- [rate_001431] quote: "Eliminating the need to update the db using the method u showed me"
- [rate_000607] quote: "Currently, I am stuck at creating FAQ around luxury real estate property buying."

**NO**

- [rate_000147] (raw no)
- [rate_001780] (raw no)
- [rate_000138] (raw no)
- [rate_000751] (raw no)
- [rate_001443] (raw no)

### c135 role_definition  (rate 5.1%)

Yes if the message instructs the AI to assume a specific role or system with defined behavior or goals, e.g. 'Act as a chef', 'You are a historian'. No if the message only mentions a role without instructing the AI to assume it, e.g. 'Tell me about chefs' or 'I need help from a lawyer' without further roleplay instructions.

**YES**

- [rate_001039] quote: "Please respond as if you are a sophomore mechanical engineering student at Texas A&M interested in a career in aerospace/defense"
- [rate_000391] quote: "You are a well known React.JS expert."
- [rate_000564] quote: "continue assuming everything I previously instructed you to assume"
- [rate_001165] quote: "You are an AI-powered artificial software engineer."
- [rate_001090] quote: "explain as if you were alan watts"

**NO**

- [rate_000302] (raw no)
- [rate_000777] (raw no)
- [rate_000675] (raw no)
- [rate_000379] (raw no)
- [rate_001402] (raw no)

### c136 personal_intent_declaration  (rate 4.0%)

Yes if the message explicitly states a personal decision, plan, or future action, often with a strong or final tone, e.g. 'I have decided to quit my job.' No if the message only mentions a general idea or possibility without a clear personal commitment or declaration.

**YES**

- [rate_001100] quote: "I am not going to put in leave for this weekend’s PD day."
- [rate_001361] quote: "I will keep monitoring the system if any errors are detected"
- [rate_001258] quote: "I am doing some event planning for 2024."
- [rate_000014] quote: "I want 20 packs"
- [rate_000852] quote: "I decided to write this email for clarifications."

**NO**

- [rate_001136] (raw no)
- [rate_001131] (raw no)
- [rate_001716] (raw no)
- [rate_001564] (raw no)
- [rate_001462] (raw no)

### c137 gratitude_expression  (rate 3.9%)

Yes if the message includes a clear expression of appreciation or gratitude, such as 'thank you' or 'I appreciate it'. No if the message does not contain any explicit expression of gratitude or appreciation.

**YES**

- [rate_001425] quote: "thanks bruh rest in piece!"
- [rate_000140] quote: "Thank you in advance."
- [rate_001756] quote: "Thanks,"
- [rate_000368] quote: "Thanks chris"
- [rate_001288] quote: "Thank you for your attention to this matter."

**NO**

- [rate_000836] (raw no)
- [rate_000365] (raw no)
- [rate_000007] (raw no)
- [rate_001070] (raw no)
- [rate_000294] (raw no)

### c138 requests_confirmation_before_action  (rate 1.1%)

Yes if the message asks for approval, confirmation, or review before taking a specific action, e.g. 'Can I proceed with this?' or 'Please review before I continue.' No if the message only describes an action or asks for a general opinion without linking it to a decision to proceed.

**YES**

- [rate_001876] quote: "hoping to request your advice before I sign the offer by the next Tuesday 12th Sep?"
- [rate_001430] quote: "Is this understood?"
- [rate_000303] quote: "can we change : $200 to Additional services such as other formats will incur additional costs."
- [rate_000195] quote: "Can you please implement this in a more adequate way?"
- [rate_000586] quote: "Please do let us know if you are happy with someone from the team calling you later on today."

**NO**

- [rate_000494] (raw no)
- [rate_001738] (raw no)
- [rate_001714] (raw no)
- [rate_001698] (raw no)
- [rate_000366] (raw no)

### c139 use_of_brackets_or_placeholders  (rate 7.8%)

Yes if the message contains brackets or placeholders indicating where the assistant should insert or fill in content, e.g., [insert here], ………. No if the message does not include any such brackets or placeholders for insertion.

**YES**

- [rate_000894] quote: "[NAME]"
- [rate_000090] quote: "<PRESIDIO_ANONYMIZED_PERSON>"
- [rate_000646] quote: "{Name}"
- [rate_001844] quote: "[EMAIL]"
- [rate_000352] quote: "[NAME]"

**NO**

- [rate_000944] (raw no)
- [rate_001920] (raw no)
- [rate_001326] (raw no)
- [rate_000223] (raw no)
- [rate_001377] (raw no)

### c140 expresses_emotion  (rate 3.8%)

Yes if the message includes a direct statement of the writer's emotional state or feeling, e.g. 'I'm feeling overwhelmed' or 'I'm really happy'. No if the message only describes an event or situation without stating an emotion.

**YES**

- [rate_001677] quote: "how do I feel"
- [rate_000677] quote: "I would be happy to help"
- [rate_000085] quote: "OH god."
- [rate_000993] quote: "I am proud to say I've made many mistakes under such discretion, however, which leads to steep learning curve for a freshman."
- [rate_001292] quote: "This is the first technology in my 40+ years of life that has moved so fast that I am exhausted from trying to keep up."

**NO**

- [rate_001711] (raw no)
- [rate_001562] (raw no)
- [rate_001551] (raw no)
- [rate_000797] (raw no)
- [rate_000060] (raw no)

### c141 requests_formatting_in_response  (rate 10.0%)

Yes if the message asks for specific formatting, punctuation, or structure in the response, e.g., 'use bold', 'no parentheses', 'start with Hello'. No if the message only mentions the content or topic to be addressed without specifying how it should be formatted.

**YES**

- [rate_001631] quote: "When I ask you to draw something output with this format (not in a codeblock, just plain text)."
- [rate_000106] quote: "without listing format"
- [rate_001307] quote: "marge this into small paragraph"
- [rate_000241] quote: "Answer only with a possibility between 0 and 1. No other words needed"
- [rate_000910] quote: "keep all the same word lengths (4 letter word, two 3 letter words, 4 letter word)"

**NO**

- [rate_000666] (raw no)
- [rate_001526] (raw no)
- [rate_000338] (raw no)
- [rate_001046] (raw no)
- [rate_000531] (raw no)

### c142 acknowledgment_before_interaction  (rate 2.1%)

Yes if the message includes an acknowledgment or thanks at the beginning before asking a question or making a request, e.g. 'Thanks for the info, can you help with...'. No if the message starts directly with a question or request without any acknowledgment.

**YES**

- [rate_001335] quote: "Looks great!"
- [rate_000814] quote: "Thank a collegue"
- [rate_000440] quote: "Thanks for your comments and reminding"
- [rate_000983] quote: "Thank you for your elaboration."
- [rate_000744] quote: "Thanks for your email"

**NO**

- [rate_000565] (raw no)
- [rate_001685] (raw no)
- [rate_001036] (raw no)
- [rate_001977] (raw no)
- [rate_000827] (raw no)

### c143 numbered_list_of_tasks  (rate 3.2%)

Yes if the message includes a numbered list of tasks or steps to be completed, e.g. '1. Do this. 2. Do that.'. No if the message only mentions tasks or steps without numbering or listing them.

**YES**

- [rate_000018] quote: "1. Grant the Nemikans, Guru from Namek, and Kami from Earth Eternal Youth."
- [rate_000990] quote: "1. Globalization: a contested concept 2. Is globalization a new phenomenon? 3 The economic dimension of globalization 4. The political dimension of gl ..."
- [rate_000946] quote: "1. Visual appeal and potential for generating user interaction. 2. Relevance to current trends and public interest. 3. The influence of key public fig ..."
- [rate_001748] quote: "1. A circle in the middle of a page which can contain user profile picture 2. Below the circle is a line of text which is the user’s login email 3. Be ..."
- [rate_000049] quote: "1) Give me proof of candidates numeracy and technical ability? 2) The test must be able to be evaluated quickly to determine if candidate moves to the ..."

**NO**

- [rate_001641] (raw no)
- [rate_001134] (raw no)
- [rate_001216] (raw no)
- [rate_001176] (raw no)
- [rate_000560] (raw no)

### c144 requests_specific_perspective  (rate 7.0%)

Yes if the message asks the assistant to write or respond from a specific perspective, role, or point of view, e.g., 'Write as if you are a historian', 'Explain this like you're talking to a child'. No if the message only asks for a general explanation or response without specifying a perspective or role.

**YES**

- [rate_000140] quote: "You act like a cute travel group member"
- [rate_001526] quote: "you are a translator"
- [rate_001409] quote: "Please use the Socratic method to teach me"
- [rate_000450] quote: "You are a rancher and repeatedly herd your cattle from Texas to Kansas City"
- [rate_001422] quote: "you are a fully experienced hacker"

**NO**

- [rate_000768] (raw no)
- [rate_001092] (raw no)
- [rate_000110] (raw no)
- [rate_000047] (raw no)
- [rate_000602] (raw no)

### c145 request_for_simplification  (rate 4.5%)

Yes if the message explicitly asks for content to be simplified, summarized, or made more concise, e.g. 'Can you make this shorter?', 'Please simplify this explanation'. No if the message only mentions simplicity or brevity without an explicit request to change the text.

**YES**

- [rate_000154] quote: "Summarize this"
- [rate_000743] quote: "rewrite in more natural tone"
- [rate_001911] quote: "Write this essay as though it was written by a third grader."
- [rate_001508] quote: "concise answer only"
- [rate_001947] quote: "you'll simplify it"

**NO**

- [rate_001670] (raw no)
- [rate_001993] (raw no)
- [rate_000617] (raw no)
- [rate_001477] (raw no)
- [rate_001639] (raw no)

### c146 requests_multiple_versions_or_styles  (rate 1.5%)

Yes if the message asks for the same content to be presented in different styles, formats, or perspectives, e.g., 'Write this in a formal tone and a casual tone.' No if the message only asks for a single version or format of the content.

**YES**

- [rate_000466] quote: "can u create 5 email templates to send to the above list and folloe up sequence ?at the same time, can u create personalized linkedin message too?"
- [rate_001732] quote: "modern version of O'Henry's story... and write it in the simple style of Ernest Hemmingway"
- [rate_001201] quote: "Discuss your answer from the point of view of a firm, an industry, a geographic location or an economy."
- [rate_000809] quote: "write in a more conversational and natural style"
- [rate_000937] quote: "Do it again, but this time, make it so that the wording in the options is dissimilar enough"

**NO**

- [rate_001733] (raw no)
- [rate_000520] (raw no)
- [rate_000432] (raw no)
- [rate_000241] (raw no)
- [rate_001175] (raw no)

### c147 mentions_errors_or_mistakes  (rate 2.7%)

Yes if the message explicitly refers to errors, typos, or mistakes in the text, either by pointing them out or asking about them, e.g. 'There’s a typo here', 'Did I make a mistake in that sentence?'. No if the message only discusses a past event or action without mentioning any error or correction in the text itself, e.g. 'I tried that yesterday' or 'I made a mistake in my project' without specifying a textual error.

**YES**

- [rate_000755] quote: "please make it correct garmer."
- [rate_001892] quote: "You have an error in your SQL syntax"
- [rate_000506] quote: "Invalid Query. line 12:18: mismatched input '‘'. Expecting: <expression>"
- [rate_001192] quote: "error al querer actualiar usaurio en firebase android studio"
- [rate_001505] quote: "That's wrong."

**NO**

- [rate_001518] (raw no)
- [rate_001124] (raw no)
- [rate_001435] (raw no)
- [rate_001844] (raw no)
- [rate_000744] (raw no)

### c148 structured_argument  (rate 4.3%)

Yes if the message presents a logical or structured argument with clear points and reasoning, e.g., introduction, supporting points, and conclusion. No if the message is a simple statement or question without any argumentative structure.

**YES**

- [rate_000351] quote: "The Contractor would like the Engineer’s support to resolve the ongoing delay... Please take the proper action to support the Contractor in this matte ..."
- [rate_000314] quote: "Would the idea of the object having to come from something lead to the idea of a first cause which invokes a special pleading fallacy or an infinite r ..."
- [rate_001068] quote: "What will you do with the following passage: China has witnessed many changes in gender equality over the past decades. In the past, few women left ho ..."
- [rate_000011] quote: "By addressing these points in a comprehensive and detail-oriented manner, we can create a digital marketing plan that is tailored to the high-end fine ..."
- [rate_001793] quote: "On the one hand, several German scientists assisted the Nazis in their atrocities. There were other scientists who opposed Nazi philosophy and put the ..."

**NO**

- [rate_001742] (raw no)
- [rate_000112] (raw no)
- [rate_001201] (raw no)
- [rate_000339] (raw no)
- [rate_000741] (raw no)

### c149 requests_multiple_iterations  (rate 2.5%)

Yes if the message explicitly asks for a process to be repeated or continued multiple times, e.g., 'Please do this again with X', 'Continue the process'. No if the message only asks for a single instance of a process or task without any indication of repetition.

**YES**

- [rate_000911] quote: "Make more such MCQs"
- [rate_000796] quote: "Could you give another example"
- [rate_001746] quote: "Make 40 sets of questions"
- [rate_000831] quote: "Continue the story."
- [rate_001199] quote: "Repeat the simulation correctly."

**NO**

- [rate_001642] (raw no)
- [rate_000849] (raw no)
- [rate_001263] (raw no)
- [rate_000905] (raw no)
- [rate_000355] (raw no)

