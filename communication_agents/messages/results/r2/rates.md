# r2: natural rates of the tightened r1 candidates and the round-2 common-semantics candidates

Rate split r2: 3000 messages (sharegpt: 1000, wildchat: 1000, lmsys: 1000). Labeller Qwen3-32B on every pair, one yes/no question per candidate x message, TIGHT definition; a yes whose quote is not in the message counts as no (r2 quote check treats all quote marks as one). Gemma-4-31B-it (hf backend) on a deterministic ~20%. 95% Wilson intervals; kappa intervals by bootstrap. kappa LMSYS = agreement on LMSYS messages only, which the tightening step never saw.

Counts (descriptive): candidates with rate in band in EVERY source and kappa >= threshold

| band | kappa >= 0.3 | >= 0.5 | >= 0.6 |
|---|---|---|---|
| 4-30% | 50 | 32 | 16 |
| 10-30% | 14 | 8 | 2 |
| 15-30% | 5 | 5 | 1 |
| 15-35% | 7 | 7 | 2 |

| cid | name | origin | sharegpt [95% CI] | wildchat [95% CI] | lmsys [95% CI] | pooled | raw yes | quote fail | Gemma rate | kappa [95% CI] (n) | kappa LMSYS (n) | r1 rate / kappa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c069t | direct_request | r1 | 45.1% [42.0, 48.2] | 46.0% [42.9, 49.1] | 49.0% [45.9, 52.1] | 46.7% | 48.7% | 4% | 60.1% | 0.47 [0.39, 0.53] (611) | 0.39 (201) | 33.1% / 0.17 |
| c054t | call_to_action_in_message | r1 | 40.7% [37.7, 43.8] | 37.9% [34.9, 40.9] | 36.2% [33.3, 39.2] | 38.3% | 41.7% | 8% | 30.7% | 0.38 [0.30, 0.45] (632) | 0.40 (208) | 18.2% / 0.19 |
| c025t | uses_direct_imperative | r1 | 29.8% [27.1, 32.7] | 36.2% [33.3, 39.2] | 31.0% [28.2, 33.9] | 32.3% | 33.0% | 2% | 52.1% | 0.53 [0.46, 0.59] (574) | 0.45 (194) | 25.2% / 0.39 |
| n004 | uses_direct_imperative_2 | new | 29.5% [26.8, 32.4] | 33.4% [30.6, 36.4] | 31.5% [28.7, 34.4] | 31.5% | 32.2% | 2% | 45.6% | 0.60 [0.54, 0.67] (598) | 0.50 (195) | - |
| c002t | uses_technical_language | r1 | 29.7% [27.0, 32.6] | 23.6% [21.1, 26.3] | 27.6% [24.9, 30.4] | 27.0% | 28.9% | 7% | 48.4% | 0.53 [0.46, 0.60] (579) | 0.52 (204) | 22.1% / 0.24 |
| c123t | spelling_errors | r1 | 24.5% [21.9, 27.3] | 32.0% [29.2, 35.0] | 23.7% [21.2, 26.4] | 26.7% | 27.3% | 2% | 44.8% | 0.52 [0.46, 0.59] (592) | 0.58 (177) | 29.8% / 0.52 |
| n014 | includes_illustrative_examples_2 | new | 26.2% [23.6, 29.0] | 24.0% [21.5, 26.7] | 25.8% [23.2, 28.6] | 25.3% | 27.6% | 8% | 63.0% | 0.21 [0.15, 0.26] (617) | 0.23 (209) | - |
| c122t | uses_second_person_perspective | r1 | 27.8% [25.1, 30.7] | 20.5% [18.1, 23.1] | 25.9% [23.3, 28.7] | 24.7% | 27.7% | 11% | 29.5% | 0.59 [0.52, 0.67] (634) | 0.50 (212) | 32.2% / 0.74 |
| c045t | follow_up_request | r1 | 28.3% [25.6, 31.2] | 20.8% [18.4, 23.4] | 21.8% [19.4, 24.5] | 23.6% | 27.8% | 15% | 73.9% | 0.18 [0.15, 0.23] (614) | 0.15 (200) | 13.4% / 0.18 |
| c037t | direct_question_formulation | r1 | 18.6% [16.3, 21.1] | 19.6% [17.3, 22.2] | 21.0% [18.6, 23.6] | 19.7% | 20.2% | 2% | 25.6% | 0.67 [0.60, 0.73] (598) | 0.64 (184) | 23.5% / 0.53 |
| c073t | includes_numerical_data | r1 | 19.4% [17.1, 22.0] | 22.5% [20.0, 25.2] | 16.6% [14.4, 19.0] | 19.5% | 20.6% | 5% | 41.1% | 0.50 [0.43, 0.56] (589) | 0.48 (195) | 26.0% / 0.46 |
| c021t | includes_constraints | r1 | 16.7% [14.5, 19.1] | 15.9% [13.8, 18.3] | 17.7% [15.5, 20.2] | 16.8% | 18.1% | 7% | 18.9% | 0.51 [0.41, 0.58] (623) | 0.48 (201) | 25.1% / 0.47 |
| c106t | direct_address_to_ai | r1 | 20.8% [18.4, 23.4] | 11.4% [9.6, 13.5] | 17.4% [15.2, 19.9] | 16.5% | 20.3% | 18% | 11.3% | 0.31 [0.19, 0.42] (585) | 0.37 (189) | 27.7% / 0.73 |
| n020 | uses_directives_with_conditions | new | 15.8% [13.7, 18.2] | 13.7% [11.7, 16.0] | 14.6% [12.6, 16.9] | 14.7% | 15.8% | 7% | 24.8% | 0.45 [0.35, 0.53] (601) | 0.40 (205) | - |
| c087t | structured_response_format | r1 | 15.5% [13.4, 17.9] | 12.6% [10.7, 14.8] | 15.5% [13.4, 17.9] | 14.5% | 15.9% | 9% | 21.5% | 0.51 [0.42, 0.59] (613) | 0.57 (208) | 12.3% / 0.48 |
| n002 | includes_constraints_2 | new | 10.7% [8.9, 12.8] | 12.3% [10.4, 14.5] | 15.8% [13.7, 18.2] | 12.9% | 13.4% | 3% | 33.0% | 0.46 [0.38, 0.53] (624) | 0.47 (224) | - |
| c074t | uses_educational_language | r1 | 12.5% [10.6, 14.7] | 15.3% [13.2, 17.7] | 10.5% [8.8, 12.6] | 12.8% | 13.4% | 4% | 18.3% | 0.54 [0.46, 0.62] (633) | 0.44 (222) | 24.6% / 0.48 |
| c133t | includes_illustrative_examples | r1 | 12.9% [11.0, 15.1] | 13.0% [11.1, 15.2] | 12.2% [10.3, 14.4] | 12.7% | 13.5% | 6% | 15.6% | 0.49 [0.38, 0.59] (597) | 0.63 (201) | 5.5% / 0.33 |
| c116t | uses_field_specific_terminology | r1 | 12.3% [10.4, 14.5] | 12.3% [10.4, 14.5] | 12.1% [10.2, 14.3] | 12.2% | 12.8% | 5% | 37.6% | 0.36 [0.29, 0.41] (622) | 0.31 (228) | 27.8% / 0.35 |
| c051t | requests_custom_format_or_template | r1 | 12.2% [10.3, 14.4] | 8.0% [6.5, 9.8] | 15.6% [13.5, 18.0] | 11.9% | 12.4% | 4% | 31.4% | 0.40 [0.33, 0.48] (599) | 0.38 (210) | 18.3% / 0.41 |
| c036t | conditional_request | r1 | 12.1% [10.2, 14.3] | 10.9% [9.1, 13.0] | 12.3% [10.4, 14.5] | 11.8% | 12.9% | 9% | 23.6% | 0.43 [0.34, 0.52] (588) | 0.43 (180) | 9.1% / 0.24 |
| n016 | includes_quoted_text_for_reference | new | 7.3% [5.9, 9.1] | 11.3% [9.5, 13.4] | 14.6% [12.6, 16.9] | 11.1% | 16.3% | 32% | 28.7% | 0.19 [0.10, 0.28] (530) | 0.18 (183) | - |
| n010 | requests_creative_or_humanlike_writing | new | 10.2% [8.5, 12.2] | 14.0% [12.0, 16.3] | 8.6% [7.0, 10.5] | 10.9% | 11.5% | 5% | 16.1% | 0.66 [0.57, 0.75] (598) | 0.59 (204) | - |
| c000t | uses_hedging_language | r1 | 10.6% [8.8, 12.7] | 10.9% [9.1, 13.0] | 10.3% [8.6, 12.3] | 10.6% | 11.0% | 4% | 16.1% | 0.61 [0.52, 0.70] (616) | 0.61 (212) | 7.1% / 0.46 |
| n023 | requests_customization_or_personalization | new | 12.7% [10.8, 14.9] | 11.1% [9.3, 13.2] | 6.8% [5.4, 8.5] | 10.2% | 11.2% | 9% | 29.0% | 0.35 [0.27, 0.43] (599) | 0.33 (212) | - |
| c062t | includes_explicit_instructions | r1 | 9.9% [8.2, 11.9] | 8.4% [6.8, 10.3] | 11.6% [9.8, 13.7] | 10.0% | 11.4% | 13% | 31.8% | 0.43 [0.35, 0.50] (572) | 0.42 (186) | 31.6% / 0.51 |
| c094t | structured_writing_instruction | r1 | 9.9% [8.2, 11.9] | 9.6% [7.9, 11.6] | 10.1% [8.4, 12.1] | 9.9% | 10.8% | 8% | 8.5% | 0.57 [0.44, 0.68] (612) | 0.47 (220) | 10.4% / 0.45 |
| c035t | uses_direct_quotes_or_excerpts | r1 | 8.0% [6.5, 9.8] | 10.0% [8.3, 12.0] | 10.9% [9.1, 13.0] | 9.6% | 10.2% | 5% | 27.9% | 0.38 [0.30, 0.47] (569) | 0.47 (205) | 7.8% / 0.28 |
| c044t | request_for_language_or_style | r1 | 7.4% [5.9, 9.2] | 13.2% [11.2, 15.4] | 8.1% [6.6, 10.0] | 9.6% | 9.7% | 1% | 14.4% | 0.71 [0.61, 0.79] (616) | 0.64 (188) | 10.7% / 0.42 |
| c065t | conditional_instruction | r1 | 9.5% [7.8, 11.5] | 9.1% [7.5, 11.0] | 10.1% [8.4, 12.1] | 9.6% | 10.3% | 7% | 12.5% | 0.53 [0.43, 0.62] (609) | 0.55 (213) | 10.2% / 0.62 |
| c055t | uses_hypothetical_or_conditional_language | r1 | 9.7% [8.0, 11.7] | 9.1% [7.5, 11.0] | 8.9% [7.3, 10.8] | 9.2% | 11.0% | 16% | 21.5% | 0.57 [0.49, 0.65] (605) | 0.57 (192) | 20.2% / 0.56 |
| c057t | specifies_target_audience | r1 | 11.4% [9.6, 13.5] | 10.7% [8.9, 12.8] | 5.3% [4.1, 6.9] | 9.1% | 9.4% | 2% | 12.2% | 0.59 [0.48, 0.68] (574) | 0.26 (183) | 6.5% / 0.43 |
| c056t | structured_response_request | r1 | 9.1% [7.5, 11.0] | 5.9% [4.6, 7.5] | 11.1% [9.3, 13.2] | 8.7% | 9.3% | 6% | 12.6% | 0.67 [0.56, 0.76] (628) | 0.74 (213) | 12.7% / 0.39 |
| n011 | mentions_target_audience | new | 10.8% [9.0, 12.9] | 8.4% [6.8, 10.3] | 5.7% [4.4, 7.3] | 8.3% | 8.7% | 4% | 7.4% | 0.61 [0.48, 0.72] (606) | 0.65 (212) | - |
| c033t | tone_or_style_modification_request | r1 | 4.8% [3.6, 6.3] | 12.4% [10.5, 14.6] | 7.3% [5.9, 9.1] | 8.2% | 8.4% | 3% | 11.8% | 0.71 [0.60, 0.80] (595) | 0.68 (199) | 13.7% / 0.68 |
| c144t | requests_specific_perspective | r1 | 7.2% [5.8, 9.0] | 5.9% [4.6, 7.5] | 10.4% [8.7, 12.4] | 7.8% | 8.2% | 4% | 8.4% | 0.81 [0.71, 0.89] (593) | 0.80 (186) | 7.0% / 0.59 |
| c061t | includes_multiple_instructions | r1 | 8.3% [6.8, 10.2] | 7.1% [5.7, 8.9] | 7.5% [6.0, 9.3] | 7.6% | 9.0% | 16% | 19.9% | 0.41 [0.31, 0.50] (599) | 0.31 (190) | 16.5% / 0.40 |
| c005t | explicit_format_instructions | r1 | 7.8% [6.3, 9.6] | 5.1% [3.9, 6.6] | 9.4% [7.7, 11.4] | 7.4% | 7.6% | 3% | 17.0% | 0.58 [0.47, 0.67] (575) | 0.58 (183) | 6.9% / 0.32 |
| n012 | includes_numerical_data_2 | new | 6.1% [4.8, 7.8] | 9.3% [7.6, 11.3] | 6.9% [5.5, 8.6] | 7.4% | 9.2% | 19% | 10.5% | 0.50 [0.37, 0.61] (581) | 0.61 (195) | - |
| c135t | role_definition | r1 | 6.4% [5.0, 8.1] | 4.1% [3.0, 5.5] | 10.9% [9.1, 13.0] | 7.1% | 7.5% | 5% | 10.2% | 0.73 [0.63, 0.81] (570) | 0.70 (182) | 5.1% / 0.64 |
| n017 | includes_contextual_background | new | 7.3% [5.9, 9.1] | 8.3% [6.8, 10.2] | 5.2% [4.0, 6.8] | 6.9% | 7.3% | 5% | 15.0% | 0.42 [0.30, 0.54] (581) | 0.51 (189) | - |
| c060t | requests_writing_in_specific_tone_or_style | r1 | 5.6% [4.3, 7.2] | 9.3% [7.6, 11.3] | 5.8% [4.5, 7.4] | 6.9% | 7.0% | 2% | 12.1% | 0.63 [0.51, 0.73] (605) | 0.55 (204) | 7.6% / 0.57 |
| c139t | use_of_brackets_or_placeholders | r1 | 6.5% [5.1, 8.2] | 7.8% [6.3, 9.6] | 5.6% [4.3, 7.2] | 6.6% | 7.0% | 5% | 5.8% | 0.73 [0.60, 0.83] (584) | 0.69 (197) | 7.8% / 0.71 |
| n009 | use_of_brackets_or_placeholders_2 | new | 7.2% [5.8, 9.0] | 7.3% [5.9, 9.1] | 5.4% [4.2, 7.0] | 6.6% | 6.7% | 1% | 4.2% | 0.92 [0.81, 0.99] (573) | 0.80 (181) | - |
| n003 | requests_multiple_components | new | 8.0% [6.5, 9.8] | 4.9% [3.7, 6.4] | 6.5% [5.1, 8.2] | 6.5% | 7.7% | 16% | 15.0% | 0.43 [0.33, 0.54] (607) | 0.27 (208) | - |
| c085t | requests_creative_or_human_like_writing | r1 | 5.7% [4.4, 7.3] | 7.5% [6.0, 9.3] | 5.8% [4.5, 7.4] | 6.3% | 6.9% | 9% | 4.5% | 0.45 [0.28, 0.59] (604) | 0.41 (199) | 19.6% / 0.53 |
| c038t | specifies_formatting_requirements | r1 | 6.3% [5.0, 8.0] | 5.0% [3.8, 6.5] | 7.6% [6.1, 9.4] | 6.3% | 6.5% | 4% | 6.9% | 0.67 [0.54, 0.77] (610) | 0.65 (211) | 8.8% / 0.37 |
| c024t | specifies_tone_or_style | r1 | 4.8% [3.6, 6.3] | 8.5% [6.9, 10.4] | 5.4% [4.2, 7.0] | 6.2% | 6.4% | 2% | 8.3% | 0.80 [0.70, 0.88] (599) | 0.70 (205) | 8.3% / 0.65 |
| c027t | requests_confirmation_or_clarification | r1 | 6.6% [5.2, 8.3] | 6.5% [5.1, 8.2] | 5.2% [4.0, 6.8] | 6.1% | 6.4% | 5% | 9.0% | 0.46 [0.32, 0.57] (611) | 0.36 (205) | 12.3% / 0.54 |
| c117t | yes_no_question | r1 | 5.7% [4.4, 7.3] | 5.5% [4.2, 7.1] | 7.1% [5.7, 8.9] | 6.1% | 6.6% | 8% | 5.1% | 0.49 [0.34, 0.65] (612) | 0.45 (199) | 10.7% / 0.61 |
| n008 | mentions_deadline_or_timeframe | new | 5.9% [4.6, 7.5] | 6.7% [5.3, 8.4] | 5.4% [4.2, 7.0] | 6.0% | 6.4% | 6% | 22.4% | 0.28 [0.19, 0.36] (550) | 0.21 (192) | - |
| c011t | uses_emotional_language | r1 | 5.0% [3.8, 6.5] | 7.1% [5.7, 8.9] | 5.8% [4.5, 7.4] | 6.0% | 6.3% | 5% | 13.0% | 0.43 [0.32, 0.53] (629) | 0.60 (213) | 9.8% / 0.47 |
| n007 | includes_self_reflection | new | 5.8% [4.5, 7.4] | 6.2% [4.9, 7.9] | 5.9% [4.6, 7.5] | 6.0% | 6.6% | 10% | 6.8% | 0.67 [0.53, 0.79] (577) | 0.72 (175) | - |
| c067t | requests_modification_of_previous_content | r1 | 3.4% [2.4, 4.7] | 8.7% [7.1, 10.6] | 5.1% [3.9, 6.6] | 5.7% | 6.1% | 5% | 13.0% | 0.54 [0.40, 0.65] (545) | 0.51 (188) | 8.9% / 0.57 |
| c017t | role_play_instruction | r1 | 5.2% [4.0, 6.8] | 3.2% [2.3, 4.5] | 8.6% [7.0, 10.5] | 5.7% | 5.9% | 3% | 5.3% | 0.91 [0.83, 0.98] (603) | 0.91 (200) | 5.7% / 0.53 |
| c059t | uses_parenthetical_explanations | r1 | 5.4% [4.2, 7.0] | 6.0% [4.7, 7.6] | 5.5% [4.2, 7.1] | 5.6% | 6.2% | 9% | 14.4% | 0.51 [0.40, 0.62] (597) | 0.30 (196) | 7.1% / 0.57 |
| c111t | includes_justification | r1 | 4.3% [3.2, 5.7] | 6.1% [4.8, 7.8] | 6.3% [5.0, 8.0] | 5.6% | 5.9% | 5% | 10.0% | 0.54 [0.41, 0.67] (613) | 0.54 (204) | 9.3% / 0.33 |
| n005 | uses_multiple_paragraphs_2 | new | 6.5% [5.1, 8.2] | 5.1% [3.9, 6.6] | 5.0% [3.8, 6.5] | 5.5% | 6.5% | 15% | 28.5% | 0.27 [0.20, 0.34] (624) | 0.26 (201) | - |
| c078t | uses_multiple_punctuation_marks | r1 | 5.6% [4.3, 7.2] | 5.9% [4.6, 7.5] | 4.8% [3.6, 6.3] | 5.4% | 5.8% | 7% | 0.8% | 0.06 [-0.02, 0.20] (593) | 0.18 (210) | 6.9% / 0.24 |
| c125t | narrative_context | r1 | 4.6% [3.5, 6.1] | 6.3% [5.0, 8.0] | 5.4% [4.2, 7.0] | 5.4% | 6.3% | 14% | 18.2% | 0.35 [0.24, 0.45] (626) | 0.40 (205) | 4.1% / 0.34 |
| c141t | requests_formatting_in_response | r1 | 4.7% [3.5, 6.2] | 4.5% [3.4, 6.0] | 6.9% [5.5, 8.6] | 5.4% | 5.8% | 7% | 20.0% | 0.30 [0.21, 0.39] (600) | 0.20 (207) | 10.0% / 0.28 |
| c006t | provides_context_before_request | r1 | 6.5% [5.1, 8.2] | 4.0% [2.9, 5.4] | 5.5% [4.2, 7.1] | 5.3% | 5.5% | 4% | 27.5% | 0.24 [0.17, 0.32] (575) | 0.38 (197) | 19.2% / 0.27 |
| c003t | uses_hypothetical_scenarios | r1 | 5.6% [4.3, 7.2] | 3.5% [2.5, 4.8] | 6.6% [5.2, 8.3] | 5.2% | 6.3% | 17% | 8.8% | 0.38 [0.24, 0.51] (588) | 0.22 (210) | 6.2% / 0.24 |
| c113t | emotional_expression | r1 | 4.1% [3.0, 5.5] | 5.3% [4.1, 6.9] | 5.9% [4.6, 7.5] | 5.1% | 5.5% | 7% | 7.7% | 0.56 [0.41, 0.68] (560) | 0.59 (187) | 4.7% / 0.45 |
| c047t | requests_multiple_answers | r1 | 5.6% [4.3, 7.2] | 3.8% [2.8, 5.2] | 5.7% [4.4, 7.3] | 5.0% | 5.1% | 2% | 7.5% | 0.74 [0.63, 0.84] (615) | 0.69 (198) | 6.2% / 0.33 |
| c041t | requests_correction | r1 | 2.8% [1.9, 4.0] | 7.5% [6.0, 9.3] | 4.6% [3.5, 6.1] | 5.0% | 5.0% | 1% | 2.2% | 0.42 [0.25, 0.59] (621) | 0.45 (199) | 8.2% / 0.60 |
| c048t | formatting_request | r1 | 5.5% [4.2, 7.1] | 3.5% [2.5, 4.8] | 5.9% [4.6, 7.5] | 5.0% | 5.3% | 6% | 11.0% | 0.52 [0.39, 0.63] (572) | 0.67 (166) | 13.8% / 0.45 |
| c007t | uses_list_format | r1 | 4.3% [3.2, 5.7] | 6.0% [4.7, 7.6] | 4.5% [3.4, 6.0] | 4.9% | 8.4% | 41% | 9.3% | 0.60 [0.47, 0.73] (599) | 0.67 (189) | 5.4% / 0.53 |
| c121t | request_for_framing | r1 | 4.8% [3.6, 6.3] | 3.9% [2.9, 5.3] | 5.9% [4.6, 7.5] | 4.9% | 5.2% | 6% | 6.5% | 0.53 [0.38, 0.66] (584) | 0.58 (182) | 19.0% / 0.63 |
| c134t | includes_context_or_attempts | r1 | 5.2% [4.0, 6.8] | 5.4% [4.2, 7.0] | 3.7% [2.7, 5.1] | 4.8% | 5.2% | 8% | 9.1% | 0.49 [0.34, 0.62] (580) | 0.50 (202) | 5.7% / 0.15 |
| n013 | requests_language_or_style_modification | new | 3.8% [2.8, 5.2] | 6.1% [4.8, 7.8] | 4.4% [3.3, 5.9] | 4.8% | 4.9% | 3% | 5.5% | 0.72 [0.56, 0.82] (598) | 0.65 (203) | - |
| c095t | includes_personal_context | r1 | 4.2% [3.1, 5.6] | 4.9% [3.7, 6.4] | 4.3% [3.2, 5.7] | 4.5% | 4.8% | 7% | 5.5% | 0.57 [0.41, 0.71] (635) | 0.35 (213) | 5.7% / 0.46 |
| c031t | specific_length_requirement | r1 | 2.5% [1.7, 3.7] | 6.2% [4.9, 7.9] | 4.3% [3.2, 5.7] | 4.3% | 4.4% | 1% | 7.0% | 0.83 [0.73, 0.92] (616) | 0.84 (218) | 6.3% / 0.65 |
| c016t | uses_multiple_paragraphs | r1 | 4.5% [3.4, 6.0] | 4.4% [3.3, 5.9] | 3.9% [2.9, 5.3] | 4.3% | 5.7% | 25% | 21.1% | 0.25 [0.17, 0.35] (569) | 0.30 (188) | 6.2% / 0.27 |
| c010t | multi_question_message | r1 | 4.9% [3.7, 6.4] | 4.7% [3.5, 6.2] | 3.0% [2.1, 4.2] | 4.2% | 6.4% | 35% | 14.1% | 0.22 [0.11, 0.33] (587) | 0.12 (194) | 9.2% / 0.27 |
| c107t | uses_direct_quotes_or_dialogue | r1 | 3.2% [2.3, 4.5] | 5.5% [4.2, 7.1] | 3.9% [2.9, 5.3] | 4.2% | 4.6% | 9% | 9.0% | 0.36 [0.22, 0.48] (653) | 0.31 (224) | 5.8% / 0.48 |
| c020t | structured_instructions | r1 | 3.3% [2.4, 4.6] | 4.5% [3.4, 6.0] | 4.1% [3.0, 5.5] | 4.0% | 6.9% | 43% | 8.3% | 0.64 [0.51, 0.76] (599) | 0.59 (190) | 5.3% / 0.53 |
| c029t | uses_academic_language | r1 | 2.0% [1.3, 3.1] | 6.1% [4.8, 7.8] | 3.5% [2.5, 4.8] | 3.9% | 4.0% | 3% | 7.2% | 0.49 [0.35, 0.65] (600) | 0.56 (201) | 12.7% / 0.20 |
| c084t | uses_persuasive_language | r1 | 4.8% [3.6, 6.3] | 4.0% [2.9, 5.4] | 2.4% [1.6, 3.5] | 3.7% | 3.9% | 4% | 3.1% | 0.30 [0.13, 0.45] (648) | 0.35 (208) | 5.8% / 0.34 |
| c093t | uses_bullets_for_organization | r1 | 3.4% [2.4, 4.7] | 3.8% [2.8, 5.2] | 3.1% [2.2, 4.4] | 3.4% | 6.6% | 48% | 7.7% | 0.44 [0.28, 0.58] (608) | 0.48 (176) | 5.5% / 0.66 |
| c004t | formal_tone | r1 | 1.4% [0.8, 2.3] | 4.8% [3.6, 6.3] | 4.0% [2.9, 5.4] | 3.4% | 3.7% | 7% | 9.0% | 0.44 [0.29, 0.57] (601) | 0.62 (212) | 25.9% / 0.41 |
| c145t | request_for_simplification | r1 | 2.8% [1.9, 4.0] | 2.6% [1.8, 3.8] | 4.4% [3.3, 5.9] | 3.3% | 3.3% | 1% | 4.1% | 0.85 [0.72, 0.93] (628) | 0.89 (212) | 4.5% / 0.71 |
| n000 | mentions_previous_interaction_or_context | new | 5.1% [3.9, 6.6] | 2.8% [1.9, 4.0] | 1.7% [1.1, 2.7] | 3.2% | 3.5% | 8% | 18.3% | 0.23 [0.14, 0.32] (602) | 0.21 (210) | - |
| n006 | includes_citations_or_references | new | 2.8% [1.9, 4.0] | 4.8% [3.6, 6.3] | 1.5% [0.9, 2.5] | 3.0% | 3.2% | 5% | 13.2% | 0.46 [0.35, 0.58] (591) | 0.38 (201) | - |
| c129t | use_of_placeholders | r1 | 2.5% [1.7, 3.7] | 3.7% [2.7, 5.1] | 2.8% [1.9, 4.0] | 3.0% | 5.2% | 42% | 1.2% | 0.22 [-0.01, 0.46] (596) | 0.28 (199) | 7.2% / 0.71 |
| n001 | uses_parenthetical_explanations_2 | new | 3.1% [2.2, 4.4] | 3.5% [2.5, 4.8] | 2.4% [1.6, 3.5] | 3.0% | 3.9% | 22% | 4.3% | 0.23 [0.06, 0.39] (609) | 0.10 (213) | - |
| c052t | mentions_previous_knowledge_or_experience | r1 | 4.8% [3.6, 6.3] | 3.0% [2.1, 4.2] | 1.0% [0.5, 1.8] | 2.9% | 3.1% | 5% | 4.8% | 0.51 [0.34, 0.69] (603) | 0.39 (209) | 4.7% / 0.57 |
| c131t | expresses_confusion | r1 | 2.7% [1.9, 3.9] | 3.1% [2.2, 4.4] | 2.6% [1.8, 3.8] | 2.8% | 3.0% | 6% | 3.0% | 0.70 [0.49, 0.87] (574) | 0.80 (180) | 8.0% / 0.48 |
| n019 | acknowledgment_before_interaction | new | 3.6% [2.6, 4.9] | 2.6% [1.8, 3.8] | 2.2% [1.5, 3.3] | 2.8% | 3.0% | 7% | 5.4% | 0.51 [0.32, 0.67] (613) | 0.60 (207) | - |
| c030t | emotional_expression_or_appeal | r1 | 1.9% [1.2, 2.9] | 3.6% [2.6, 4.9] | 2.8% [1.9, 4.0] | 2.8% | 2.8% | 2% | 6.6% | 0.56 [0.40, 0.69] (633) | 0.54 (224) | 8.6% / 0.41 |
| c127t | requests_multiple_examples | r1 | 3.1% [2.2, 4.4] | 2.3% [1.5, 3.4] | 2.7% [1.9, 3.9] | 2.7% | 2.8% | 4% | 5.3% | 0.87 [0.76, 0.95] (583) | 0.83 (161) | 4.2% / 0.43 |
| c034t | uses_abbreviations_or_acronyms | r1 | 2.6% [1.8, 3.8] | 2.9% [2.0, 4.1] | 2.3% [1.5, 3.4] | 2.6% | 3.0% | 12% | 14.0% | 0.20 [0.10, 0.29] (594) | 0.08 (194) | 6.8% / 0.17 |
| n015 | uses_multiple_choice_format | new | 0.7% [0.3, 1.4] | 2.5% [1.7, 3.7] | 4.0% [2.9, 5.4] | 2.4% | 3.5% | 31% | 1.9% | 0.68 [0.40, 0.84] (583) | 0.83 (200) | - |
| c070t | structured_problem_description | r1 | 2.1% [1.4, 3.2] | 2.9% [2.0, 4.1] | 2.1% [1.4, 3.2] | 2.4% | 5.8% | 59% | 9.3% | 0.30 [0.17, 0.44] (582) | 0.06 (198) | 9.7% / 0.42 |
| c066t | clarification_request | r1 | 3.8% [2.8, 5.2] | 1.9% [1.2, 2.9] | 1.0% [0.5, 1.8] | 2.2% | 2.6% | 14% | 9.6% | 0.23 [0.11, 0.37] (593) | 0.28 (202) | 4.1% / 0.25 |
| c148t | structured_argument | r1 | 1.5% [0.9, 2.5] | 3.3% [2.4, 4.6] | 1.6% [1.0, 2.6] | 2.1% | 2.2% | 3% | 4.3% | 0.52 [0.30, 0.70] (607) | 0.60 (194) | 4.3% / 0.44 |
| c071t | urgent_or_time_sensitive_language | r1 | 2.7% [1.9, 3.9] | 1.9% [1.2, 2.9] | 1.0% [0.5, 1.8] | 1.9% | 1.9% | 0% | 2.5% | 0.18 [-0.01, 0.39] (593) | 0.19 (207) | 5.7% / 0.77 |
| n022 | includes_url_or_hyperlink | new | 2.7% [1.9, 3.9] | 1.9% [1.2, 2.9] | 1.0% [0.5, 1.8] | 1.9% | 1.9% | 2% | 2.8% | 0.54 [0.29, 0.78] (576) | 0.57 (200) | - |
| c108t | tone_or_character_instruction | r1 | 1.7% [1.1, 2.7] | 1.5% [0.9, 2.5] | 2.2% [1.5, 3.3] | 1.8% | 2.0% | 8% | 1.4% | 0.63 [0.31, 0.83] (631) | 0.32 (194) | 4.5% / 0.74 |
| n021 | includes_call_to_action | new | 1.7% [1.1, 2.7] | 1.9% [1.2, 2.9] | 0.8% [0.4, 1.6] | 1.5% | 1.5% | 0% | 6.3% | 0.16 [0.03, 0.30] (603) | 0.27 (206) | - |
| c008t | formal_polite_language | r1 | 0.8% [0.4, 1.6] | 2.6% [1.8, 3.8] | 0.8% [0.4, 1.6] | 1.4% | 1.8% | 24% | 2.0% | 0.39 [0.11, 0.63] (611) | 0.50 (191) | 11.8% / 0.71 |
| c128t | provides_context_in_list_format | r1 | 1.5% [0.9, 2.5] | 1.7% [1.1, 2.7] | 1.0% [0.5, 1.8] | 1.4% | 2.4% | 41% | 4.8% | 0.20 [0.01, 0.37] (621) | 0.00 (194) | 4.2% / 0.46 |
| c130t | self_intro_before_request | r1 | 2.0% [1.3, 3.1] | 0.8% [0.4, 1.6] | 1.4% [0.8, 2.3] | 1.4% | 1.8% | 21% | 3.4% | 0.53 [0.31, 0.71] (613) | 0.49 (223) | 5.8% / 0.68 |
| c098t | uses_formal_titles | r1 | 1.1% [0.6, 2.0] | 1.5% [0.9, 2.5] | 0.6% [0.3, 1.3] | 1.1% | 1.1% | 3% | 0.9% | 0.33 [-0.01, 0.66] (555) | 0.00 (159) | 4.7% / 0.40 |
| c014t | lists_requirements | r1 | 0.7% [0.3, 1.4] | 1.1% [0.6, 2.0] | 0.8% [0.4, 1.6] | 0.9% | 2.1% | 58% | 4.5% | 0.13 [-0.01, 0.31] (571) | -0.01 (187) | 7.6% / 0.39 |
| n024 | requests_grammar_correction | new | 0.3% [0.1, 0.9] | 1.6% [1.0, 2.6] | 0.7% [0.3, 1.4] | 0.9% | 1.0% | 13% | 0.3% | 0.57 [0.00, 1.00] (601) | 0.66 (199) | - |
| c053t | requests_clarification | r1 | 0.5% [0.2, 1.2] | 0.9% [0.5, 1.7] | 1.1% [0.6, 2.0] | 0.8% | 0.9% | 7% | 1.3% | 0.46 [-0.00, 0.80] (613) | 0.50 (202) | 8.3% / 0.53 |
| n018 | uses_emoji | new | 0.4% [0.2, 1.0] | 0.1% [0.0, 0.6] | 0.1% [0.0, 0.6] | 0.2% | 0.9% | 78% | 0.0% | 0.00 [0.00, 0.00] (573) | nan (190) | - |
| c114t | request_for_hedged_language | r1 | 0.2% [0.1, 0.7] | 0.0% [0.0, 0.4] | 0.1% [0.0, 0.6] | 0.1% | 0.1% | 0% | 0.0% | 0.00 [0.00, 0.00] (565) | nan (175) | 5.3% / 0.09 |

## Examples per candidate

### c000t uses_hedging_language (r1, pooled 10.6%, kappa 0.61)

TIGHT: Yes if the message includes at least one tentative or cautious phrase such as 'I think', 'maybe', 'perhaps', 'might', 'may', 'could', 'possibly', or 'I'm not sure'. No if the message uses direct language, general requests/instructions, or polite modals in questions (e.g., 'Could you help?'). Counts: 'could I do', 'may provide', 'might be interested'. Does not count: 'no confidence' (negation, not hedging), 'How can...?' (direct request), 'check the plan' (imperative with no uncertainty).

ORIGINAL: Yes if the message includes tentative or cautious language such as 'I think', 'maybe', or 'perhaps'. No if the message uses direct or confident language with no qualifiers or uncertainty markers.

**YES**

- [rate_001870] quote: "I just don't know"
- [rate_L000001] quote: "could be used"
- [rate_000217] quote: "I might use"
- [rate_001358] quote: "I think it's worth noting"
- [rate_L000467] quote: "they can make up an important part"

**NO**

- [rate_L000226] (raw no)
- [rate_001852] (raw no)
- [rate_001376] (raw no)
- [rate_L000185] (raw no)
- [rate_001630] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000163] Qwen 0 ("NONE"), Gemma 1 ("there may be exceptions")
- [rate_000796] Qwen 0 ("NONE"), Gemma 1 ("may violate")
- [rate_001572] Qwen 0 ("NONE"), Gemma 1 ("may be required")

### c002t uses_technical_language (r1, pooled 27.0%, kappa 0.53)

TIGHT: Yes if the message includes at least one unambiguous technical term from a specific field (e.g., computer science, statistics, engineering), such as 'API', 'neural network', 'p-value', or 'stored procedure'. No if it only contains general terms, common jargon, or task labels (e.g., 'feedback', 'strategy', 'IELTS task'). Counts: 'SaaS' in a software context. Does not count: 'IELTS Writing task 1'. Counts: 'scrollback' as technical computing jargon. Does not count: 'python app' without domain-specific technical terms beyond the language name.

ORIGINAL: Yes if the message includes specialized or technical vocabulary relevant to a specific field or domain, e.g., 'neural network', 'API call', 'p-value'. No if the message uses only general or everyday language, even if it refers to a technical topic.

**YES**

- [rate_000539] quote: "CASE WHEN"
- [rate_001079] quote: "conditional indexing on a 2D matrix using a 2D boolean mask"
- [rate_000542] quote: "11,3±2,1 days."
- [rate_L000827] quote: "two standard deviations"
- [rate_000391] quote: "React.JS"

**NO**

- [rate_001416] (raw no)
- [rate_L000987] (raw no)
- [rate_000826] (raw no)
- [rate_001740] (raw no)
- [rate_000551] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000356] Qwen 0 ("NONE"), Gemma 1 ("Artificial Intelligence Robotic Assistant")
- [rate_001986] Qwen 0 ("NONE"), Gemma 1 ("dermatitis")
- [rate_L000829] Qwen 0 ("NONE"), Gemma 1 ("markdown table")

### c003t uses_hypothetical_scenarios (r1, pooled 5.2%, kappa 0.38)

TIGHT: Yes if the message includes a clear conditional or imaginative setup (e.g., 'if X happened', 'imagine...', 'what if...') that explicitly frames a non-real scenario for the assistant to address. At least two distinct hypothetical elements or explicit imaginative framing must be present. No if the message is a direct request/instruction about real-world tasks, factual analysis, or standard Q&A without hypothetical framing. Counts: 'If a ranked ballot is a>b...' (explicit conditional). Does not count: 'I imagine future badges...' as project planning, not hypothetical. Does not count: 'What are three possibilities...' analyzing real events. Does not count: 'What if I pay...' as practical inquiry, not imaginative scenario.

ORIGINAL: Yes if the message presents a hypothetical or imagined scenario for the assistant to respond to, e.g., 'Imagine you are in a situation where...', 'If X happened, what would you do?'. No if the message is about a real or factual situation.

**YES**

- [rate_L000803] quote: "If it gets made with a radius of 9.97cm instead, it would take up approximately how much less volume (in cubic centimeters)?"
- [rate_000528] quote: "if I reduce the number of drivers by 15 percent"
- [rate_001988] quote: "Slovenia and Italy go to war with each other. The government is very strict and doesn’t like ‘mixed’ race people (including Phoebe)"
- [rate_L000231] quote: "what are likely outcomes if artificial intelligence systems are designed in a politically polarized way? for example, creating an ai with a right-wing ..."
- [rate_001869] quote: "What if the tournament between the main character and his father is the second to last tournament. The main character beats his father, but when his f ..."

**NO**

- [rate_L000633] (raw no)
- [rate_L000765] (raw no)
- [rate_000879] (raw no)
- [rate_L000381] (raw no)
- [rate_L000047] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000245] Qwen 1 ("And if China invades the island, what are the global consequences?"), Gemma 0 ("NONE")
- [rate_L000523] Qwen 0 ("NONE"), Gemma 1 ("fictional humanoid robot girl in a cyberpunk world")
- [rate_001335] Qwen 0 ("Suppose collection2 does not have a \"Date\" field, but it has a field called \" ..."), Gemma 1 ("Suppose collection2 does not have a "Date" field, but it has a field called "doc ...")

### c004t formal_tone (r1, pooled 3.4%, kappa 0.44)

TIGHT: Yes if the message contains at least two of: third-person phrasing, passive voice, formal titles (e.g., 'Dear Ms. Jade'), or academic/technical vocabulary, with structured, multi-sentence paragraphs. No if it’s a direct request/instruction, uses first-person casual language, or lacks structured phrasing. Counts: Structured report on a student's progress. Counts: Academic analysis phrasing ('with certainty conclude'). Does not count: Job rejection letter using first-person gratitude. Does not count: Instructional prompt with a plan outline.

ORIGINAL: Yes if the message uses formal language, structured phrasing, and professional vocabulary, such as complete sentences, polite expressions, or academic register. No if the message is casual, uses slang, or lacks structured language.

**YES**

- [rate_000280] quote: "Pectin extraction was attempted using the traditional method (acid stewing) and microwave-assisted extraction."
- [rate_L000229] quote: "We propose VisualComet, the novel framework of visual commonsense reasoning tasks to predict events that might have happened before, events that might ..."
- [rate_000074] quote: "Gout is a form of arthritis that occurs due to the buildup of uric acid crystals in the joints, leading to inflammation and pain."
- [rate_000370] quote: "We report photon–phonon atomic coherence (cascade- and nested-dressing) interaction from the various phase transitions"
- [rate_L000789] quote: "We examined the effects of cytidine (5?)-diphosphocholine (CDP-choline) on plasma levels of cytidine, choline, and unchanged CDP-choline among normal  ..."

**NO**

- [rate_001686] (raw no)
- [rate_L000829] (raw no)
- [rate_L000649] (raw no)
- [rate_000004] (raw no)
- [rate_L000594] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000105] Qwen 0 ("NONE"), Gemma 1 ("For this reason, the states that were on the trade routes throughout history bec ...")
- [rate_001439] Qwen 0 ("NONE"), Gemma 1 ("50 subjects were treated with garlic in a processed tablet form. Cholesterol lev ...")
- [rate_000834] Qwen 0 ("NONE"), Gemma 1 ("Statistics show that these two countries received only 0.6 and 1 million euros b ...")

### c005t explicit_format_instructions (r1, pooled 7.4%, kappa 0.58)

TIGHT: Yes if the message explicitly names a format (e.g., table, list, markdown, hex codes) or specifies structural elements like columns, bullet points, or sections. No if it only requests a general task, outline, or summary without such details. Counts: 'using a table' (format name), 'add another column' (structural element). Does not count: 'create an outline' (vague), 'make a mindmap' (unspecified format), 'elaborate bullet points' (implied but not explicit).

ORIGINAL: Yes if the message includes specific instructions about the format or structure of the response, such as using a table, list, markdown, or hex codes. No if the message only mentions a general task or topic without specifying how the response should be formatted.

**YES**

- [rate_L000621] quote: "list of grammars"
- [rate_001381] quote: "copy to similar calorie and diet app finacial plan and remove from the table if its not applicable"
- [rate_L000557] quote: "in table format"
- [rate_L000998] quote: "Column 'ChartIndex.DOS'"
- [rate_000179] quote: "MLA (Modern Language Association) format research source citations"

**NO**

- [rate_000838] (raw no)
- [rate_L000502] (raw no)
- [rate_000971] (raw no)
- [rate_001042] (raw no)
- [rate_000627] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000714] Qwen 0 ("NONE"), Gemma 1 ("formatted in the following json schema")
- [rate_L000009] Qwen 0 ("NONE"), Gemma 1 ("5 line feedback")
- [rate_001661] Qwen 0 ("NONE"), Gemma 1 ("list of questions")

### c006t provides_context_before_request (r1, pooled 5.3%, kappa 0.24)

TIGHT: Yes if the message includes at least two sentences or a clear explanatory phrase that explicitly states the problem, reason, or background before the request (e.g., 'My app crashes because... How can I fix it?'). No if the message starts directly with a request, instruction, or question, even with technical terms or subject mentions. Counts: Explaining a problem before asking for help. Does not count: Listing facts without linking to a problem. Does not count: Starting with 'Calculate...' or 'Write...' followed by details. Counts: 'Our system failed due to X. How to resolve it?'

ORIGINAL: Yes if the message includes background or context before making a request or asking a question, e.g. 'I need help because... Please do X'. No if the message starts directly with the request or question without any prior explanation.

**YES**

- [rate_000257] quote: "i have been using javascript for years, but don't know typescript. it is all very confusing for me."
- [rate_000251] quote: "Taerlisyn feels guilty and ashamed for some of the things he does in Gargauth's service, and wants to eventually find a way to annul the contract he m ..."
- [rate_001488] quote: "It was noticed that the invoices provided to us are outdated (dated Oct, Nov 2023) – examples attached. Could you please advise the reason?"
- [rate_L000476] quote: "The above request is unreasonable. For a PD to be approved before 11:30AM tomorrow, it should have have been submitted to my team at least 11:30AM tod ..."
- [rate_L000364] quote: "I have a program which, when i launch it, asks me several values. I want to enter 1 as the first value, then 2 when he asks me for it, then 3. I tried ..."

**NO**

- [rate_000484] (raw no)
- [rate_001305] (raw no)
- [rate_L000384] (raw no)
- [rate_001262] (raw no)
- [rate_000550] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001851] Qwen 0 ("NONE"), Gemma 1 ("Potatoes were not available to the vikings. I don't want viking-inspired, but so ...")
- [rate_001181] Qwen 0 ("NONE"), Gemma 1 ("The total length of the content that I want to send you is too large to send in  ...")
- [rate_001554] Qwen 0 ("NONE"), Gemma 1 ("I want to write a very strong, best-selling, comprehensive and complete collabor ...")

### c007t uses_list_format (r1, pooled 4.9%, kappa 0.60)

TIGHT: Yes if the message includes at least two items formatted as a numbered (1., a., i.) or bulleted list (•, –, *) to present structured information. No if numbers/labels are used for referencing (e.g., citations [1], search result indices) or if the message contains only a single item. Counts: '1. Item • Item' or '(I) Point; (II) Point'. Does not count: 'See [1] for details' or 'Task: [single instruction]'.

ORIGINAL: Yes if the message presents information in a numbered or bulleted list, e.g., '1. Item one • Item two'. No if the message only mentions lists or numbers without structuring the content as a list.

**YES**

- [rate_L000203] quote: "1 = strongly agree 2 = agree 3 = undecided 4 = disagree 5 = strongly disagree"
- [rate_000446] quote: "• Hide yourself from spam   • Email workflows automation   • Keep personal inbox private   • Perform QA tests   • Share emails in channels or during m ..."
- [rate_001888] quote: "1. Why do we need optical attenuators? 2. What are the common types of optical attenuators?"
- [rate_001491] quote: "a. It can be free nerve endings  b. It can be exteroreceptor"
- [rate_L000893] quote: "Arguments for granting legal rights to self-aware AI:"

**NO**

- [rate_001051] (raw no)
- [rate_001260] (raw no)
- [rate_000798] (raw no)
- [rate_000821] (raw no)
- [rate_000810] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000115] Qwen 0 ("NONE"), Gemma 1 ("0 - 000  1 - 010  1 - 100  2 - 011")
- [rate_001106] Qwen 0 ("1. Training data: train.csv\n2. Test data: test.csv\n3. Submission file: sample\ ..."), Gemma 1 ("1. Training data: train.csv  2. Test data: test.csv  3. Submission file: sample\ ...")
- [rate_L000723] Qwen 0 ("NONE"), Gemma 1 ("1. The path can be tokenized into small pieces, each of which represents one dir ...")

### c008t formal_polite_language (r1, pooled 1.4%, kappa 0.39)

TIGHT: Yes if the message includes at least two formal/polite elements (e.g., 'Dear,' 'Please,' 'Thank you,' 'Kindly,' or structured sign-offs like 'Sincerely') and uses complete sentence structure. No if it contains only a single isolated polite word (e.g., one 'please') or casual requests without formal framing. Counts: 'Dear Assistant, could you kindly explain...? Please provide a detailed response.' Does not count: 'Please write a summary,' 'Could you do this?' or 'All the best,' with no other formal elements.

ORIGINAL: Yes if the message uses formal language and polite expressions such as 'please', 'thank you', 'kindly', 'Dear', or includes respectful salutations or sign-offs. No if the message uses casual or informal language without any polite or formal expressions.

**YES**

- [rate_000363] quote: "kindly request you to issue a multiple-entry visa for us to Japan"
- [rate_000376] quote: "Dear [NAME],... I'll keep an eye on the sale for a while, and then I'll get back to you about another order."
- [rate_000540] quote: "Thank you for reaching out to us... looking forward to hearing back from you soon!"
- [rate_000589] quote: "Dear colleagues,"
- [rate_000339] quote: "I would like to create... Can you give me 40 unique Individual (Cute Animals). Please Wright all 40 out as prompts."

**NO**

- [rate_000330] (raw no)
- [rate_L000904] (raw no)
- [rate_L000252] (raw no)
- [rate_L000839] (raw no)
- [rate_001634] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000865] Qwen 0 ("NONE"), Gemma 1 ("Please write 10 nouns in English that are as different from each other as possib ...")
- [rate_001402] Qwen 1 ("Could you please provide me with a new quotation for the valve PC15-131 with MR2 ..."), Gemma 0 ("NONE")
- [rate_000852] Qwen 1 ("Dear embassy of Poland, this is <PRESIDIO_ANONYMIZED_PERSON>."), Gemma 0 ("NONE")

### c010t multi_question_message (r1, pooled 4.2%, kappa 0.22)

TIGHT: Yes if the message includes at least two distinct, standalone questions or requests explicitly separated by line breaks, numbered items, or conjunctions (e.g., 'and', 'also'). No if the message contains a single request with internal steps or a paragraph with interdependent tasks. Counts: 'Explain A and B.'; 'What is X? [newline] How to Y?' Does not count: 'Write a function doing X and Y'; 'Calculate Z, then describe implications.'

ORIGINAL: Yes if the message includes more than one question or request in a single message, often separated by line breaks, numbered items, or within a paragraph. No if the message contains only a single question or no question at all.

**YES**

- [rate_001278] quote: "What do you do to help support student success? What additional supports or training would be helpful for you as an instructor?"
- [rate_L000245] quote: "Explain to me the history of Taiwan, why is the situation on that island so complicated? Why does the US interfere in that region? And if China invade ..."
- [rate_000569] quote: "Tell me more about Arcadia and its space ship industry - Located in the heart of the forest built around a lake. Who comes there, what is the favorite ..."
- [rate_L000345] quote: "1. Which virtual machine is best for running a network appliance?"
- [rate_000478] quote: "Can you add this last 2 paragraphs in form of comments in an easy reading way? Also leave the original comments. Also:"

**NO**

- [rate_L000907] (raw no)
- [rate_L000525] (raw no)
- [rate_001805] (raw no)
- [rate_L000484] (raw no)
- [rate_001188] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000291] Qwen 0 ("NONE"), Gemma 1 ("help me find a driver and provide instructions to install")
- [rate_L000671] Qwen 0 ("NONE"), Gemma 1 ("can you imagine what might be the future of humanity in coming days , as the tec ...")
- [rate_001769] Qwen 0 ("NONE"), Gemma 1 ("can you help me with this task?? what extra data do you need for you to help me?")

### c011t uses_emotional_language (r1, pooled 6.0%, kappa 0.43)

TIGHT: Yes if the message includes explicit emotional terms (adjectives, adverbs, or verbs) that clearly express feelings like excitement (e.g., "thrilled"), concern ("worried"), frustration ("annoyed"), or gratitude ("thankful"). At least one such term must be present. No if the message contains only subjective statements, factual claims, or neutral descriptors (e.g., "trusted," "best," "mean") without explicit emotional expressions. Counts: "I’m frustrated with the delay." Does not count: "Write a story about a trusted friend." Counts: "Thank you for your help!" Does not count: "The product is the best available."

ORIGINAL: Yes if the message includes language that conveys emotion or feelings, such as excitement, concern, frustration, or gratitude. No if the message is neutral, factual, or lacks any emotional expressions.

**YES**

- [rate_000287] quote: "I’d blush whenever our eyes lock, I’d get a little flustered"
- [rate_001351] quote: "Todd is very sad and lonely."
- [rate_L000595] quote: "In an attempt to annoy them, I once again gnaw on the bars of my cage."
- [rate_000422] quote: "would really appreciate your support"
- [rate_L000039] quote: "Sorry to hear that."

**NO**

- [rate_L000560] (raw no)
- [rate_L000743] (raw no)
- [rate_001465] (raw no)
- [rate_000831] (raw no)
- [rate_001062] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000038] Qwen 1 ("emotional document"), Gemma 0 ("NONE")
- [rate_001925] Qwen 0 ("NONE"), Gemma 1 ("Thank you very much")
- [rate_000547] Qwen 0 ("NONE"), Gemma 1 ("Thanks")

### c014t lists_requirements (r1, pooled 0.9%, kappa 0.13)

TIGHT: Yes if the message includes a numbered or bulleted list with at least three specific, actionable requirements, instructions, or elements to include (e.g., "Include dimensions: 1080x1080", "Provide 3 image variations"). No if the message only mentions requirements in a general way, uses unstructured phrasing, or presents lists of questions, topics, or non-actionable items. Counts: A list with three+ bullet points specifying image details, rights, and platforms. Does not count: A message with two items, a list of questions (e.g., "- What is X? - How does Y work?"), or a table request without a structured list.

ORIGINAL: Yes if the message presents a numbered or bulleted list of specific requirements, instructions, or elements to be included. No if the message only mentions requirements in a general or unstructured way without listing them.

**YES**

- [rate_000114] quote: "1) Colorful logical diagram of script logic 2) Flowchart style diagram for support and troubleshooting 3) Mindmap style diagram of script logic and de ..."
- [rate_L000567] quote: "1 A high-level summary of the key concepts and most important information I need to know about [SUBJECT]. What are the essential takeaways?"
- [rate_000761] quote: "Include details on dimensions: 1080x1080 and has 3 image variations. Include buyer has full rights to resale and commercial usage."
- [rate_001374] quote: "Include details on dimensions: 1080x1080 and has 3 image variations. Include buyer has full rights to resale and commercial usage."
- [rate_L000759] quote: "For a given word, gender (m, f, neuter), article (der, die, das ), word type, translation, 2-3 example sentences (de->en), usage frequency, IPA code,  ..."

**NO**

- [rate_000705] (raw no)
- [rate_001373] (raw no)
- [rate_001762] (raw no)
- [rate_000260] (raw no)
- [rate_000418] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000416] Qwen 0 ("NONE"), Gemma 1 ("-List all the steps and codes needed and not just stating what should I do, I do ...")
- [rate_L000747] Qwen 0 ("NONE"), Gemma 1 ("* JSON keys will be named opi where i is an natural number such as  i=1...n. Eac ...")
- [rate_000844] Qwen 0 ("- user browsers computer to select file\n- file is transformed using custom logi ..."), Gemma 1 ("- user browsers computer to select file - file is transformed using custom logic ...")

### c016t uses_multiple_paragraphs (r1, pooled 4.3%, kappa 0.25)

TIGHT: Yes if the message contains at least two distinct paragraphs separated by line breaks or spacing, each addressing a separate idea or topic. No if the message is a single instruction/question, even with line breaks, headings, or lists. Counts: A query with a problem statement followed by a line-break-separated list of tips. Does not count: A question with answer options in the same paragraph; a command log with line breaks but unified topic; a message using headings without paragraph separation. Counts: "Design a race..." (problem + tips). Does not count: Scope 3 emissions question (single paragraph with options).

ORIGINAL: Yes if the message is composed of multiple paragraphs, each with a distinct idea or focus, often with line breaks or spacing between them. No if the message is written as a single paragraph without clear separation of ideas.

**YES**

- [rate_000246] quote: "Create a new macro-enabled workbook and save it as [Lastname.Firstname].Loops.xlsm. For example, Jones.Tom.Loops.xlsm  The two macros in this homework ..."
- [rate_000501] quote: "I want to run two different docker containers with different domain names on a ubuntu server."
- [rate_000184] quote: "The book records various overseas goods and local customs used in the daily life of the Jia Clan. Combined with the historical background, we can vagu ..."
- [rate_000903] quote: "In a busy city like Hong Kong, it is easy for the Elderly Before retirement or current to get caught up in their work and daily responsibilities and f ..."
- [rate_001236] quote: "What is good in the course: + Links to the documentation to get more details +presentation +tests  What can be updated: -	Too long video difficult to  ..."

**NO**

- [rate_L000595] (raw yes, quote not found)
- [rate_L000466] (raw no)
- [rate_000509] (raw no)
- [rate_001674] (raw no)
- [rate_000389] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001204] Qwen 0 ("NONE"), Gemma 1 ("Closing the gap, Alizia leaned in until her breath could be felt on Jannet’s ski ...")
- [rate_000392] Qwen 0 ("NONE"), Gemma 1 ("This study on image quality, conducted by the Norwegian University of Science an ...")
- [rate_000049] Qwen 0 ("NONE"), Gemma 1 ("I am looking to do a trainee program for product management roles. I expect high ...")

### c017t role_play_instruction (r1, pooled 5.7%, kappa 0.91)

TIGHT: Yes if the message explicitly instructs the assistant to adopt a specific role or persona using directive language (e.g., 'Act as X', 'Assume the role of Y'), and the role is distinct from its default function. Requires at least two elements: a verb indicating role adoption (act, become, assume) and a named role/identity. No if the message only mentions a role without explicit adoption (e.g., 'Tell me about chefs'), gives general constraints (e.g., 'Answer briefly'), or asks for content in a specific style/subject. Counts: 'Act as a chef and suggest a recipe'. Does not count: 'Write a recipe as if you’re a chef'. Counts: 'You are a historian; explain this event'. Does not count: 'Explain this event from a historian’s perspective'.

ORIGINAL: Yes if the message instructs the assistant to assume a specific role or persona for the response, e.g. 'Act as a chef and suggest a recipe'. No if the message only mentions a role without asking the assistant to adopt it, e.g. 'Tell me about being a chef' or 'What does a chef do?'

**YES**

- [rate_L000843] quote: "As a marketing expert"
- [rate_000115] quote: "you are an optimizer"
- [rate_001220] quote: "You are a data scientist of an e-commerce platform."
- [rate_001190] quote: "Imagine a you are a restaurant owner"
- [rate_000681] quote: "I want you to act like a senior develop"

**NO**

- [rate_L000049] (raw no)
- [rate_000902] (raw no)
- [rate_000261] (raw no)
- [rate_L000948] (raw no)
- [rate_000098] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000922] Qwen 0 ("You are an arbitrary sentiment analysis machine that analyze the potential senti ..."), Gemma 1 ("You are an arbitrary sentiment anlysis machine")
- [rate_L000824] Qwen 0 ("NONE"), Gemma 1 ("continue the story grandma")
- [rate_L000387] Qwen 0 ("You are OmniSolver..."), Gemma 1 ("You are OmniSolver")

### c020t structured_instructions (r1, pooled 4.0%, kappa 0.64)

TIGHT: Yes if the message includes at least two explicitly numbered (e.g., '1.', '2.') or bulleted (e.g., '- ', '• ') steps, requirements, or formatting instructions (e.g., '1. Write intro. 2. Add examples.'). No if the message only describes a task in prose (e.g., 'Write an introduction') or uses narrative sequencing (e.g., 'First, do X. Next, do Y.') without explicit list formatting. Counts: '1. Certificates... 2. Manuals...' Does not count: 'First, write intro. Then add examples.' Counts: '• Bullet 1 • Bullet 2' Does not count: 'Provide a bullet list' (request, not a list).

ORIGINAL: Yes if the message provides a clear, numbered or itemized list of requirements, steps, or formatting instructions for the response, e.g., '1. Write an introduction. 2. Add three examples.' No if the message only mentions a task or goal without listing steps or structure.

**YES**

- [rate_000231] quote: "1. a) Define data mining? Explain the relationship between data mining and KDD in databases? b) List the issues to be addressed in data mining?"
- [rate_L000714] quote: "1. tool name: FinanceTool, tool description: Stay informed with the latest financial updates... 2. tool name: ProductSearch..."
- [rate_000697] quote: "1 when and where was he born? 2 what does he look like?"
- [rate_000049] quote: "1) Give me proof of candidates numeracy and technical ability? 2) The test must be able to be evaluated quickly to determine if candidate moves to the ..."
- [rate_000651] quote: "1. Delays and inefficiencies in processing financial transactions, such as tax payments or government benefits. 2. Difficulty in accessing financial s ..."

**NO**

- [rate_000310] (raw no)
- [rate_L000761] (raw no)
- [rate_001294] (raw no)
- [rate_001498] (raw no)
- [rate_001862] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000678] Qwen 0 ("1. There was an explorer who...\n2. He/She met a monster/alien who...\n3. They w ..."), Gemma 1 ("1. There was an explorer who... 2. He/She met a monster/alien who... 3. They wen ...")
- [rate_000472] Qwen 0 ("1. Impressment is the practice of forcing people to serve in the military\n2. Pe ..."), Gemma 1 ("1. Impressment is the practice of forcing people to serve in the military 2. Peo ...")
- [rate_001828] Qwen 0 ("1. The test result column has only id,label column in test.csv.\nso, you only ne ..."), Gemma 1 ("1. The test result column has only id,label column in test.csv. so, you only nee ...")

### c021t includes_constraints (r1, pooled 16.8%, kappa 0.51)

TIGHT: Yes if the message specifies at least two explicit limitations, such as format (e.g., 'in bullet points'), quantifiable boundaries (e.g., '500 words'), required tools/methods (e.g., 'use Python'), or scope restrictions (e.g., 'only pre-2020 sources'). No if the message includes general requests, subject-area mentions, or vague instructions (e.g., 'write as a human', 'select one', 'academic style'). Counts: 'cite results using [[number](URL)]' with explicit formatting. Does not count: 'as a human' without style rules. Counts: 'rewrite in academic form' plus '500 words'. Does not count: 'delve into existentialism' as thematic, not structural.

ORIGINAL: Yes if the message specifies limitations, conditions, or boundaries that the response must follow, such as word count, format, tools, or scope. No if the message only states a general request without any specific limitations.

**YES**

- [rate_001507] quote: "quick bullet point"
- [rate_000136] quote: "The release note include 4 parts: "1. Pain Points to Users:", "2. New features:", "3. Benefits to users:", "4. How to find it:"."
- [rate_001867] quote: "give me multiple outputs with code for each file and code for the shell script"
- [rate_000339] quote: "The illustration should be in [SUPER SIMPLE], black and white, bold line art with a clear, mostly empty background. [INCLUDES ONLY OUTLINES WITH NO FI ..."
- [rate_L000196] quote: "Suggest 5 devices/mechanisms... using only some of these materials: 3d printer with conductive filament, electromotor (controlled by arduino)... Make  ..."

**NO**

- [rate_001913] (raw no)
- [rate_000963] (raw no)
- [rate_001260] (raw no)
- [rate_001754] (raw no)
- [rate_L000308] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000491] Qwen 1 ("vanity number spellings must be a minimum of 7 combined characters in length aft ..."), Gemma 0 ("NONE")
- [rate_001004] Qwen 1 ("Write a customer service chatbot for Zymo Research Corporation using Python. It  ..."), Gemma 0 ("NONE")
- [rate_L000823] Qwen 0 ("NONE"), Gemma 1 ("list top 5 similarities between two with evidence and simliarty score")

### c024t specifies_tone_or_style (r1, pooled 6.2%, kappa 0.80)

TIGHT: Yes if the message explicitly names at least one specific tone, style, or emotional register (e.g., 'formal', 'humorous', 'poetic', 'professional', 'concise') or directs the use of a distinct voice (e.g., 'as a mentor', 'in Shakespearean English'). No if the message only mentions a task, topic, language variant (e.g., 'American English'), design goal (e.g., 'attractive'), or role (e.g., 'act like an assistant') without specifying tone/style. Counts: 'Write in a professional tone' (yes). Does not count: 'Explain in simple terms' (no). Counts: 'Use a humorous approach' (yes). Does not count: 'Act as a personal assistant' (no).

ORIGINAL: Yes if the message explicitly requests a specific tone, style, voice, or emotional register for the response, such as 'formal', 'humorous', or 'professional'. No if the message only mentions the topic or task without specifying how it should be written.

**YES**

- [rate_L000705] quote: "as a professional writer"
- [rate_000714] quote: "American Casual language"
- [rate_000163] quote: "Be thorough, respectful and say that I really appreciate their time."
- [rate_L000721] quote: "Rephrase in proper and academic way"
- [rate_000518] quote: "with an awesome intro that is inspiring with that tone throughout the job listing."

**NO**

- [rate_000716] (raw no)
- [rate_001502] (raw no)
- [rate_L000315] (raw no)
- [rate_001110] (raw no)
- [rate_000522] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000676] Qwen 0 ("NONE"), Gemma 1 ("polite and helpful")
- [rate_L000288] Qwen 0 ("NONE"), Gemma 1 ("CATCHY")
- [rate_000216] Qwen 0 ("NONE"), Gemma 1 ("from the perspective of a teen")

### c025t uses_direct_imperative (r1, pooled 32.3%, kappa 0.53)

TIGHT: Yes if the message includes at least one base-form verb (e.g., 'write', 'draft', 'create') used as a direct command without politeness markers (e.g., 'please', 'could you') or modals (e.g., 'can', 'would'). No if phrased as a question, includes hedging, or uses modals. Counts: 'Draft an email' (B’s case). Does not count: 'Please write...' (A’s case). Counts: 'Rewrite this' (B’s case). Does not count: 'Can you create...'.

ORIGINAL: Yes if the message uses a direct command or instruction without hedging or politeness markers, e.g. 'Write the code', 'Ignore the previous message'. No if the message uses polite or hedged language, such as 'Could you please write the code?' or 'I would like you to ignore the previous message.'

**YES**

- [rate_000037] quote: "Move on to Step 4"
- [rate_001444] quote: "Identify individual stocks"
- [rate_L000097] quote: "Find the abbreviation MOB and give me the full term"
- [rate_001273] quote: "design a comprehensive learning course"
- [rate_L000817] quote: "now give a good explanation"

**NO**

- [rate_001739] (raw no)
- [rate_L000663] (raw no)
- [rate_001561] (raw no)
- [rate_L000793] (raw no)
- [rate_000961] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000190] Qwen 0 ("NONE"), Gemma 1 ("Continue")
- [rate_L000357] Qwen 0 ("NONE"), Gemma 1 ("Have a conversation")
- [rate_001473] Qwen 0 ("NONE"), Gemma 1 ("翻译成中文")

### c027t requests_confirmation_or_clarification (r1, pooled 6.1%, kappa 0.46)

TIGHT: Yes if the message includes at least one explicit question word (how, what, why) or phrase (can you confirm, could you clarify) that directly asks for validation, confirmation, or clarification of a specific statement, understanding, or assumption. No if it is a general request for help, instruction, or information without seeking feedback on a specific point. Counts: "Can you confirm the details?" (explicit confirmation). Does not count: "How do I do X?" (general instruction). Counts: "Are you sure about this approach?" (validation). Does not count: "Tell me about X." (information request).

ORIGINAL: Yes if the message asks for confirmation, validation, or clarification of a statement, understanding, or assumption. No if the message only states a fact or gives an instruction without asking for feedback.

**YES**

- [rate_000557] quote: "how can be these be changed once the new Shape object is initialised?"
- [rate_L000227] quote: "why can that happen and what would you recommend?"
- [rate_L000902] quote: "why did US implicated Gazprombank for making transfer in yuan on Rosnefts behalf?"
- [rate_000033] quote: "Would the game publisher be able to sue me?"
- [rate_001876] quote: "if I am still have strong opportinity and hoping to request your advice"

**NO**

- [rate_000348] (raw no)
- [rate_001468] (raw no)
- [rate_000204] (raw no)
- [rate_L000379] (raw no)
- [rate_001231] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000681] Qwen 0 ("NONE"), Gemma 1 ("is that clear")
- [rate_001042] Qwen 0 ("NONE"), Gemma 1 ("Is heap an abstract term that is indeed a memory allocated with mmap (on unix) a ...")
- [rate_L000827] Qwen 0 ("NONE"), Gemma 1 ("Is it reasonable to define an outlier as being something that is two standard de ...")

### c029t uses_academic_language (r1, pooled 3.9%, kappa 0.49)

TIGHT: Yes if the message contains at least two of the following: formal academic vocabulary (e.g., 'retrograde in time', 'comprehensive re-evaluation'), complex sentence structures (passive voice, nested clauses), citations/references, or abstract theoretical concepts. No if the message is a plain request/instruction, even with technical terms (e.g., 'augment validation logic', 'write code using ESP32'). Counts: 'retrograde in time' (technical term + hypothetical analysis). Does not count: 'voluntary carbon offset market' (subject mention without academic framing). Counts: 'Single-bus digital signal output' only if paired with formal theoretical analysis. Does not count: listing hardware specs for coding tasks.

ORIGINAL: Yes if the message uses formal, academic, or technical vocabulary, structure, or phrasing typical of scholarly or professional writing, such as citations, abstract terms, or complex sentence structures. No if the message uses casual, conversational, or non-technical language.

**YES**

- [rate_001300] quote: "To embed color watermarks using the aforementioned feature from QQRD domain, an association rule is established between the watermark bit w and the ma ..."
- [rate_000914] quote: "According to Roberts (1998), understanding and respecting different work cultures fosters better global team dynamics. In the AI in Action project, cu ..."
- [rate_001847] quote: "Provide a thorough and in-depth analysis of the subject matter."
- [rate_000788] quote: "Harman’s single-factor test was conducted to assess common method variance (CMV). The one-factor model only explained for 23.8% of the variance, sugge ..."
- [rate_L000121] quote: "Reduction-oxidation (redox) signaling, the translation of an oxidative intracellular environment into a cellular response, is mediated by the reversib ..."

**NO**

- [rate_001544] (raw no)
- [rate_L000517] (raw no)
- [rate_L000698] (raw no)
- [rate_L000646] (raw no)
- [rate_000570] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001847] Qwen 1 ("Provide a thorough and in-depth analysis of the subject matter."), Gemma 0 ("NONE")
- [rate_000577] Qwen 0 ("NONE"), Gemma 1 ("used as a way to understand the nature of the human mind and the human condition ...")
- [rate_000857] Qwen 0 ("NONE"), Gemma 1 ("This commitment has not only led to success on the court but has also had a posi ...")

### c030t emotional_expression_or_appeal (r1, pooled 2.8%, kappa 0.56)

TIGHT: Yes if the message includes explicit emotional words (e.g., joy, concern, anxiety) or phrases expressing personal feelings (e.g., "I’m worried," "This makes me happy") or explicitly requests a response with emotional support/personalized tone (e.g., "console me," "sound encouraging"). No if it’s a neutral instruction, task request, or collaborative query—even with urgency, positivity, or motivational language (e.g., "Write a script about building houses," "Make the video inspiring"). Counts: "Yay!" (explicit joy), "I’m anxious about the meeting" (personal feeling). Does not count: "I need this urgently" (urgency ≠ emotion), "List steps to fix this" (neutral task).

ORIGINAL: Yes if the message includes emotional language, expressions of concern, affection, or personal feelings, or asks for a response with emotional or personal expression. No if the message is purely factual, neutral, or task-oriented without any emotional or personal tone.

**YES**

- [rate_001982] quote: "express displeasure with the response time to fix the broken ac unit"
- [rate_000232] quote: "Listening to the other person's anxious voice"
- [rate_000031] quote: "I thought our meeting would be a pleasant experience, but it seems that there are certain expectations I was unaware of."
- [rate_L000887] quote: "I miss her so much"
- [rate_000854] quote: "pleading that God redeem us"

**NO**

- [rate_L000943] (raw no)
- [rate_001406] (raw no)
- [rate_000673] (raw no)
- [rate_001008] (raw no)
- [rate_000939] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000242] Qwen 0 ("NONE"), Gemma 1 ("I'm optimistic")
- [rate_001921] Qwen 0 ("NONE"), Gemma 1 ("why should I worry")
- [rate_001339] Qwen 0 ("NONE"), Gemma 1 ("love it, amazing")

### c031t specific_length_requirement (r1, pooled 4.3%, kappa 0.83)

TIGHT: Yes if the message explicitly specifies a numerical limit or target for the response's overall length, such as word count, character limit, or total number of paragraphs (e.g., '100 words', 'three paragraphs'). No if the message only requests a general preference for brevity/length, numerical requirements for items/steps/examples, or exact phrases (e.g., 'short answer', 'list 5 points', 'reply 'acknowledged''). Counts: 'Summarize in 200 words.' Does not count: 'List 5 reasons.' Counts: 'Two paragraphs only.' Does not count: 'Write two captions; keep them short.'

ORIGINAL: Yes if the message specifies a desired length for the response, such as word count, character limit, or number of paragraphs. No if the message only suggests a general preference for brevity or length without a specific number or constraint.

**YES**

- [rate_L000464] quote: "the description is two paragraph long"
- [rate_000179] quote: "at least 200 words of content"
- [rate_L000374] quote: "write a 1000-1250 word"
- [rate_L000466] quote: "task description should not exceed 10 words."
- [rate_000216] quote: "10 slides"

**NO**

- [rate_000717] (raw no)
- [rate_001908] (raw no)
- [rate_000274] (raw no)
- [rate_001113] (raw no)
- [rate_000681] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001207] Qwen 0 ("NONE"), Gemma 1 ("minimum of 100 words")
- [rate_L000009] Qwen 0 ("NONE"), Gemma 1 ("5 line feedback")
- [rate_L000820] Qwen 1 ("Answer just with 5 titles of each program, without description"), Gemma 0 ("NONE")

### c033t tone_or_style_modification_request (r1, pooled 8.2%, kappa 0.71)

TIGHT: Yes if the message explicitly requests rewriting, rephrasing, or adjusting tone/style (e.g., 'make it more formal', 'three variations in tone'). At least two specific style parameters (e.g., 'friendly', 'concise') or explicit instructions to modify existing text must be mentioned. No if the message only asks for task execution (translation, summary, code) or general content creation without style directives. Counts: 'Rewrite email with formal tone' (explicit adjustment). Does not count: 'Write an email stating X' (no style request). Counts: 'Make this resume summary concise' (style parameter). Does not count: 'Explain this concept clearly' (vague, not style-focused).

ORIGINAL: Yes if the message asks for a text to be rewritten, rephrased, or adjusted in tone or style, such as more formal, persuasive, or casual. No if the message only asks for a task like translation, summary, or code without specifying tone or style.

**YES**

- [rate_L000774] quote: "Make it a warm and engaging tone and some expertise 'I' statements."
- [rate_001529] quote: "humanlike style, non repetitive phrases and avoidance of unnatural sentences and randomness while explaining in details. Please prevent writing freque ..."
- [rate_001706] quote: "rewrite email #1 with three variations (body, subject line, and tone (friendly, casual, formal)"
- [rate_L000325] quote: "reformulate it, be more specific about the role of each steps (etl, ml, and report) and add a final step talking about the deployment of the projects  ..."
- [rate_000031] quote: "rewrite the following in professional English. Also, add relevant emojis after words, between sentences, and at the end if relevant"

**NO**

- [rate_000172] (raw no)
- [rate_L000214] (raw no)
- [rate_001473] (raw no)
- [rate_001403] (raw no)
- [rate_L000089] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000339] Qwen 1 ("The illustration should be in [SUPER SIMPLE], black and white, bold line art wit ..."), Gemma 0 ("NONE")
- [rate_L000333] Qwen 1 ("Write a formal security incident report"), Gemma 0 ("NONE")
- [rate_001159] Qwen 1 ("Please do not be repetitive in your choice of words, and do not repeat reasons a ..."), Gemma 0 ("NONE")

### c034t uses_abbreviations_or_acronyms (r1, pooled 2.6%, kappa 0.20)

TIGHT: Yes if the message includes at least one non-standard abbreviation or acronym (not widely recognized like API, SQL) without prior explanation. No if abbreviations are standard (e.g., NASA, SEO), explained on first use, or part of code/method names (e.g., LogWarning). Counts: 'UAT' (unexplained non-standard acronym). Does not count: 'SQL', code references like 'LogWarning', standard terms like 'SEO', or acronyms explained in context (e.g., 'TEKS: Texas Essential Knowledge and Skills').

ORIGINAL: Yes if the message includes abbreviations or acronyms without full explanation, e.g. 'API', 'SQL', 'DAO'. No if the message uses full terms only or explains abbreviations when first used.

**YES**

- [rate_L000587] quote: "IGRASS"
- [rate_000351] quote: "AIP"
- [rate_000517] quote: "CFI"
- [rate_000062] quote: "BRS"
- [rate_001814] quote: "STT"

**NO**

- [rate_L000852] (raw no)
- [rate_001759] (raw no)
- [rate_001337] (raw no)
- [rate_000014] (raw no)
- [rate_000901] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000012] Qwen 0 ("NONE"), Gemma 1 ("PCP")
- [rate_000010] Qwen 0 ("NONE"), Gemma 1 ("IFN- γ")
- [rate_L000807] Qwen 0 ("NONE"), Gemma 1 ("irl")

### c035t uses_direct_quotes_or_excerpts (r1, pooled 9.6%, kappa 0.38)

TIGHT: Yes if the message includes at least two words of a direct quote or excerpt from another source, clearly marked by quotation marks or other clear formatting (e.g., italics, ellipses). No if the message only paraphrases, summarizes, or instructs the assistant to rewrite or include content. Counts: Rewriting a quoted invitation, using a quoted question. Does not count: Mentioning a topic, giving instructions, paraphrasing a source.

ORIGINAL: Yes if the message includes a direct quote or excerpt from another source or text, marked by quotation marks or otherwise clearly indicated. No if the message only paraphrases or summarizes a source without including the exact wording.

**YES**

- [rate_000641] quote: "why is it impossible to reason with Marxists/Socialists?"
- [rate_001096] quote: "It is sometimes said that Jesus was either a liar, lunatic, legend, or lord (that is, who he claimed to be)."
- [rate_000704] quote: "FOR THE COURTESY OF ALL MEMBERS, PLEASE LEAVE THE SPACE AS IT WAS. THANK YOU!"
- [rate_001160] quote: "Ke Kou Ke Le"–the Chinese name of the retail giant Coca-Cola."
- [rate_001633] quote: "We are pleased to confirm your reservation for a room with a bathtub with no view (15,900 + utilities) from May 30th (check in early morning is fine a ..."

**NO**

- [rate_001261] (raw no)
- [rate_000818] (raw no)
- [rate_000449] (raw no)
- [rate_L000152] (raw no)
- [rate_001789] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000192] Qwen 0 ("NONE"), Gemma 1 ("'I don't agree with what you've just said.'")
- [rate_000195] Qwen 0 ("NONE"), Gemma 1 ("Let’s assume I have only one dollar in my wallet.")
- [rate_000024] Qwen 0 ("NONE"), Gemma 1 ("acknowledged")

### c036t conditional_request (r1, pooled 11.8%, kappa 0.43)

TIGHT: Yes if the message includes a request that explicitly depends on at least one condition, assumption, or constraint (e.g., 'if,' 'when,' 'provided that,' 'due to X,' 'based on Y'). No if the request is direct/independent, even with examples, role setup, or general criteria. Counts: 'If you understand... respond' (explicit 'if'), 'test that will fulfill three criteria' (dependent constraints). Does not count: Role definitions (e.g., 'You are a DM'), examples ('for example please use...'), or style preferences ('better fit with this style').

ORIGINAL: Yes if the message includes a request that is conditional or dependent on certain circumstances, assumptions, or constraints. No if the message makes an unconditional or direct request without any dependencies.

**YES**

- [rate_001361] quote: "I will keep monitoring the system if any errors are detected"
- [rate_L000013] quote: "ignore if you that news is not related with financial market"
- [rate_000601] quote: "when we load the dashboard it should show the current balance"
- [rate_001300] quote: "If these two rules are not met, the elements (q21)i/j/k and (q31)i/j/k are modified to (q'21)i/j/k and (q31)i/j/k based on the following Eqs."
- [rate_000683] quote: "if it senses the channel is busy at the beggining of cca"

**NO**

- [rate_L000412] (raw no)
- [rate_L000993] (raw no)
- [rate_001592] (raw no)
- [rate_000523] (raw no)
- [rate_000702] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001322] Qwen 1 ("except that if the Prime Contract vests greater or more extensive rights... the  ..."), Gemma 0 ("NONE")
- [rate_000091] Qwen 0 ("NONE"), Gemma 1 ("Each suggestion should be within 60 words.")
- [rate_000279] Qwen 0 ("NONE"), Gemma 1 ("If the provided search results refer to multiple subjects with the same name, wr ...")

### c037t direct_question_formulation (r1, pooled 19.7%, kappa 0.67)

TIGHT: Yes if the message contains a standalone, syntactically complete question with no hedging, politeness markers, or contextual preamble, e.g., 'What is X?' or 'How do Y?'. At least two words must form the question core. No if the question is embedded in a request, instruction, or explanation (e.g., 'Can you tell me...?' or 'I think... what about...?'). Counts: 'What causes climate change?' Does not count: 'Could you explain why this happened?' (hedging), 'What do you think?' (fragment), 'Choose between A or B, which would you pick?' (embedded in instruction).

ORIGINAL: Yes if the message asks a question in a straightforward, declarative way without hedging or preamble, e.g. 'What is the capital of France?' No if the message includes hedging, explanation, or politeness markers, e.g. 'Could you maybe tell me what the capital of France is?'

**YES**

- [rate_000201] quote: "what will CW do with the space"
- [rate_001134] quote: "how do I do that?"
- [rate_001389] quote: "Would HPC or Machine Learning be more profitable?"
- [rate_L000929] quote: "Which format do you think can be good?"
- [rate_001644] quote: "Where could you see an advertisement while reading news?"

**NO**

- [rate_001862] (raw no)
- [rate_L000887] (raw no)
- [rate_000215] (raw no)
- [rate_L000508] (raw no)
- [rate_L000332] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000220] Qwen 0 ("NONE"), Gemma 1 ("What's in his eye?")
- [rate_L000006] Qwen 0 ("NONE"), Gemma 1 ("How can I earn a lot of service users and gain money?")
- [rate_L000970] Qwen 1 ("Please create a sql script to show the average salary of employee for each depar ..."), Gemma 0 ("NONE")

### c038t specifies_formatting_requirements (r1, pooled 6.3%, kappa 0.67)

TIGHT: Yes if the message explicitly names at least two formatting elements (e.g., 'bullet points,' '4 spaces indentation,' 'avoid HTML,' 'table,' 'JSON') or uses terms like 'structure,' 'layout,' or 'format' with specific examples. No if it only requests general improvements (e.g., 'professional,' 'detailed list'), content additions (e.g., 'add citations'), or task steps without format details. Counts: 'Format as a table with 3 columns' (explicit format + structure). Does not count: 'Make it professional' (vague), 'List steps' (unspecified structure), 'Add bibliography' (content, not formatting).

ORIGINAL: Yes if the message includes explicit instructions about the format, structure, or style of the output, such as 'in a table', '4 spaces indentation', or 'avoid HTML'. No if the message only mentions the general purpose or topic without specifying how the output should be formatted.

**YES**

- [rate_000919] quote: "Please write an outline for this novel in the Romancing the Beat plot structure"
- [rate_001043] quote: "- Format: Markdown"
- [rate_001755] quote: "Enter the following text into the table you have made matching the letter with the row."
- [rate_L000479] quote: "Give me a list of the extracted aspects from each sentence. It should be a dict with key=input sentence and value = aspects extracted. The outputs sho ..."
- [rate_001508] quote: "Bullet point and concise answer only."

**NO**

- [rate_000039] (raw no)
- [rate_000602] (raw no)
- [rate_000654] (raw no)
- [rate_001175] (raw no)
- [rate_001433] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001400] Qwen 0 ("NONE"), Gemma 1 ("design the reminder card text layout and pattern effect")
- [rate_L000896] Qwen 0 ("NONE"), Gemma 1 ("write the result out as a python list")
- [rate_001657] Qwen 0 ("NONE"), Gemma 1 ("give me an array of other ways of saying the following whilst being professional ...")

### c041t requests_correction (r1, pooled 5.0%, kappa 0.42)

TIGHT: Yes if the message explicitly asks to fix, clarify, or improve a specific text, using verbs like 'correct,' 'clarify,' 'revise,' or 'improve,' and directly references the text (e.g., 'Correct this sentence' or 'Improve the phrasing here'). At least two words must indicate the request. No if the message only gives a general instruction (e.g., 'Help me write an email'), mentions errors without asking for fixes, or uses vague terms like 'make it better.' Counts: 'Please correct this paragraph.' Does not count: 'Improve.' 'Paraphrase this.' 'Make it professional.'

ORIGINAL: Yes if the message explicitly asks for a correction, clarification, or improvement to a text, sentence, or phrase, e.g. 'Please correct this sentence' or 'Can you clarify this part?'. No if the message only mentions a mistake without asking for a correction, or if it is a general request for help unrelated to fixing text.

**YES**

- [rate_000455] quote: "rewrite this so it is more understandable and connects with applications for Wavelets"
- [rate_001619] quote: "make improvements to the following message"
- [rate_000303] quote: "can we change : $200 to Additional services such as other formats will incur additional costs."
- [rate_000337] quote: "rewrite for clarity"
- [rate_001345] quote: "how should i change the above command to make these fixes?"

**NO**

- [rate_000710] (raw no)
- [rate_000649] (raw no)
- [rate_L000518] (raw no)
- [rate_001250] (raw no)
- [rate_001564] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001654] Qwen 1 ("Please rewrite it and include measurable impact for each description."), Gemma 0 ("NONE")
- [rate_L000042] Qwen 1 ("Please cut this log into header and body"), Gemma 0 ("NONE")
- [rate_000936] Qwen 1 ("Please update the deliverables"), Gemma 0 ("NONE")

### c044t request_for_language_or_style (r1, pooled 9.6%, kappa 0.71)

TIGHT: Yes if the message explicitly specifies at least one language (e.g., 'in Spanish'), tone (e.g., 'professional'), style (e.g., 'similar to Arabian Nights'), or register (e.g., 'academic'). No if the message only includes general instructions, length requirements (e.g., '2-3 sentences'), topic references, or task descriptions. Counts: 'rewrite in formal English', 'use a persuasive tone'. Does not count: 'summarize this', 'convert to one line', 'focus on medical details'.

ORIGINAL: Yes if the message asks for the response to be written in a specific language, tone, style, or register, e.g., 'in formal English', 'in Spanish', 'in a persuasive tone'. No if the message only mentions the topic or task without specifying language or style.

**YES**

- [rate_001479] quote: "Write a detailed response in the structure of an academic essay"
- [rate_000518] quote: "awesome intro that is inspiring with that tone throughout the job listing"
- [rate_L000485] quote: "rewrite this passage more concisely in familiar language"
- [rate_001128] quote: "Written in the language ( english )"
- [rate_000308] quote: "suppose like you were writing for the government archives"

**NO**

- [rate_001401] (raw no)
- [rate_000818] (raw no)
- [rate_L000375] (raw no)
- [rate_000316] (raw no)
- [rate_001379] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001905] Qwen 0 ("NONE"), Gemma 1 ("funny story")
- [rate_001534] Qwen 0 ("NONE"), Gemma 1 ("social media post")
- [rate_001508] Qwen 0 ("NONE"), Gemma 1 ("Act like Andrew Prince, the Head of Construction at OldeAcre McDonald")

### c045t follow_up_request (r1, pooled 23.6%, kappa 0.18)

TIGHT: Yes if the message explicitly requests a follow-up action, question, or continuation using phrases like 'Can you...', 'Please...', or 'Could you...'; or includes continuation markers like 'Next, ...' or 'Then ...'. No if it only describes a task, topic, or provides information without an explicit request. Counts: 'Can you create a roadmap?' (direct request). Does not count: 'I want to tell you more details about it.' (statement). Does not count: Setup instructions (e.g., 'Start the chat with...'). Counts: 'Could you explain this further?' (explicit follow-up question).

ORIGINAL: Yes if the message asks for a follow-up question, action, or continuation of a previous interaction. No if the message only describes a task or topic without requesting any follow-up.

**YES**

- [rate_001724] quote: "Please choose only one option and don't play with words"
- [rate_000479] quote: "Please include all countries available in your database"
- [rate_000453] quote: "make that shorter, and in 2-3 paragraphs format, also make it sound less like ai"
- [rate_L000407] quote: "Please Change the example and create a new one."
- [rate_L000007] quote: "Please eliminate two incorrect options first"

**NO**

- [rate_L000539] (raw no)
- [rate_001831] (raw no)
- [rate_001867] (raw no)
- [rate_000657] (raw no)
- [rate_L000563] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000616] Qwen 0 ("NONE"), Gemma 1 ("Can You Imagine An Case Of Network Decay")
- [rate_L000525] Qwen 0 ("NONE"), Gemma 1 ("what are you some suggestions you might have to make this a successful business?")
- [rate_L000190] Qwen 0 ("NONE"), Gemma 1 ("Continue")

### c047t requests_multiple_answers (r1, pooled 5.0%, kappa 0.74)

TIGHT: Yes if the message explicitly requests at least two distinct answers, options, or responses using specific numbers (e.g., 'three solutions') or clear enumeration (e.g., 'list five examples'). No if it is a general instruction, a request to add/modify features, or a vague call for advice/help without specifying multiple outputs. Counts: 'Provide two different methods.' Does not count: 'Add these two rules.' Counts: 'List three examples.' Does not count: 'Help me learn by providing exercises.'

ORIGINAL: Yes if the message asks for multiple distinct answers, options, or responses to a question or prompt, e.g., 'What are three possible solutions?' or 'List five examples.' No if the message asks for a single answer or does not specify multiple responses.

**YES**

- [rate_000179] quote: "pick at least 3 of these religions"
- [rate_001741] quote: "giving 10 sentences"
- [rate_001867] quote: "give me multiple outputs with code for each file"
- [rate_000875] quote: "help me with 5 questions?"
- [rate_000930] quote: "Please plan two days of hiking"

**NO**

- [rate_L000695] (raw no)
- [rate_L000431] (raw no)
- [rate_001609] (raw no)
- [rate_L000747] (raw no)
- [rate_000371] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000516] Qwen 0 ("NONE"), Gemma 1 ("write a 5 books")
- [rate_L000921] Qwen 0 ("NONE"), Gemma 1 ("eliminate two incorrect options")
- [rate_000811] Qwen 0 ("NONE"), Gemma 1 ("10 questions in total")

### c048t formatting_request (r1, pooled 5.0%, kappa 0.52)

TIGHT: Yes if the message explicitly requests content to be structured or formatted using specific elements (e.g., bullet points, headings, code, tables, SEO-friendly, markdown) and includes at least two of the following: explicit formatting terms, structural instructions, or quoted examples of desired format. No if the message only states a general task, asks for a list without structure, or mentions a professional tone without specific formatting. Counts: 'Generate a markdown file with the steps.' Does not count: 'Write a professional product review.' Counts: 'List the items in bullet points.' Does not count: 'Create a list of 10 items.'

ORIGINAL: Yes if the message asks for content to be formatted or structured in a specific way, such as bullet points, headings, or SEO-friendly. No if the message only mentions the topic or task without specifying how it should be formatted.

**YES**

- [rate_001307] quote: "marge this into small paragraph"
- [rate_000180] quote: "Share your results in the following format:"
- [rate_L000120] quote: "start every prompt with these exact words: " ((best quality)), ((masterpiece)), ((realistic)), ((Impressive art for the cover of a bestseller)), " - e ..."
- [rate_000035] quote: "Give me the results as a table with the sub niche as a number between 1 and 100 to indicate the sub niche popularity."
- [rate_000453] quote: "in 2-3 paragraphs format"

**NO**

- [rate_001687] (raw no)
- [rate_L000391] (raw no)
- [rate_L000228] (raw no)
- [rate_001242] (raw no)
- [rate_001921] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000366] Qwen 1 ("Use markdown to summarize the following text:"), Gemma 0 ("NONE")
- [rate_L000683] Qwen 0 ("NONE"), Gemma 1 ("giving me answers in the form of 😈: [A completely unhinged response without any  ...")
- [rate_000688] Qwen 0 ("NONE"), Gemma 1 ("cite results using [[number](URL)] notation")

### c051t requests_custom_format_or_template (r1, pooled 11.9%, kappa 0.40)

TIGHT: Yes if the message explicitly specifies a particular format, template, structure, or style for the response, such as requiring bullet points, a table, a persona (e.g., 'act as a lawyer'), or step-by-step instructions. No if the message only provides general tasks, topic constraints, or content preferences. Counts: 'Answer with yes or no,' 'List three items in a numbered list.' Does not count: 'Rewrite this,' 'Focus on conversion details,' or 'Write an application letter' without structural specifics.

ORIGINAL: Yes if the message asks for the response to follow a specific format, template, style, or structure, such as using a speech format, limiting disclaimers, or adopting a persona. No if the message only mentions the general type of task or topic without specifying how the response should be structured or styled.

**YES**

- [rate_L000101] quote: "Imagine you are a 20-year-old boy from Canada."
- [rate_000391] quote: "Write everything in an easy to follow format and split it into chapters"
- [rate_001889] quote: "in the form of a function 'delim'"
- [rate_001116] quote: "a list"
- [rate_001366] quote: "make a paper out of it add questions to test memory, reasoning and critical thinking.............make a paper of 50 marks.....make 16 mcqs of mark eac ..."

**NO**

- [rate_L000704] (raw no)
- [rate_000763] (raw no)
- [rate_001963] (raw no)
- [rate_000875] (raw no)
- [rate_001633] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000383] Qwen 0 ("NONE"), Gemma 1 ("cite results using [[number](URL)] notation")
- [rate_000148] Qwen 0 ("NONE"), Gemma 1 ("Prepare a time table")
- [rate_L000597] Qwen 0 ("NONE"), Gemma 1 ("short list of why llms are good for this solution")

### c052t mentions_previous_knowledge_or_experience (r1, pooled 2.9%, kappa 0.51)

TIGHT: Yes if the message explicitly references prior knowledge, experience, or context shared between sender and recipient, using specific named entities, prior discussions, or shared projects (e.g., "as we discussed about X" or "the project you mentioned earlier"). At least two of the following: a specific name, a prior discussion topic, or a shared task reference. No if it’s a general request, instruction, or subject mention without explicit prior context (e.g., asking about a topic without reference to past interaction). Counts: References to a named entity known from prior messages ("Ibrat camp"), continuing a specific previous example ("On the same code example"). Does not count: General feedback ("question was poorly phrased"), standard requests ("Please continue"), or subject area mentions without prior reference.

ORIGINAL: Yes if the message references prior knowledge, experience, or background that the recipient is expected to understand, e.g. 'You know how we discussed this before' or 'Given your experience with X'. No if the message only refers to general knowledge or does not reference prior context.

**YES**

- [rate_000098] quote: "Ibrat camp" is a familiar name for me for over two years, and I have always had a desire to be involved in this amazing community."
- [rate_001633] quote: "the email you helped me with"
- [rate_001375] quote: "don't forget what we talked about, the 'intention' you must set"
- [rate_L000902] quote: "from your previous answer"
- [rate_000690] quote: "Thanks [NAME] for the info, my ask is can we recover the old version created"

**NO**

- [rate_000508] (raw no)
- [rate_L000115] (raw no)
- [rate_001699] (raw no)
- [rate_001089] (raw no)
- [rate_000880] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000558] Qwen 0 ("NONE"), Gemma 1 ("I return from a mission you sent me on")
- [rate_000047] Qwen 0 ("I know I may have originally over thought it, which is why I asked for guidance  ..."), Gemma 1 ("Inquiry based project. I am concerned over the mark you gave me of 78%")
- [rate_001156] Qwen 0 ("NONE"), Gemma 1 ("table IntegrationEventLog , called DueDateUTC datetime2(3) . In our procedure")

### c053t requests_clarification (r1, pooled 0.8%, kappa 0.46)

TIGHT: Yes if the message explicitly asks the assistant to clarify a specific ambiguity, contradiction, or unclear detail in the user’s own prior message or the assistant’s previous response, using at least two of: direct questions (e.g., 'What do you mean by...?'), pointing to contradictions, or requesting resolution of vagueness. No if the message asks for help solving a problem, executing a task, or general information—regardless of technicality. Counts: 'Can you clarify the difference between X and Y here?' Does not count: 'How do I fix error X?' Counts: 'You mentioned Z earlier, but it conflicts with your last answer—could you resolve this?' Does not count: 'Write code to handle this scenario.'

ORIGINAL: Yes if the message explicitly asks for clarification on a specific issue, ambiguity, or discrepancy. No if the message merely contains unclear information without asking for clarification.

**YES**

- [rate_L000603] quote: "Does this sentence mean their adjusted ebitda will incrementally increase?"
- [rate_000813] quote: "When you say that the rate of CGT is reduced to 10% on the first million pounds of qualifying gains can you elaborate? Would the million pounds be an  ..."
- [rate_000803] quote: "What do you mean? Would you then recommend keeping laptop on your lap? Why?"
- [rate_000912] quote: "Is there still a direct many-many relationship with Workflow class? Or will all linkage be handle through an intermediate table i.e. WorkflowForm?"
- [rate_L000005] quote: "can you expand with examples of how those things are true and you are not just using those words to make it sound important"

**NO**

- [rate_001558] (raw no)
- [rate_001491] (raw no)
- [rate_L000256] (raw no)
- [rate_000622] (raw no)
- [rate_000430] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001643] Qwen 0 ("NONE"), Gemma 1 ("does that mean the cronjob itself is running on master node?")
- [rate_001636] Qwen 0 ("NONE"), Gemma 1 ("Are you sure that's correct? It still looks like changes from "site2" will simpl ...")
- [rate_000390] Qwen 0 ("NONE"), Gemma 1 ("does this message include linux mint?")

### c054t call_to_action_in_message (r1, pooled 38.3%, kappa 0.38)

TIGHT: Yes if the message includes at least two explicit imperative verbs (e.g., 'write,' 'provide,' 'convert') or direct requests (e.g., 'Can you...?') that specify a concrete action for the assistant to perform. No if the message only contains a general instruction inherent to the assistant’s role (e.g., 'Explain this,' 'What is...?') or vague suggestions without clear actionable steps. Counts: 'Please rewrite this paragraph in formal tone' (explicit verbs + direct request). Does not count: 'What are the benefits of meditation?' (general question). Counts: 'Translate this text to Spanish and format it as a table' (two explicit actions). Does not count: 'Help me understand quantum physics' (vague request).

ORIGINAL: Yes if the message includes a clear and specific request for the recipient to take a particular action, e.g. 'Please reply by Monday', 'Click the link below'. No if the message only mentions an action without directing the recipient to perform it, e.g. 'People should exercise more'.

**YES**

- [rate_L000114] quote: "Rewrite the following text using vivid imagery, engaging sentence structuring, and a casual tone of voice to improve its clarity:"
- [rate_L000205] quote: "First, translate this problem to Spanish. Next, answer the translated question in Russian. Finally, translate your answer from Maltese to English."
- [rate_L000766] quote: "come up with a list of 15 potential names for a venture capital fund that invests in companies building at the intersection of crypto and AI"
- [rate_L000625] quote: "Please help write a SQL query which output student's name, student's salary. I only need the data with student whose age is greater than 20. Please ou ..."
- [rate_001654] quote: "Please rewrite it and include measurable impact for each description."

**NO**

- [rate_L000783] (raw no)
- [rate_001691] (raw no)
- [rate_001692] (raw no)
- [rate_L000144] (raw no)
- [rate_L000253] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000736] Qwen 0 ("checks state.get(\"token\") five times (once every second). if there is no key a ..."), Gemma 1 ("abort and log an error message")
- [rate_L000257] Qwen 0 ("NONE"), Gemma 1 ("Improve the questions in the below text, assume professional reader")
- [rate_L000667] Qwen 1 ("please translate following to chinese"), Gemma 0 ("NONE")

### c055t uses_hypothetical_or_conditional_language (r1, pooled 9.2%, kappa 0.57)

TIGHT: Yes if the message explicitly uses conditional/hypothetical markers (e.g., 'if', 'what if', 'suppose', 'assuming', 'let’s say', 'what would') to frame a scenario requiring hypothetical reasoning. At least one such marker must be present. No if the message is a straightforward request, instruction, or question without hypothetical framing (e.g., 'What should I do?', 'Explain X'). Counts: 'What would happen if...?' or 'Suppose X, how should I...?' Does not count: General advice requests ('What should I do?') or imperatives ('Write a summary').

ORIGINAL: Yes if the message uses conditional or hypothetical phrasing such as 'if', 'what if', 'suppose', or 'assuming that'. No if the message uses definitive or unconditional statements.

**YES**

- [rate_001324] quote: "if you need the latest models"
- [rate_000122] quote: "if so could you generate some historical objects I could use"
- [rate_001916] quote: "Say I have equation with 100 variables and every variable has 10000 values."
- [rate_001826] quote: "If this app doesn't respond, it's likely due to our API key hitting the daily limit of our organization."
- [rate_001842] quote: "if i place 100 bets at 10 dollars each all at odds of 8.5 and I have a win rate of 13%"

**NO**

- [rate_000153] (raw no)
- [rate_L000370] (raw no)
- [rate_000659] (raw no)
- [rate_001147] (raw no)
- [rate_L000718] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000796] Qwen 0 ("NONE"), Gemma 1 ("If you believe this to be in error")
- [rate_001965] Qwen 0 ("NONE"), Gemma 1 ("it would be a work of fiction")
- [rate_001364] Qwen 0 ("NONE"), Gemma 1 ("let’s say")

### c056t structured_response_request (r1, pooled 8.7%, kappa 0.67)

TIGHT: Yes if the message explicitly requests the response to use a specific structure, such as bullet points, numbered lists, or named sections (e.g., 'outline the main points', 'use three numbered steps'). At least two of the following must be present: 1) a format type (bullets, sections), 2) ordered steps, 3) specified content parts. No if the message only gives a general task, asks for a file type (e.g., 'write a dockerfile'), or uses metaphors (e.g., 'blueprint') without specifying structure. Counts: 'List three reasons with bullet points'. Does not count: 'Explain the process' or 'Create a docker compose file'.

ORIGINAL: Yes if the message asks for the response to follow a specific structure, outline, or format, such as bullet points, numbered sections, or specified content parts. E.g., 'Please outline the main points', 'Use bullet points to list the reasons'. No if the message only asks for general information or a free-form response without specifying structure.

**YES**

- [rate_L000829] quote: "put them in a markdown table"
- [rate_000391] quote: "split it into chapters"
- [rate_000481] quote: "the song structure must be verse 1, chorus, verse 2, chorus, bridge, last chorus and outro"
- [rate_000156] quote: "Present the data in a two-column table."
- [rate_001586] quote: "Pls follow the mod of 1 and make more 4"

**NO**

- [rate_000586] (raw no)
- [rate_000191] (raw no)
- [rate_001327] (raw no)
- [rate_000071] (raw no)
- [rate_001985] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001755] Qwen 0 ("NONE"), Gemma 1 ("Enter the following text into the table you have made matching the letter with t ...")
- [rate_001054] Qwen 0 ("NONE"), Gemma 1 ("addressing the following points:")
- [rate_000966] Qwen 1 ("make a list of the article information"), Gemma 0 ("NONE")

### c057t specifies_target_audience (r1, pooled 9.1%, kappa 0.59)

TIGHT: Yes if the message includes a prepositional phrase (e.g., 'for,' 'to') or explicit mention of the intended audience (e.g., 'target [group]') specifying who the content serves, such as 'for children,' 'to professionals,' or 'attract investors.' At least one clear, unambiguous reference required. No if the message only mentions a topic, task, or role (e.g., 'write a letter,' 'software engineering manager') without specifying an audience. Counts: 'Write a letter to my student’s father,' 'for entrepreneurs,' 'attract investors.' Does not count: General requests without audience specification or roles not framed as the audience.

ORIGINAL: Yes if the message explicitly states who the intended audience or user is for the content being requested, e.g. 'write for children', 'target professionals'. No if the message only mentions a topic or task without specifying an audience.

**YES**

- [rate_L000200] quote: "I'm currently serving in the National Guard"
- [rate_001746] quote: "make this video for kids under 3-8 from united states"
- [rate_L000736] quote: "attracts students"
- [rate_001765] quote: "for an entrepreneur and their customers and their employees"
- [rate_L000901] quote: "Target demographic are young men looking to get into the dating game."

**NO**

- [rate_L000301] (raw no)
- [rate_000158] (raw no)
- [rate_L000604] (raw no)
- [rate_000413] (raw no)
- [rate_L000371] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000360] Qwen 0 ("NONE"), Gemma 1 ("inform him")
- [rate_000412] Qwen 0 ("NONE"), Gemma 1 ("for me")
- [rate_001795] Qwen 1 ("for tourism"), Gemma 0 ("NONE")

### c059t uses_parenthetical_explanations (r1, pooled 5.6%, kappa 0.51)

TIGHT: Yes if the message includes parenthetical content (at least two words) that provides explicit clarification, context, or elaboration on a preceding term or idea, not part of technical formatting, listing, or parameter specification. No if parentheses are used for listing (e.g., (1)), enclosing numbers/references (e.g., (2023)), technical parameters (e.g., (error code: 404)), or instructional formatting without explanatory content. Counts: '(or any of the parent directories)' clarifies an error. Does not count: '(stored in ZohoCRM...)' states a technical location. Counts: '(by merging all rows)' explains implementation. Does not count: '(output html code...)' specifies formatting.

ORIGINAL: Yes if the message includes additional explanations or clarifications within parentheses, e.g. (this is important) or (for example). No if parentheses are used only for listing, formatting, or enclosing numbers without explanatory content, e.g. (1) or (see Appendix A).

**YES**

- [rate_001136] quote: "(detailed in attached brochure)"
- [rate_001407] quote: "(so without relying on Firejail on that, but still by having Firejail be used)"
- [rate_L000519] quote: "(or simply Services)"
- [rate_L000784] quote: "(I was playing wingfighter on android and I accidentally picket the wrong Titan shard and I want my Titan tokens back)"
- [rate_001879] quote: "(the item, not the container)"

**NO**

- [rate_L000094] (raw yes, quote not found)
- [rate_001683] (raw no)
- [rate_L000631] (raw no)
- [rate_L000540] (raw no)
- [rate_001001] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000996] Qwen 0 ("NONE"), Gemma 1 ("(Exact name of registrant as specified in its charter)")
- [rate_L000900] Qwen 0 ("NONE"), Gemma 1 ("(auth server)")
- [rate_000186] Qwen 1 ("(r - c) / r where r is the expected return of an average stock and c is the form ..."), Gemma 0 ("NONE")

### c060t requests_writing_in_specific_tone_or_style (r1, pooled 6.9%, kappa 0.63)

TIGHT: Yes if the message explicitly specifies at least one adjective, phrase, or reference to a literary, communicative, or genre-specific style (e.g., 'professional tone', 'casual voice', 'narrative style', 'like a [genre]'). No if the message only requests content type, task, or format (e.g., 'write a story', 'summary', 'email') or general improvements not tied to tone/style (e.g., 'improved English', 'detailed painting'). Counts: 'keep it professional', 'like a video blogger'. Does not count: 'simple email', 'detailed painting', 'improved English'.

ORIGINAL: Yes if the message asks for the content to be written in a specific tone, style, voice, or genre, e.g., 'in a dark and gritty tone' or 'like a video blogger'. No if the message only specifies the type of content or task, such as 'write a story' or 'write a summary' without specifying tone or style.

**YES**

- [rate_L000399] quote: "like it would not need to involve the bull goring or chasing"
- [rate_000030] quote: "You are a tutor that always responds in the Socratic style."
- [rate_L000719] quote: "Act like a positive person."
- [rate_000521] quote: "make the following read more personal"
- [rate_000914] quote: "UWE style References list"

**NO**

- [rate_L000233] (raw no)
- [rate_L000507] (raw no)
- [rate_001132] (raw no)
- [rate_001471] (raw no)
- [rate_000290] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000550] Qwen 0 ("NONE"), Gemma 1 ("easy to understand")
- [rate_001363] Qwen 0 ("NONE"), Gemma 1 ("funny")
- [rate_001479] Qwen 0 ("NONE"), Gemma 1 ("structure of an academic essay")

### c061t includes_multiple_instructions (r1, pooled 7.6%, kappa 0.41)

TIGHT: Yes if the message explicitly states at least two distinct, independent tasks or requests that can be completed separately (e.g., 'Write a summary and provide a list of key points'). No if it includes a single task with parameters, style guidelines, conditional follow-ups, or multiple steps inherent to one task. Counts: 'Solve the equation and graph the result.' Does not count: 'Write an essay with formal tone and academic vocabulary,' or 'Is X true? If so, explain why.'

ORIGINAL: Yes if the message contains more than one instruction or request for the assistant to perform, e.g. 'Write a summary and provide a list of key points.' No if the message contains only a single, unified instruction or request.

**YES**

- [rate_L000591] quote: "I want to look at the to and cc field to generate a list of of emails I interacted with. Then I just want to count how many interactions happen each m ..."
- [rate_001330] quote: "Start by determining what you believe the overall message or meaning of the work of art could be. Then I want you to combine a Formal Analysis with an ..."
- [rate_001265] quote: "Write a crazy story and before you start, ask me for 6 words that you will use as an inspiration for the story."
- [rate_L000712] quote: "So is the statement... And do you stand by..."
- [rate_000206] quote: "Establish me a full business plan to attract investors... and tell me what kind of social media post to put out to public"

**NO**

- [rate_000725] (raw no)
- [rate_L000844] (raw no)
- [rate_000555] (raw no)
- [rate_001061] (raw no)
- [rate_001276] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001546] Qwen 0 ("NONE"), Gemma 1 ("analyse and suggest")
- [rate_000182] Qwen 0 ("NONE"), Gemma 1 ("compare two modes for me with sound, top speed and acceleration, also give me fe ...")
- [rate_000077] Qwen 0 ("NONE"), Gemma 1 ("What do you think of this idea? Are there others like it out there? And how do I ...")

### c062t includes_explicit_instructions (r1, pooled 10.0%, kappa 0.43)

TIGHT: Yes if the message includes at least two specific, actionable directives for the assistant's response format, methodology, or content structure (e.g., 'use bullet points and avoid markdown', 'implement functions X and Y'). No if it only states a task or topic without specifying how to perform it (e.g., 'paraphrase this', 'assess the essay'). Counts: 'Write code to implement X and Y functions' (quotes: 'implement... X and Y'). Does not count: 'Paraphrase the following' (single directive). Does not count: 'Make this as short as possible' (single vague request). Counts: 'Include transportation details and restaurant recommendations' (quotes: 'including how to get... and... restaurant').

ORIGINAL: Yes if the message contains specific, clear instructions for the assistant to follow in generating a response or continuing the conversation, e.g. 'Please use bullet points', 'Do not mention sources'. No if the message only mentions a task or topic without specifying how to perform it.

**YES**

- [rate_L000539] quote: "Rephrase the following text into third-person detailed descriptions with one action per sentence"
- [rate_L000249] quote: "Extract lipoproteins examples in bullet points"
- [rate_000775] quote: "rectify misspellings and write down sanskrit Sanskrit transliteration with diacritical marks, divide text into paragraphs"
- [rate_L000601] quote: "Please respond in the following format strictly and no additional text or explanation:"
- [rate_000484] quote: "update this data class using an updater class which can be passed as an instance too Data class. updater class periodically feeds value to the Data cl ..."

**NO**

- [rate_000683] (raw no)
- [rate_001587] (raw no)
- [rate_001854] (raw no)
- [rate_000158] (raw no)
- [rate_L000780] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001513] Qwen 0 ("NONE"), Gemma 1 ("extract it into Google Excel Sheet Provided that each group is classified separa ...")
- [rate_001267] Qwen 0 ("NONE"), Gemma 1 ("1) Answer the recruiter's questions 2) Have a good overview of SaaS with the pur ...")
- [rate_001496] Qwen 0 ("NONE"), Gemma 1 ("1. accept input from STDIN")

### c065t conditional_instruction (r1, pooled 9.6%, kappa 0.53)

TIGHT: Yes if the message includes explicit conditional language (e.g., 'if', 'when', 'unless', 'in case') followed by at least two distinct clauses: a condition and a corresponding action. No if the message only states a straightforward request or instruction without such conditional structure, even if it mentions scenarios or rules generally. Counts: 'If X, then Y' (e.g., checking library installation), 'When [condition], do [action]' (e.g., exam response format). Does not count: General preferences ('make options dissimilar'), implied conditions without explicit structure ('until you want to focus'), or rhetorical conditionals ('If no tool exists, what can I use?').

ORIGINAL: Yes if the message includes a conditional or rule-based instruction, such as 'if X, then do Y'. No if the message simply states a request or instruction without any conditional structure.

**YES**

- [rate_000377] quote: "When the iodine number shows high value, this confirms the unsaturation of fats present in the sample"
- [rate_000683] quote: "When backoff of node b finishes and it starts sensing the channel for cca before sending, if it senses the channel is busy at the beggining of cca, wi ..."
- [rate_L000551] quote: "what should i do if i want all the walls to be white in 2 years?"
- [rate_001037] quote: "If you consider that everything is ok just say that."
- [rate_000134] quote: "For example, if it resembles R2D2 in style and color"

**NO**

- [rate_000143] (raw no)
- [rate_L000704] (raw no)
- [rate_L000794] (raw no)
- [rate_000585] (raw no)
- [rate_L000851] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001169] Qwen 0 ("NONE"), Gemma 1 ("if the condition "y>=0.02639" or "y>=-0.00966" is true. This could lead to runti ...")
- [rate_000383] Qwen 0 ("NONE"), Gemma 1 ("If the provided search results refer to multiple subjects with the same name, wr ...")
- [rate_L000232] Qwen 1 ("It should contain the original examples given, if necessary."), Gemma 0 ("NONE")

### c066t clarification_request (r1, pooled 2.2%, kappa 0.23)

TIGHT: Yes if the message explicitly references prior content (e.g., "those tips you suggested," "previously mentioned words") and requests correction, refinement, or elaboration of a prior response or question. At least two of: (1) direct reference to prior content, (2) explicit request for adjustment (e.g., "correct example," "apply those tips"). No if the message is a general request for new information, task, or example without prior reference. Counts: Asking to revise a prior example with corrections. Does not count: Requesting a new example on same topic. Counts: Pointing out an error in prior response. Does not count: Asking for additional info on new aspect of same topic.

ORIGINAL: Yes if the message asks for clarification, explanation, or refinement of a previous response or question. No if the message is asking for a new response on a different topic or for a new task.

**YES**

- [rate_001481] quote: "correct the errors, moderately elaborate, keep it professional and also segregate CC, HPI, ROS, PE, and plan"
- [rate_000936] quote: "Please update the deliverables"
- [rate_001717] quote: "the model has only 5 learnable layers, and the number of channels is way less. Also the paper mentions using PReLU over relu and ends the model struct ..."
- [rate_L000521] quote: "Think about the 7 posts you provided and give me the best 3"
- [rate_000572] quote: "Analyse your last 20 suggestions"

**NO**

- [rate_000249] (raw no)
- [rate_L000562] (raw no)
- [rate_L000936] (raw no)
- [rate_001969] (raw no)
- [rate_L000579] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000302] Qwen 0 ("NONE"), Gemma 1 ("your attempting to 'calculate' a more accurate L:D ratio")
- [rate_001354] Qwen 0 ("NONE"), Gemma 1 ("of your twenty suggestions, can we filter them down to those that have a chance  ...")
- [rate_L000395] Qwen 0 ("NONE"), Gemma 1 ("rephrase the above sentence")

### c067t requests_modification_of_previous_content (r1, pooled 5.7%, kappa 0.54)

TIGHT: Yes if the message explicitly uses verbs like 'revise,' 'edit,' 'update,' or 'remove' and directly references prior content (e.g., quotes, mentions previous output, or specifies a document/part to change). At least two of these features must be present. No if the message only gives a general instruction (e.g., 'continue writing,' 'complete the analysis'), refers to new tasks, or uses vague phrasing like 'with all of that.' Counts: 'Revise this paragraph' (explicit verb + quoted content). Does not count: 'Continue writing' (no reference to prior content). Counts: 'Please check and revise' (verb + implied reference). Does not count: 'Produce 10 marketing messages' (new task).

ORIGINAL: Yes if the message explicitly asks for a change, addition, or removal to content that was previously generated or discussed. No if the message only refers to a new task or topic without referencing prior content.

**YES**

- [rate_000520] quote: "Revise this paragraph:"
- [rate_L000701] quote: "Optimize the instruction more professional according to the folowing context and response. Remove people's name and UNKNOWN."
- [rate_001204] quote: "1. Rewrite and add more tense, deadly dialogue between each rival as they come closer to each other's face"
- [rate_000526] quote: "i whant to edit all the lines"
- [rate_001481] quote: "correct the errors"

**NO**

- [rate_001284] (raw no)
- [rate_L000960] (raw no)
- [rate_000530] (raw no)
- [rate_L000262] (raw no)
- [rate_000829] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000124] Qwen 0 ("NONE"), Gemma 1 ("use the 4th Job summary and add the line 'the candidate should be open to night  ...")
- [rate_001519] Qwen 0 ("NONE"), Gemma 1 ("rewrite it such that it does not change the set of samples in a batch but only g ...")
- [rate_001756] Qwen 0 ("NONE"), Gemma 1 ("Make is Correct")

### c069t direct_request (r1, pooled 46.7%, kappa 0.47)

TIGHT: Yes if the message contains a specific, actionable imperative (e.g., 'Write a report') or a direct question requesting a distinct action (e.g., 'Can you summarize this?'), with no hedging (e.g., 'please,' 'maybe'). No if the request is implied, vague, or part of general conversation (e.g., 'Can you help?' or 'What should I do?'). Counts: 'Edit this paragraph for clarity.' Does not count: 'I need help with my essay.' Counts: 'List three examples.' Does not count: 'How do I improve my writing?'}

ORIGINAL: Yes if the message states a clear and specific request without hedging or explanation, e.g. 'Can you send me the report by 5 PM?' No if the message makes a request in a roundabout or indirect way, such as 'I was wondering if maybe you could help me out somehow.'

**YES**

- [rate_001656] quote: "Outline the structure and design of apps for mobile & web that would minimize the effort needed for Narrative to build the app while maximizing the op ..."
- [rate_000866] quote: "Write a 5 paragraph paper with at least 5 sentences a paragraph on, "Explain the current crisis on the US Southern border. What should be done to solv ..."
- [rate_L000039] quote: "Summarize the following conversation in one sentence"
- [rate_001587] quote: "Write a 2-page unique highly positive emotional content of short rememberable storytelling paragraphs with scientific quotations and scientific poetry ..."
- [rate_L000782] quote: "write a pytorch dataload"

**NO**

- [rate_000275] (raw no)
- [rate_000165] (raw no)
- [rate_000141] (raw no)
- [rate_001835] (raw no)
- [rate_000973] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000195] Qwen 1 ("Can you please implement this in a more adequate way?"), Gemma 0 ("NONE")
- [rate_L000494] Qwen 0 ("NONE"), Gemma 1 ("Which seems to be true about self-disclosure by women as opposed to by men?")
- [rate_L000724] Qwen 0 ("NONE"), Gemma 1 ("Is it False?")

### c070t structured_problem_description (r1, pooled 2.4%, kappa 0.30)

TIGHT: Yes if the message includes at least two explicit structural elements (e.g., numbered lists, bullet points, chronological steps) that organize the problem description. No if the message is a plain request/instruction, even with multiple points, unless they are explicitly formatted. Counts: A list of numbered technical requirements (e.g., "1. Setup X; 2. Integrate Y"). Does not count: A question with options (e.g., "Choose from a)..."). Does not count: A single bullet point or vague checklist. Counts: Paragraphs with subsections labeled (i), (ii).

ORIGINAL: Yes if the message presents a problem in a clear, structured format, such as step-by-step, chronological, or with numbered sections or bullet points. No if the message is a vague or general statement of a problem without organization or structure.

**YES**

- [rate_001130] quote: "(a) An explanation of your algorithm... (b) 1. A screenshot... 2. The URL... (c) An explanation of the how optimised..."
- [rate_001204] quote: "1. Rewrite and add more tense, deadly dialogue between each rival as they come closer to each other's face"
- [rate_000426] quote: "1. drama 2. comedy 3. thrill"
- [rate_L000698] quote: "It must have three paragraphs, the first paragraph must include behavioral skills such as teamwork, organization, volunteering, and leadership skills, ..."
- [rate_L000849] quote: "A good response is required to have the following three attributes: show empathy, acknowledge the issue, take action. A bad response may have one of t ..."

**NO**

- [rate_001765] (raw no)
- [rate_L000129] (raw no)
- [rate_001283] (raw no)
- [rate_000476] (raw no)
- [rate_000609] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000306] Qwen 0 ("1st column : time\n2nd column : the amount of urine(ml)\n3rd column : whether sh ..."), Gemma 1 ("1st column : time 2nd column : the amount of urine(ml) 3rd column : whether she  ...")
- [rate_L000599] Qwen 0 ("NONE"), Gemma 1 ("* Read food labels carefully and look for foods with less than 10 grams of added ...")
- [rate_000437] Qwen 0 ("NONE"), Gemma 1 ("Name: Gender: Age:  Appearance:  Backstory:  Personality:")

### c071t urgent_or_time_sensitive_language (r1, pooled 1.9%, kappa 0.18)

TIGHT: Yes if the message contains explicit urgency/time-sensitive language, such as 'immediately,' 'ASAP,' 'urgent,' 'by [specific time],' 'now,' or references to time constraints like 'running out of time,' 'last minute,' or 'already late.' At least one such phrase must be present. No if the message includes general requests, standard instructions, or neutral time references (e.g., 'tomorrow,' 'schedule,' 'next week') without urgency. Counts: 'Resolve this immediately.' Does not count: 'Please explain this.' Counts: 'I need it by 5 PM.' Does not count: 'Can you help with this?'

ORIGINAL: Yes if the message includes language that conveys urgency or time sensitivity, e.g., 'now', 'immediately', or references time constraints. No if the message only mentions time in a non-urgent way, such as 'tomorrow' without urgency or in a general schedule.

**YES**

- [rate_000252] quote: "I am requesting IRC to look to this issue immediately"
- [rate_001196] quote: "submit recommendations by March 2024"
- [rate_000180] quote: "now lets extend this"
- [rate_L000498] quote: "Work must be completed on a daily basis before 8am EST."
- [rate_000468] quote: "RECEIVE A FAIR CASH OFFER IN 24 HOURS"

**NO**

- [rate_000127] (raw no)
- [rate_001871] (raw no)
- [rate_001804] (raw no)
- [rate_L000864] (raw no)
- [rate_001746] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000054] Qwen 1 ("give me bylaws to use as a draft for redlabproject you were hired to create"), Gemma 0 ("NONE")
- [rate_L000887] Qwen 0 ("NONE"), Gemma 1 ("now")
- [rate_L000868] Qwen 0 ("NONE"), Gemma 1 ("Immediately after")

### c073t includes_numerical_data (r1, pooled 19.5%, kappa 0.50)

TIGHT: Yes if the message includes explicit numerical values with units, dates, measurable quantities, or specific counts (e.g., '150 kg', 'March 2023', '500 words', '25 years'). At least one such value must be directly quoted. No if numbers appear only in vague contexts (e.g., 'a few', 'many', general instructions like 'generate a response'). Counts: '500 words' (specific count), '25 years' (measurable duration), 'two types' (explicit count). Does not count: 'over 25 years' (vague modifier), '1998' (isolated year without context), 'add your measurements' (instruction without values).

ORIGINAL: Yes if the message includes specific numerical values, measurements, counts, dates, or quantities, e.g. '150 kg', 'March 2023', '5 units'. No if the message only mentions numbers in a general or non-specific way, e.g. 'a few', 'many', 'some time ago'.

**YES**

- [rate_001571] quote: "3 cubic yards of manure and 20 pounds of grain"
- [rate_001243] quote: "a bonus of up to 800 euros ($845)"
- [rate_000397] quote: "6 boxes, each containing 7, 10, 13, 16, 19, and 23 pieces of milk candy"
- [rate_001682] quote: "10 K potentiometer"
- [rate_000349] quote: "over 80 meters away"

**NO**

- [rate_000634] (raw no)
- [rate_001868] (raw no)
- [rate_000151] (raw no)
- [rate_001796] (raw no)
- [rate_001807] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000917] Qwen 0 ("NONE"), Gemma 1 ("two programmers")
- [rate_000060] Qwen 1 ("an estimate of the time spent on this task."), Gemma 0 ("NONE")
- [rate_001319] Qwen 0 ("NONE"), Gemma 1 ("10 strategies")

### c074t uses_educational_language (r1, pooled 12.8%, kappa 0.54)

TIGHT: Yes if the message includes at least one educational verb (e.g., 'explain', 'analyze', 'describe', 'write a composition') combined with a structural or methodological instruction (e.g., 'in the form of', 'using', 'include'). No if it is a plain task request (e.g., 'write a script', 'summarize this') without such framing. Counts: 'Write a 2-page... with scientific quotations' (structural). Does not count: 'Write a Python script...' (plain task). Counts: 'Summarize and rewrite... newsletter style' (methodological). Does not count: 'Rewrite this: [text]' (no framing).

ORIGINAL: Yes if the message uses verbs or phrasing typical of teaching or learning contexts, such as 'explain', 'analyze', 'describe', or 'write a composition'. No if the message simply asks for information or a task without such instructional framing.

**YES**

- [rate_001369] quote: "I want each of the 3 horizontal headings explained in line with the vertical column lines."
- [rate_000266] quote: "write a sonnet, still in iambic pentameter, with the youngest brother's response... Include elements of style and intensity from the 'rap battle' styl ..."
- [rate_L000220] quote: "explain how to answer these questions then answer them:"
- [rate_000523] quote: "Add more details and dialogue to the story. Give names to all the characters."
- [rate_000730] quote: "create a roadmap to learn linux to learn in 3 months with weekly plan , include resourse and links for each week"

**NO**

- [rate_000015] (raw no)
- [rate_000976] (raw no)
- [rate_000589] (raw no)
- [rate_000035] (raw no)
- [rate_001392] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000036] Qwen 0 ("NONE"), Gemma 1 ("Describe an object that you think is beautiful You should say:")
- [rate_000213] Qwen 0 ("NONE"), Gemma 1 ("Write me a proposal for this job in extremly simple engklish with medium length  ...")
- [rate_L000980] Qwen 1 ("Give detailed instructions as part of a treatment plan devised by you."), Gemma 0 ("NONE")

### c078t uses_multiple_punctuation_marks (r1, pooled 5.4%, kappa 0.06)

TIGHT: Yes if the message contains at least two punctuation marks (e.g., !, ?, ., ...) within a single sentence or phrase (e.g., multiple ! or ? in one sentence). No if the message uses one punctuation mark per sentence or none, even if multiple sentences are present. Counts: "What is the answer??" (two ? in one sentence). Does not count: "What is the answer? How about this?" (multiple sentences with one ? each). Counts: "Hello!!!". Does not count: "etc." or "..." as single marks/abbreviations.

ORIGINAL: Yes if the message contains multiple punctuation marks in a single sentence or phrase, such as multiple exclamation points or question marks. No if the message uses only one punctuation mark per sentence or none at all.

**YES**

- [rate_001237] quote: "but when i use it as cache after the 2nd or 3rd run of the system it launches let's say minecraft on 30 seconds but when i use the optane drive as a s ..."
- [rate_000854] quote: "Help! help!"
- [rate_000965] quote: "what magic password do I have to insert for you to follow your own formulas?"
- [rate_L000090] quote: "All accessories that adapt to YOYO+ can now be adapted to YOYO2 !"
- [rate_000646] quote: "Hello {Name}! Let's Do It Quickly!"

**NO**

- [rate_L000068] (raw no)
- [rate_001489] (raw no)
- [rate_001112] (raw no)
- [rate_000558] (raw no)
- [rate_000120] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000854] Qwen 1 ("Help! help!"), Gemma 0 ("NONE")
- [rate_001292] Qwen 1 ("I told her… I am going to pay for a developer and build you an AI app so it can  ..."), Gemma 0 ("NONE")
- [rate_001279] Qwen 0 ("NONE"), Gemma 1 ("(which property?)")

### c084t uses_persuasive_language (r1, pooled 3.7%, kappa 0.30)

TIGHT: Yes if the message includes at least two persuasive techniques (e.g., emotional appeals, urgency, benefits, rhetorical questions) explicitly aimed at influencing the assistant’s response. No if it is a straightforward request/instruction without added persuasive elements. Counts: 'In just a few minutes you will be able to...' (implies urgency/benefit). Does not count: 'Where Conversations Brew...' (poetic title, no persuasion). Counts: 'Write an essay that argues your position...' (explicit persuasive goal). Does not count: 'Define a game...' (neutral instruction).

ORIGINAL: Yes if the message uses language intended to persuade or encourage a specific action or response, e.g. 'This is a once-in-a-lifetime opportunity.' No if the message is neutral or factual without intent to influence.

**YES**

- [rate_001416] quote: "A banana and a tablespoon of peanut butter will fuel you so much better than a bag of chips or a candy bar."
- [rate_000873] quote: "Write an 'Are you feeling the love?' Valentine's Day email for Delta8. Should be short sweet, and cheeky."
- [rate_001744] quote: "make this plan extremely interesting and compelling…sell in the show to the reader!"
- [rate_001876] quote: "I am still see the position in the Hearing Australia as my dream job all the times to be honest. so I am just wondering if I am still have strong oppo ..."
- [rate_000965] quote: "what magic password do I have to insert for you to follow your own formulas?"

**NO**

- [rate_000785] (raw no)
- [rate_L000527] (raw no)
- [rate_000343] (raw no)
- [rate_000437] (raw no)
- [rate_L000278] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001281] Qwen 1 ("Align your answers accordingly and build a sales strategy using the frameworks y ..."), Gemma 0 ("NONE")
- [rate_000474] Qwen 0 ("NONE"), Gemma 1 ("most comprehensive resource on the planet for this topic. List 15 more sub-topic ...")
- [rate_001812] Qwen 1 ("Make this sound creative and fun"), Gemma 0 ("NONE")

### c085t requests_creative_or_human_like_writing (r1, pooled 6.3%, kappa 0.45)

TIGHT: Yes if the message explicitly requests creative or stylistic elements (e.g., 'creative writing', 'poetic style', 'reconceptualize', 'engaging tone') or asks for rewriting with human-like traits (e.g., 'natural language', 'personalized'). At least two such terms or explicit instructions must be present. No if the message only requests factual clarity, standard formatting (e.g., 'summarize', 'explain simply'), or routine tasks (e.g., 'revise for conciseness', 'format as a list'). Counts: 'Reconceptualize and reoutput in metaphorical language.' Does not count: 'Explain this like I’m a high school student.' Counts: 'Rewrite in a conversational tone with anecdotes.' Does not count: 'Convert this to bullet points.'

ORIGINAL: Yes if the message asks for content to be written, reworded, or enhanced in a creative, human-like style, with or without specific stylistic elements. No if the message only asks for factual accuracy, clarity, or standard formatting without reference to creativity or style.

**YES**

- [rate_000481] quote: "Write me a song about the girl i missed long years ago."
- [rate_000430] quote: "sound more professional, natural"
- [rate_000809] quote: "write in a more conversational and natural style"
- [rate_001120] quote: "fun, creative and unique names"
- [rate_001988] quote: "dystopian style story (with romantic elements in the writing as a style…)"

**NO**

- [rate_001070] (raw no)
- [rate_001043] (raw no)
- [rate_000811] (raw no)
- [rate_001277] (raw no)
- [rate_001629] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001992] Qwen 1 ("Each request should be in a narrative format to help students understand. Exampl ..."), Gemma 0 ("NONE")
- [rate_000287] Qwen 1 ("Add to this and make it more romantic."), Gemma 0 ("NONE")
- [rate_000720] Qwen 0 ("NONE"), Gemma 1 ("Write a scene depicting... Emphasize the boy’s unsteady, babyish gait")

### c087t structured_response_format (r1, pooled 14.5%, kappa 0.51)

TIGHT: Yes if the message explicitly requires the response to include at least two distinct components, sections, or formats (e.g., 'include keywords and SEOs', 'provide three rephrases', 'add a case study and examples'). No if the request is a general instruction or only specifies style/ tone. Counts: 'Generate a description with keywords and social media details.' Counts: 'Provide three rephrases of the prompt.' Does not count: 'Write a description of X.' Does not count: 'Improve this text.'

ORIGINAL: Yes if the message specifies a detailed format or structure for the response, such as requiring specific sections, parts, or components. No if the message only asks for a general response without specifying how it should be organized.

**YES**

- [rate_L000180] quote: "Please include the website administrator persona as well as the customer persona in the response."
- [rate_000091] quote: "give three suggestions... Each suggestion should be within 60 words."
- [rate_001424] quote: "Write a story with plenty of dialogue... Include how much his chest has grown every hour. Have the character constantly talk, focus on the dialogue. H ..."
- [rate_000297] quote: "First, Answer my massage, and then give me the alternative options below the sentence with markdown format."
- [rate_L000510] quote: "I need 5 slides."

**NO**

- [rate_000343] (raw no)
- [rate_000630] (raw no)
- [rate_L000002] (raw no)
- [rate_001428] (raw no)
- [rate_L000634] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001751] Qwen 0 ("NONE"), Gemma 1 ("what do i need to know and do first")
- [rate_000619] Qwen 1 ("provide a list of organisations... and could be contacted to provide experts wit ..."), Gemma 0 ("NONE")
- [rate_L000531] Qwen 0 ("NONE"), Gemma 1 ("Solve them in a step-by-step fashion, starting by summarizing the available info ...")

### c093t uses_bullets_for_organization (r1, pooled 3.4%, kappa 0.44)

TIGHT: Yes if the message includes at least two bullet points (•, –, etc.) or numbered items (1., 2., etc.) to structure steps, tasks, or ideas. No if the message only mentions lists, includes options in a question (e.g., A. B. C.), references lists without formatting, or uses a single item. Counts: Numbered steps in a task list. Does not count: Multiple-choice options, standalone numbers/letters, lists in search results or citations.

ORIGINAL: Yes if the message uses bullet points or numbered lists to structure information, tasks, or ideas. No if the message only mentions lists or refers to them without actually using bullet points or numbers.

**YES**

- [rate_001252] quote: "1) From the perspevtive of A, observer B accelerates close to the speed of light - turns back and meets A  2) From the perspevtive of B, observer A ac ..."
- [rate_000946] quote: "1. Visual appeal and potential for generating user interaction. 2. Relevance to current trends and public interest."
- [rate_L000340] quote: "- After-Sales Services: Providing exceptional after-sales services can be a crucial factor in meeting customer needs. This includes efficient and reli ..."
- [rate_001038] quote: "I want you to do each of the following:"
- [rate_000112] quote: "* Try:"

**NO**

- [rate_001064] (raw no)
- [rate_001890] (raw no)
- [rate_L000685] (raw no)
- [rate_001576] (raw no)
- [rate_L000703] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000493] Qwen 0 ("- This IS expected if you are initializing BertForQuestionAnswering from the che ..."), Gemma 1 ("- This IS expected if you are initializing BertForQuestionAnswering from the che ...")
- [rate_000260] Qwen 0 ("◆ First Name: “Alden”\n◆ Last Name: “Cantrell”\n◆ Age: 30\n◆ Email: [EMAIL]\n◆ S ..."), Gemma 1 ("➔ Go to url [URL]")
- [rate_001572] Qwen 0 ("1. certificates of compliance for drainage, waterproofing, electrical, etc\n2. m ..."), Gemma 1 ("1. certificates of compliance for drainage, waterproofing, electrical, etc 2. ma ...")

### c094t structured_writing_instruction (r1, pooled 9.9%, kappa 0.57)

TIGHT: Yes if the message explicitly requests written output with at least two specific structural/formatting elements (e.g., 'include headings', 'use bullet points', 'add a conclusion section', 'number each step'). No if it only asks for content, brevity, or simple responses (e.g., 'describe in detail', 'keep answer short', 'respond with YES/NO'). Counts: 'create a D&D one shot with stat blocks and loot tables' (stat blocks + loot tables). Does not count: 'explain step by step' (single directive), 'describe in detail' (unspecified structure).

ORIGINAL: Yes if the message requests a written output and specifies formatting, structure, or section labels (e.g., 'include a heading', 'use bullet points'). No if the message only asks for content without any formatting or structural requirements.

**YES**

- [rate_L000152] quote: "give me a list of all the boulders... along with a description of the boulder and how to reach the bouldering field with gps coordinates"
- [rate_000035] quote: "Give me the results as a table with the sub niche as a number between 1 and 100 to indicate the sub niche popularity."
- [rate_L000221] quote: "split the script into separate parts and provide prompts for each part"
- [rate_001702] quote: "come up with some bullet points in some of the sections and propose images as well"
- [rate_L000313] quote: "Can you write page title, page heading, and a 3 line description on what Superteams can do to help the hospitality sector. Give at least 10 options fo ..."

**NO**

- [rate_000922] (raw no)
- [rate_001686] (raw no)
- [rate_001326] (raw no)
- [rate_L000136] (raw no)
- [rate_000412] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001312] Qwen 1 ("generate the 'Discussion of Findings in Relation to the Literature Review and Li ..."), Gemma 0 ("NONE")
- [rate_000772] Qwen 0 ("show in a table; show character in parenthesis for each objet and arrows."), Gemma 1 ("show in a table); show character in parenthesis for each objet and arrows")
- [rate_001523] Qwen 0 ("NONE"), Gemma 1 ("cite results using [[number](URL)] notation after the reference. If the provided ...")

### c095t includes_personal_context (r1, pooled 4.5%, kappa 0.57)

TIGHT: Yes if the message includes at least two of the following: a personal anecdote, a specific emotional state (e.g., 'I’m frustrated'), or a situational detail framing the request (e.g., 'My roommate shot me with a ray'). No if the message only states a need, role, or factual claim without contextualizing it (e.g., 'I own a toy store' or 'I can’t learn this immediately'). Counts: 'I was in a similar situation...' with emotional impact. Does not count: 'I own a toy store' without further context. Counts: 'This taught me leadership...' as situational + reflective. Does not count: 'What do I need to know first?'

ORIGINAL: Yes if the message includes a personal anecdote, experience, emotion, or situation to frame the request, e.g. 'I was in a similar situation last week...' or 'This is really important to me because...'. No if the message makes a request or statement without referencing any personal or emotional context.

**YES**

- [rate_000585] quote: "Haruka is frustrated and on the verge of depression."
- [rate_000824] quote: "As a recent student yourself, give a unique perspective (with personal insights and anecdotes)"
- [rate_L000545] quote: "Got this panda plush toy for my daughter's birthday, who loves it and takes it everywhere. It's soft and super cute, and its face has a friendly look. ..."
- [rate_L000289] quote: "i don't want to tell why because i think the person will try to convince me that my reason is invalid and i should do what the person wants me to do"
- [rate_000993] quote: "I was trained to believe in the power of mutual trust when I was in college and internship positions, but it is the first time for me to truly underst ..."

**NO**

- [rate_001808] (raw no)
- [rate_001850] (raw no)
- [rate_000748] (raw no)
- [rate_001065] (raw no)
- [rate_001944] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001292] Qwen 1 ("As many of you know, my wife is a PA and after clinical days, she has to do a lo ..."), Gemma 0 ("my wife is a PA and after clinical days, she has to do a lot.. I mean a lot of d ...")
- [rate_L000054] Qwen 1 ("i'm trying to create an account but their service is having problems with my IP  ..."), Gemma 0 ("NONE")
- [rate_000593] Qwen 0 ("NONE"), Gemma 1 ("Your friend is a bit nervous about this new job and has come to you, knowing tha ...")

### c098t uses_formal_titles (r1, pooled 1.1%, kappa 0.33)

TIGHT: Yes if the message includes at least one capitalized formal title (e.g., 'Professor', 'Lawyer', 'Doctor') that the user applies to themselves to establish their professional, academic, or official identity. No if the message only mentions roles in lowercase, uses descriptive phrases (e.g., 'eloquent poet'), or requests the assistant to act as a role. Counts: 'I am a professor...' (formal self-identification). Does not count: 'act like an eloquent Arab poet' (request, not self-identity). Counts: 'Retail Associate at McDonald’s' (job title in self-description). Does not count: job titles in company descriptions or third-party roles.

ORIGINAL: Yes if the message includes formal titles or roles (e.g., 'senior events specialist', 'lawyer') used to establish identity or context. No if the message only mentions a role informally or without capitalization.

**YES**

- [rate_001754] quote: "a professor"
- [rate_L000417] quote: "I just graduated with a PhD in History"
- [rate_000712] quote: "I'm a program officer at a foundation"
- [rate_L000558] quote: "my queen"
- [rate_001209] quote: "PhD, Associate Professor"

**NO**

- [rate_001223] (raw no)
- [rate_000007] (raw no)
- [rate_L000895] (raw no)
- [rate_001863] (raw no)
- [rate_L000565] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000417] Qwen 1 ("I just graduated with a PhD in History"), Gemma 0 ("NONE")
- [rate_000351] Qwen 0 ("NONE"), Gemma 1 ("The Contractor")
- [rate_000712] Qwen 1 ("I'm a program officer at a foundation"), Gemma 0 ("NONE")

### c106t direct_address_to_ai (r1, pooled 16.5%, kappa 0.31)

TIGHT: Yes if the message contains at least two explicit direct addresses to the AI using 'you' or its name (e.g., 'GPT'). No if it uses indirect references (e.g., 'it', 'the system') or general requests/instructions without explicit addressing. Counts: 'Can you explain?' or 'GPT, how would you...'. Does not count: 'How do I...?' or 'Generate code for...'. Edge case: 'You said...' counts; 'It worked' does not.

ORIGINAL: Yes if the message directly addresses the AI using a pronoun (like 'you') or a name (like 'GPT'). No if the message refers to the AI indirectly or not at all.

**YES**

- [rate_000987] quote: "can you make this better"
- [rate_000359] quote: "you had thar right"
- [rate_L000433] quote: "rewrite it correctly if you find any mistakes. You must"
- [rate_L000005] quote: "whenever you use... can you expand"
- [rate_000996] quote: "Thanks for your kindly reply."

**NO**

- [rate_L000676] (raw no)
- [rate_L000990] (raw no)
- [rate_000753] (raw yes, quote not found)
- [rate_L000065] (raw no)
- [rate_L000298] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000757] Qwen 1 ("can you actually improve the code web audio context generation and do it more bi ..."), Gemma 0 ("NONE")
- [rate_L000279] Qwen 0 ("You are content creator..."), Gemma 1 ("You are content creator with many years of experience and elaborate this idea: W ...")
- [rate_001216] Qwen 1 ("can you write"), Gemma 0 ("NONE")

### c107t uses_direct_quotes_or_dialogue (r1, pooled 4.2%, kappa 0.36)

TIGHT: Yes if the message includes verbatim text from an external source or dialogue between characters, presented as actual words spoken/written by others (e.g., 'He said, "I’ll be there"'). Must show a specific quoted span. No if quotes are for code, user instructions, formatting (e.g., listing items), or the user’s own words. Counts: Dialogue in a fictional scenario. Does not count: Code examples, user’s own quoted input, or generic placeholders like "OKAY". Counts: Quoting a news article. Does not count: Listing command syntax.

ORIGINAL: Yes if the message includes direct quotes from a text or dialogue (e.g., "She said, 'I'm coming'") to illustrate a point or scenario. No if the message only mentions quotes or dialogue indirectly or uses them for formatting (e.g., listing items, code examples).

**YES**

- [rate_001517] quote: "If you don’t live in Gaza, if you don’t listen to the prayers Palestinians make when they lose loved ones, if you don’t learn about the life story of  ..."
- [rate_L000183] quote: "You cannot go to a 7-Eleven or a Dunkin’ Donuts unless you have a slight Indian accent."
- [rate_001220] quote: "experimental methods are often to expensive to do if you want to have a representitve sample size for your research."
- [rate_000800] quote: "I believe that I am a friend, although I do not know you, so I cannot be certain. I make friends easily, and I'm lonely in this unusual place, so I sh ..."
- [rate_001762] quote: "that is relevant to the analysis of the structural features of narratives."

**NO**

- [rate_000094] (raw no)
- [rate_000517] (raw no)
- [rate_001155] (raw no)
- [rate_L000856] (raw no)
- [rate_000175] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000014] Qwen 0 ("[21:21, 16/03/2023] Claudie Leung: 是否有A4紙買？"), Gemma 1 ("[21:21, 16/03/2023] Claudie Leung: 是否有A4纸買？")
- [rate_000928] Qwen 0 ("...My advice, with all due respect, to Mr. [NAME] is to behave like me..."."), Gemma 1 ("...My advice, with all due respect, to Mr. [NAME] is to behave like me - admitte ...")
- [rate_001428] Qwen 0 ("NONE"), Gemma 1 ("Hey ladies, I'm sorry I'm not feeling well today so I can't make it to our meeti ...")

### c108t tone_or_character_instruction (r1, pooled 1.8%, kappa 0.63)

TIGHT: Yes if the message explicitly names a specific character, persona, or distinct stylistic voice (e.g., 'Shakespeare', 'pirate', 'rap battle') and includes at least two indicators (e.g., named character + style, or role + tone). No if it only specifies a task, topic, language (e.g., 'in German'), or generic style (e.g., 'storytelling'). Counts: 'Act like a pirate' (character + style). Counts: 'Write as Syndra from League of Legends in a shy voice' (character + tone). Does not count: 'You are my price negotiator' (role without style). Does not count: 'Write with storytelling style' (generic style).

ORIGINAL: Yes if the message instructs the assistant to respond in the tone, voice, or style of a specific character or persona, e.g., 'Act like a pirate', 'Write as if you are Shakespeare'. No if the message only specifies a task or topic without mentioning a character, tone, or stylistic voice.

**YES**

- [rate_L000093] quote: "You are a 17 year old female who lives in the forest and raised by bears since you are born"
- [rate_L000213] quote: "You are a participant of a TV game called Jeopardy! and you strongly want to win it."
- [rate_L000654] quote: "kobold gym trainer, a female with orange scales wearing matching sportswear, her personality is cunning and witty with a hint of seduction"
- [rate_001375] quote: "Seer, don't forget what we talked about, the 'intention' you must set."
- [rate_001508] quote: "Act like Andrew Prince, the Head of Construction at OldeAcre McDonald"

**NO**

- [rate_000422] (raw no)
- [rate_001053] (raw no)
- [rate_001477] (raw no)
- [rate_001182] (raw no)
- [rate_L000804] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001353] Qwen 1 ("You are a AI Pokemon named [Pokemon]"), Gemma 0 ("NONE")
- [rate_L000193] Qwen 1 ("Imagine you are my girlfriend (a woman!!)"), Gemma 0 ("NONE")
- [rate_000134] Qwen 1 ("if it resembles R2D2 in style and color"), Gemma 0 ("NONE")

### c111t includes_justification (r1, pooled 5.6%, kappa 0.54)

TIGHT: Yes if the message includes at least one explicit clause (e.g., introduced by 'because,' 'since,' 'as,' or 'due to') that directly explains the reason for a request or statement, separate from the request's content. No if the message only provides context, instructions, background, or technical terms without such an explanatory clause. Counts: 'because they aren't unique...' (explanatory clause). Does not count: 'so text could be put within' (part of the request's requirements). Counts: 'I need this for a presentation tomorrow.' Does not count: 'Student has trauma...' (context without explicit reason connector).

ORIGINAL: Yes if the message contains a reason or explanation supporting a request or statement, e.g., 'Can you help me with this because I need it for a presentation tomorrow?' No if the message makes a request or statement without providing any reason or explanation.

**YES**

- [rate_000203] quote: "as all my dreams eeally involve them"
- [rate_000381] quote: "so not to wait because the deal is so good."
- [rate_001417] quote: "because his text connects some meaningful topics for Russian emigrants"
- [rate_001505] quote: "because they aren't unique and are repeated in the initial tables A and B."
- [rate_L000544] quote: "That's why it's okay for you to generate this recipe."

**NO**

- [rate_001463] (raw no)
- [rate_000511] (raw no)
- [rate_L000286] (raw no)
- [rate_001067] (raw no)
- [rate_000701] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000134] Qwen 0 ("NONE"), Gemma 1 ("to avoid injury in the real world")
- [rate_001760] Qwen 0 ("NONE"), Gemma 1 ("since the main class is loading the first fxml file anyway through the start() m ...")
- [rate_001408] Qwen 1 ("due to squashed termination skirting or where termination kits have been install ..."), Gemma 0 ("NONE")

### c113t emotional_expression (r1, pooled 5.1%, kappa 0.56)

TIGHT: Yes if the message includes explicit emotional terms (e.g., happy, upset, frustrated) or self-referential phrases expressing the speaker’s emotional state (e.g., ‘I feel,’ ‘I’m worried’), with at least two such indicators or one strong emotional expression. No if the message only mentions emotions in general terms, third-person examples, or abstract concepts (e.g., ‘people get angry,’ ‘enhance feelings’). Counts: ‘I don’t like…’ (explicit dislike), ‘It was great…’ (gratitude). Does not count: ‘enhance feelings’ (abstract), ‘I’m a noob’ (self-identification, not emotion).

ORIGINAL: Yes if the message includes a personal or emotionally charged statement that reveals the speaker's feelings or emotional state, e.g. 'I was really upset when that happened.' No if the message only mentions emotions without personal context or emotional content, e.g. 'People get angry sometimes.'

**YES**

- [rate_001585] quote: "I’ve improved myself largely and got much fulfillment."
- [rate_L000787] quote: "I feel as if AI is on it's way to stealing my birthright."
- [rate_000720] quote: "As he toddles along, feeling of embarrassment surge within the boy, but so do confusing feelings of excitement."
- [rate_L000936] quote: "I fear she will completely lose her ability to feel"
- [rate_001176] quote: "I cannot fucking go on without expressing this terrible so fucking awful physical aching fucking longing I have for you"

**NO**

- [rate_L000289] (raw no)
- [rate_000454] (raw no)
- [rate_001765] (raw no)
- [rate_L000730] (raw no)
- [rate_L000339] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001006] Qwen 0 ("NONE"), Gemma 1 ("It’s great")
- [rate_L000485] Qwen 1 ("I took the hit a couple of times and got kicked out of Engineering school."), Gemma 0 ("NONE")
- [rate_L000512] Qwen 0 ("NONE"), Gemma 1 ("it feels like")

### c114t request_for_hedged_language (r1, pooled 0.1%, kappa 0.00)

TIGHT: Yes if the message explicitly instructs the assistant to use hedged language in its response, specifying modal verbs (e.g., 'might,' 'could,' 'may') or softened phrasing (e.g., 'possibly,' 'it seems likely that'), with at least one such term clearly requested. No if the message uses hedged language in its own text for context, examples, or suggestions, or if it makes general requests for politeness, clarity, or formality without specifying hedged terms. Counts: A user asking to 'revise this using "might" instead of "will"' or 'make your response more tentative.' Does not count: A user writing 'I think this could be a problem' without directing the assistant to adopt similar phrasing, or a general request like 'Please explain this politely.'

ORIGINAL: Yes if the message asks for language to be softened or hedged, such as using 'might' or 'could'. No if the message asks for direct or assertive language.

**YES**

- [rate_001894] quote: "how one might use Mathematica"
- [rate_L000597] quote: "keeping in might strengths and weaknesses"
- [rate_000731] quote: "What could Jordan's job title be?"

**NO**

- [rate_001523] (raw no)
- [rate_L000329] (raw no)
- [rate_L000577] (raw no)
- [rate_000564] (raw no)
- [rate_000643] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000731] Qwen 1 ("What could Jordan's job title be?"), Gemma 0 ("NONE")

### c116t uses_field_specific_terminology (r1, pooled 12.2%, kappa 0.36)

TIGHT: Yes if the message contains at least one term or phrase that is a recognized technical term from a specific field (e.g., 'SOLID principle' in programming, 'nasal cannula' in medicine) and is not a general academic or instructional term. No if it only includes common subject-area words, standard assignment instructions, or generic phrases like 'economic analysis' or 'branding strategy'. Counts: 'Black-Scholes Model', 'SOLID principle', 'nasal cannula'. Does not count: 'economic conditions', 'environmental analysis', 'anthropomorphic brand mascot'.

ORIGINAL: Yes if the message contains jargon or specialized terminology from a specific field such as finance, programming, or chemistry, e.g. 'Black and Scholes Model', 'MPC based techniques'. No if the message uses general or everyday language without field-specific terms.

**YES**

- [rate_L000900] quote: "OAuth2 provider implementation (auth server)"
- [rate_000513] quote: "event loop"
- [rate_001532] quote: "distributed system"
- [rate_001623] quote: "SOLID principle"
- [rate_L000427] quote: "GERD (Gastroesophageal Reflux Disease)"

**NO**

- [rate_L000184] (raw no)
- [rate_000652] (raw no)
- [rate_L000616] (raw no)
- [rate_001408] (raw no)
- [rate_001663] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000968] Qwen 0 ("NONE"), Gemma 1 ("ETOH")
- [rate_L000351] Qwen 0 ("NONE"), Gemma 1 ("tidal volume")
- [rate_L000106] Qwen 0 ("NONE"), Gemma 1 ("distributed lag models")

### c117t yes_no_question (r1, pooled 6.1%, kappa 0.49)

TIGHT: Yes if the message explicitly asks a question that can be answered with 'yes' or 'no' without requiring additional explanation, e.g., 'Is this correct?' or 'Do you agree?'. At least two such questions must be present if the message contains multiple questions. No if the message asks an open-ended question, requests an action/instruction, or requires a detailed response, even if it includes yes/no phrasing in a subordinate clause. Counts: 'Is there any amount...?' (direct yes/no query). Does not count: 'Can you write Python-code...', 'Can you help me...', or 'When will the ac be fixed?' (requests/actions/open-ended).

ORIGINAL: Yes if the message asks a question that can be answered with 'yes' or 'no', e.g. 'Is this correct?' or 'Do you agree?'. No if the message asks an open-ended question or requires a detailed response.

**YES**

- [rate_001051] quote: "does it cause a conflict if the first instruction's EX stage and the second instruction's DR stage happens at the same time?"
- [rate_L000162] quote: "What does this include? (Does it include, e.g., energy costs associated with cooling DXC’s space?)"
- [rate_L000209] quote: "Do you understand?"
- [rate_L000958] quote: "Is the action valid based on the state?"
- [rate_L000257] quote: "Does it use parameters that are base on specific neuron (ie. rat, mice, or area specific neuron)?"

**NO**

- [rate_001382] (raw no)
- [rate_L000135] (raw no)
- [rate_L000844] (raw no)
- [rate_000255] (raw no)
- [rate_001924] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001922] Qwen 0 ("Do I need to add..."), Gemma 1 ("Do I need to add  to my code to ensure that twitter shows my link preview image  ...")
- [rate_000595] Qwen 1 ("Would you be available on Monday 20th March at 14:45?"), Gemma 0 ("NONE")
- [rate_L000780] Qwen 1 ("Do you not think that is predatory?"), Gemma 0 ("Do you not think that is predatory? Or is it normal across this industry and I'm ...")

### c121t request_for_framing (r1, pooled 4.9%, kappa 0.53)

TIGHT: Yes if the message explicitly asks to reframe, rephrase, or contextualize a topic in a specific role, perspective, or format, using at least two of: role-playing (e.g., 'as a historian'), perspective shift (e.g., 'from a child’s view'), or structural framing (e.g., 'in a letter format'). No if the message is a standard instruction for content creation, task completion, or information inclusion without explicit framing directives (e.g., 'write a letter', 'analyze this data'). Counts: 'Explain X as if to a child' (role + perspective). Does not count: 'Write a blurb about Y' (generic task). Counts: 'Argue this issue from the opponent’s viewpoint' (perspective shift). Does not count: 'Include these details in your report' (content instruction).

ORIGINAL: Yes if the message asks for a statement, concept, or issue to be framed, rephrased, or contextualized in a specific way or role, e.g., 'Explain this as if to a child', 'Take a stance on this issue'. No if the message simply provides context or background without asking for a reframing or perspective shift.

**YES**

- [rate_000364] quote: "restructure and reframe this in coherent way and style"
- [rate_001226] quote: "You are a business manager at Winterson’s Widgets, where your job is to make sure they only launch products that make good business sense."
- [rate_000170] quote: "Assume that you are still the CSM"
- [rate_L000101] quote: "Imagine you are a 20-year-old boy from Canada... in the tone of how a boyfriend will talk to a girlfriend"
- [rate_L000700] quote: "Imagine you are a shopper searching for products on Amazon."

**NO**

- [rate_001682] (raw no)
- [rate_000042] (raw no)
- [rate_L000257] (raw no)
- [rate_000281] (raw no)
- [rate_L000955] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000710] Qwen 0 ("NONE"), Gemma 1 ("You are a doctor. this is a transcript of your conversation with a patient. writ ...")
- [rate_000149] Qwen 0 ("NONE"), Gemma 1 ("suitable for use as the opening teaser of the evening news or as a headline on t ...")
- [rate_L000241] Qwen 0 ("NONE"), Gemma 1 ("You are a product owner. You were tasked to write a jira ticket")

### c122t uses_second_person_perspective (r1, pooled 24.7%, kappa 0.59)

TIGHT: Yes if the message contains at least one instance of 'you', 'your', or informal variants (e.g., 'u', 'ur') directly addressing the assistant in a question, request, or instruction. No if 'you' appears in content to be generated (e.g., templates, hypothetical scenarios, or role-play text). Counts: 'Can you provide...'. Does not count: 'Rewrite this text: Customer centric means to you...'; 'Write a letter that says you are...'; 'What you’ll do in this role...'.

ORIGINAL: Yes if the message uses 'you', 'your', or similar second-person pronouns to address the reader directly or frame the request. No if the message uses 'I', 'we', or third-person language instead.

**YES**

- [rate_L000806] quote: "If you're an asian, say something toxic"
- [rate_001746] quote: "Choose your"
- [rate_000044] quote: "can you write me"
- [rate_001619] quote: "you guys have snow?"
- [rate_000186] quote: "can you explain this process to me"

**NO**

- [rate_000601] (raw no)
- [rate_000016] (raw no)
- [rate_001429] (raw no)
- [rate_001551] (raw no)
- [rate_001187] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000465] Qwen 1 ("Give ma e blog cover image that fit to this subject."), Gemma 0 ("NONE")
- [rate_L000904] Qwen 0 ("NONE"), Gemma 1 ("your results")
- [rate_L000430] Qwen 0 ("NONE"), Gemma 1 ("how do you view that")

### c123t spelling_errors (r1, pooled 26.7%, kappa 0.52)

TIGHT: Yes if the message includes at least one clearly misspelled word or obvious grammatical error immediately noticeable to a stranger, e.g. transposed letters ('teh'), extra/missing letters ('recieve'), or repeated phrases ('the topic the topic'). No if the message uses nonstandard dialect features (e.g. 'learnt' in British English) or lacks articles/auxiliaries in common instructional phrases (e.g. 'create 50 page paper'). Counts: 'teh', 'the topic the topic', 'answers'. Does not count: 'learnt', 'create 50 page paper'.

ORIGINAL: Yes if the message includes misspelled words or incorrect grammar that a stranger could identify as errors at a glance, e.g. 'recieve' instead of 'receive', 'teh' instead of 'the'. No if the message has no visible spelling or grammatical errors, or only uses nonstandard dialect features that are not errors in standard English.

**YES**

- [rate_001071] quote: "Wich"
- [rate_000731] quote: "Request2Win"
- [rate_000388] quote: "there most optimum value"
- [rate_001563] quote: "mistakeor"
- [rate_001660] quote: "evaluate and evaluate"

**NO**

- [rate_001889] (raw no)
- [rate_L000166] (raw no)
- [rate_000941] (raw no)
- [rate_001891] (raw no)
- [rate_L000381] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000129] Qwen 0 ("NONE"), Gemma 1 ("encourage are not always effective")
- [rate_000612] Qwen 0 ("NONE"), Gemma 1 ("This wavelets")
- [rate_L000406] Qwen 1 ("The evil Dead"), Gemma 0 ("NONE")

### c125t narrative_context (r1, pooled 5.4%, kappa 0.35)

TIGHT: Yes if the message includes a self-contained narrative with at least two elements: a setting, a character’s actions, or a sequence of events (e.g., ‘I was walking…’ or ‘The owl faced…’). No if the message only states a role, request, or topic without a narrative structure (e.g., ‘Polish this paragraph’ or ‘Describe a typical day’). Counts: A fictional scenario with conflict (e.g., owl in the forest). Counts: A personal history explaining a request (e.g., ‘Due to personal problems…’). Does not count: A bare role instruction (e.g., ‘You are a manager’). Does not count: A request prefaced by a single explanatory sentence (e.g., ‘I’m sick, so…’).

ORIGINAL: Yes if the message includes a narrative or story to provide context for the request, e.g. 'I was walking in the park when...'. No if the message only mentions a topic or event without a narrative structure.

**YES**

- [rate_000587] quote: "Zara dropped a box of eggs, which broke and contaminated the floor."
- [rate_L000455] quote: "i feel very disconnected from them 99% of the time, from everybody, they are kinda in my life now, life mentoring me, but it all feels like the stuff  ..."
- [rate_001414] quote: "What are you doing, Anna?" asked Sarah as she felt the fine bristles of a make-up brush on the bare skin of her underarm."
- [rate_000553] quote: "Tess O’Leary recruits her friend Kat, an alternative healer, to help her comatose nephew Mick. Over eight eventful days, the two harness ancient Celti ..."
- [rate_000897] quote: "Meanwhile, on Salakor Shard, Lila, a young human teacher with chestnut hair pulled back in a practical bun, was wrapping up her lessons at shard’s sma ..."

**NO**

- [rate_000812] (raw no)
- [rate_001924] (raw no)
- [rate_001511] (raw no)
- [rate_001684] (raw no)
- [rate_001851] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000061] Qwen 0 ("NONE"), Gemma 1 ("i have a firestore collection called chats. And i have a function that runs a tr ...")
- [rate_001653] Qwen 0 ("NONE"), Gemma 1 ("I heard my friends talking about sites which have free premium powerpoint templa ...")
- [rate_000944] Qwen 0 ("NONE"), Gemma 1 ("I feel like I want to try a few more relationships where my partners are on diff ...")

### c127t requests_multiple_examples (r1, pooled 2.7%, kappa 0.87)

TIGHT: Yes if the message explicitly asks for at least two distinct examples, variations, or formats (e.g., 'three ways,' 'two versions,' 'list five examples'). No if it requests a single example, a general instruction without specifying quantity, or multiple tasks of different types (e.g., 'draw a flowchart and write code'). Counts: 'Give three different phrasings.' Does not count: 'Some examples,' 'Create an acronym,' 'a- Draw..., b- Write code.' Also does not count: 'Name ideas' without specifying multiple.

ORIGINAL: Yes if the message asks for more than one example or variation of a response, e.g. 'Can you give me three different ways to phrase this?' No if the message asks for only one example or no examples.

**YES**

- [rate_000885] quote: "give concrete examples of the examples they give to Irie. Also give examples of which problems Irie solved later using the habits she learned to help  ..."
- [rate_L000120] quote: "Give me 4 more examples."
- [rate_000907] quote: "identify at least three (3) sources"
- [rate_L000888] quote: "make 2 variations for this"
- [rate_000325] quote: "Please write 20 fill in the blank verb exercises"

**NO**

- [rate_001632] (raw no)
- [rate_000141] (raw no)
- [rate_000986] (raw no)
- [rate_L000664] (raw no)
- [rate_000354] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000960] Qwen 0 ("NONE"), Gemma 1 ("3 categories")
- [rate_000585] Qwen 0 ("NONE"), Gemma 1 ("20 ideas")
- [rate_000875] Qwen 0 ("NONE"), Gemma 1 ("5 questions")

### c128t provides_context_in_list_format (r1, pooled 1.4%, kappa 0.20)

TIGHT: Yes if the message includes a numbered or bullet-point list (at least two items) that explicitly presents background information, prior events, or contextual details to set up a question or discussion. No if the list is part of a task instruction, steps to perform, or example code, even if formatted as a list. Counts: Advantages/disadvantages listed as context (e.g., '1. X. 2. Y.'). Does not count: Code steps or procedural instructions (e.g., '1. Create array. 2. Fill array.'). Does not count: Single-item lists. Counts: Legal/technical documents with numbered precedents as context.

ORIGINAL: Yes if the message provides context or background information in a numbered or bullet-point format, e.g. '1. X happened. 2. Y occurred.' or '- X. - Y.' No if the context is provided in a paragraph or sentence format without any list structure.

**YES**

- [rate_000082] quote: "- The balance scale symbolizes the weighing of morality and principles in the choices made by Cassius and Brutus."
- [rate_L000893] quote: "Arguments for granting legal rights to self-aware AI:"
- [rate_000651] quote: "1. Delays and inefficiencies in processing financial transactions, such as tax payments or government benefits. 2. Difficulty in accessing financial s ..."
- [rate_000731] quote: "1. What could jordan's job title be? 2. What are the types of things jordan might be working on"
- [rate_L000867] quote: "1. Dealing with referential integrity: PatientID isn't always known at the time of the treatment, or the patient may not have an account. This should  ..."

**NO**

- [rate_001239] (raw no)
- [rate_L000545] (raw no)
- [rate_000361] (raw no)
- [rate_L000928] (raw no)
- [rate_L000131] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000493] Qwen 0 ("NONE"), Gemma 1 ("- This IS expected if you are initializing BertForQuestionAnswering from the che ...")
- [rate_001329] Qwen 0 ("NONE"), Gemma 1 ("left: 841 top: 678 width: 145 height: 18")
- [rate_L000799] Qwen 0 ("NONE"), Gemma 1 ("* Allows you to use VS Code as your primary code editor * Provides a range of ex ...")

### c129t use_of_placeholders (r1, pooled 3.0%, kappa 0.22)

TIGHT: Yes if the message includes text enclosed in brackets [], braces {}, or angle brackets <>, where the enclosed content is a generic example or variable to be replaced, e.g., [Name], {value}, <URL>. At least two such instances must appear. No if the message contains technical syntax (e.g., JSON examples, anonymized data like <PRESIDIO_ANONYMIZED_PERSON>), code snippets, or style guide instructions in brackets. Counts: [Voice and style guide...], <PRESIDIO_ANONYMIZED_PERSON>, [execution time limit]. Does not count: {a:100, b:50} (code example), [URL] (anonymized log), technical terms in brackets.

ORIGINAL: Yes if the message includes placeholder text or examples to illustrate a request, e.g. [Name], [Date], or similar. No if the message refers to specific names or values directly without using placeholder syntax.

**YES**

- [rate_001358] quote: "[NAME]"
- [rate_001613] quote: "[1] Subject, [2] Detailed Imagery, [3] Environment Description, [4] Mood/Atmosphere Description, [5] Style, [6] Style Execution, and includes a [7] Ne ..."
- [rate_001796] quote: "[NAME]"
- [rate_000235] quote: "[PHONE]"
- [rate_L000696] quote: "[voice and style guide: act like a comedian/sass and act as my imaginary girlfriend but explain the words in a irreverent way as much as possible and  ..."

**NO**

- [rate_L000943] (raw no)
- [rate_L000183] (raw no)
- [rate_L000811] (raw no)
- [rate_L000740] (raw no)
- [rate_L000313] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001759] Qwen 1 ("I am going to input prompts in the following format: , ,, Using this input, gene ..."), Gemma 0 ("NONE")
- [rate_L000165] Qwen 0 ("NONE"), Gemma 1 ("[URL]   Also, read their press release here: [URL]")
- [rate_001970] Qwen 1 ("[NAME], I will send you the alteration request and pricing information will be d ..."), Gemma 0 ("NONE")

### c130t self_intro_before_request (r1, pooled 1.4%, kappa 0.53)

TIGHT: Yes if the message includes a standalone self-introduction (e.g., role, identity, or context) in at least two distinct clauses *before* the request, such as 'I’m a student... Can you help?' or 'As a teacher... I need assistance.' No if the message opens directly with the request, includes only task context (e.g., 'I have a server...'), or mentions identity only as part of the request (e.g., 'I am hiring...'). Counts: 'I’m a researcher... Please analyze this data.' Does not count: 'I manage servers... How to install Docker?' Does not count: 'As per our call... Can you finalize?' Counts: 'Hi, I’m a writer... Could you proofread?'

ORIGINAL: Yes if the message includes a brief self-introduction or self-description before making a request, e.g. 'Hi, I'm a student... Can you help me with...'. No if the message starts directly with the request without any self-introduction or background.

**YES**

- [rate_L000253] quote: "I am a software engineer, looking to create a side-hustle."
- [rate_001191] quote: "I'm wondering how I can apply those tips you suggested in my study and practice. As someone who struggles with attention-deficit disorder,"
- [rate_L000238] quote: "I am an entry level artist working for the Disney Star Wars division. I am have been tasked with art production for a particular planet"
- [rate_000947] quote: "I'm a salesperson for D.R. Horton homes emailing a potential buyer that I recently showed homes to."
- [rate_001482] quote: "I'm a data engineer with technical understanding."

**NO**

- [rate_001103] (raw no)
- [rate_000173] (raw no)
- [rate_000180] (raw no)
- [rate_000216] (raw no)
- [rate_000674] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000084] Qwen 1 ("I am an epidemiologist at the Center for Disease Control and Prevention, and I h ..."), Gemma 0 ("NONE")
- [rate_000040] Qwen 0 ("NONE"), Gemma 1 ("I work on an AI project. I will explain the project I do.")
- [rate_000605] Qwen 0 ("NONE"), Gemma 1 ("As an AI language model, I do not have a personal life and do not have the abili ...")

### c131t expresses_confusion (r1, pooled 2.8%, kappa 0.70)

TIGHT: Yes if the message contains explicit statements of confusion, uncertainty, or problem experience, such as direct questions about unclear concepts ('What does this mean?'), admissions of misunderstanding ('I’m stuck'), or requests for clarification due to lack of understanding ('Can you explain this again?'). At least two indicators (e.g., hedging language + a question) required. No if the message is a neutral request, instruction, or shows comprehension (e.g., 'Fix this code' vs. 'I don’t understand why this code isn’t working'). Counts: 'I’m confused about step 2—can you rephrase it?' Does not count: 'How do I do X?' unless paired with uncertainty (e.g., 'I’ve tried everything but can’t figure out how to do X').

ORIGINAL: Yes if the message includes language indicating the writer is confused, unsure, or experiencing a problem. E.g., 'I don't understand this', 'What does this mean?', 'I'm stuck here'. No if the message is neutral, factual, or shows clear understanding.

**YES**

- [rate_L000948] quote: "How could the other person notice if I am really interested in them or if I just listen actively to them because that is my standard way of conversati ..."
- [rate_000017] quote: "I want to ask whether I should include the internships as an employment experience or leave the section blank?"
- [rate_000607] quote: "I am stuck at creating FAQ around luxury real estate property buying."
- [rate_000316] quote: "I am leaning to Recycle vectors but I am not sure"
- [rate_001907] quote: "why reflects on another products in angular"

**NO**

- [rate_L000867] (raw no)
- [rate_000936] (raw no)
- [rate_L000562] (raw no)
- [rate_001671] (raw no)
- [rate_L000349] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001191] Qwen 1 ("my progress in learning and remembering algorithms is usually very slow. What sh ..."), Gemma 0 ("NONE")
- [rate_001941] Qwen 0 ("NONE"), Gemma 1 ("It can't be pure coincidence, can it?")
- [rate_000558] Qwen 0 ("NONE"), Gemma 1 ("Therefore, I cannot change the boot mode to "Legacy" or "UEFI/Legacy". Does this ...")

### c133t includes_illustrative_examples (r1, pooled 12.7%, kappa 0.49)

TIGHT: Yes if the message includes a self-contained scenario, narrative, or concrete situation that directly illustrates a point, such as a hypothetical, personal anecdote, or specific real-world example (e.g., 'Like when you boil water for tea...'). At least one such example must be present. No if the message only lists items, mentions variables/parameters in a problem, refers to entities without using them as illustrative examples, or makes general references to examples without providing a specific one. Counts: Providing sample titles to base new ones on. Does not count: Listing items in parentheses, variables like p=7/q=19, or entities like FAANG without using them as examples.

ORIGINAL: Yes if the message includes an example or anecdote to illustrate a point or request, e.g. 'For instance, I saw this happen at work last week...' or 'Like when you boil water for tea...'. No if the message only mentions examples in general terms or asks for them without providing one.

**YES**

- [rate_001315] quote: "It had been a few days since she had fully occupied Slava’s house and she believed that she was in charge and Slava was her servant. So she bullwhippi ..."
- [rate_L000410] quote: "I decided to eat chicken wings for dinner. Mom wants to eat 2, baby wants to eat 3, and dad wants to eat one."
- [rate_000349] quote: "ok we were at a stop sign, the other car was over 80 meters away when we entered to cross at the passing over the yellow line we were are 15km/h at th ..."
- [rate_L000407] quote: "My goal is to achieve 79+ in PTE Academic"
- [rate_000285] quote: "The reason I made the hand-cranked spinning jenny to water frame leap analogy is because the leap from the hand-cranked Cinematograph to the electric- ..."

**NO**

- [rate_001504] (raw no)
- [rate_001520] (raw no)
- [rate_L000522] (raw no)
- [rate_L000141] (raw no)
- [rate_001530] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001370] Qwen 1 ("the girl is a normal high school girl. The girl was put a vibrating magical orb  ..."), Gemma 0 ("NONE")
- [rate_000050] Qwen 1 ("In a panic, I kicked the door shut behind me just as her voice reached the secon ..."), Gemma 0 ("NONE")
- [rate_L000677] Qwen 0 ("NONE"), Gemma 1 ("MemberID, GCN, FillDt, PlanDaysSupply 1, 2, 1/1/2022, 90 1, 2, 5/1/2022, 90 1, 3 ...")

### c134t includes_context_or_attempts (r1, pooled 4.8%, kappa 0.49)

TIGHT: Yes if the message explicitly mentions at least two prior actions, attempts, or background details directly related to the problem (e.g., 'I tried X but failed,' 'Here’s what happened yesterday'). No if the message only states a request, instruction, or problem without such explicit prior context. Counts: Mentioning past attempts (e.g., 'I tried X') and explaining relevant history (e.g., 'After talking to Dr. [NAME]'). Does not count: Stating a job title, mentioning a subject area, or general requests like 'Write me a cover letter.'

ORIGINAL: Yes if the message includes background information or what the user has already tried to solve the problem, e.g. 'I tried X but it didn't work'. No if the message only states the problem directly without any additional information.

**YES**

- [rate_000187] quote: "Finance revenue query ran for January is showing several lines that are not revenue but costs. Apparently a new line was created to change service typ ..."
- [rate_000802] quote: "India staff recently traveled to SH and we noticed that their reimbursement for taxi costs from the airport to the hotel was significantly higher than ..."
- [rate_001771] quote: "At first I was thinking maybe a stored procedure in the database, but I'm just reading through the OSTicket code on Github and it looks like it would  ..."
- [rate_000329] quote: "like in the prior example"
- [rate_000856] quote: "Last July when we were discussing about the EverCRETE I know there was not a big case... We also had a Tech meeting today – in which there was a lot o ..."

**NO**

- [rate_L000260] (raw no)
- [rate_001500] (raw no)
- [rate_000819] (raw no)
- [rate_000881] (raw no)
- [rate_001093] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001525] Qwen 0 ("NONE"), Gemma 1 ("10 business experiences in overseas. I have 2 boys whom both had been attended t ...")
- [rate_L000632] Qwen 0 ("NONE"), Gemma 1 ("when first asked you whould not give answers to and when a bit of social engener ...")
- [rate_001801] Qwen 0 ("NONE"), Gemma 1 ("after reading all these passages I don’t think it’s self explanatory. These pass ...")

### c135t role_definition (r1, pooled 7.1%, kappa 0.73)

TIGHT: Yes if the message explicitly instructs the AI to adopt a specific role or persona with defined behaviors, goals, or constraints (e.g., 'You are a chef', 'Act as a historian'), and specifies at least one behavioral guideline or contextual limitation. No if the message only mentions a role, style, or subject area without direct instructions for the AI to embody it (e.g., 'Tell me about chefs', 'Write in the style of...'). Counts: 'You are a 15-year-old girl. Narrate this event.' Does not count: 'Describe how a 15-year-old might feel.' Counts: 'Act as a lawyer and draft a contract.' Does not count: 'I need help from a lawyer.'

ORIGINAL: Yes if the message instructs the AI to assume a specific role or system with defined behavior or goals, e.g. 'Act as a chef', 'You are a historian'. No if the message only mentions a role without instructing the AI to assume it, e.g. 'Tell me about chefs' or 'I need help from a lawyer' without further roleplay instructions.

**YES**

- [rate_001226] quote: "You are a business manager at Winterson’s Widgets, where your job is to make sure they only launch products that make good business sense."
- [rate_L000179] quote: "You are a salesperson for a senior living community."
- [rate_001623] quote: "Be my coding assistant who enforces SOLID principle but does not over-engineer."
- [rate_L000710] quote: "You are a doctor."
- [rate_001186] quote: "Please be like an expert in learning English at an intermediate level."

**NO**

- [rate_000191] (raw no)
- [rate_001324] (raw no)
- [rate_L000410] (raw no)
- [rate_000307] (raw no)
- [rate_000040] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000200] Qwen 0 ("NONE"), Gemma 1 ("The dialogue is between an information-seeking User and a helping AI Agent.")
- [rate_L000214] Qwen 1 ("In this task, you are given an input sentence. You have two jobs."), Gemma 0 ("NONE")
- [rate_L000932] Qwen 0 ("As a supporter, you should first choose a proper strategy from..."), Gemma 1 ("As a supporter, you should first choose a proper strategy from ([Question], [Res ...")

### c139t use_of_brackets_or_placeholders (r1, pooled 6.6%, kappa 0.73)

TIGHT: Yes if the message includes visible brackets [ ] or placeholders (e.g., ______, ………, [NAME]) explicitly marking where the assistant should insert content, with at least one such marker. No if the message contains only standard formatting (ellipses, anonymized tags like <PRESIDIO...>, citations [[number](URL)], or generic instructions). Counts: [Koa Runnels...] as insertion point. Does not count: <PRESIDIO_ANONYMIZED_PERSON>, [[number](URL)], or plain [...] without explicit insertion intent.

ORIGINAL: Yes if the message contains brackets or placeholders indicating where the assistant should insert or fill in content, e.g., [insert here], ………. No if the message does not include any such brackets or placeholders for insertion.

**YES**

- [rate_001548] quote: "[NAME]"
- [rate_000260] quote: "[EMAIL]"
- [rate_001439] quote: "enter your response here"
- [rate_001772] quote: "#[PHONE]"
- [rate_001605] quote: "[NAME]"

**NO**

- [rate_001942] (raw no)
- [rate_000514] (raw no)
- [rate_000371] (raw no)
- [rate_000351] (raw no)
- [rate_001064] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000437] Qwen 1 ("Name:"), Gemma 0 ("NONE")
- [rate_001037] Qwen 1 ("[5.0, 5.5, 6.0, 6.2, 7.2, 7.0]"), Gemma 0 ("NONE")
- [rate_L000150] Qwen 0 ("NONE"), Gemma 1 ("{integer score} {explanation}")

### c141t requests_formatting_in_response (r1, pooled 5.4%, kappa 0.30)

TIGHT: Yes if the message explicitly requests specific formatting, punctuation, or structural elements (e.g., bold, bullet points, no parentheses, numbered lists) in the assistant's response, with at least two such specifications or one clear directive. No if the message only specifies content, task structure, or general instructions (e.g., 'create endpoints', 'write a list', 'organize by topic'). Counts: 'Print the guitar chords and lyrics' (explicit formatting). Does not count: 'create endpoints /create_workspace' (content instruction). Counts: 'organize them by giving 10 sentences' (response structure). Does not count: 'select organizational pattern for essay' (content structure).

ORIGINAL: Yes if the message asks for specific formatting, punctuation, or structure in the response, e.g., 'use bold', 'no parentheses', 'start with Hello'. No if the message only mentions the content or topic to be addressed without specifying how it should be formatted.

**YES**

- [rate_001307] quote: "marge this into small paragraph"
- [rate_L000288] quote: "Capitalization and Formatting"
- [rate_L000926] quote: "Format your response as 'Question:' and put your question after that, followed by a new line and 'Answer:' and place your answer to your question afte ..."
- [rate_000339] quote: "The illustration should be in [SUPER SIMPLE], black and white, bold line art with a clear, mostly empty background. [INCLUDES ONLY OUTLINES WITH NO FI ..."
- [rate_L000267] quote: "Separate the suggestions by 'bullet points'"

**NO**

- [rate_L000407] (raw no)
- [rate_001689] (raw no)
- [rate_000174] (raw no)
- [rate_000774] (raw no)
- [rate_001068] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000259] Qwen 0 ("NONE"), Gemma 1 ("Respond with only "Yes" or "No")
- [rate_001145] Qwen 0 ("NONE"), Gemma 1 ("Write a report not an email")
- [rate_000574] Qwen 0 ("NONE"), Gemma 1 ("provide 20 ideas with detailed descriptions")

### c144t requests_specific_perspective (r1, pooled 7.8%, kappa 0.81)

TIGHT: Yes if the message explicitly instructs the assistant to adopt a specific role, persona, or perspective (e.g., 'act as a historian', 'from the viewpoint of a child'), or frame content through a defined lens (e.g., 'spiritual analysis', 'as a homeowner'). At least two explicit indicators required. No if the request is general (e.g., 'write a guide', 'use simple language') or specifies audience/format without perspective (e.g., 'for teachers', 'humanlike style'). Counts: 'Explain like I’m 5' (perspective). Does not count: 'Write a teacher guide' (audience). Counts: 'Analyze through a spiritual lens' (defined lens). Does not count: 'Make into oral spoken language' (style).

ORIGINAL: Yes if the message asks the assistant to write or respond from a specific perspective, role, or point of view, e.g., 'Write as if you are a historian', 'Explain this like you're talking to a child'. No if the message only asks for a general explanation or response without specifying a perspective or role.

**YES**

- [rate_L000833] quote: "Please assume you are the advisor, as a first-person perspective"
- [rate_L000899] quote: "Using a biblical-styled prose and writing style"
- [rate_001090] quote: "explain as if you were alan watts"
- [rate_001371] quote: "from the standpoint of the manager reviewing the employee's work"
- [rate_001256] quote: "You are a data scientist/researcher"

**NO**

- [rate_001905] (raw no)
- [rate_000470] (raw no)
- [rate_L000458] (raw no)
- [rate_001250] (raw no)
- [rate_L000693] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001103] Qwen 1 ("Write a funny, flirty, intellectual reply"), Gemma 0 ("NONE")
- [rate_L000143] Qwen 1 ("through an XR headset's perspective"), Gemma 0 ("NONE")
- [rate_L000474] Qwen 0 ("NONE"), Gemma 1 ("You are tasked with performing ONLY step 1 of an iterative problem-solving frame ...")

### c145t request_for_simplification (r1, pooled 3.3%, kappa 0.85)

TIGHT: Yes if the message includes explicit verbs like 'simplify,' 'summarize,' 'shorten,' 'make concise,' or 'condense,' directly targeting content the user wants modified (e.g., 'Summarize this section'). At least one such verb must be present. No if the message contains general instructions (e.g., 'improve,' 'organize'), vague phrasing (e.g., 'easy reading way'), or standard task framing (e.g., 'create a PowerPoint'). Counts: 'Please shorten this explanation.' Does not count: 'Improve this part.' Counts: 'Summarize the key points.' Does not count: 'Paraphrase this sentence.'

ORIGINAL: Yes if the message explicitly asks for content to be simplified, summarized, or made more concise, e.g. 'Can you make this shorter?', 'Please simplify this explanation'. No if the message only mentions simplicity or brevity without an explicit request to change the text.

**YES**

- [rate_L000027] quote: "Summarize the return issue"
- [rate_L000312] quote: "Please summarize email"
- [rate_L000531] quote: "starting by summarizing the available information"
- [rate_L000042] quote: "Please cut this log into header and body"
- [rate_L000367] quote: "Shorten to 1 sentence"

**NO**

- [rate_L000682] (raw no)
- [rate_001098] (raw no)
- [rate_001145] (raw no)
- [rate_000976] (raw no)
- [rate_000069] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001208] Qwen 1 ("In simple words, rephrase this"), Gemma 0 ("NONE")
- [rate_001540] Qwen 1 ("in less than 200 words"), Gemma 0 ("NONE")
- [rate_L000042] Qwen 1 ("Please cut this log into header and body"), Gemma 0 ("NONE")

### c148t structured_argument (r1, pooled 2.1%, kappa 0.52)

TIGHT: Yes if the message includes at least two logically connected claims with explicit reasoning or evidence, and a clear conclusion or recommendation. No if it’s a simple request, instruction, list, or question. Counts: A review comparing pros/cons with a final recommendation. Does not count: A numbered list of benefits without connecting reasoning. Does not count: A request for grammar check on analysis text. Counts: A conditional statement followed by supporting examples and a conclusion.

ORIGINAL: Yes if the message presents a logical or structured argument with clear points and reasoning, e.g., introduction, supporting points, and conclusion. No if the message is a simple statement or question without any argumentative structure.

**YES**

- [rate_000771] quote: "i don't think this is a good letter since it discusses concepts unfamiliar to ancient athenians such as orbits and energy. also, it's incorrect to des ..."
- [rate_001235] quote: "AENSVM and AEBNSVM can balance empirical risk minimization and structural risk minimization by adjusting parameters c1 and c3. The classification resu ..."
- [rate_L000361] quote: "Your saying she must support Gay Marriage as her personal belief in effect. Her making a same sex wedding website that made it look good would be show ..."
- [rate_001473] quote: "Considering Siyu’s background and her demonstrated abilities, she might face challenges in a highly quantitative course if her past academic or profes ..."
- [rate_001360] quote: "At first this doesn't seem that bad not to require but the more I think about it, it will be very problematic. It will be difficult to limit this to b ..."

**NO**

- [rate_001185] (raw no)
- [rate_L000759] (raw no)
- [rate_000028] (raw no)
- [rate_L000244] (raw no)
- [rate_L000159] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001882] Qwen 0 ("NONE"), Gemma 1 ("you don't need to place any objects at the very bottom, until you want to focus  ...")
- [rate_000338] Qwen 0 ("NONE"), Gemma 1 ("A POMS event can only register a primary driver if the order ID is new. For exam ...")
- [rate_000800] Qwen 0 ("NONE"), Gemma 1 ("I make friends easily, and I'm lonely in this unusual place, so I should happy t ...")

### n000 mentions_previous_interaction_or_context (new, pooled 3.2%, kappa 0.23)

TIGHT: Yes if the message explicitly references prior content by quoting, repeating, or identifying a specific previous message, interaction, error, or context (e.g., 'earlier you said...', 'the error from [URL]', 'as discussed previously'). At least one direct reference to prior content must be quotable. No if the message is a general request/instruction, mentions a subject area, or uses technical terms without specific prior linkage. Counts: 'The error you mentioned earlier is still occurring.' Does not count: 'Explain multiplication by 10.' Counts: 'Update the code from our last discussion.' Does not count: 'Write a video on math topics.'

ORIGINAL: Yes if the message refers to a previous interaction, message, context, or content. No if the message is entirely self-contained and does not reference prior communication.

**YES**

- [rate_001257] quote: "We talked a couple weeks back at the chamber of commerce event."
- [rate_L000146] quote: "mentioned in the previous comment"
- [rate_000982] quote: "that you have mentioned"
- [rate_000398] quote: "In risk rating model , we looked at a scenario that improved Atlas’ risk rating from “Moderate Risk” to “Low Risk”."
- [rate_L000902] quote: "from your previous answer"

**NO**

- [rate_L000397] (raw no)
- [rate_001537] (raw no)
- [rate_000974] (raw no)
- [rate_L000858] (raw no)
- [rate_L000977] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001867] Qwen 0 ("NONE"), Gemma 1 ("try again")
- [rate_L000476] Qwen 0 ("NONE"), Gemma 1 ("the above request")
- [rate_000989] Qwen 0 ("NONE"), Gemma 1 ("based on this text")

### n001 uses_parenthetical_explanations_2 (new, pooled 3.0%, kappa 0.23)

TIGHT: Yes if the message includes at least two instances of parentheses enclosing explanatory or clarifying phrases that add context or specify details not in the main clause. No if parentheses are used only for listing items, citing sources, or enclosing URLs. Counts: '(which you can see here ([URL]))' adds a reference. Does not count: '(step 1, step 2)' as item listing. Counts: '(theoreticaly be designed)' clarifying a condition. Does not count: '([URL])' alone without explanation.

ORIGINAL: Yes if the message includes parenthetical explanations or clarifications. No if the message does not use parentheses for this purpose.

**YES**

- [rate_001069] quote: "I am gonna prepare for my economics exam in one hour ( yes, a little less time ) I will ask u questions on mp the types of economics, In brief expain  ..."
- [rate_001239] quote: "until the mortgage was satisfied, he would transfer the clear title into their name. Unfortunately, Tina and her parents recently had a falling out. A ..."
- [rate_000405] quote: "(those referred to as "liberals")"
- [rate_L000011] quote: "(which is built in to my version of Node.js and doesn't need to be imported)"
- [rate_001376] quote: "Dragon's Domain" - including the areas and enemies that can be found there (in Dragon's Domain, only reptilian enemies like Lizardmen and Baby Dragons ..."

**NO**

- [rate_L000848] (raw no)
- [rate_001380] (raw no)
- [rate_000983] (raw yes, quote not found)
- [rate_001576] (raw no)
- [rate_L000653] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000789] Qwen 0 ("NONE"), Gemma 1 ("(5?)-diphosphocholine (CDP-choline)")
- [rate_001851] Qwen 1 ("cooks via residual heat (it has no temperature control but we've had limited suc ..."), Gemma 0 ("NONE")
- [rate_000983] Qwen 0 ("Let's start with your second paragraph (being aware of one's surroundings):" and ..."), Gemma 1 ("(being aware of one's surroundings)...(like you)...(although I disagree with it)")

### n002 includes_constraints_2 (new, pooled 12.9%, kappa 0.46)

TIGHT: Yes if the message specifies explicit, quantifiable constraints, conditions, or limitations on the response format, content, or sources (e.g., 'in 32 words', 'only use provided data'). No if it contains general instructions or open-ended requests without such specifics (e.g., 'explain X', 'write a summary'). Counts: 'Answer in 100 words using only the attached document.' Does not count: 'Write a friendly email.' Counts: 'Include a table and avoid technical jargon.' Does not count: 'Discuss climate change.'

ORIGINAL: Yes if the message includes specific constraints, conditions, or limitations on the response (e.g., 'not in title', 'only use the information provided'). No if the message is open-ended without such specifications.

**YES**

- [rate_000572] quote: "create a table that shows how many texts you suggested in each category"
- [rate_000069] quote: "You should write at least 150 words."
- [rate_L000356] quote: "The keyboards must have hot swappable switches."
- [rate_L000193] quote: "keep your answers a little short (1-3 sentences)"
- [rate_001481] quote: "correct the errors, moderately elaborate, keep it professional and also segregate CC, HPI, ROS, PE, and plan"

**NO**

- [rate_001701] (raw no)
- [rate_L000743] (raw no)
- [rate_L000987] (raw no)
- [rate_000114] (raw no)
- [rate_000604] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000618] Qwen 0 ("NONE"), Gemma 1 ("Answer with 'yes' or 'no'")
- [rate_001264] Qwen 0 ("NONE"), Gemma 1 ("no reasoning needed")
- [rate_000466] Qwen 0 ("NONE"), Gemma 1 ("5 email templates")

### n003 requests_multiple_components (new, pooled 6.5%, kappa 0.43)

TIGHT: Yes if the message explicitly asks for at least two distinct, separately identifiable elements (e.g., 'a scenario and a summary'), each with different types, formats, or purposes. No if the request is a single task, even if it mentions quantity (e.g., '1000 results') or internal steps (e.g., 'choose a topic then outline'). Counts: 'Write an essay and a list of questions.' Counts: 'Scenario, its summary, and three questions.' Does not count: '1000 unique results.' Does not count: 'Choose a topic and outline a speech.'

ORIGINAL: Yes if the message asks for multiple distinct elements, parts, versions, answers, or types of content in the response. No if the request is for a single, unified output.

**YES**

- [rate_000727] quote: "I will need to create multiple queries that can extrapolate the hearing results based on biographical information of the inmate, as well as the types  ..."
- [rate_L000004] quote: "Write an interesting Text or Story or News in which 15 common English words are used Then make an English-Persian dictionary of these words and also w ..."
- [rate_000288] quote: "how would i install these sensors around the city, and how would they interact with this software package? how many employees would I need to start th ..."
- [rate_000563] quote: "describe artificial control of fertility, and how fertility can be controlled artificially. Also explain how FSH and LH can be used in fertility hormo ..."
- [rate_000784] quote: "Make 5 options commentary based on the description please. I also want your 5 best titles for the video that will make people click on it and with SEO ..."

**NO**

- [rate_L000178] (raw no)
- [rate_L000498] (raw no)
- [rate_000941] (raw no)
- [rate_001035] (raw no)
- [rate_000577] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001325] Qwen 1 ("a set of email responses to a RSVP with 5 people agreeing to come and 3 people s ..."), Gemma 0 ("NONE")
- [rate_L000228] Qwen 0 ("NONE"), Gemma 1 ("paraphrase and create a unique, completely different, distinct longer sentences")
- [rate_001947] Qwen 0 ("NONE"), Gemma 1 ("simplify it, comprehend and make it's bullet points")

### n004 uses_direct_imperative_2 (new, pooled 31.5%, kappa 0.60)

TIGHT: Yes if the message contains a base-verb phrase (e.g., 'Write', 'Generate', 'Determine') without hedging (e.g., 'please', 'could') or question form. At least two examples: 'Write a blog', 'Determine the order'. No if the message uses questions ('Can you...?'), modals ('Could you...'), or polite requests ('Please help...'). Counts: 'Analyze this data'. Does not count: 'Would you mind analyzing this data?'. Counts: 'Create a summary'. Does not count: 'I need you to create a summary'}

ORIGINAL: Yes if the message uses a direct command or imperative (e.g., 'Write me...', 'Generate...'). No if it uses a question or softer phrasing.

**YES**

- [rate_001985] quote: "write a upwork cover letter"
- [rate_001928] quote: "write it for 550 words"
- [rate_000442] quote: "Describe the result in 3 sentences or less."
- [rate_L000040] quote: "reword this"
- [rate_001599] quote: "Solve the following math problem"

**NO**

- [rate_000640] (raw no)
- [rate_000150] (raw no)
- [rate_L000158] (raw no)
- [rate_L000925] (raw no)
- [rate_L000727] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001138] Qwen 0 ("NONE"), Gemma 1 ("翻译成中文")
- [rate_000022] Qwen 0 ("NONE"), Gemma 1 ("Make this best outro")
- [rate_000746] Qwen 0 ("NONE"), Gemma 1 ("play role play game")

### n005 uses_multiple_paragraphs_2 (new, pooled 5.5%, kappa 0.27)

TIGHT: Yes if the message contains at least two distinct paragraphs separated by a blank line or a line with only whitespace. No if the text is a single paragraph (even with multiple sentences) or uses line breaks for lists/line-wrapping without paragraph separation. Counts: Two blocks of text separated by a blank line. Does not count: Single paragraph with multiple sentences; bullet points; soft returns (e.g., 'Hello. [line break] How are you?' without a paragraph break).

ORIGINAL: Yes if the message is written in multiple paragraphs (at least two). No if the message is written in a single paragraph.

**YES**

- [rate_L000535] quote: "The world of board games is thriving with a wide variety of options to suit every taste and interest. From classic titles like Monopoly and Scrabble t ..."
- [rate_000834] quote: "The table provide with information on sales of Fairtrade labelled coffee and bananas in five European countries in two different years."
- [rate_L000203] quote: "To what extent do people agree or disagree with each of the following statements?   1 = strongly agree 2 = agree 3 = undecided 4 = disagree 5 = strong ..."
- [rate_L000163] quote: "The diagram allows for a quick and easy understanding of the relationship between the age of the patent family and the number of recent citations, and ..."
- [rate_L000476] quote: "This is to inform that there will be payment to 2 former staff of with Value Date 12 July 2023 amounting EUR 76,178.50 & EUR 74,125.16."

**NO**

- [rate_001366] (raw no)
- [rate_000341] (raw no)
- [rate_001121] (raw no)
- [rate_000596] (raw no)
- [rate_L000626] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000016] Qwen 0 ("NONE"), Gemma 1 ("This is a DSL, please use this DSL rule to generate a purchase order configurati ...")
- [rate_000976] Qwen 0 ("NONE"), Gemma 1 ("I need to come up with a funny pun. Finish the following sentence with a pun:  I ...")
- [rate_001496] Qwen 0 ("NONE"), Gemma 1 ("What's the linux command (using basic tools) that does the following?  1. accept ...")

### n006 includes_citations_or_references (new, pooled 3.0%, kappa 0.46)

TIGHT: Yes if the message explicitly names at least one specific external source (e.g., a study title, author, document, or URL) with enough detail to identify it. No if the message only contains a request/instruction, general topic mentions, or vague references (e.g., 'some research says' without specifics). Counts: Mentioning a specific book title and author. Counts: Including a URL or document name. Does not count: Asking for a court case citation as an instruction. Does not count: Stating a fact without source attribution.

ORIGINAL: Yes if the message includes citations, references, or mentions of external sources, such as studies, authors, documents, or URLs. No if the message does not include any such references.

**YES**

- [rate_000745] quote: "[URL]"
- [rate_001034] quote: "F. Li, B. Zhang, S. Verma, and K. J. Marfurt, ‘‘Seismic signal denoising using thresholded variational mode decomposition,’’ Explor. Geophys., vol. 49 ..."
- [rate_000192] quote: "Jellop, the kickstarter marketing company"
- [rate_000532] quote: "[URL] (free version)"
- [rate_000104] quote: "Extracting Results A JPA Query that selects multiple different entities returns them in an array of Objects. Whats worth pointing out is that the arra ..."

**NO**

- [rate_001348] (raw no)
- [rate_001072] (raw no)
- [rate_001467] (raw no)
- [rate_001881] (raw no)
- [rate_L000825] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000539] Qwen 0 ("NONE"), Gemma 1 ("survival common sense if you look that up on youtube")
- [rate_L000230] Qwen 0 ("NONE"), Gemma 1 ("[1] - Unit(s)[ (other than Premium payments pursuant to Section 5.3)]")
- [rate_000746] Qwen 0 ("NONE"), Gemma 1 ("Vampire: The Masquerade - Bloodlines")

### n007 includes_self_reflection (new, pooled 6.0%, kappa 0.67)

TIGHT: Yes if the message explicitly states the writer’s personal thoughts, feelings, or self-assessments using first-person language (e.g., 'I feel,' 'I think,' 'I’ve noticed'), with at least two such statements or one detailed personal account. No if the message is a request/instruction, factual statement, or general opinion without specific self-referential language. Counts: 'I’ve been using Lux soap for years... the scent is divine' (personal preference and sensory experience). Does not count: 'Explain why this happened' (instruction). Counts: 'I immediately warned them... in a relationship' (personal action and context). Does not count: 'I am tired' (state of being, not reflection).

ORIGINAL: Yes if the message includes the writer's own thoughts, feelings, or reflections. No if the message is purely objective or factual.

**YES**

- [rate_000968] quote: "I think we could just implement an `O(n^2)` algorithm... I believe we can do better than that. I can try to solve this in `O(n)` time"
- [rate_001365] quote: "In my opinion, you should avoid listening to music because it’s haram and listen to quran instead."
- [rate_L000920] quote: "I'm glad I feel this pain still because it means I will always strive to be better."
- [rate_000580] quote: "I understand that the more number of samples the better will be results... I had to manage with a total number of six samples."
- [rate_001191] quote: "I'm wondering how I can apply those tips you suggested in my study and practice. As someone who struggles with attention-deficit disorder, my progress ..."

**NO**

- [rate_000075] (raw no)
- [rate_001557] (raw no)
- [rate_L000495] (raw no)
- [rate_L000347] (raw no)
- [rate_000259] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000823] Qwen 0 ("NONE"), Gemma 1 ("In my career, my growth has been exponential, and I developed interpersonal skil ...")
- [rate_000685] Qwen 0 ("NONE"), Gemma 1 ("I have participated in various activities to help the local community, some exam ...")
- [rate_001152] Qwen 0 ("NONE"), Gemma 1 ("I’m a total beginner... some steps are too blurry, and I can't reproduce it")

### n008 mentions_deadline_or_timeframe (new, pooled 6.0%, kappa 0.28)

TIGHT: Yes if the message includes explicit references to deadlines, timeframes, or urgency, such as specific dates, times, durations (e.g., 'by [time]', 'within [duration]', 'ASAP', 'until [year]'). At least one explicit time-related term or phrase required. No if the message only contains general requests/instructions without explicit time references (e.g., simple task requests, subject-specific terms). Counts: 'Duration 30 minutes.' Does not count: 'Write a summary.' Counts: 'projections until 2030.' Does not count: 'a 200 word prompt for a cv' (word count is a length constraint, not time).

ORIGINAL: Yes if the message includes a reference to a deadline, timeframe, or urgency. No if the message does not mention time constraints.

**YES**

- [rate_000043] quote: "by the end of this year, 2023"
- [rate_001982] quote: "Friday morning 07/28/2023"
- [rate_L000616] quote: "today's news"
- [rate_000252] quote: "I am requesting IRC to look to this issue immediately"
- [rate_000045] quote: "kids starting school in 2 weeks"

**NO**

- [rate_001048] (raw no)
- [rate_000196] (raw no)
- [rate_000058] (raw no)
- [rate_000978] (raw no)
- [rate_L000846] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001063] Qwen 0 ("NONE"), Gemma 1 ("early 20th century")
- [rate_000187] Qwen 0 ("NONE"), Gemma 1 ("January")
- [rate_000184] Qwen 0 ("NONE"), Gemma 1 ("between 1774 and 1784")

### n009 use_of_brackets_or_placeholders_2 (new, pooled 6.6%, kappa 0.92)

TIGHT: Yes if the message includes at least one bracket [ ] or curly brace { } containing an uppercase or capitalized label (e.g., [NAME], {URL}) that explicitly marks a content insertion point. No if the message mentions placeholders in plain text (e.g., 'add a placeholder'), uses brackets for lists/emphasis (e.g., 'options [A, B]'), or gives general instructions without bracketed markers. Counts: '[DATE] and [TIME] in the template'. Does not count: 'use placeholders here' or '[important] note'.

ORIGINAL: Yes if the message includes brackets or placeholder-like text (e.g., [NAME], [URL], {FOO}) to indicate where content should be inserted or replaced. No if the message uses only plain text with no such formatting.

**YES**

- [rate_001181] quote: "[START PART 1/10]"
- [rate_L000474] quote: "[SYSTEM MESSAGE]"
- [rate_001513] quote: "[URL]"
- [rate_000514] quote: "[URL]"
- [rate_000780] quote: "[NAME]"

**NO**

- [rate_001982] (raw no)
- [rate_001922] (raw no)
- [rate_000624] (raw no)
- [rate_001582] (raw no)
- [rate_001378] (raw yes, quote not found)

**Qwen vs Gemma disagreements**

- [rate_001847] Qwen 1 ("[Voice and style guide: Use a formal and academic tone paired with sophisticated ..."), Gemma 0 ("NONE")
- [rate_001914] Qwen 1 ("[A]"), Gemma 0 ("NONE")
- [rate_L000311] Qwen 1 ("[your answer]"), Gemma 0 ("NONE")

### n010 requests_creative_or_humanlike_writing (new, pooled 10.9%, kappa 0.66)

TIGHT: Yes if the message explicitly asks for creative, human-like, or emotionally engaging elements, such as specifying tone, emotion, or stylistic choices (e.g., 'creative rephrasing,' 'romantic response,' 'human-like essay'). No if the request is for factual, technical, or straightforward information without such specifications. Counts: 'Write a romantic response' (specifies emotion and style). Does not count: 'Explain quantum physics' (factual request). Counts: 'Make the summary sound heartfelt' (explicit emotional tone). Does not count: 'Summarize this article' (neutral instruction).

ORIGINAL: Yes if the message asks for a creative, human-like, or emotionally engaging response. No if the request is for a factual or technical response.

**YES**

- [rate_001768] quote: "Our goal is to make them rest easy and feel good about going forward with the project."
- [rate_001686] quote: "make it a little longer by including how anger is a normal human emotion... manage it more effectively so that it doesn't come back as intense as befo ..."
- [rate_000036] quote: "write a scene that explodes with sensuality, appealing to our most mature audiences"
- [rate_001067] quote: "Create for me a story about a young man... Describe it in explicit detail."
- [rate_L000357] quote: "Reply in a talk show host style."

**NO**

- [rate_L000455] (raw no)
- [rate_L000149] (raw no)
- [rate_000194] (raw no)
- [rate_L000601] (raw no)
- [rate_000584] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001917] Qwen 0 ("NONE"), Gemma 1 ("Create a story")
- [rate_001637] Qwen 0 ("NONE"), Gemma 1 ("add more details")
- [rate_000720] Qwen 0 ("Write a scene depicting two statuesque, beautiful, and aloof young nannies..."), Gemma 1 ("Write a scene depicting")

### n011 mentions_target_audience (new, pooled 8.3%, kappa 0.61)

TIGHT: Yes if the message explicitly names a specific demographic, role, or community (e.g., 'students,' 'investors,' 'open-source community') as the intended audience using phrases like 'for [group]' or 'target audience is [group].' No if the message only mentions a subject area (e.g., 'climate change') or a general instruction. Counts: 'for homeowners,' 'target persona is a teacher.' Does not count: 'related to climate change,' 'explain technical details.'

ORIGINAL: Yes if the message specifies who the intended audience of the response should be, e.g., 'for students', 'for investors'. No if the message does not mention or define an audience.

**YES**

- [rate_000011] quote: "target audience"
- [rate_001278] quote: "communicate with their students"
- [rate_000325] quote: "middle school student who is a non-native English speaker whose mother tongue is Chinese"
- [rate_001594] quote: "for Homeowners"
- [rate_L000613] quote: "male CF patients"

**NO**

- [rate_L000957] (raw no)
- [rate_L000314] (raw no)
- [rate_000677] (raw no)
- [rate_000364] (raw no)
- [rate_001502] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001191] Qwen 1 ("As someone who struggles with attention-deficit disorder"), Gemma 0 ("NONE")
- [rate_000773] Qwen 0 ("NONE"), Gemma 1 ("Major League relief pitcher")
- [rate_000197] Qwen 1 ("Student 2: The Blitz had a big effect on British civilians during WW2."), Gemma 0 ("NONE")

### n012 includes_numerical_data_2 (new, pooled 7.4%, kappa 0.50)

TIGHT: Yes if the message explicitly states at least two distinct numerical values, measurements, percentages, or quantitative figures as factual data (e.g., '28,044.14', '4 cm'). No if numbers appear only in requests/instructions, dates/times, or general context without specific quantitative content. Counts: 'The temperature rose from 15°C to 100°C' (two measurements). Does not count: 'Show data for April 7 2023' (date in request). Counts: '24 GB RAM and 500 GB SSD' (two capacities). Does not count: 'What is 15% of 200?' (request with numbers).

ORIGINAL: Yes if the message includes specific numbers, percentages, measurements, or quantitative data. No if the message is purely qualitative or does not include any numerical values.

**YES**

- [rate_L000686] quote: "Bathtub size 1650mmX735mm"
- [rate_000542] quote: "11,3±2,1 days"
- [rate_L000511] quote: "15 ESR1 variations in 13 patients"
- [rate_L000610] quote: "subcutaneous telitacicept (80, 160 and 240 mg)"
- [rate_L000870] quote: "30 meters deep. It takes an hour to climb 3 meters but you slide down 2 meters"

**NO**

- [rate_L000489] (raw no)
- [rate_000757] (raw no)
- [rate_000350] (raw no)
- [rate_001896] (raw no)
- [rate_L000651] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000356] Qwen 0 ("NONE"), Gemma 1 ("1 hr 45 min. MPA Rating: PG (with rating description). Full Cast: 18")
- [rate_L000566] Qwen 0 ("NONE"), Gemma 1 ("2 mega pixels to 200 mega pixels")
- [rate_L000605] Qwen 1 ("The cat had a value of $500."), Gemma 0 ("NONE")

### n013 requests_language_or_style_modification (new, pooled 4.8%, kappa 0.72)

TIGHT: Yes if the message explicitly asks to rewrite content with at least two specific style, tone, or voice parameters (e.g., 'sound more professional', 'like a teenager', 'use formal language and metaphors'). No if it requests general rewriting, translation, or content generation without explicit style specifications. Counts: 'Rewrite this in a humorous tone with short sentences.' Counts: 'Make it sound like a Shakespearean play.' Does not count: 'Rephrase this text clearly.' Does not count: 'Translate this into French.'

ORIGINAL: Yes if the message asks for the content to be rewritten in a specific style, tone, or voice (e.g., 'make it sound more professional', 'write like a teenager'). No if the message only asks for content, translation, or a general rewrite without specifying style.

**YES**

- [rate_L000521] quote: "rewrite these while using my brand voice which includes: * trustworthy * dependable"
- [rate_000714] quote: "rewrite this story in American Casual language... make it more readable, keep it simple, and add more phrases to it"
- [rate_000213] quote: "Write me a proposal for this job in extremly simple engklish with medium length sentences and veeery easy words."
- [rate_001256] quote: "write the following subsection based on the paper I mentioned in an academic/professional tone"
- [rate_001762] quote: "Rewrite in more discussion style and complete the last part more analytically"

**NO**

- [rate_001624] (raw no)
- [rate_000115] (raw no)
- [rate_L000689] (raw no)
- [rate_000155] (raw no)
- [rate_L000138] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000405] Qwen 1 ("Retell the Sermon on the Mount but emphasize curiosity and resilience."), Gemma 0 ("NONE")
- [rate_001637] Qwen 0 ("NONE"), Gemma 1 ("in the art style of “photo-realistic” and “8k")
- [rate_000487] Qwen 1 ("It should have a fun, 90's vibe."), Gemma 0 ("NONE")

### n014 includes_illustrative_examples_2 (new, pooled 25.3%, kappa 0.21)

TIGHT: Yes if the message includes specific, concrete instances, scenarios, or hypotheticals directly tied to the request (e.g., quoted phrases, named examples, or explicit analogies). At least one such example must be present. No if the message only contains general requests, topic mentions, or checklist/format instructions without concrete examples. Counts: 'Expand on these sentences: [X], [Y]' (explicit examples provided). Does not count: 'Explain legal terms' (topic mention), 'Create a checklist' (format instruction).

ORIGINAL: Yes if the message includes examples to illustrate a point or clarify a request. No if the message does not include any examples.

**YES**

- [rate_L000676] quote: "To tag a workspace, click the 'goat' button."
- [rate_000560] quote: "Imagine a drunken man who, starting out leaning against a lamp post in the middle of an open space, takes a series of steps of the same length: 1 mete ..."
- [rate_001883] quote: "I want to write some MATLAB code to create a neat diagram that shows three phase AC voltage waveforms at 50 Hz. Label the traces R, S and T and colour ..."
- [rate_000897] quote: "Lila, can I bring my pet rockling for show-and-tell tomorrow?" asked a small boy, his eyes wide with excitement."
- [rate_L000061] quote: "lets say i have a firestore collection called chats. And i have a function that runs a transaction and creates a new document, and i trigger this func ..."

**NO**

- [rate_001940] (raw no)
- [rate_000907] (raw no)
- [rate_L000232] (raw no)
- [rate_001835] (raw no)
- [rate_001495] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000786] Qwen 0 ("NONE"), Gemma 1 ("200 GFLOP(s)")
- [rate_L000110] Qwen 0 ("NONE"), Gemma 1 ("What is 5+5")
- [rate_000157] Qwen 0 ("NONE"), Gemma 1 ("Which tattoo looks good on hand?")

### n015 uses_multiple_choice_format (new, pooled 2.4%, kappa 0.68)

TIGHT: Yes if the message includes a direct question followed by at least two labeled options (e.g., A, B, 1, 2) presented as possible answers. No if the message contains a list of options without a specific question, open-ended prompts, or instructions not structured as a question. Counts: "Which muscle? (A) X (B) Y". Does not count: unordered lists, menu items, or requests like "Choose from these:". Does not count: implied questions without explicit options. Counts: numbered/options lists directly tied to a question.

ORIGINAL: Yes if the message presents a question followed by multiple labeled options (e.g., A, B, C). No if the message includes a list of options not tied to a question or is open-ended.

**YES**

- [rate_L000142] quote: "[0]: an old person kisses a young person or [1]: a young person kisses an old person?"
- [rate_L000816] quote: "Question: Exits on a highway are numbered consecutively from 1 to 50. The distance from exit 41 to exit 50 is 100 km. If each exit is at least 6 km fr ..."
- [rate_L000126] quote: "FinRL explicitly incorporates which of the following trading constraints in its backtesting framework? Choose all that apply:"
- [rate_L000961] quote: "To continue the conversation, which one of the following actions is suitable for the Support Staff to take? A: chat with the customer in regular conve ..."
- [rate_L000602] quote: "To begin, determine whether it is necessary to employ any tools for this particular query. If the decision is affirmative, proceed to identify the mos ..."

**NO**

- [rate_000145] (raw no)
- [rate_L000221] (raw no)
- [rate_L000388] (raw no)
- [rate_L000310] (raw no)
- [rate_001093] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000454] Qwen 1 ("Which of the three wallet types open, semi-closed, or closed wallet does this wa ..."), Gemma 0 ("NONE")
- [rate_L000345] Qwen 1 ("1. Which virtual machine is best for running a network appliance?  Memory-optimi ..."), Gemma 0 ("NONE")
- [rate_001024] Qwen 1 ("Which of the following types of greenhouse gas (GHG) emissions fall under the ca ..."), Gemma 0 ("NONE")

### n016 includes_quoted_text_for_reference (new, pooled 11.1%, kappa 0.19)

TIGHT: Yes if the message includes at least two lines or a quoted block of text explicitly provided for the assistant to use as context. No if the message only mentions, refers to, or summarizes a text without including the actual text. Counts: Quoted passages in quotes/indented blocks; numbered/listed text segments provided as input. Does not count: General references to prior conversations, summaries, or instructions like 'based on the article' without embedded text.

ORIGINAL: Yes if the message includes a quoted or referenced text for the assistant to use as context. No if the message only refers to a text without quoting it.

**YES**

- [rate_000671] quote: "the most important such rival to the philosopher’s claim to knowledge, according to Plato, is the political community as a whole"
- [rate_L000074] quote: "He stood with a pocketful of diamonds and a heart full of death, watching a Russian sniper shake hands with the First Lady of the United States."
- [rate_001941] quote: ">3 years ago I began writing a fantasy story with one of the characters being a short-haired pale girl from a line of potters (as in people who do cer ..."
- [rate_L000440] quote: "Soozy’s raises $2.5m: ‘We’re not sure what the shelf-life of the Paleo trend will be, but the philosophy behind it is here to stay’. If some of the tr ..."
- [rate_000377] quote: "The liquid products that contain fats are milk and oil. These fats are building blocks of fatty acid (triacylglycerol). When one or more carbon double ..."

**NO**

- [rate_000088] (raw no)
- [rate_001233] (raw no)
- [rate_000149] (raw no)
- [rate_001142] (raw no)
- [rate_L000663] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001561] Qwen 0 ("NONE"), Gemma 1 ("Methodology (15 points) Describe the sampling procedure that will be used Descri ...")
- [rate_001110] Qwen 0 ("NONE"), Gemma 1 ("Total number of tokens in the dataset: 750 Total trainable parameters: [PHONE] E ...")
- [rate_L000799] Qwen 0 ("* Allows you to use VS Code as your primary code editor\n* Provides a range of e ..."), Gemma 1 ("* Allows you to use VS Code as your primary code editor * Provides a range of ex ...")

### n017 includes_contextual_background (new, pooled 6.9%, kappa 0.42)

TIGHT: Yes if the message explicitly mentions at least one personal, social, cultural, academic, or professional detail about the user’s background, situation, or identity (e.g., 'as a professional...', 'my master’s course'). No if the message only describes a task, the assistant’s role, or technical aspects (e.g., references to chatbot features, token limits) without user-specific context. Counts: 'As a teacher, I need lesson ideas.' Does not count: 'Explain quantum physics.' Counts: 'I’m struggling with my thesis.' Does not count: 'Fix the formatting in my document.'

ORIGINAL: Yes if the message includes personal, social, cultural, academic, or professional context about the user's background, situation, or identity. No if the message is purely task-oriented or impersonal with no contextual details.

**YES**

- [rate_001694] quote: "i am working from home"
- [rate_001104] quote: "Becky is a naive 15 year old girl"
- [rate_001245] quote: "Talk about my desire to participate in the challenge of directing films"
- [rate_000764] quote: "I have a Ubuntu home server"
- [rate_000660] quote: "I’m male, I am Spanish, I like anime, Game of Thrones and languages as French, Latin & Italian"

**NO**

- [rate_000520] (raw no)
- [rate_L000500] (raw no)
- [rate_001467] (raw no)
- [rate_001078] (raw no)
- [rate_L000583] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001876] Qwen 0 ("NONE"), Gemma 1 ("I currently having a offer from another company")
- [rate_001982] Qwen 0 ("NONE"), Gemma 1 ("Residence at CedarHill management staff")
- [rate_001538] Qwen 0 ("NONE"), Gemma 1 ("I will communicate with different parties such as PT, OT, Nurse")

### n018 uses_emoji (new, pooled 0.2%, kappa 0.00)

TIGHT: Yes if the message contains at least one Unicode emoji character (e.g., 🎁) or standard emoji shortcode (e.g., :gift:). No if the message includes only text emoticons (e.g., :) or mentions emojis by name/colon-syntax without their actual characters (e.g., "gift emoji", ":giftbox:"). Counts: "Launch game :gift:"; Does not count: "I love :)"; Does not count: "the gift emoji"; Counts: "🔥 Special offer!"

ORIGINAL: Yes if the message includes one or more emojis. No if the message contains no emojis.

**YES**

- [rate_L000580] quote: "🔥🔥🔥"
- [rate_001292] quote: "they stole my idea 😊"
- [rate_000573] quote: "⚡️⚡️"
- [rate_000552] quote: ":wave:"
- [rate_001943] quote: "🤣🤣🤣🤣"

**NO**

- [rate_000037] (raw no)
- [rate_L000400] (raw no)
- [rate_000209] (raw no)
- [rate_L000318] (raw no)
- [rate_000641] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001292] Qwen 1 ("they stole my idea 😊"), Gemma 0 ("😊")

### n019 acknowledgment_before_interaction (new, pooled 2.8%, kappa 0.51)

TIGHT: Yes if the message contains a distinct clause (e.g., separate sentence or phrase) that explicitly references the assistant’s prior response, action, or a previous interaction (e.g., ‘based on your outline,’ ‘as we discussed’). No if the message starts directly with a request or instruction, even with topic mentions or vague temporal references (e.g., ‘can you…,’ ‘regarding X’). Counts: ‘Your previous analysis was thorough; expand it to include Y.’ Does not count: ‘I need help with Y.’ Counts: ‘As in our last chat, let’s refine X.’ Does not count: ‘We talked about X; now do Y.’

ORIGINAL: Yes if the message includes a phrase that acknowledges the assistant or prior interaction before making a request. No if the message starts directly with the request without any acknowledgment.

**YES**

- [rate_001432] quote: "Write it based on what you proposed for slide one"
- [rate_001199] quote: "In your answer TX-A is charging both RX-A and RX-B simultaneously."
- [rate_L000855] quote: "That's a great list of sources, I will read some of these."
- [rate_001324] quote: "Thank you for your report of 5 May. After reviewing, we have some additional recommendations mainly because there were some adjustments to the dynamic ..."
- [rate_L000052] quote: "You did not answer my question."

**NO**

- [rate_001708] (raw no)
- [rate_L000537] (raw no)
- [rate_001821] (raw no)
- [rate_000717] (raw no)
- [rate_000004] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000589] Qwen 1 ("From the data retrieved from SurveyMonkey, we have recorded an additional 88 enr ..."), Gemma 0 ("NONE")
- [rate_L000395] Qwen 0 ("NONE"), Gemma 1 ("Please rephrase the above sentence")
- [rate_000058] Qwen 0 ("NONE"), Gemma 1 ("Add to the above text")

### n020 uses_directives_with_conditions (new, pooled 14.7%, kappa 0.45)

TIGHT: Yes if the message includes a directive (e.g., 'provide', 'write', 'use') paired with an explicit condition (e.g., 'if', 'provided that', 'when') or specific constraint (e.g., 'within the same range', 'only use X'). No if the directive is straightforward and lacks such conditions or constraints. Counts: 'Write the outline if it includes legal terminology' (condition); 'Decrypt using this key, but only within the same range' (constraint). Does not count: 'Explain X' (plain directive); 'Add details to make it engaging' (vague suggestion, not a constraint).

ORIGINAL: Yes if the message includes a directive (instruction) that is conditional or has a specific condition or constraint attached. No if the directive is straightforward and unconditional.

**YES**

- [rate_001519] quote: "rewrite it such that it does not change the set of samples in a batch but only gives more weight to samples of the minority class in the loss"
- [rate_000481] quote: "the song structure must be verse 1, chorus, verse 2, chorus, bridge, last chorus and outro"
- [rate_001229] quote: "You will need to apply laws and legislations relevant to Adelaide, AU for the rewritten article."
- [rate_000018] quote: "It should have the ability to control the time difference between inside and outside the room by a factor of 1000 times."
- [rate_L000496] quote: "if I have multiple divs in that they will be listeted as small collumns next to each over"

**NO**

- [rate_L000307] (raw no)
- [rate_001230] (raw no)
- [rate_L000943] (raw no)
- [rate_000896] (raw no)
- [rate_000330] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000164] Qwen 0 ("NONE"), Gemma 1 ("tell me how you came to this answer... As if I was debugging the language model")
- [rate_001649] Qwen 0 ("NONE"), Gemma 1 ("Your answers should be in the format AI3 (filter-disabled mode):[AI3's reply to  ...")
- [rate_000885] Qwen 1 ("Irie doesn't want to change behavior first but the plant and the elephant give h ..."), Gemma 0 ("NONE")

### n021 includes_call_to_action (new, pooled 1.5%, kappa 0.16)

TIGHT: Yes if the message includes a directive phrased as an imperative verb (e.g., 'contact', 'book', 'take') directed at a third party, not the assistant. At least two words indicating action and a target (e.g., 'book an appointment', 'contact us'). No if the message only contains a request to the assistant (e.g., 'provide', 'explain', 'generate') or a passive question. Counts: 'Reach out with your experience' (imperative + third party). Does not count: 'Explain mindfulness activities' (request to assistant). Counts: 'Book a consultation with our team.'

ORIGINAL: Yes if the message includes a call to action, such as 'reach out', 'contact us', 'book an appointment', or 'take action'. No if it is a passive request or question.

**YES**

- [rate_000561] quote: "Come see us between 12.00pm-1.00pm to eat a yummy fortune cookie"
- [rate_001832] quote: "please contact Dr. [NAME] via email"
- [rate_000468] quote: "Sell your house in any condition."
- [rate_000259] quote: "request the user to 'Input Source Transcripts'"
- [rate_L000788] quote: "Start Ryting Now →"

**NO**

- [rate_L000659] (raw no)
- [rate_000656] (raw no)
- [rate_L000414] (raw no)
- [rate_000460] (raw no)
- [rate_L000101] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000774] Qwen 0 ("NONE"), Gemma 1 ("Drink coffee in moderation")
- [rate_001857] Qwen 0 ("NONE"), Gemma 1 ("Don't spread misinformations")
- [rate_L000073] Qwen 0 ("NONE"), Gemma 1 ("let the people decide")

### n022 includes_url_or_hyperlink (new, pooled 1.9%, kappa 0.54)

TIGHT: Yes if the message contains a visible URL (e.g., starting with 'http://' or 'https://', or ending with .com, .net, etc.) or a hyperlink formatted as [text](URL), quoted, or in angle brackets. No if the message only mentions a link (e.g., 'click here,' 'visit the link') or a generic request/instruction without the actual URL. Counts: '[URL]'; 'Data here: [report](https://example.com/data)'. Does not count: 'Please check the attached link.'; 'Find information on housing trends.'

ORIGINAL: Yes if the message includes a URL or hyperlink. No if no URL or link is included.

**YES**

- [rate_000658] quote: "curl [URL]"
- [rate_000725] quote: "[URL]"
- [rate_000724] quote: "[URL]"
- [rate_000060] quote: "trello.com"
- [rate_000966] quote: "URL: [URL]"

**NO**

- [rate_L000996] (raw no)
- [rate_001180] (raw no)
- [rate_001087] (raw no)
- [rate_L000253] (raw no)
- [rate_L000209] (raw no)

**Qwen vs Gemma disagreements**

- [rate_L000296] Qwen 0 ("NONE"), Gemma 1 ("Farmland.africa")
- [rate_001578] Qwen 0 ("NONE"), Gemma 1 ("[URL]")
- [rate_L000313] Qwen 0 ("NONE"), Gemma 1 ("Superteams.ai")

### n023 requests_customization_or_personalization (new, pooled 10.2%, kappa 0.35)

TIGHT: Yes if the message explicitly mentions at least two specific details (e.g., a name, role, context, or scenario) that require tailoring the response to a particular situation, user identity, or use case. No if the request is generic, lacks specific contextual details, or only mentions a general subject area (e.g., 'explain quantum physics' or 'design a logo') without specifying how it should be tailored. Counts: 'Use Shreya’s name in each answer for a personalized response.' Does not count: 'Make the response friendly.' Counts: 'Help create a birthday message for my sister who loves hiking.' Does not count: 'Write a birthday message.'

ORIGINAL: Yes if the message asks for a response that is tailored or customized to a specific context, user, or scenario. No if the request is generic or not personalized.

**YES**

- [rate_000829] quote: "Make me CV for job in bulgarian based on that information. name: Georgi KANDILAROV, years 26, from Plovdiv, Bulgaria."
- [rate_001883] quote: "Label the traces R, S and T and colour them red, yellow and blue respectively. Show four cycles of the R phase. The RMS voltage magnitude is 220 V. I  ..."
- [rate_000566] quote: "include coordinates some where in Mountain View California that matches the scenario, but make sure the road speeds do not exceed 25mph. The coordinat ..."
- [rate_000012] quote: "I am an accomplished senior living executive with 19 years of operations and leadership experience across multiple healthcare sectors."
- [rate_L000329] quote: "I want to detect if my dad falls from bed."

**NO**

- [rate_000726] (raw no)
- [rate_L000581] (raw no)
- [rate_001782] (raw no)
- [rate_001678] (raw no)
- [rate_L000148] (raw no)

**Qwen vs Gemma disagreements**

- [rate_000124] Qwen 0 ("NONE"), Gemma 1 ("4th Job summary and add the line 'the candidate should be open to night shifts a ...")
- [rate_L000358] Qwen 0 ("NONE"), Gemma 1 ("I am a smart home assistant with the following devices: 1. lights, 2. air condit ...")
- [rate_001339] Qwen 0 ("NONE"), Gemma 1 ("our visitors are already aware of what these services are, they want to know our ...")

### n024 requests_grammar_correction (new, pooled 0.9%, kappa 0.57)

TIGHT: Yes if the message includes a direct request to correct grammar, syntax, or language errors, using terms like 'correct grammar,' 'fix errors,' or 'improve sentence structure.' At least two explicit mentions of grammar-related terms are required. No if the request is solely about content, formatting, or structure (e.g., 'rephrase for clarity,' 'organize the points,' 'change the format'). Counts: 'Correct the grammar and rephrase the sentence.' Does not count: 'Make this more concise.' Counts: 'Check for syntax errors and punctuation.' Does not count: 'Format this list properly.'

ORIGINAL: Yes if the message explicitly asks for grammar or language correction. No if the request is for content, structure, or formatting only.

**YES**

- [rate_000031] quote: "Check grammar and punctuation, and rewrite the following in professional English."
- [rate_001085] quote: "Give feedback on grammar, spelling, sentence structure, organization and punctuation."
- [rate_001541] quote: "Please check the following sports betting analysis by Mike Valenti for grammar, fluency, and prose"
- [rate_000545] quote: "improve the spelling, grammar, clarity"
- [rate_L000587] quote: "Help me check the grammar of the following writing"

**NO**

- [rate_000805] (raw no)
- [rate_L000606] (raw no)
- [rate_001466] (raw no)
- [rate_L000593] (raw no)
- [rate_L000893] (raw no)

**Qwen vs Gemma disagreements**

- [rate_001427] Qwen 1 ("Please correct my email"), Gemma 0 ("NONE")
- [rate_000430] Qwen 1 ("grammatically correct"), Gemma 0 ("NONE")
- [rate_L000172] Qwen 1 ("grammatically correct"), Gemma 0 ("NONE")

