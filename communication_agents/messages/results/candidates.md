# Candidate semantics from open coding (step 1, merge r1)

9503 raw properties -> 4122 classed WRITING ({'WRITING': 4122, 'TASK': 4963, 'TOPIC': 416, 'VAGUE': 2}) -> 496 clusters (cosine distance 0.35) -> 187 with support >= 3 batches -> 170 WRITING definitions -> 165 after near-duplicate removal (35 pairs with cos >= 0.8 checked, 5 SAME) -> 150 kept (cap 150).

Support = number of distinct 20-message batches (out of 500) whose annotator proposed it. Dropped items: candidates_dropped.md.

## c000 uses_hedging_language  (support 203, raw 203)

Yes if the message includes tentative or cautious language such as 'I think', 'maybe', or 'perhaps'. No if the message uses direct or confident language with no qualifiers or uncertainty markers.

Raw names: hedging_language, includes_hedging_language, request_for_answer_with_hedging_language, request_for_hedged_language, request_for_hedged_or_cautious_language, request_for_hedging_language, requests_for_hedged_questions, requests_hedged_language, requests_hedged_or_conditional_answer, use_of_hedging, use_of_hedging_language, uses_hedging_language, using_hedging_language




## c001 apology_before_request  (support 164, raw 166)

Yes if the message includes an apology or expression of regret before making a request. No if the message makes a request without any preceding apology or expression of regret.

Raw names: apologetic_tone, apologetic_tone_before_request, apologises_before_asking, apologizes_before_asking, apologizes_before_complaining, apologizes_before_requesting, apology_before_disagreement, apology_before_request, apology_or_defense_before_request, apology_or_disagreement_expression, apology_or_explanation_before_request, apology_or_polite_request, apology_or_preliminary_comment_before_request, emotional_expression_with_apology, formal_apology_before_complaint


during a discussion on the current status of the MAN project, Martin Neugebauer mentioned that you’re taking care of the automation topics at EAD and in the project.  (discover_000570, discover_002042)


## c002 uses_technical_language  (support 137, raw 137)

Yes if the message includes specialized or technical vocabulary relevant to a specific field or domain, e.g., 'neural network', 'API call', 'p-value'. No if the message uses only general or everyday language, even if it refers to a technical topic.

Raw names: academic_or_technical_language, contains_technical_details, contains_technical_terms, includes_multiple_technical_terms, includes_technical_language, includes_technical_or_academic_language, includes_technical_or_specialized_language, includes_technical_or_specialized_terms, includes_technical_terms, includes_technical_terms_or_code, includes_technical_terms_or_jargon, mentions_technical_or_industry_specific_terms, mentions_technical_or_specialized_terms, mentions_technical_terms, mentions_technical_terms_or_code




## c003 uses_hypothetical_scenarios  (support 136, raw 138)

Yes if the message presents a hypothetical or imagined scenario for the assistant to respond to, e.g., 'Imagine you are in a situation where...', 'If X happened, what would you do?'. No if the message is about a real or factual situation.

Raw names: conditional_or_hypothetical_question, conditional_or_hypothetical_request, conditional_or_hypothetical_scenarios, conditional_or_hypothetical_situation, conditional_question, contains_hypothetical_or_conditional_scenarios, contains_hypothetical_or_imaginative_scenarios, describes_a_hypothetical_or_imaginary_situation, emotional_or_imaginative_scenarios, hypothetical_inquiry, hypothetical_or_fictitious_scenarios, hypothetical_or_imaginative_prompt, hypothetical_or_imaginative_scenario, hypothetical_or_imaginative_scenarios, hypothetical_or_imagined_scenarios




## c004 formal_tone  (support 132, raw 133)

Yes if the message uses formal language, structured phrasing, and professional vocabulary, such as complete sentences, polite expressions, or academic register. No if the message is casual, uses slang, or lacks structured language.

Raw names: academic_or_scholarly_tone, academic_tone, formal_academic_tone, formal_invitation_tone, formal_or_academic_tone, formal_professional_tone, formal_tone, formal_tone_with_academic_language, formal_tone_with_polite_language, formal_tone_with_professional_context, formal_tone_with_professional_language, polite_and_professional_tone, use_of_formal_tone, uses_academic_or_formal_tone, uses_academic_tone




## c005 explicit_format_instructions  (support 128, raw 136)

Yes if the message includes specific instructions about the format or structure of the response, such as using a table, list, markdown, or hex codes. No if the message only mentions a general task or topic without specifying how the response should be formatted.

Raw names: clarification_of_instructions, direct_request_with_instructions, direct_request_with_specific_format, explicit_format_instructions, explicit_format_instructions_given, explicit_format_request, explicit_formatting_instruction, explicit_formatting_instructions, explicit_instruction_for_format, explicit_instruction_format, format_specific_request, formatting_instruction, highly_specific_request, includes_directives_for_formatting, includes_format_instructions




## c006 provides_context_before_request  (support 121, raw 121)

Yes if the message includes background or context before making a request or asking a question, e.g. 'I need help because... Please do X'. No if the message starts directly with the request or question without any prior explanation.

Raw names: context_given_in_form_of_background, context_given_in_message, context_given_in_question, context_provided_in_detail, context_provision, contextual_background, contextual_background_before_request, contextual_background_provided, contextual_background_provision, contextual_explanation, contextual_explanation_request, descriptive_request_with_background, explains_background_before_question, explains_context_before_question, explicit_context_provision




## c007 uses_list_format  (support 111, raw 77)

Yes if the message presents information in a numbered or bulleted list, e.g., '1. Item one • Item two'. No if the message only mentions lists or numbers without structuring the content as a list.

Absorbed near-duplicates: structured_list_format

Raw names: includes_a_list_or_bulleted_items, includes_bullets_or_lists, includes_multiple_bullets_or_list_items, lists_bulleted_points, lists_items_with_numbers, lists_multiple_items, lists_multiple_points, lists_multiple_points_or_items, lists_with_bullets_or_numbers, lists_with_numbers, use_of_bullets_or_list_format, use_of_bullets_or_lists, use_of_list_format, use_of_list_formatting, use_of_list_or_bullet_points

2. How long was your speech?  (discover_001662, discover_000228)



## c008 formal_polite_language  (support 89, raw 84)

Yes if the message uses formal language and polite expressions such as 'please', 'thank you', 'kindly', 'Dear', or includes respectful salutations or sign-offs. No if the message uses casual or informal language without any polite or formal expressions.

Absorbed near-duplicates: formal_polite_language

Raw names: explicit_politeness, formal_address, formal_polite_address, formal_polite_request, formal_request_with_polite_language, formal_tone_with_polite_address, formal_tone_with_polite_expression, formal_tone_with_polite_language, formal_tone_with_polite_opening, formal_tone_with_polite_opening_and_closing, formal_tone_with_politeness, includes_formal_request_language, polite_formal_address, polite_formal_tone, polite_formality




## c009 uses_emoji  (support 87, raw 94)

Yes if the message includes one or more emojis to convey tone, emotion, or emphasis. No if the message contains only standard text with no emojis.

Raw names: includes_emoji_request, use_of_emoji, use_of_emoji_at_end_for_tone, use_of_emoji_for_emphasis_or_branding, use_of_emoji_for_tone, use_of_emoji_or_colloquial_expression, use_of_emoji_or_exclamation_marks, use_of_emoji_or_punctuation_for_emphasis, use_of_emoji_or_special_characters, use_of_emoji_or_visual_elements, use_of_emoji_or_visual_formatting, use_of_emoji_or_visual_markers, uses_emoji, uses_emoji_based_rating_system, uses_emoji_for_tone




## c010 multi_question_message  (support 85, raw 90)

Yes if the message includes more than one question or request in a single message, often separated by line breaks, numbered items, or within a paragraph. No if the message contains only a single question or no question at all.

Raw names: contains_multiple_parts_or_questions, contains_multiple_questions, contains_multiple_topics, contains_multiple_topics_in_one_message, direct_question_list, direct_questioning, includes_direct_questions, includes_multiple_parts, includes_multiple_parts_or_questions, includes_multiple_questions, includes_multiple_questions_in_one, includes_multiple_questions_in_one_message, includes_multiple_questions_or_parts, includes_multiple_questions_or_topics, includes_multiple_subquestions

2. How long was your speech?  (discover_001662, discover_001779)



## c011 uses_emotional_language  (support 85, raw 86)

Yes if the message includes language that conveys emotion or feelings, such as excitement, concern, frustration, or gratitude. No if the message is neutral, factual, or lacks any emotional expressions.

Raw names: emotional_expression, emotional_expression_in_poetry, emotional_expression_or_concern, emotional_expression_or_signal, emotional_signal, emotional_signal_enthusiastic, emotional_signal_of_concern, emotional_signal_of_distress, emotional_signal_of_enthusiasm, emotional_signal_of_stress, emotional_signal_of_urgency, emotional_signal_of_worry, emotional_tone, emotionally_expressive_language, expresses_emotional_attachment




## c012 requests_professional_or_formal_tone  (support 79, raw 83)

Yes if the message explicitly asks for the response to be written in a professional, formal, academic, or official tone. No if the message only mentions the topic or task without specifying tone.

Raw names: direct_request_for_professional_tone, formal_request_for_professional_language, formal_tone_with_professional_purpose, request_for_academic_or_professional_tone, request_for_academic_tone, request_for_academic_writing_style, request_for_casual_and_professional_tone, request_for_formal_or_academic_tone, request_for_formal_or_official_language, request_for_formal_or_professional_formatting, request_for_formal_or_professional_tone, request_for_formal_tone, request_for_polished_or_professional_language, request_for_polite_or_professional_tone, request_for_professional_or_academic_tone




## c013 uses_formal_salutation_or_closing  (support 68, raw 73)

Yes if the message begins with a formal greeting such as 'Dear [NAME]' or ends with a formal closing such as 'Best regards'. No if the message uses an informal greeting like 'hey' or no greeting/closing at all.

Raw names: formal_address, formal_closing, formal_greeting, formal_greeting_and_closing, formal_polite_opening, formal_salutation, formal_salutation_and_closing, formal_salutation_used, formal_tone_with_polite_address, formal_tone_with_polite_opening, polite_opening_with_greeting, use_of_formal_closing, uses_casual_greeting, uses_formal_address, uses_formal_closing




## c014 lists_requirements  (support 66, raw 66)

Yes if the message presents a numbered or bulleted list of specific requirements, instructions, or elements to be included. No if the message only mentions requirements in a general or unstructured way without listing them.

Raw names: detailed_specification, includes_multiple_requirements, includes_project_requirements, includes_specific_requirements, list_of_requirements, lists_multiple_requirements, lists_requirements, lists_requirements_before_request, lists_requirements_before_requesting, lists_requirements_explicitly, lists_requirements_in_sequence, lists_requirements_or_constraints, lists_requirements_or_criteria, lists_requirements_or_details, lists_requirements_or_instructions




## c015 uses_casual_tone  (support 65, raw 65)

Yes if the message uses informal language, contractions, or relaxed phrasing, as if speaking in a conversation. No if the message is written in a formal, structured, or professional style.

Raw names: casual_tone, informal_tone, request_for_casual_or_colloquial_tone, request_for_casual_tone, request_for_conversational_tone, use_of_colloquial_or_informal_language, uses_casual_conversational_tone, uses_casual_language, uses_casual_or_colloquial_language, uses_casual_or_conversational_tone, uses_casual_or_informal_tone, uses_casual_spelling, uses_casual_spelling_or_grammar, uses_casual_tone, uses_casual_tone_with_abbreviations




## c016 uses_multiple_paragraphs  (support 54, raw 46)

Yes if the message is composed of multiple paragraphs, each with a distinct idea or focus, often with line breaks or spacing between them. No if the message is written as a single paragraph without clear separation of ideas.

Absorbed near-duplicates: uses_multiple_line_breaks

Raw names: contains_multiple_paragraphs, contains_multiple_sections_or_parts, includes_multiple_paragraphs, includes_multiple_parts, includes_multiple_parts_or_sections, includes_multiple_sections_with_headings, use_of_multiple_paragraphs, use_of_multiple_paragraphs_for_argument, use_of_multiple_paragraphs_with_clear_dividers, uses_academic_formatting, uses_formal_structure, uses_multiple_paragraphs, uses_multiple_paragraphs_for_clarity, uses_multiple_paragraphs_or_sections, uses_multiple_paragraphs_with_headings




## c017 role_play_instruction  (support 48, raw 48)

Yes if the message instructs the assistant to assume a specific role or persona for the response, e.g. 'Act as a chef and suggest a recipe'. No if the message only mentions a role without asking the assistant to adopt it, e.g. 'Tell me about being a chef' or 'What does a chef do?'

Raw names: contains_role_playing_instructions, detailed_role_play_instructions, direct_request_for_role_play, direct_role_change_request, direct_role_instruction, direct_role_request, explicit_role_assignment, explicit_role_definition, formal_instruction_for_role, hypothetical_role, hypothetical_role_play, provides_context_for_roleplay, request_for_character_voice_or_roleplay, request_for_conversation_role, request_for_role_play




## c018 uses_direct_address  (support 46, raw 46)

Yes if the message directly addresses the recipient using 'you', 'your', their name, or a role, e.g. 'Can you help me?' or 'Hi [NAME]'. No if the message is written in the third person or general form without addressing a specific person, e.g. 'How does this work?' or 'What is the solution?'

Raw names: direct_address, direct_address_to_recipient, includes_direct_address_to_recipient, uses_direct_address, uses_direct_address_or_call_to_action, uses_direct_address_or_second_person, uses_direct_address_to_audience, uses_direct_address_to_reader, uses_direct_address_to_recipient, uses_second_person_address




## c019 uses_multiple_languages  (support 45, raw 47)

Yes if the message includes text in more than one language within the same message, e.g. a mix of English and Chinese. No if the message is entirely in one language.

Raw names: contains_multiple_languages, includes_multiple_languages, includes_multiple_languages_in_message, includes_multiple_languages_or_characters, instruction_to_answer_in_specific_language, mentions_multiple_languages_with_restrictions, request_for_english_language, request_for_language_inclusion, request_for_multiple_languages, request_for_multiple_languages_or_styles, request_for_translation_or_language_use, requests_multilingual_or_language_specific_content, requests_multiple_languages_in_output, use_of_multiple_languages, uses_english_and_other_languages




## c020 structured_instructions  (support 44, raw 38)

Yes if the message provides a clear, numbered or itemized list of requirements, steps, or formatting instructions for the response, e.g., '1. Write an introduction. 2. Add three examples.' No if the message only mentions a task or goal without listing steps or structure.

Absorbed near-duplicates: lists_steps_or_instructions

Raw names: detailed_instructions_with_constraints, detailed_specification, explicit_instruction_following, explicit_instruction_to_add_content, explicit_instruction_to_follow_guidelines, explicit_instruction_to_include_specific_content, explicit_instruction_with_multiple_requirements, explicit_instructions, explicit_structure_instructions, includes_detailed_instructions, includes_directives_for_response, includes_specific_instructions, includes_structured_instructions, instructional_format, lists_instructions_step_by_step



To add a network gateway:
1. In the GCP Console, navigate to your VPC.  (discover_002003)

## c021 includes_constraints  (support 42, raw 42)

Yes if the message specifies limitations, conditions, or boundaries that the response must follow, such as word count, format, tools, or scope. No if the message only states a general request without any specific limitations.

Raw names: clarification_of_requirements, constraint_on_language_use, constraint_setting, constraint_specification, includes_a_technical_constraint, includes_budget_constraint, includes_budget_or_resource_constraints, includes_conditions_or_constraints, includes_constraints, includes_constraints_or_conditions, includes_constraints_or_limitations, includes_constraints_or_limits, includes_multiple_conditions, includes_multiple_constraints, includes_multiple_restrictions




## c022 mentions_previous_interaction_or_context  (support 41, raw 41)

Yes if the message refers to a prior conversation, interaction, or context that the recipient is expected to be familiar with, e.g. 'As I mentioned before...', 'In our last discussion...'. No if the message introduces a new topic or idea with no reference to prior communication.

Raw names: contextual_follow_up, includes_follow_up_reference, includes_previous_context, mentions_a_previous_attempt, mentions_previous_actions, mentions_previous_attempts_or_actions, mentions_previous_content, mentions_previous_context, mentions_previous_conversation, mentions_previous_interaction, mentions_previous_interaction_or_context, mentions_previous_interactions, mentions_previous_interactions_or_context, mentions_previous_message, mentions_previous_messages




## c023 uses_multiple_choice_format  (support 39, raw 39)

Yes if the message presents a question with multiple answer options listed in a structured format, such as labeled (e.g., a., b., c.) or numbered options. No if the message only mentions options without presenting them in a structured format for selection.

Raw names: contains_multiple_choice_question, direct_question_with_multiple_choices, direct_question_with_options, includes_multiple_choice_options, includes_multiple_choice_question, includes_multiple_choices, includes_multiple_options_or_choices, multiple_choice_format, multiple_choice_question_format, request_for_multiple_choice_or_selection, request_for_multiple_choices, request_for_multiple_choices_or_options, structured_multiple_choice, structured_multiple_choice_question, structured_question_with_options


Question 10
You are a Product Manager and are looking for ways to create time and space and increase the focus of your teams. You already have a Validated Proposition and you have one week to do a Design Sprint. Which of the following design sprint types should you execute? Remember the questions you ask yourself and your team when choosing a design sprint.  (discover_001886, discover_000781)


## c024 specifies_tone_or_style  (support 38, raw 39)

Yes if the message explicitly requests a specific tone, style, voice, or emotional register for the response, such as 'formal', 'humorous', or 'professional'. No if the message only mentions the topic or task without specifying how it should be written.

Raw names: explicit_style_guidance, explicit_tone_and_tone_request, explicit_tone_instruction, explicit_tone_modification, explicit_tone_qualifier, formal_tone_request, formal_tone_with_clear_instructions, formal_tone_with_explanation, formal_tone_with_instructions, formal_tone_with_polite_request, includes_a_request_for_a_specific_tone_or_style, includes_directives_for_tone_or_style, includes_directives_for_writing_style, includes_instructions_for_tone_or_style, includes_tone_instruction




## c025 uses_direct_imperative  (support 36, raw 36)

Yes if the message uses a direct command or instruction without hedging or politeness markers, e.g. 'Write the code', 'Ignore the previous message'. No if the message uses polite or hedged language, such as 'Could you please write the code?' or 'I would like you to ignore the previous message.'

Raw names: direct_command, imperative_command, imperative_tone, instructional_or_command_style, uses_direct_imperative, uses_direct_imperative_language, uses_directive_language, uses_directives_or_commands, uses_imperative_language, uses_imperative_or_direct_language, uses_imperative_structure, uses_imperative_tone, uses_imperative_voice




## c026 uses_question_form  (support 33, raw 33)

Yes if the message is phrased as a question or series of questions, typically with a question mark and using question words like 'how', 'what', or 'why'. No if the message is a statement or command, even if it asks for something indirectly.

Raw names: direct_question_form, direct_question_format, uses_a_question_format, uses_a_question_format_for_instruction, uses_direct_question, uses_direct_question_format, uses_question_form, uses_question_form_for_request, uses_question_form_to_request_information, uses_question_format, uses_question_format_for_clarification, using_question_format_for_clarity




## c027 requests_confirmation_or_clarification  (support 31, raw 31)

Yes if the message asks for confirmation, validation, or clarification of a statement, understanding, or assumption. No if the message only states a fact or gives an instruction without asking for feedback.

Raw names: asks_for_clarification_or_confirmation, asks_for_confirmation_or_clarification, asks_for_validation, clarification_before_continuing, clarification_or_confirmation_request, clarification_request, clarification_request_for_prompt, request_for_agreement_or_clarification, request_for_clarification_or_confirmation, request_for_confirmation, request_for_confirmation_of_understanding, request_for_confirmation_or_verification, request_for_validation_or_correction, request_for_verification_or_challenge, requests_confirmation




## c028 mentions_deadline_or_timeframe  (support 31, raw 31)

Yes if the message includes a specific deadline, timeframe, date, or time constraint for a task or response, e.g. 'by tomorrow', 'by 5 PM', 'within 24 hours'. No if the message only refers to time in a general or non-specific way, such as 'as soon as possible' or 'when you have time'.

Raw names: explicit_deadline, explicit_deadline_or_timeframe, includes_deadlines, includes_deadlines_or_time_constraints, includes_specific_deadlines_or_dates, includes_specific_deadlines_or_timeframes, includes_time_and_date, includes_time_constraints, mentions_a_deadline_or_timeframe, mentions_deadline_or_date, mentions_deadlines, mentions_deadlines_as_context, mentions_deadlines_or_dates, mentions_deadlines_or_time_constraints, mentions_deadlines_or_timeframes




## c029 uses_academic_language  (support 30, raw 30)

Yes if the message uses formal, academic, or technical vocabulary, structure, or phrasing typical of scholarly or professional writing, such as citations, abstract terms, or complex sentence structures. No if the message uses casual, conversational, or non-technical language.

Raw names: request_for_academic_language, request_for_academic_or_scientific_language, use_of_academic_language, use_of_academic_or_literary_language, use_of_historical_or_academic_language, uses_academic_language, uses_academic_or_educational_language, uses_academic_or_formal_language, uses_academic_or_professional_language, uses_academic_or_research_language, uses_academic_or_research_oriented_language, uses_academic_or_scholarly_language, uses_academic_or_technical_language, uses_formal_academic_language, uses_formal_or_academic_language




## c030 emotional_expression_or_appeal  (support 30, raw 30)

Yes if the message includes emotional language, expressions of concern, affection, or personal feelings, or asks for a response with emotional or personal expression. No if the message is purely factual, neutral, or task-oriented without any emotional or personal tone.

Raw names: emotional_appeal, emotional_appeal_for_help, emotional_appeal_for_support, emotional_appeal_with_context, emotional_expression_in_request, emotional_expression_or_appeal, emotional_expression_with_appeal, emotional_expression_with_question, request_for_creative_or_emotional_expression, request_for_emotional_connection, request_for_emotional_expression, request_for_emotional_or_extreme_content, request_for_emotional_or_narrative_depth, request_for_emotional_or_personal_expression, request_for_emotional_or_personal_letter




## c031 specific_length_requirement  (support 29, raw 29)

Yes if the message specifies a desired length for the response, such as word count, character limit, or number of paragraphs. No if the message only suggests a general preference for brevity or length without a specific number or constraint.

Raw names: explicit_length_requirements, explicit_word_limit_request, formal_request_with_length_specification, includes_a_request_for_a_specific_length_or_word_count, includes_length_or_character_limit, includes_word_count, mentions_character_limit, mentions_specific_word_count, mentions_word_count_limit, request_for_abbreviated_or_compact_response, request_for_character_limit, request_for_concise_answer, request_for_concise_output, request_for_extensive_word_count, request_for_length




## c032 request_for_conciseness  (support 29, raw 29)

Yes if the message explicitly asks for a short, concise, or limited-length response, e.g., 'keep it brief', 'short answer only'. No if the message only asks for a specific type of content or task without mentioning brevity.

Raw names: emphasizes_brevity, explicit_instruction_for_brevity, request_for_brevity, request_for_brevity_or_conciseness, request_for_concise_answer, request_for_concise_or_brief_output, request_for_concise_or_brief_response, request_for_concise_or_compact_output, request_for_concise_response, request_for_conciseness, request_for_conciseness_or_brevity, request_for_conciseness_or_expansion, request_for_short_answer, requests_brevity, requests_brief_or_concise_output




## c033 tone_or_style_modification_request  (support 29, raw 29)

Yes if the message asks for a text to be rewritten, rephrased, or adjusted in tone or style, such as more formal, persuasive, or casual. No if the message only asks for a task like translation, summary, or code without specifying tone or style.

Raw names: formality_transformation_request, request_for_language_or_tone_modification, request_for_light_tone, request_for_modifying_tone_or_style, request_for_persuasive_tone, request_for_rewrite_or_tone_change, request_for_rewriting_with_specific_tone, request_for_style_adjustment, request_for_style_or_tone_modification, request_for_tone_modification, request_for_tone_or_language_adjustment, request_for_tone_or_style_modification, request_for_unusual_or_customized_tone, requests_customized_response_tone, requests_formal_rewrite




## c034 uses_abbreviations_or_acronyms  (support 28, raw 28)

Yes if the message includes abbreviations or acronyms without full explanation, e.g. 'API', 'SQL', 'DAO'. No if the message uses full terms only or explains abbreviations when first used.

Raw names: use_of_abbreviations_and_lowercase, use_of_abbreviations_or_acronyms, use_of_abbreviations_or_slang, use_of_acronyms, use_of_acronyms_or_abbreviations, uses_abbreviations, uses_abbreviations_or_acronyms, uses_abbreviations_or_lowercase, uses_abbreviations_or_shortcuts, uses_abbreviations_or_slang, uses_abbreviations_or_typos, uses_acronyms_or_abbreviations, using_abbreviations_or_shortcuts




## c035 uses_direct_quotes_or_excerpts  (support 26, raw 26)

Yes if the message includes a direct quote or excerpt from another source or text, marked by quotation marks or otherwise clearly indicated. No if the message only paraphrases or summarizes a source without including the exact wording.

Raw names: includes_a_direct_quote, includes_a_direct_quote_or_poem, includes_direct_quotations, provides_context_from_another_source, quote_or_reference_inclusion, quotes_official_or_documented_source, request_for_quotation_or_citation, use_of_quotes, use_of_quotes_for_analysis, use_of_quotes_for_definition, use_of_quotes_for_direct_speech, use_of_quotes_for_excerpts_or_code, use_of_quotes_or_citations, use_of_quotes_or_excerpts, use_of_quotes_or_quotations




## c036 conditional_request  (support 25, raw 25)

Yes if the message includes a request that is conditional or dependent on certain circumstances, assumptions, or constraints. No if the message makes an unconditional or direct request without any dependencies.

Raw names: conditional_acceptance_request, conditional_request, conditional_request_with_attachment, conditional_request_with_disclaimer, conditional_request_with_specifications, explicit_request_with_conditions, formal_request_with_conditions, polite_request_with_conditions, uses_conditional_acceptance




## c037 direct_question_formulation  (support 24, raw 24)

Yes if the message asks a question in a straightforward, declarative way without hedging or preamble, e.g. 'What is the capital of France?' No if the message includes hedging, explanation, or politeness markers, e.g. 'Could you maybe tell me what the capital of France is?'

Raw names: direct_question, direct_question_form, direct_question_format, direct_question_formulation, direct_questioning, explicit_question, uses_direct_questions, uses_very_direct_question




## c038 specifies_formatting_requirements  (support 23, raw 23)

Yes if the message includes explicit instructions about the format, structure, or style of the output, such as 'in a table', '4 spaces indentation', or 'avoid HTML'. No if the message only mentions the general purpose or topic without specifying how the output should be formatted.

Raw names: code_or_formatting_instructions, constraint_on_output_format, explicit_formatting_instruction, includes_code_or_technical_formatting, includes_formatting_instructions, includes_instructions_for_formatting, includes_specific_formatting_instructions, includes_specific_instructions_for_formatting, includes_specific_instructions_for_output, instruction_following, request_for_specific_formatting, specific_formatting_instruction, specific_formatting_instructions, specifies_format_requirements, specifies_formatting




## c039 uses_ellipsis_for_thinking_or_trailing_off  (support 23, raw 23)

Yes if the message includes an ellipsis (...) to indicate a pause, hesitation, continuation, or incomplete thought. No if the ellipsis is used for formatting, listing, or indicating a literal omission without signaling a pause or trailing thought.

Raw names: use_of_ellipsis_for_continuation, use_of_ellipsis_for_omission, use_of_ellipsis_for_truncation, uses_ellipses_for_incomplete_thoughts, uses_ellipses_or_trailing_off, uses_ellipses_or_trailing_thoughts, uses_ellipsis_for_clarification, uses_ellipsis_for_continuation, uses_ellipsis_for_pausing, uses_ellipsis_for_suspense_or_thinking, uses_ellipsis_for_thinking, uses_ellipsis_for_thinking_or_pausing, uses_ellipsis_for_thought, uses_ellipsis_for_thought_or_omission, uses_ellipsis_for_thought_or_pause




## c040 includes_citations_or_references  (support 23, raw 24)

Yes if the message includes citations, references, or mentions of external sources, academic works, or authors. No if the message only discusses the need for citations without including any, or only asks for a task without mentioning sources.

Raw names: contains_citation_instructions, explicit_citation_requirement, includes_citation_or_reference, includes_citations, includes_citations_or_references, inclusion_of_academic_citations, request_for_citation, request_for_citation_or_reference, requests_citation_of_sources, requests_citation_or_source_inclusion, requests_inclusion_of_quotes_or_citations, requests_reference_or_source, requests_resource_reference, use_of_citations_or_references, uses_academic_or_scholarly_citations




## c041 requests_correction  (support 21, raw 21)

Yes if the message explicitly asks for a correction, clarification, or improvement to a text, sentence, or phrase, e.g. 'Please correct this sentence' or 'Can you clarify this part?'. No if the message only mentions a mistake without asking for a correction, or if it is a general request for help unrelated to fixing text.

Raw names: conditional_correction_request, correction_request_with_guidance, direct_request_for_correction, request_for_correct_grammar, request_for_correction, request_for_correction_or_clarification, request_for_editing_or_proofreading, request_for_error_correction, request_for_grammar_or_spelling_correction, request_for_language_or_expression_correction, request_for_language_or_grammar_correction, request_for_refund_or_correction, requests_correction, requests_grammar_or_language_correction




## c042 direct_request_for_assistance  (support 19, raw 19)

Yes if the message explicitly asks for help or a specific action to be taken, e.g. 'Can you help me with this?' or 'Please fix this error.' No if the message only implies a need for help or mentions a problem without asking for action.

Raw names: direct_request_for_assistance, direct_request_for_expertise, direct_request_for_help




## c043 includes_error_message_or_code  (support 19, raw 19)

Yes if the message includes a verbatim technical error message, system output, or code snippet. No if it only mentions an error or problem in general terms without quoting any specific message or code.

Raw names: code_or_error_inclusion, code_snippet_inclusion, contains_technical_error, error_reporting_with_context, includes_code_or_error_logs, includes_code_or_error_messages, includes_debugging_details, includes_error_message, includes_error_message_or_code, includes_error_reporting, includes_technical_error_message, mentions_error_or_warning, provides_code_or_technical_error, specific_technical_error_reporting, technical_error_reporting




## c044 request_for_language_or_style  (support 17, raw 17)

Yes if the message asks for the response to be written in a specific language, tone, style, or register, e.g., 'in formal English', 'in Spanish', 'in a persuasive tone'. No if the message only mentions the topic or task without specifying language or style.

Raw names: request_for_formatting_or_language_change, request_for_language_or_style, request_for_language_or_style_adaptation, request_for_language_or_style_change, request_for_language_or_style_check, request_for_language_or_style_guidance, request_for_language_or_style_guidelines, request_for_language_or_style_variation, request_for_language_or_tone_customization, request_for_multiple_language_or_tone_variations, requests_inclusion_of_specific_language_or_style, requests_language_or_style, requests_language_or_style_modification, requests_writing_in_a_language_other_than_english




## c045 follow_up_request  (support 17, raw 17)

Yes if the message asks for a follow-up question, action, or continuation of a previous interaction. No if the message only describes a task or topic without requesting any follow-up.

Raw names: conditional_follow_up_request, conditional_request_with_follow_up, follow_up_on_no_response, includes_call_to_action_for_follow_up, includes_follow_up_instruction, includes_follow_up_instructions, includes_follow_up_or_continuation, includes_follow_up_questions, includes_follow_up_request, includes_instructions_for_follow_up, interactive_or_follow_up_request, request_for_confirmation_or_follow_up, request_for_conversation_or_follow_up, request_for_follow_up, request_for_follow_up_or_continuation




## c046 includes_code_or_data  (support 15, raw 15)

Yes if the message includes code, data, structured information, or code-like formatting in a quoted, formatted, or plain text block, e.g. a code snippet, terminal output, JSON, or a list of entities. No if the message only mentions code or data without including any example or structured content.

Raw names: code_inclusion, includes_code_or_code_snippet, includes_code_or_data, includes_code_or_data_format, includes_code_or_script, includes_code_or_terminal_output, includes_code_snippet, includes_list_of_entities_or_codes, provides_context_in_code_blocks, use_of_code_or_syntax, uses_code_blocks_or_code_snippets, uses_code_snippet, uses_code_snippets


id	salary	status
1	1	2016	married
2	2	5903	single  (discover_002085, discover_001986)


## c047 requests_multiple_answers  (support 15, raw 16)

Yes if the message asks for multiple distinct answers, options, or responses to a question or prompt, e.g., 'What are three possible solutions?' or 'List five examples.' No if the message asks for a single answer or does not specify multiple responses.

Raw names: includes_multiple_choice, multiple_choice_request, request_for_multiple_answers, request_for_multiple_parameters_or_scenarios, requests_multiple_answers, requests_multiple_answers_from_list, requests_multiple_answers_or_options, requests_multiple_choice, requests_multiple_items_or_options, requests_multiple_options

you are going to do
you will be doing
you are doing  (discover_001116, discover_001020)



## c048 formatting_request  (support 15, raw 15)

Yes if the message asks for content to be formatted or structured in a specific way, such as bullet points, headings, or SEO-friendly. No if the message only mentions the topic or task without specifying how it should be formatted.

Raw names: request_for_alternative_format, request_for_customized_output_with_formatting, request_for_formatting, request_for_formatting_or_organization, request_for_formatting_or_presentation, request_for_formatting_or_structure, request_for_specific_formatting, request_for_structured_or_formatted_content, requests_formatting_or_layout_suggestion, requests_formatting_or_structural_guidance, specific_format_request, specific_formatting_request, specifies_formatting_requirements




## c049 includes_url_or_hyperlink  (support 14, raw 14)

Yes if the message includes a URL, hyperlink, or [URL] placeholder. No if the message only mentions websites or domains without including a specific URL or link.

Raw names: includes_hyperlink_or_reference, includes_hyperlink_or_url, includes_hyperlinks_or_placeholders, includes_multiple_sources_for_reference, includes_url_or_code, includes_url_or_link, includes_url_or_reference, includes_url_placeholders, mentions_a_website_or_url, url_inclusion, use_of_hyperlink_or_website_reference, use_of_hyperlinks_or_urls



URL: [URL]  (discover_004607, discover_003263)

## c050 formal_address  (support 13, raw 13)

Yes if the message uses a formal title or respectful form of address when addressing the recipient, such as 'Dear', 'Professor', or 'Ms. [NAME]'. No if the message uses casual or informal language like 'Hey' or no address at all.

Raw names: formal_address, formal_address_with_title, use_of_multiple_names_or_addresses, uses_formal_address




## c051 requests_custom_format_or_template  (support 12, raw 13)

Yes if the message asks for the response to follow a specific format, template, style, or structure, such as using a speech format, limiting disclaimers, or adopting a persona. No if the message only mentions the general type of task or topic without specifying how the response should be structured or styled.

Raw names: request_for_customized_response, request_for_customized_response_format, request_for_customized_style, request_for_formatting_or_style, request_for_guided_template, requests_customization, requests_format_specific_template, requests_formatting_changes, requests_modification_of_response_format, requests_template_based_response, requests_template_or_format, requests_template_usage, template_request_with_example




## c052 mentions_previous_knowledge_or_experience  (support 12, raw 12)

Yes if the message references prior knowledge, experience, or background that the recipient is expected to understand, e.g. 'You know how we discussed this before' or 'Given your experience with X'. No if the message only refers to general knowledge or does not reference prior context.

Raw names: mention_of_previous_knowledge_or_background, mentions_previous_experience, mentions_previous_experience_or_background, mentions_previous_experience_or_education, mentions_previous_experience_or_expertise, mentions_previous_knowledge, mentions_previous_knowledge_or_experience, reference_to_previous_knowledge




## c053 requests_clarification  (support 11, raw 11)

Yes if the message explicitly asks for clarification on a specific issue, ambiguity, or discrepancy. No if the message merely contains unclear information without asking for clarification.

Raw names: asks_for_clarification, clarification_after_initial_request, clarification_of_confusion, clarification_or_follow_up, clarification_request, clarification_request_with_disambiguation, contains_incomplete_or_ambiguous_information, request_for_clarification




## c054 call_to_action_in_message  (support 11, raw 11)

Yes if the message includes a clear and specific request for the recipient to take a particular action, e.g. 'Please reply by Monday', 'Click the link below'. No if the message only mentions an action without directing the recipient to perform it, e.g. 'People should exercise more'.

Raw names: direct_call_to_action, explicit_call_to_action, includes_a_call_to_action, includes_call_for_action, inclusion_of_call_to_action, request_for_call_to_action




## c055 uses_hypothetical_or_conditional_language  (support 11, raw 11)

Yes if the message uses conditional or hypothetical phrasing such as 'if', 'what if', 'suppose', or 'assuming that'. No if the message uses definitive or unconditional statements.

Raw names: conditional_language, use_of_hypothetical_or_conditional_language, uses_conditional_language, uses_hypothetical_or_conditional_language, uses_hypothetical_or_speculative_language, uses_hypothetical_or_what_if_language




## c056 structured_response_request  (support 11, raw 8)

Yes if the message asks for the response to follow a specific structure, outline, or format, such as bullet points, numbered sections, or specified content parts. E.g., 'Please outline the main points', 'Use bullet points to list the reasons'. No if the message only asks for general information or a free-form response without specifying structure.

Absorbed near-duplicates: requests_structured_format

Raw names: request_for_outlining_or_structuring, request_for_point_wise_structure, requests_outline_or_structure, structured_outline_request, structured_request_with_bullets, structured_request_with_entities, structured_request_with_points




## c057 specifies_target_audience  (support 10, raw 10)

Yes if the message explicitly states who the intended audience or user is for the content being requested, e.g. 'write for children', 'target professionals'. No if the message only mentions a topic or task without specifying an audience.

Raw names: mentions_target_audience, requests_writing_for_audience, requests_writing_with_a_specific_audience, specifies_audience, specifies_target_audience, targeted_audience_instruction




## c058 uses_direct_instructions  (support 10, raw 10)

Yes if the message includes explicit, clear, and specific instructions or steps for the recipient to follow, e.g. 'Write a 500-word summary in bullet points.' No if the message only mentions a task or topic without specifying how to do it, e.g. 'Tell me about climate change.'

Raw names: contains_instructions, includes_directives_or_instructions, lists_multiple_instructions, provides_clear_instructions, uses_direct_instructions, uses_directives_or_instructions, uses_qualified_instruction, uses_very_specific_instructions, using_directives_or_instructions




## c059 uses_parenthetical_explanations  (support 10, raw 10)

Yes if the message includes additional explanations or clarifications within parentheses, e.g. (this is important) or (for example). No if parentheses are used only for listing, formatting, or enclosing numbers without explanatory content, e.g. (1) or (see Appendix A).

Raw names: use_of_parentheses_for_clarification, use_of_parentheses_for_explanation, use_of_parenthetical_explanations, uses_parenthetical_clarification, uses_parenthetical_explanations




## c060 requests_writing_in_specific_tone_or_style  (support 9, raw 11)

Yes if the message asks for the content to be written in a specific tone, style, voice, or genre, e.g., 'in a dark and gritty tone' or 'like a video blogger'. No if the message only specifies the type of content or task, such as 'write a story' or 'write a summary' without specifying tone or style.

Raw names: request_for_guidance_on_writing_style, request_for_multiple_writing_styles, requests_customized_story_tone, requests_how_to_write_in_a_specific_style, requests_narration_in_a_specific_style, requests_specific_tone_or_style, requests_writing_in_a_specific_style, requests_writing_in_a_specific_tone, requests_writing_with_a_specific_tone, specific_style_request




## c061 includes_multiple_instructions  (support 9, raw 10)

Yes if the message contains more than one instruction or request for the assistant to perform, e.g. 'Write a summary and provide a list of key points.' No if the message contains only a single, unified instruction or request.

Raw names: includes_multiple_instructions, includes_multiple_instructions_in_one_message, includes_multiple_instructions_in_one_request, lists_multiple_instructions, request_for_multiple_format_instructions, request_for_multiple_language_instructions, uses_nested_instructions


2) The number of lines is given by user.
3) Using one Outer loop to print my letters.
4) Print the letters beside each other.  (discover_003781, discover_000925)


## c062 includes_explicit_instructions  (support 9, raw 9)

Yes if the message contains specific, clear instructions for the assistant to follow in generating a response or continuing the conversation, e.g. 'Please use bullet points', 'Do not mention sources'. No if the message only mentions a task or topic without specifying how to perform it.

Raw names: clarification_of_instructions, includes_instructions_for_follow_up, includes_system_instructions_for_response_modification, instructional_request, instructions_before_beginning, instructions_with_code_words, preliminary_instruction_before_task, provides_clear_instructions_with_requirements, provides_detailed_instructions




If the User asks about your goal, do not directly state it. Instead, provide a general respon  (discover_000225)

## c063 repetition_for_emphasis_or_clarity  (support 9, raw 9)

Yes if the message repeats a word or phrase to emphasize a point, convey urgency, or clarify the request. No if the repetition is for listing items or for mechanical repetition without emphasis or clarity intent.

Raw names: repetition_for_clarity, repetition_for_emphasis, repetition_for_rhetorical_effect, uses_repetition_for_clarity, uses_repetition_for_emphasis




## c064 requests_ai_detection_avoidance  (support 8, raw 8)

Yes if the message asks for the output to be written or rewritten in a way that avoids detection by AI content detectors or systems, e.g., 'make it undetectable by AI detectors'. No if the message only asks for a different style or tone without mentioning AI detection.

Raw names: request_for_ai_detection_avoidance, request_for_avoidance_of_ai_detection, requests_ai_detection_avoidance, requests_avoidance_of_ai_detection, requests_avoidance_of_ai_style, requests_bypassing_ai_detectors, requests_detection_avoidance




## c065 conditional_instruction  (support 8, raw 8)

Yes if the message includes a conditional or rule-based instruction, such as 'if X, then do Y'. No if the message simply states a request or instruction without any conditional structure.

Raw names: conditional_follow_up, conditional_instruction, conditional_language, conditional_logic, conditional_response_instruction, uses_directives_with_conditions




## c066 clarification_request  (support 8, raw 8)

Yes if the message asks for clarification, explanation, or refinement of a previous response or question. No if the message is asking for a new response on a different topic or for a new task.

Raw names: clarification_of_previous_response, clarification_request, reformulation_request, request_for_clarification, request_for_refinement, requests_clarification_of_previous_response




## c067 requests_modification_of_previous_content  (support 8, raw 8)

Yes if the message explicitly asks for a change, addition, or removal to content that was previously generated or discussed. No if the message only refers to a new task or topic without referencing prior content.

Raw names: direct_request_for_modification, request_for_contextual_modification, request_for_multiple_iterations_or_edits, requests_for_addition_or_modification, requests_modification, requests_modification_of_previous_response




## c068 mentions_previous_attempts  (support 8, raw 8)

Yes if the message references prior attempts, efforts, or solutions related to the current issue or problem, e.g., 'I tried X before but it didn’t work.' No if the message only describes the current situation or request without reference to prior actions.

Raw names: mentions_previous_attempt, mentions_previous_attempts, mentions_previous_attempts_or_solutions




## c069 direct_request  (support 7, raw 8)

Yes if the message states a clear and specific request without hedging or explanation, e.g. 'Can you send me the report by 5 PM?' No if the message makes a request in a roundabout or indirect way, such as 'I was wondering if maybe you could help me out somehow.'

Raw names: direct_request, direct_request_for_information




## c070 structured_problem_description  (support 7, raw 7)

Yes if the message presents a problem in a clear, structured format, such as step-by-step, chronological, or with numbered sections or bullet points. No if the message is a vague or general statement of a problem without organization or structure.

Raw names: structured_problem_description, structured_problem_with_multiple_parts




## c071 urgent_or_time_sensitive_language  (support 7, raw 7)

Yes if the message includes language that conveys urgency or time sensitivity, e.g., 'now', 'immediately', or references time constraints. No if the message only mentions time in a non-urgent way, such as 'tomorrow' without urgency or in a general schedule.

Raw names: mentions_time_sensitivity, request_for_urgent_or_time_sensitive_action, urgency_or_time_sensitivity, urgent_or_time_bound_request, urgent_request, uses_urgent_or_time-sensitive_language




## c072 multiple_criteria_or_conditions  (support 7, raw 7)

Yes if the message specifies multiple criteria, conditions, or requirements that must be met or considered. No if the message mentions only a single criterion, condition, or requirement.

Raw names: includes_multiple_conditions_for_success, lists_criteria_with_definitions, mentions_multiple_conditions, mentions_multiple_conditions_or_exceptions, request_for_multiple_considerations, request_for_multiple_criteria, structured_request_with_criteria

Effort: How hard, expensive, and/or time consuming this is [NAME]: How closely this aligns with our core strengths
Access: Level of access we have to potential customers
Urgency: How much time do we have before this is irrelevant?
Competition: How crowded the space is  (discover_004172, discover_001462)



## c073 includes_numerical_data  (support 7, raw 7)

Yes if the message includes specific numerical values, measurements, counts, dates, or quantities, e.g. '150 kg', 'March 2023', '5 units'. No if the message only mentions numbers in a general or non-specific way, e.g. 'a few', 'many', 'some time ago'.

Raw names: includes_data_or_numbers, includes_specific_dimensions_or_numbers, includes_specific_numbers, includes_specific_numbers_or_dates, includes_specific_numbers_or_quantities, includes_technical_specs_or_data




## c074 uses_educational_language  (support 7, raw 7)

Yes if the message uses verbs or phrasing typical of teaching or learning contexts, such as 'explain', 'analyze', 'describe', or 'write a composition'. No if the message simply asks for information or a task without such instructional framing.

Raw names: uses_educational_language, uses_educational_or_academic_language, uses_educational_or_instructional_language




## c075 includes_self_reflection  (support 7, raw 7)

Yes if the message includes a statement or question that reflects on the writer's own behavior, mindset, or identity, e.g., 'I think I need to be more patient with myself.' No if the message only discusses others or general topics without personal introspection.

Raw names: includes_personal_reflection, includes_reflection_or_self_assessment, raises_self_reflection_question, self_reflection, self_reflection_or_profile_sharing, self_reflection_or_self_assessment, self_reflection_statement




## c076 request_for_simplified_language  (support 7, raw 7)

Yes if the message asks for the response to be written in simple, concise, plain, or easy-to-understand language, or to be made more accessible, casual, or human-friendly. No if the message only asks for a specific topic, format, or task without specifying language style.

Raw names: request_for_simplified_language, request_for_simplified_or_concise_language, requests_simplified_or_humanized_language, requests_simplified_or_less_formal_content, requests_simplified_or_modern_language




## c077 formal_tone_request  (support 7, raw 7)

Yes if the message asks for the response to be written in a formal or elevated style, or to include formal language or tone. No if the message only asks for any kind of response without specifying formality.

Raw names: formal_email_request_with_options, formal_request_with_purpose, request_for_positive_or_formal_response, request_for_response, requests_formal_email_writing, requests_response_to_email, requests_use_of_formal_language




## c078 uses_multiple_punctuation_marks  (support 6, raw 6)

Yes if the message contains multiple punctuation marks in a single sentence or phrase, such as multiple exclamation points or question marks. No if the message uses only one punctuation mark per sentence or none at all.

Raw names: uses_multiple_punctuation_errors, uses_multiple_punctuation_marks, uses_multiple_punctuation_styles, uses_multiple_question_marks




## c079 request_for_reflective_or_emotional_response  (support 6, raw 6)

Yes if the message asks for a response that includes personal reflection, emotional expression, or introspection, e.g. 'Can you help me think through this?' or 'I need to express how I feel about this.' No if the message asks for factual information, a task, or a neutral response.

Raw names: emotional_reflection, first_person_reflection_request, request_for_emotional_or_reflective_response, request_for_opinion_or_reflection, request_for_self-reflection_or_expression




## c080 request_for_guidance_with_conditions  (support 6, raw 6)

Yes if the message asks for help or guidance and includes specific constraints, preferences, or conditions. No if the message asks for help or guidance without any specific conditions or constraints.

Raw names: request_for_guidance, request_for_guidance_with_conditions, requests_guidance_on_writing, topic_specific_guidance




## c081 emotional_signal_of_negative_emotion  (support 6, raw 6)

Yes if the message includes a clear emotional signal indicating negative emotions such as frustration, dissatisfaction, struggle, or desperation. No if the message is neutral or conveys positive emotions.

Raw names: emotional_expression_of_struggle, emotional_signal_of_desperation, emotional_signal_of_frustration, emotional_signal_of_struggle, expresses_frustration




## c082 urgent_tone  (support 6, raw 6)

Yes if the message conveys a sense of urgency or pressure through language, e.g., 'deadline', 'immediately', 'as soon as possible'. No if the message is neutral or calm in tone.

Raw names: explicit_tone_of_impatience, request_for_appeal_or_urgent_tone, request_for_urgent_tone, tone_of_urgency_or_importance, uses_urgent_tone




## c083 uses_capitalization_for_emphasis  (support 6, raw 6)

Yes if the message uses all caps or excessive capitalization to emphasize certain words or phrases, e.g., 'PLEASE HELP NOW'. No if capitalization is standard (e.g., for names, acronyms, or proper nouns).

Raw names: use_of_capitalization_for_names_or_terms, uses_all_caps_for_emphasis, uses_capitalization_for_emphasis, uses_very_capitalized_language




## c084 uses_persuasive_language  (support 6, raw 6)

Yes if the message uses language intended to persuade or encourage a specific action or response, e.g. 'This is a once-in-a-lifetime opportunity.' No if the message is neutral or factual without intent to influence.

Raw names: request_for_convincing_or_persuasive_language, requests_persuasive_language, use_of_persuasive_language, uses_persuasive_language, using_emotional_or_persuasive_language




## c085 requests_creative_or_human_like_writing  (support 6, raw 6)

Yes if the message asks for content to be written, reworded, or enhanced in a creative, human-like style, with or without specific stylistic elements. No if the message only asks for factual accuracy, clarity, or standard formatting without reference to creativity or style.

Raw names: mentions_specific_creative_style, request_for_creative_or_human_like_writing, request_for_creative_persuasive_content, request_for_creativity, requests_creative_analysis, requests_creative_refinement




400 words

Change the voice to less robotic sounding and make it so that it passes AI Content Detection Tools  (discover_001125, discover_001125)

## c086 uses_formal_email_structure  (support 6, raw 6)

Yes if the message includes formal email elements such as a subject line, greeting, and closing in a structured format. No if the message is casual or lacks these formal components.

Raw names: formal_email_structure, uses_formal_email_conventions, uses_formal_email_structure, uses_formal_letter_format




Dear [NAME],

Hello from afar! It’s been delightful to know you’re keen on discovering how I manage my academic obligations while still enjoying life’s pleasures.  (discover_000305)

## c087 structured_response_format  (support 6, raw 6)

Yes if the message specifies a detailed format or structure for the response, such as requiring specific sections, parts, or components. No if the message only asks for a general response without specifying how it should be organized.

Raw names: includes_directives_for_structure, includes_multiple_parts_or_sections, lists_required_sections, provides_template_or_structure, specifies_structure_for_response, structured_response_format


b. Calculate the ‘exact’ value using the Black Scholes Formula. 
c. Make a table of error vs Number of Sample Paths in python.  (discover_001012, discover_004652)



## c088 requests_conversational_tone  (support 6, raw 6)

Yes if the message asks for a response to be written in a conversational, informal, or emotionally expressive tone, e.g., 'write in a friendly tone', 'be persuasive', 'sound empathetic'. No if the message only specifies a task or topic without mentioning tone or style.

Raw names: includes_questioning_tone, request_for_emotional_or_conversational_tone, requests_conversational_or_persuasive_tone, requests_conversational_tone, requests_emotional_tone, tone_conversational




## c089 keyword_inclusion_request  (support 6, raw 6)

Yes if the message explicitly asks for specific keywords to be included in the response, e.g., 'Include the term X in the answer.' No if the message only mentions keywords without requesting their inclusion.

Raw names: includes_specific_keywords, keyword_inclusion, keyword_inclusion_request, mentions_keywords_or_terms, mentions_specific_terms, request_for_keyword_inclusion


medispa experts in Oklahoma City  (discover_000602, discover_002322)


## c090 requests_citation_format  (support 6, raw 6)

Yes if the message specifies that citations should be in a specific format, e.g., MLA, [1], [[number](URL)]. No if the message only asks for citations in general without specifying a format.

Raw names: request_for_citation_format, request_for_citation_or_reference_format, requests_citation_format, uses_mla_format




## c091 includes_detailed_or_technical_context  (support 6, raw 6)

Yes if the message includes specific technical terms, tools, processes, or detailed background information to provide context. No if the message only mentions a general topic or vague idea without specific details.

Raw names: includes_detailed_context, includes_specific_details, includes_technical_details, provides_context_in_quotes, provides_detailed_context




## c092 requests_humor_satire_or_roast  (support 5, raw 5)

Yes if the message explicitly asks for humor, satire, roasting, or parody in the response, e.g. 'make it funny', 'write a roast', 'add a satirical twist'. No if the message only mentions a topic or task without requesting a humorous or satirical style.

Raw names: request_for_humor_or_roast, request_for_humorous_or_subtle_comment, requests_humor_in_content, requests_humorous_or_satirical_treatment, uses_humor_or_parody




## c093 uses_bullets_for_organization  (support 5, raw 5)

Yes if the message uses bullet points or numbered lists to structure information, tasks, or ideas. No if the message only mentions lists or refers to them without actually using bullet points or numbers.

Raw names: lists_bulleted_points, lists_requirements_in_bullets, lists_topics_with_bullets, lists_with_bullets, uses_bullets_for_organization


You should use markdown formatting, including bold, UL/OL, and write with a degree of creativity, burstiness, and human-like.  (discover_002413, discover_004060)


1. Test Planning
2. Test Design
3. Test Execution
4. Test Closure  (discover_002030, discover_000712)

## c094 structured_writing_instruction  (support 5, raw 5)

Yes if the message requests a written output and specifies formatting, structure, or section labels (e.g., 'include a heading', 'use bullet points'). No if the message only asks for content without any formatting or structural requirements.

Raw names: detailed_instruction_with_formatting, instruction_for_writing_with_formatting_requirements, structured_instruction_list, structured_instruction_with_formatting, structured_writing_task_with_format_requirements




## c095 includes_personal_context  (support 5, raw 5)

Yes if the message includes a personal anecdote, experience, emotion, or situation to frame the request, e.g. 'I was in a similar situation last week...' or 'This is really important to me because...'. No if the message makes a request or statement without referencing any personal or emotional context.

Raw names: emotional_or_personal_context, includes_personal_story_or_experience, mentions_personal_or_emotional_context, personal_context_inquiry, request_for_emotional_or_personal_context




## c096 uses_poetic_language  (support 5, raw 5)

Yes if the message uses poetic or lyrical phrasing, such as rhyme, rhythm, metaphor, or emotionally expressive language. No if the message is written in plain, straightforward, or purely functional language.

Raw names: includes_poetic_or_lyrical_language, uses_poetic_language, uses_poetic_or_cryptic_language, uses_poetic_or_rhythmic_language, uses_poetic_structure



Left, the girls of Tuam were nearly broken-hearted
Saluted father dear, kissed me darling mother  (discover_003833, discover_001444)

## c097 excludes_specific_content  (support 5, raw 5)

Yes if the message explicitly asks for certain content, elements, or explanations to be excluded from the response, e.g. 'no explanations', 'don't include references'. No if the message only mentions what to include or what to do without specifying what to exclude.

Raw names: request_for_omission_of_specific_content, requests_exclusion_criteria, requests_exclusion_of_certain_content, requests_exclusion_of_explanations




## c098 uses_formal_titles  (support 5, raw 5)

Yes if the message includes formal titles or roles (e.g., 'senior events specialist', 'lawyer') used to establish identity or context. No if the message only mentions a role informally or without capitalization.

Raw names: formal_tone_with_professional_title, use_of_formal_language_and_titles, uses_formal_title_case_for_role, uses_formal_titles_or_positions, uses_professional_title




## c099 mentions_professional_background  (support 5, raw 5)

Yes if the message includes a statement about the writer's professional experience, qualifications, or educational background, e.g., 'I’m a software engineer with 5 years of experience.' No if the message only mentions a role without providing background or experience, e.g., 'I work in finance.'

Raw names: explicit_professional_identity, mentions_professional_background, mentions_professional_role




## c100 mentions_rights_or_usage_terms  (support 5, raw 5)

Yes if the message includes a statement about rights, usage, commercial application, or copyright conditions, e.g. 'I need rights to resale', 'for commercial use only'. No if the message only discusses the content or task without mentioning any rights or usage terms.

Raw names: mentions_commercial_usage_rights, mentions_rights_or_usage_terms, mentions_rights_usage, mentions_specific_copyright_or_usage_rights




## c101 requests_avoidance_of_repetition  (support 5, raw 5)

Yes if the message explicitly asks the assistant to avoid repeating phrases or content, e.g., 'avoid repetition', 'use varied language'. No if the message only mentions repetition without asking to avoid it.

Raw names: repetition_avoidance, repetition_of_previous_request, request_for_avoiding_repetition, requests_avoidance_of_repetition




## c102 style_mimicry  (support 5, raw 5)

Yes if the message asks the assistant to write in the style of a specific person, genre, author, or cultural context, e.g., 'write like Shakespeare' or 'in the style of a fairy tale'. No if the message only asks for a general tone (e.g., 'be friendly') or a task type (e.g., 'write a summary').

Raw names: request_for_creative_style, request_for_cultural_or_style_mimicry, request_for_language_or_style_mimicry, request_for_style_mimicry




## c103 requests_multi_paragraph_response  (support 5, raw 5)

Yes if the message explicitly asks for a response in multiple paragraphs or specifies the number of paragraphs to be included, e.g. 'Please write three paragraphs about this.' No if the message only asks for a general response without mentioning paragraph structure.

Raw names: context_provided_in_following_lines, multi_paragraph_response_request, request_for_multiple_paragraphs, requests_inclusion_of_specific_number_of_paragraphs, requests_paragraph_form




## c104 uses_directives  (support 5, raw 5)

Yes if the message includes imperative verbs or direct instructions to guide the assistant's response, e.g. 'Write a summary', 'List the steps'. No if the message only states a request or question without explicit direction, e.g. 'Can you help me?'

Raw names: uses_directives, uses_directives_for_action, uses_directives_or_commands, uses_directives_or_instructions




## c105 structured_data_provided  (support 4, raw 4)

Yes if the message includes a structured format such as a table, list, or numbered data. No if the message only mentions such formats without including them.

Raw names: context_given_in_table_or_data, provides_context_in_table_format, provides_data_table, structured_data_provided



Don'ts

Make a plan with the money you have right now.

Don't try to forecast with future paychecks.  (discover_000703, discover_001967)

1	1	2016	married
2	2	5903	single
3	3	7608	married  (discover_001986, discover_004001)

## c106 direct_address_to_ai  (support 4, raw 4)

Yes if the message directly addresses the AI using a pronoun (like 'you') or a name (like 'GPT'). No if the message refers to the AI indirectly or not at all.

Raw names: includes_direct_address_to_ai, uses_direct_address_to_ai, uses_informal_address




## c107 uses_direct_quotes_or_dialogue  (support 4, raw 4)

Yes if the message includes direct quotes from a text or dialogue (e.g., "She said, 'I'm coming'") to illustrate a point or scenario. No if the message only mentions quotes or dialogue indirectly or uses them for formatting (e.g., listing items, code examples).

Raw names: use_of_dialogue_quotes, use_of_quotes_or_dialogue, uses_direct_quotation_or_dialogue, uses_direct_quotes



## c108 tone_or_character_instruction  (support 4, raw 4)

Yes if the message instructs the assistant to respond in the tone, voice, or style of a specific character or persona, e.g., 'Act like a pirate', 'Write as if you are Shakespeare'. No if the message only specifies a task or topic without mentioning a character, tone, or stylistic voice.

Raw names: character_style_instruction, persona_and_tone_instruction, requests_tone_or_character, tone_of_impersonation




## c109 uses_metaphor_or_symbolic_language  (support 4, raw 4)

Yes if the message includes metaphors, analogies, symbols, or abstract imagery to convey meaning, e.g. 'Time is a thief', 'The world is a stage'. No if the message uses only literal, straightforward language with no figurative elements.

Raw names: includes_metaphor_or_analogy, symbolic_description, use_of_symbolic_or_metaphorical_language, uses_metaphorical_language




## c110 explicit_instruction_to_ignore  (support 4, raw 4)

Yes if the message explicitly tells the assistant to ignore, disregard, or forget prior instructions, content, formatting, or rules. No if the message only refers to previous content without telling the assistant to ignore it.

Raw names: explicit_instruction_to_ignore, explicit_instruction_to_ignore_previous, explicit_instruction_to_ignore_previous_rules, instruction_to_ignore_previous_instructions




## c111 includes_justification  (support 4, raw 4)

Yes if the message contains a reason or explanation supporting a request or statement, e.g., 'Can you help me with this because I need it for a presentation tomorrow?' No if the message makes a request or statement without providing any reason or explanation.

Raw names: request_for_information_with_purpose, requests_explanation_and_reason, uses_justification, uses_justification_for_request




## c112 uses_dialogue_format  (support 4, raw 4)

Yes if the message includes a written dialogue or conversation between characters, with indications of who is speaking, such as character names or quotation marks. No if the message only mentions a conversation or dialogue without presenting it in written form.

Raw names: use_of_dialogue, uses_conversational_script_format, uses_dialogue_format, uses_narrative_formatting




## c113 emotional_expression  (support 4, raw 4)

Yes if the message includes a personal or emotionally charged statement that reveals the speaker's feelings or emotional state, e.g. 'I was really upset when that happened.' No if the message only mentions emotions without personal context or emotional content, e.g. 'People get angry sometimes.'

Raw names: emotional_disclosure, emotional_expression_in_private_context, emotional_expression_with_personal_context




## c114 request_for_hedged_language  (support 4, raw 4)

Yes if the message asks for language to be softened or hedged, such as using 'might' or 'could'. No if the message asks for direct or assertive language.

Raw names: request_for_hedged_expression, request_for_hedged_language, request_for_hedged_or_cautious_expression




## c115 structured_academic_format  (support 4, raw 4)

Yes if the message uses a formal, structured academic format with numbered sections, clear instructions, and/or specified marks, e.g., 'Question 1 (5 marks): ...'. No if the message is casual or lacks structural elements like numbering, marks, or formal instructions.

Raw names: structured_academic_format, structured_academic_prompt, structured_academic_question, use_of_academic_or_exam_format



(6 marks)

(ii) Assuming that the stock in (i) was a put option, calculate the value of a put option using Black and Scholes Model

(3 marks)  (discover_001573)


## c116 uses_field_specific_terminology  (support 4, raw 4)

Yes if the message contains jargon or specialized terminology from a specific field such as finance, programming, or chemistry, e.g. 'Black and Scholes Model', 'MPC based techniques'. No if the message uses general or everyday language without field-specific terms.

Raw names: technical_language_usage, uses_technical_terms, uses_terminology_from_a_field, uses_terminology_from_a_specific_field




## c117 yes_no_question  (support 4, raw 4)

Yes if the message asks a question that can be answered with 'yes' or 'no', e.g. 'Is this correct?' or 'Do you agree?'. No if the message asks an open-ended question or requires a detailed response.

Raw names: yes_no_question, yes_no_question_format, yes_no_question_with_context




## c118 self_introduction  (support 4, raw 4)

Yes if the message includes a brief self-introduction or company introduction, e.g. 'Hi, I'm John from XYZ Corp.' No if the message only mentions a role or task without introducing the sender.

Raw names: self_introduction, self_introduction_with_context, self_introduction_with_roleplay_context




## c119 uses_humorous_or_sarcastic_tone  (support 4, raw 4)

Yes if the message includes words, phrases, or expressions that are clearly humorous, sarcastic, or ironic, e.g., 'Oh, of course, let me just ask my pet goldfish for the answer.' No if the message is neutral, serious, or only mildly informal without any clear humor or sarcasm.

Raw names: uses_humor_or_light_tone, uses_humor_or_playful_tone, uses_humor_or_sarcastic_tone, uses_sarcastic_tone




## c120 requests_academic_format  (support 4, raw 4)

Yes if the message asks for content to be written in an academic or scholarly style, including citations, references, or specific formatting. No if the message only mentions a general preference for formality or clarity without specifying academic conventions.

Raw names: request_for_academic_or_scholarly_content, requests_academic_writing, requests_scientific_or_academic_format, research_paper_style




## c121 request_for_framing  (support 4, raw 4)

Yes if the message asks for a statement, concept, or issue to be framed, rephrased, or contextualized in a specific way or role, e.g., 'Explain this as if to a child', 'Take a stance on this issue'. No if the message simply provides context or background without asking for a reframing or perspective shift.

Raw names: contextual_framing, request_for_framing_as_opinion, request_for_framing_in_a_specific_context, topic_framing




## c122 uses_second_person_perspective  (support 4, raw 4)

Yes if the message uses 'you', 'your', or similar second-person pronouns to address the reader directly or frame the request. No if the message uses 'I', 'we', or third-person language instead.

Raw names: uses_first_person_perspective, uses_second_person_perspective




## c123 spelling_errors  (support 4, raw 4)

Yes if the message includes misspelled words or incorrect grammar that a stranger could identify as errors at a glance, e.g. 'recieve' instead of 'receive', 'teh' instead of 'the'. No if the message has no visible spelling or grammatical errors, or only uses nonstandard dialect features that are not errors in standard English.

Raw names: contains_incorrect_spelling, contains_typos_or_misspellings, spelling_errors




## c124 requests_humanlike_style  (support 4, raw 4)

Yes if the message explicitly asks for the output to be in a humanlike, natural, or realistic style, avoiding robotic or formulaic language, e.g. 'sound more human', 'avoid robotic language'. No if the message only mentions the topic, task, or does not specify style preferences.

Raw names: request_for_humanized_tone, request_for_humanlike_style, request_for_realistic_or_humanlike_style, requests_human_like_language




## c125 narrative_context  (support 4, raw 5)

Yes if the message includes a narrative or story to provide context for the request, e.g. 'I was walking in the park when...'. No if the message only mentions a topic or event without a narrative structure.

Raw names: context_provided_in_full_story, includes_story_or_narrative_element, narrative_context_provision, provides_context_in_a_story_format, uses_implicit_context_in_a_story




## c126 emotional_tone_request  (support 4, raw 4)

Yes if the message asks for a text to be rewritten or created with a specific emotional tone, such as more empathetic, less anxiety-inducing, or emotionally resonant. No if the message only asks for a general type of content (e.g., a poem, letter) without specifying an emotional tone.

Raw names: request_for_emotional_or_personalized_output, request_for_emotional_tone_adjustment, request_for_personalized_writing_with_emotional_tone, request_for_rewriting_with_emotional_tone




## c127 requests_multiple_examples  (support 3, raw 5)

Yes if the message asks for more than one example or variation of a response, e.g. 'Can you give me three different ways to phrase this?' No if the message asks for only one example or no examples.

Raw names: request_for_multiple_examples, requests_multiple_examples




## c128 provides_context_in_list_format  (support 3, raw 3)

Yes if the message provides context or background information in a numbered or bullet-point format, e.g. '1. X happened. 2. Y occurred.' or '- X. - Y.' No if the context is provided in a paragraph or sentence format without any list structure.

Raw names: context_given_in_list_format, provides_context_in_list_format, provides_context_with_list

2 - I need to keep track of different production batches, writing down different measurements along the batch production process (sometimes spanning 2 days) and put it in a spreadsheet.  (discover_002124, discover_003251)

- Also get the comedy from the weapons they’re using that are relevant to their place in society - eg a lobster, a bin lid etc  (discover_003282, discover_000207)


## c129 use_of_placeholders  (support 3, raw 3)

Yes if the message includes placeholder text or examples to illustrate a request, e.g. [Name], [Date], or similar. No if the message refers to specific names or values directly without using placeholder syntax.

Raw names: formal_request_with_placeholders, instruction_with_placeholder, use_of_placeholders


DSE controller can install on any genset, but we need below details.  (discover_003410, discover_003970)


## c130 self_intro_before_request  (support 3, raw 3)

Yes if the message includes a brief self-introduction or self-description before making a request, e.g. 'Hi, I'm a student... Can you help me with...'. No if the message starts directly with the request without any self-introduction or background.

Raw names: self_description_before_request, self_introduction_before_request




## c131 expresses_confusion  (support 3, raw 3)

Yes if the message includes language indicating the writer is confused, unsure, or experiencing a problem. E.g., 'I don't understand this', 'What does this mean?', 'I'm stuck here'. No if the message is neutral, factual, or shows clear understanding.

Raw names: expresses_confusion_or_problem, expresses_confusion_or_uncertainty, expresses_frustration_or_confusion




## c132 request_for_creative_language  (support 3, raw 3)

Yes if the message asks for the response to use engaging, creative, or vivid language, e.g. 'Please make it sound exciting' or 'Use imaginative language'. No if the message only asks for clarity or correctness without mentioning style.

Raw names: request_for_compelling_or_engaging_language, request_for_creative_or_engaging_language, uses_creative_or_imaginative_language




## c133 includes_illustrative_examples  (support 3, raw 3)

Yes if the message includes an example or anecdote to illustrate a point or request, e.g. 'For instance, I saw this happen at work last week...' or 'Like when you boil water for tea...'. No if the message only mentions examples in general terms or asks for them without providing one.

Raw names: argumentative_expression_with_examples, request_for_exemplification_or_illustration, use_of_illustrative_examples




## c134 includes_context_or_attempts  (support 3, raw 3)

Yes if the message includes background information or what the user has already tried to solve the problem, e.g. 'I tried X but it didn't work'. No if the message only states the problem directly without any additional information.

Raw names: describes_problem_and_attempts, direct_problem_description, problem_description_with_context


## c135 role_definition  (support 3, raw 3)

Yes if the message instructs the AI to assume a specific role or system with defined behavior or goals, e.g. 'Act as a chef', 'You are a historian'. No if the message only mentions a role without instructing the AI to assume it, e.g. 'Tell me about chefs' or 'I need help from a lawyer' without further roleplay instructions.

Raw names: role_and_goal_definition, specifies_role_or_system, uses_simulation_or_roleplay_instructions



## c136 personal_intent_declaration  (support 3, raw 3)

Yes if the message explicitly states a personal decision, plan, or future action, often with a strong or final tone, e.g. 'I have decided to quit my job.' No if the message only mentions a general idea or possibility without a clear personal commitment or declaration.

Raw names: clarification_of_intent, personal_decision_announcement, self_declaration_of_intent




## c137 gratitude_expression  (support 3, raw 3)

Yes if the message includes a clear expression of appreciation or gratitude, such as 'thank you' or 'I appreciate it'. No if the message does not contain any explicit expression of gratitude or appreciation.

Raw names: emotional_signal_of_appreciation, emotional_signal_of_gratitude, gratitude_expression_with_reflection




## c138 requests_confirmation_before_action  (support 3, raw 3)

Yes if the message asks for approval, confirmation, or review before taking a specific action, e.g. 'Can I proceed with this?' or 'Please review before I continue.' No if the message only describes an action or asks for a general opinion without linking it to a decision to proceed.

Raw names: request_for_confirmation_of_action, requesting_confirmation_before_proceeding, requests_review_before_action




## c139 use_of_brackets_or_placeholders  (support 3, raw 3)

Yes if the message contains brackets or placeholders indicating where the assistant should insert or fill in content, e.g., [insert here], ………. No if the message does not include any such brackets or placeholders for insertion.

Raw names: includes_brackets_or_placeholders, use_of_brackets_for_insertion, use_of_placeholders_or_gaps




## c140 expresses_emotion  (support 3, raw 3)

Yes if the message includes a direct statement of the writer's emotional state or feeling, e.g. 'I'm feeling overwhelmed' or 'I'm really happy'. No if the message only describes an event or situation without stating an emotion.

Raw names: expresses_personal_emotion, mentions_emotional_state, mentions_personal_or_emotional_situation




## c141 requests_formatting_in_response  (support 3, raw 3)

Yes if the message asks for specific formatting, punctuation, or structure in the response, e.g., 'use bold', 'no parentheses', 'start with Hello'. No if the message only mentions the content or topic to be addressed without specifying how it should be formatted.

Raw names: request_for_prefix_or_format_in_response, requests_inclusion_of_specific_punctuation_or_formatting, requests_writing_with_constraints



## c142 acknowledgment_before_interaction  (support 3, raw 3)

Yes if the message includes an acknowledgment or thanks at the beginning before asking a question or making a request, e.g. 'Thanks for the info, can you help with...'. No if the message starts directly with a question or request without any acknowledgment.

Raw names: acknowledgment_before_question, acknowledgment_before_request, acknowledgment_confirmation




## c143 numbered_list_of_tasks  (support 3, raw 3)

Yes if the message includes a numbered list of tasks or steps to be completed, e.g. '1. Do this. 2. Do that.'. No if the message only mentions tasks or steps without numbering or listing them.

Raw names: lists_tasks_in_numbered_format, request_for_abbreviated_or_compact_list, structured_list_of_tasks



2- Plane the system including a timeline for each process  (discover_000536, discover_004984)

## c144 requests_specific_perspective  (support 3, raw 3)

Yes if the message asks the assistant to write or respond from a specific perspective, role, or point of view, e.g., 'Write as if you are a historian', 'Explain this like you're talking to a child'. No if the message only asks for a general explanation or response without specifying a perspective or role.

Raw names: includes_a_request_for_a_specific_perspective_or_point_of_view, requests_writing_from_perspective, requests_writing_with_a_specific_perspective




## c145 request_for_simplification  (support 3, raw 3)

Yes if the message explicitly asks for content to be simplified, summarized, or made more concise, e.g. 'Can you make this shorter?', 'Please simplify this explanation'. No if the message only mentions simplicity or brevity without an explicit request to change the text.

Raw names: direct_request_for_simplification, request_for_simplification_or_brevity, seeking_simplification_or_brevity




## c146 requests_multiple_versions_or_styles  (support 3, raw 3)

Yes if the message asks for the same content to be presented in different styles, formats, or perspectives, e.g., 'Write this in a formal tone and a casual tone.' No if the message only asks for a single version or format of the content.

Raw names: request_for_adding_content_in_style, requests_multiple_versions_or_styles




## c147 mentions_errors_or_mistakes  (support 3, raw 3)

Yes if the message explicitly refers to errors, typos, or mistakes in the text, either by pointing them out or asking about them, e.g. 'There’s a typo here', 'Did I make a mistake in that sentence?'. No if the message only discusses a past event or action without mentioning any error or correction in the text itself, e.g. 'I tried that yesterday' or 'I made a mistake in my project' without specifying a textual error.

Raw names: mentions_a_previous_mistake_or_error, mentions_errors_or_corrections, mentions_errors_or_typos




## c148 structured_argument  (support 3, raw 3)

Yes if the message presents a logical or structured argument with clear points and reasoning, e.g., introduction, supporting points, and conclusion. No if the message is a simple statement or question without any argumentative structure.

Raw names: structured_argument, structured_argument_with_evidence, structured_argument_with_introduction_and_conclusion




## c149 requests_multiple_iterations  (support 3, raw 3)

Yes if the message explicitly asks for a process to be repeated or continued multiple times, e.g., 'Please do this again with X', 'Continue the process'. No if the message only asks for a single instance of a process or task without any indication of repetition.

Raw names: request_for_multiple_rounds_or_iterations, requests_multiple_iterations



