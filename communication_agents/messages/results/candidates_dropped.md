# What the step-1 merge (r1) dropped, and why

## Stage 1: raw properties not classed WRITING

### TASK: 4963 raw properties

Most common names: request_for_creative_content (58), request_for_comparison_or_analysis (33), direct_request_for_rewrite (32), request_for_multiple_choice_answer (32), request_for_creative_writing (30), request_for_translation (27), multiple_choice_question (26), requests_creative_content (26), direct_request_for_code (24), request_for_explanation_of_concept (24), request_for_definition_or_explanation (23), requests_translation (22), request_for_technical_explanation (21), request_for_comparison (20), request_for_analysis (18), requests_creative_writing (17), request_for_concise_summary (17), request_for_real_world_application (16), request_for_summary (16), translation_request (16), request_for_multiple_variations (16), requests_explanation_of_concept (15), direct_request_for_action (15), request_for_guidance_or_advice (14), request_for_code_or_script (14), request_for_rewrite_or_rephrasing (13), requests_creative_or_imaginative_content (12), request_for_rewrite (12), requests_comparison_or_analysis (12), request_for_paraphrasing (12), request_for_technical_implementation (12), request_for_technical_troubleshooting (11), requests_summarization (11), direct_request_for_writing (11), requests_definition_or_explanation (11), request_for_language_translation (10), request_for_grammar_correction (10), request_for_explanation_or_definition (10), request_for_summarization (10), request_for_creative_or_imaginative_content (10)

### TOPIC: 416 raw properties

Most common names: technical_error_reporting (13), technical_problem_description (8), includes_error_message (6), request_for_real_world_application (5), error_reporting (4), includes_code_or_technical_language (4), includes_technical_details (4), mentions_software_or_platform (4), includes_code_or_technical_terms (3), error_reporting_with_stack_trace (2), request_for_job_or_career_advice (2), request_for_medical_advice (2), mentions_educational_context (2), mentions_cultural_or_social_context (2), mentions_multiple_locations (2), mentions_cultural_or_national_context (2), includes_cultural_or_national_context (2), mentions_technical_tools (2), mentions_technical_errors (2), mentions_software_or_tools (2), mentions_error_message (2), code_inclusion (2), technical_project_description (2), mentions_cultural_or_geographic_context (2), mentions_specific_software_or_tool (2), mentions_professional_experience (2), project_description_with_goals (2), mentions_specific_location (2), mentions_performance_issue (1), mentions_tool_or_library (1), technical_specificity (1), reference_to_official_documentation (1), request_for_medical_diagnosis (1), technical_question_with_specific_context (1), error_message_with_stack_trace (1), machine_learning_concept_question (1), code_or_technical_explanation (1), request_for_expertise_confirmation (1), request_for_security_or_safety_measures (1), mentions_rights_for_resale (1)

### VAGUE: 2 raw properties

Most common names: ambiguous_request (1), request_for_transformation_or_roleplay (1)

## Stage 3: clusters whose merged definition was not WRITING (or unparsable)

- [category TASK] requests_multiple_components (support 156): Yes if the message asks for a response that includes multiple distinct parts, sections, components, or items in a single request. No if the message asks for only one clear item, part, or task. | raw: multi_part_request, request_for_multiple_items, requests_multiple_parts, requests_multiple_components
- [category TASK] requests_revision_or_improvement (support 30): Yes if the message asks for a text to be revised, improved, corrected, or polished for clarity, style, grammar, or tone. No if the message only asks for a new text to be created or for information to be provided without reference to an existing text. | raw: requests_correction_or_improvement, requests_improvement, request_for_revision, request_for_revision_or_improvement
- [category TASK] requests_multiple_output_types (support 17): Yes if the message asks for multiple types of content or output (e.g., text, code, images) in a single request. No if the message asks for only one type of content or output. | raw: requests_multiple_types_of_content, request_for_multiple_types_of_content, requests_multiple_media_types, request_for_multiple_formats
- [category TASK] requests_cultural_or_contextual_inclusion (support 15): Yes if the message asks for the response to include cultural, social, linguistic, or contextual elements or references. No if the message only mentions such elements without asking for them to be included in the response. | raw: mentions_cultural_or_social_context, requests_cultural_or_linguistic_adaptation, includes_cultural_or_contextual_details, requests_writing_with_cultural_or_geographic_references
- [category TASK] requests_polishing_or_editing (support 14): Yes if the message asks for a text to be polished, edited, refined, or improved in clarity, style, grammar, or tone. No if the message only asks for a new text to be written or for information to be provided. | raw: requests_polished_language, requests_polished_or_revised_text, request_for_polished_language, request_for_editing_or_polishing
- [category TASK] requests_feedback_or_evaluation (support 14): Yes if the message asks for feedback, evaluation, analysis, or assessment of the writer's work, text, idea, or performance, e.g. 'Can you critique this?', 'What parts need improvement?'. No if the message only asks for a correction without requesting an evaluation or opinion. | raw: corrective_feedback, requests_feedback_on_writing, requests_feedback_or_evaluation, requests_feedback_loop
- [category TASK] requests_customized_response (support 8): Yes if the message asks for the response to be tailored to a specific context, audience, purpose, style, or personal detail, e.g. 'Write this for a 5-year-old', 'Include my name', 'Make it sound professional'. No if the message only asks for a general response without specifying any customization. | raw: requests_a_customized_or_tailored_response, request_for_customization_or_tailoring, request_for_customization, requests_customized_or_tailored_response
- [support < MIN_SUPPORT after split] indirect_request (support 1): Yes if the message makes a request in a roundabout or indirect way, e.g. 'I was hoping you might be able to help me with something if it’s not too much trouble.' No if the message states a clear and specific request without hedging or explanation. | raw: direct_request, direct_request_for_information, indirect_request
- [category TASK] requests_multiple_versions (support 6): Yes if the message asks for multiple versions, variations, or iterations of a response, e.g. 'Can you write this in three different styles?' or 'Please provide two versions of the summary.' No if the message asks for only one version or does not specify multiple outputs. | raw: requests_multiple_versions, request_for_multiple_versions_or_parts, request_for_multiple_variants, requests_multiple_variations
- [category TASK] rewrite_request (support 6): Yes if the message explicitly or politely asks for a text to be rewritten, rephrased, or redacted, optionally with specific stylistic, structural, or purpose-related instructions (e.g., formal, polite, concise, to avoid detection). No if the message only asks for a different type of task like translation, explanation, or code generation. | raw: polite_request_for_rewrite, formal_language_request, direct_request_for_polite_rewriting, direct_request_for_rewrite
- [category TASK] request_for_writing_style_guidance (support 5): Yes if the message asks for advice, analysis, or help to adjust or emulate a specific writing style. No if the message only asks for content creation without specifying style. | raw: request_for_guidance_on_writing_style, request_for_guided_writing, request_for_expansion_with_guidelines, request_for_analysis_of_writing_style
- [support < MIN_SUPPORT after split] example_based_request (support 1): Yes if the message includes a specific example to support or clarify the request, e.g. 'How would you rephrase this sentence: "It’s raining cats and dogs"?' No if the request is made without any example provided. | raw: requests_multiple_examples, request_for_multiple_examples, example_based_request, uses_multiple_sentences_for_request
- [support < MIN_SUPPORT after split] instructional_tone (support 2): Yes if the message uses directive language or step-by-step instructions to guide an action, e.g., 'Write a summary', 'Create a list', 'Rewrite this paragraph'. No if the message is a general statement, question, or request without specific guidance. | raw: instructional_tone, uses_educational_or_instructional_tone, uses_educational_or_parental_tone
- [support < MIN_SUPPORT after split] educational_or_parental_tone (support 2): Yes if the message uses a tone appropriate for giving feedback, advice, or guidance in an educational or parental context, e.g., 'You should consider this', 'Let me explain why'. No if the message is neutral or lacks evaluative or advisory language. | raw: instructional_tone, uses_educational_or_instructional_tone, uses_educational_or_parental_tone
- [category TASK] requests_inclusion_of_specific_elements (support 4): Yes if the message asks for specific names, characters, entities, terms, or language to be included in the response, e.g. 'Include the character John', 'Mention the company name', 'Use business terminology'. No if the message only asks for a general type of content or task without specifying particular elements to include, e.g. 'Write a story', 'Explain this concept'. | raw: includes_specific_characters_or_names, requests_inclusion_of_names_or_characters, requests_inclusion_of_specific_entities_or_people, requests_inclusion_of_elements
- [category TASK] polite_refusal_request (support 4): Yes if the message asks for help in formulating a polite way to refuse a request, optionally including an explanation. No if the message simply states a refusal without asking for help in phrasing it. | raw: polite_rejection_with_explanation, uses_justification_for_refusal, request_for_polite_refusal
- [category TASK] request_for_expansion (support 4): Yes if the message asks for more details, examples, elaboration, or a longer version of a previous response. No if the message only asks for a new response or a different type of content without reference to expanding prior content. | raw: requests_expansion_or_elaboration, request_for_adding_examples_or_details, request_for_expansion_or_brainstorming, request_for_expanded_or_detailed_response
- [support < MIN_SUPPORT after split] requests_inclusion_of_data_or_examples (support 2): Yes if the message asks for data, examples, or real-world applications to be included in the response. No if the message only mentions a topic or task without asking for specific content types. | raw: requests_inclusion_of_results_or_data, data_inclusion_in_request, requests_inclusion_of_data_or_examples, data_inclusion
- [support < MIN_SUPPORT after split] data_inclusion_in_message (support 2): Yes if the message includes detailed numerical or statistical data as part of the input. No if the message only asks for data without providing it. | raw: requests_inclusion_of_results_or_data, data_inclusion_in_request, requests_inclusion_of_data_or_examples, data_inclusion
- [category TASK] requests_list_format (support 3): Yes if the message asks for information to be presented in a list format. No if the message does not specify or request a list format. | raw: request_for_list_format, requests_list_format, direct_request_for_list_format
- [support < MIN_SUPPORT after split] requests_explanation_before_answer (support 2): Yes if the message asks the assistant to explain or provide background before answering the main question, e.g., 'Can you first explain how this works before giving the answer?' No if the message only asks a direct question without requesting prior explanation. | raw: clarification_request, includes_a_direct_question, requests_explanation_before_answer
- [support < MIN_SUPPORT after split] clarification_request (support 1): Yes if the message asks whether a specific text or content was generated by the assistant, e.g., 'Was this response generated by you?' No if the message asks about the content or correctness of the response without questioning its origin. | raw: clarification_request, includes_a_direct_question, requests_explanation_before_answer

## Stage 4: near-duplicates folded

- cos 0.87: folded formal_polite_language into formal_polite_language
- cos 0.856: folded uses_multiple_line_breaks into uses_multiple_paragraphs
- cos 0.838: folded structured_list_format into uses_list_format
- cos 0.828: folded lists_steps_or_instructions into structured_instructions
- cos 0.824: folded requests_structured_format into structured_response_request

## Stage 4: pairs checked and kept apart

- cos 0.9: formal_tone vs uses_casual_tone (kept_both)
- cos 0.885: requests_professional_or_formal_tone vs specifies_tone_or_style (kept_both)
- cos 0.878: requests_professional_or_formal_tone vs formal_tone_request (kept_both)
- cos 0.859: structured_list_format vs structured_data_provided (kept_both)
- cos 0.856: uses_emotional_language vs emotional_expression_or_appeal (kept_both)
- cos 0.856: uses_multiple_paragraphs vs uses_very_long_messages (kept_both)
- cos 0.856: structured_response_request vs structured_response_format (kept_both)
- cos 0.851: specifies_tone_or_style vs requests_conversational_tone (kept_both)
- cos 0.847: emotional_expression_or_appeal vs emotional_expression (kept_both)
- cos 0.839: requests_professional_or_formal_tone vs requests_conversational_tone (kept_both)
- cos 0.839: uses_technical_language vs uses_field_specific_terminology (kept_both)
- cos 0.835: structured_list_format vs structured_writing_instruction (kept_both)
- cos 0.835: request_for_language_or_style vs request_for_simplified_language (kept_both)
- cos 0.834: uses_emotional_language vs emotional_expression (kept_both)
- cos 0.83: emotional_expression vs expresses_emotion (kept_both)
- cos 0.83: formal_polite_language vs gratitude_expression (kept_both)
- cos 0.829: specifies_tone_or_style vs formal_tone_request (kept_both)
- cos 0.829: formal_tone vs formal_tone_request (kept_both)
- cos 0.827: specifies_tone_or_style vs requests_writing_in_specific_tone_or_style (kept_both)
- cos 0.817: style_mimicry vs tone_or_character_instruction (kept_both)
- cos 0.812: explicit_format_instructions vs requests_formatting_in_response (kept_both)
- cos 0.81: uses_emotional_language vs expresses_emotion (kept_both)
- cos 0.81: formatting_request vs structured_writing_instruction (kept_both)
- cos 0.807: explicit_format_instructions vs structured_response_format (kept_both)
- cos 0.806: includes_constraints vs specific_length_requirement (kept_both)
- cos 0.805: requests_confirmation_or_clarification vs requests_clarification (kept_both)
- cos 0.805: specifies_tone_or_style vs request_for_language_or_style (kept_both)
- cos 0.805: requests_writing_in_specific_tone_or_style vs requests_conversational_tone (kept_both)
- cos 0.801: formal_tone_request vs requests_conversational_tone (kept_both)
- cos 0.801: requests_correction vs requests_clarification (kept_both)

## Stage 5: cap

15 lowest-support candidates cut by the cap.
