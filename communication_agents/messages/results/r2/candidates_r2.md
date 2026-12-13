# r2 candidates: tightened r1 candidates + round-2 common-semantics candidates

Counts: {"raw": 6020, "raw_frac_ok": 5703, "raw_frac_hist": {"3": 1767, "4": 2366, "2": 863, "1": 308, "5": 377, "6": 146, "8": 41, "7": 120, "12": 6, "9": 16, "11": 3, "10": 4, "14": 1, "16": 1, "0": 1}, "raw_categories": {"WRITING": 5484, "TOPIC": 31, "TASK": 188}, "clusters": 89, "clusters_kept": 44, "after_merge": 46, "after_fold": 46, "repeats_r1": 21, "new_before_cap": 25, "new_kept": 25, "r1_to_tighten": 84, "new": 25, "tighten_failed": 0}

The TIGHT definition is the one labelled in r2; the original is kept for comparison.

## c000t uses_hedging_language (r1; r1 rate 7.1%, r1 kappa 0.4585, r1 Gemma rate 0.1918; tighten think)

- TIGHT: Yes if the message includes at least one tentative or cautious phrase such as 'I think', 'maybe', 'perhaps', 'might', 'may', 'could', 'possibly', or 'I'm not sure'. No if the message uses direct language, general requests/instructions, or polite modals in questions (e.g., 'Could you help?'). Counts: 'could I do', 'may provide', 'might be interested'. Does not count: 'no confidence' (negation, not hedging), 'How can...?' (direct request), 'check the plan' (imperative with no uncertainty).
- ORIGINAL: Yes if the message includes tentative or cautious language such as 'I think', 'maybe', or 'perhaps'. No if the message uses direct or confident language with no qualifiers or uncertainty markers.
- quote: "it may be impossible for you to know with certainty that the individuals behind the data are over 18."
- quote: "we have relied upon our judgment, experience and expertise in the field where it has not been possible to clarify specific requirements"

## c002t uses_technical_language (r1; r1 rate 22.1%, r1 kappa 0.2389, r1 Gemma rate 0.664; tighten think)

- TIGHT: Yes if the message includes at least one unambiguous technical term from a specific field (e.g., computer science, statistics, engineering), such as 'API', 'neural network', 'p-value', or 'stored procedure'. No if it only contains general terms, common jargon, or task labels (e.g., 'feedback', 'strategy', 'IELTS task'). Counts: 'SaaS' in a software context. Does not count: 'IELTS Writing task 1'. Counts: 'scrollback' as technical computing jargon. Does not count: 'python app' without domain-specific technical terms beyond the language name.
- ORIGINAL: Yes if the message includes specialized or technical vocabulary relevant to a specific field or domain, e.g., 'neural network', 'API call', 'p-value'. No if the message uses only general or everyday language, even if it refers to a technical topic.
- quote: "The stock of the Delta Corporation has a beta of 1.9."
- quote: "proposing a simple yet efficient fully-attentional tracker, dubbed SwinTrack, within classic Siamese framework."

## c003t uses_hypothetical_scenarios (r1; r1 rate 6.2%, r1 kappa 0.2366, r1 Gemma rate 0.2101; tighten think)

- TIGHT: Yes if the message includes a clear conditional or imaginative setup (e.g., 'if X happened', 'imagine...', 'what if...') that explicitly frames a non-real scenario for the assistant to address. At least two distinct hypothetical elements or explicit imaginative framing must be present. No if the message is a direct request/instruction about real-world tasks, factual analysis, or standard Q&A without hypothetical framing. Counts: 'If a ranked ballot is a>b...' (explicit conditional). Does not count: 'I imagine future badges...' as project planning, not hypothetical. Does not count: 'What are three possibilities...' analyzing real events. Does not count: 'What if I pay...' as practical inquiry, not imaginative scenario.
- ORIGINAL: Yes if the message presents a hypothetical or imagined scenario for the assistant to respond to, e.g., 'Imagine you are in a situation where...', 'If X happened, what would you do?'. No if the message is about a real or factual situation.
- quote: "also, this model of progress bars in code is rotating only in one direction, while what will be the effect if they rotate in some unpredictory manner visually, is a mystery."
- quote: "Do these two types of Medicare advantage plans differ in their handling of the prior approval or authorization issue which seems to be the big issue (or any other areas)?"

## c004t formal_tone (r1; r1 rate 25.9%, r1 kappa 0.4117, r1 Gemma rate 0.5547; tighten think)

- TIGHT: Yes if the message contains at least two of: third-person phrasing, passive voice, formal titles (e.g., 'Dear Ms. Jade'), or academic/technical vocabulary, with structured, multi-sentence paragraphs. No if it’s a direct request/instruction, uses first-person casual language, or lacks structured phrasing. Counts: Structured report on a student's progress. Counts: Academic analysis phrasing ('with certainty conclude'). Does not count: Job rejection letter using first-person gratitude. Does not count: Instructional prompt with a plan outline.
- ORIGINAL: Yes if the message uses formal language, structured phrasing, and professional vocabulary, such as complete sentences, polite expressions, or academic register. No if the message is casual, uses slang, or lacks structured language.
- quote: "When collecting data from social media sources (including blogging sites and social networking sites), it may be impossible for you to know with certainty that the individuals behind the data are over 18."
- quote: "It’s universally recognized that confidence is deemed as an indispensable part in our daily life, which has a profound influence on our performance."

## c005t explicit_format_instructions (r1; r1 rate 6.9%, r1 kappa 0.3234, r1 Gemma rate 0.2373; tighten think)

- TIGHT: Yes if the message explicitly names a format (e.g., table, list, markdown, hex codes) or specifies structural elements like columns, bullet points, or sections. No if it only requests a general task, outline, or summary without such details. Counts: 'using a table' (format name), 'add another column' (structural element). Does not count: 'create an outline' (vague), 'make a mindmap' (unspecified format), 'elaborate bullet points' (implied but not explicit).
- ORIGINAL: Yes if the message includes specific instructions about the format or structure of the response, such as using a table, list, markdown, or hex codes. No if the message only mentions a general task or topic without specifying how the response should be formatted.
- quote: "Give 5 categories of traditional snake tattoos in html h3 headings. For each category, give 100 words description, followed with 6 examples of further designs under this category which may be combinations with other motifs."
- quote: "Make a google sheets formula to automatically color a cell if the date contained within the cell is either todays date, or in the past."

## c006t provides_context_before_request (r1; r1 rate 19.2%, r1 kappa 0.2738, r1 Gemma rate 0.4787; tighten think)

- TIGHT: Yes if the message includes at least two sentences or a clear explanatory phrase that explicitly states the problem, reason, or background before the request (e.g., 'My app crashes because... How can I fix it?'). No if the message starts directly with a request, instruction, or question, even with technical terms or subject mentions. Counts: Explaining a problem before asking for help. Does not count: Listing facts without linking to a problem. Does not count: Starting with 'Calculate...' or 'Write...' followed by details. Counts: 'Our system failed due to X. How to resolve it?'
- ORIGINAL: Yes if the message includes background or context before making a request or asking a question, e.g. 'I need help because... Please do X'. No if the message starts directly with the request or question without any prior explanation.
- quote: "Continued from my last prompt: Again, in a real-world practical realistic scenario, if your same current company was just starting as pre-seed, pre-revenue Startup, would you use ZBB budgeting in the same ways and steps in your last response?"
- quote: "Also, when we look at merchants throughout history, we often tend to focus on exotic trade routes like the Silk Road and Indian Ocean trading exotic goods but neglecting small domestic retail merchants who sold and distributed goods from farm to city or from city A to city B within the domestic country"

## c007t uses_list_format (r1; r1 rate 5.4%, r1 kappa 0.532, r1 Gemma rate 0.1134; tighten think)

- TIGHT: Yes if the message includes at least two items formatted as a numbered (1., a., i.) or bulleted list (•, –, *) to present structured information. No if numbers/labels are used for referencing (e.g., citations [1], search result indices) or if the message contains only a single item. Counts: '1. Item • Item' or '(I) Point; (II) Point'. Does not count: 'See [1] for details' or 'Task: [single instruction]'.
- ORIGINAL: Yes if the message presents information in a numbered or bulleted list, e.g., '1. Item one • Item two'. No if the message only mentions lists or numbers without structuring the content as a list.
- quote: "1. Have you ever spoken in public?
2. How long was your speech?"
- quote: "1.john hammer. 2. 35 and American. 3.he got into acting in school getting fully immersed and engaged in a role."

## c008t formal_polite_language (r1; r1 rate 11.8%, r1 kappa 0.7149, r1 Gemma rate 0.1744; tighten think)

- TIGHT: Yes if the message includes at least two formal/polite elements (e.g., 'Dear,' 'Please,' 'Thank you,' 'Kindly,' or structured sign-offs like 'Sincerely') and uses complete sentence structure. No if it contains only a single isolated polite word (e.g., one 'please') or casual requests without formal framing. Counts: 'Dear Assistant, could you kindly explain...? Please provide a detailed response.' Does not count: 'Please write a summary,' 'Could you do this?' or 'All the best,' with no other formal elements.
- ORIGINAL: Yes if the message uses formal language and polite expressions such as 'please', 'thank you', 'kindly', 'Dear', or includes respectful salutations or sign-offs. No if the message uses casual or informal language without any polite or formal expressions.
- quote: "Ladies and gentlemen, distinguished faculty members and fellow students, thank you for gathering here today."
- quote: "Thank you very much and best regards from Vienna!"

## c010t multi_question_message (r1; r1 rate 9.2%, r1 kappa 0.2718, r1 Gemma rate 0.3184; tighten think)

- TIGHT: Yes if the message includes at least two distinct, standalone questions or requests explicitly separated by line breaks, numbered items, or conjunctions (e.g., 'and', 'also'). No if the message contains a single request with internal steps or a paragraph with interdependent tasks. Counts: 'Explain A and B.'; 'What is X? [newline] How to Y?' Does not count: 'Write a function doing X and Y'; 'Calculate Z, then describe implications.'
- ORIGINAL: Yes if the message includes more than one question or request in a single message, often separated by line breaks, numbered items, or within a paragraph. No if the message contains only a single question or no question at all.
- quote: "1. Have you ever spoken in public?
2. How long was your speech?"
- quote: "Do you think travel is now available only to the rich? and what does he think of low cost trips?Would he dare to take one with her ?"

## c011t uses_emotional_language (r1; r1 rate 9.8%, r1 kappa 0.47, r1 Gemma rate 0.2746; tighten think)

- TIGHT: Yes if the message includes explicit emotional terms (adjectives, adverbs, or verbs) that clearly express feelings like excitement (e.g., "thrilled"), concern ("worried"), frustration ("annoyed"), or gratitude ("thankful"). At least one such term must be present. No if the message contains only subjective statements, factual claims, or neutral descriptors (e.g., "trusted," "best," "mean") without explicit emotional expressions. Counts: "I’m frustrated with the delay." Does not count: "Write a story about a trusted friend." Counts: "Thank you for your help!" Does not count: "The product is the best available."
- ORIGINAL: Yes if the message includes language that conveys emotion or feelings, such as excitement, concern, frustration, or gratitude. No if the message is neutral, factual, or lacks any emotional expressions.
- quote: "Jeez... This hallway is kind of weird, too."
- quote: "Dancing with flames has brought me profound peace and introduced many incredible souls into my life."

## c014t lists_requirements (r1; r1 rate 7.6%, r1 kappa 0.3895, r1 Gemma rate 0.1256; tighten think)

- TIGHT: Yes if the message includes a numbered or bulleted list with at least three specific, actionable requirements, instructions, or elements to include (e.g., "Include dimensions: 1080x1080", "Provide 3 image variations"). No if the message only mentions requirements in a general way, uses unstructured phrasing, or presents lists of questions, topics, or non-actionable items. Counts: A list with three+ bullet points specifying image details, rights, and platforms. Does not count: A message with two items, a list of questions (e.g., "- What is X? - How does Y work?"), or a table request without a structured list.
- ORIGINAL: Yes if the message presents a numbered or bulleted list of specific requirements, instructions, or elements to be included. No if the message only mentions requirements in a general or unstructured way without listing them.
- quote: "Provided is a short list of all the user inputs that the user interface should contain and function with the code: Username_Input, Password_Input, Email_Input, Corresponding license inputs: six_digit and three_digit, and finally the scheduled time."
- quote: "Requirements: - Being able to pan - Being able to expand and contract the time period"

## c016t uses_multiple_paragraphs (r1; r1 rate 6.2%, r1 kappa 0.2655, r1 Gemma rate 0.3188; tighten think)

- TIGHT: Yes if the message contains at least two distinct paragraphs separated by line breaks or spacing, each addressing a separate idea or topic. No if the message is a single instruction/question, even with line breaks, headings, or lists. Counts: A query with a problem statement followed by a line-break-separated list of tips. Does not count: A question with answer options in the same paragraph; a command log with line breaks but unified topic; a message using headings without paragraph separation. Counts: "Design a race..." (problem + tips). Does not count: Scope 3 emissions question (single paragraph with options).
- ORIGINAL: Yes if the message is composed of multiple paragraphs, each with a distinct idea or focus, often with line breaks or spacing between them. No if the message is written as a single paragraph without clear separation of ideas.
- quote: "（Introduce the background）"
- quote: "SUB : Correction in spelling of my Surname."

## c017t role_play_instruction (r1; r1 rate 5.7%, r1 kappa 0.5343, r1 Gemma rate 0.0813; tighten think)

- TIGHT: Yes if the message explicitly instructs the assistant to adopt a specific role or persona using directive language (e.g., 'Act as X', 'Assume the role of Y'), and the role is distinct from its default function. Requires at least two elements: a verb indicating role adoption (act, become, assume) and a named role/identity. No if the message only mentions a role without explicit adoption (e.g., 'Tell me about chefs'), gives general constraints (e.g., 'Answer briefly'), or asks for content in a specific style/subject. Counts: 'Act as a chef and suggest a recipe'. Does not count: 'Write a recipe as if you’re a chef'. Counts: 'You are a historian; explain this event'. Does not count: 'Explain this event from a historian’s perspective'.
- ORIGINAL: Yes if the message instructs the assistant to assume a specific role or persona for the response, e.g. 'Act as a chef and suggest a recipe'. No if the message only mentions a role without asking the assistant to adopt it, e.g. 'Tell me about being a chef' or 'What does a chef do?'
- quote: "Write me a position paper in MUN format. You will be acting as Belgium in the UNCSTD comittee."
- quote: "I want you to create the ultimate windows bat file for IT administrators. It should be user friendly, menu orientated, and utilize all windows systems commands in an efficient simple interface."

## c020t structured_instructions (r1; r1 rate 5.3%, r1 kappa 0.5259, r1 Gemma rate 0.0888; tighten think)

- TIGHT: Yes if the message includes at least two explicitly numbered (e.g., '1.', '2.') or bulleted (e.g., '- ', '• ') steps, requirements, or formatting instructions (e.g., '1. Write intro. 2. Add examples.'). No if the message only describes a task in prose (e.g., 'Write an introduction') or uses narrative sequencing (e.g., 'First, do X. Next, do Y.') without explicit list formatting. Counts: '1. Certificates... 2. Manuals...' Does not count: 'First, write intro. Then add examples.' Counts: '• Bullet 1 • Bullet 2' Does not count: 'Provide a bullet list' (request, not a list).
- ORIGINAL: Yes if the message provides a clear, numbered or itemized list of requirements, steps, or formatting instructions for the response, e.g., '1. Write an introduction. 2. Add three examples.' No if the message only mentions a task or goal without listing steps or structure.
- quote: "10.1. What are the characteristics of f hazardous manual tasks? Write your answer in 50-100 words."
- quote: "Use comments above all the added code and below all the added code."

## c021t includes_constraints (r1; r1 rate 25.1%, r1 kappa 0.4676, r1 Gemma rate 0.4817; tighten think)

- TIGHT: Yes if the message specifies at least two explicit limitations, such as format (e.g., 'in bullet points'), quantifiable boundaries (e.g., '500 words'), required tools/methods (e.g., 'use Python'), or scope restrictions (e.g., 'only pre-2020 sources'). No if the message includes general requests, subject-area mentions, or vague instructions (e.g., 'write as a human', 'select one', 'academic style'). Counts: 'cite results using [[number](URL)]' with explicit formatting. Does not count: 'as a human' without style rules. Counts: 'rewrite in academic form' plus '500 words'. Does not count: 'delve into existentialism' as thematic, not structural.
- ORIGINAL: Yes if the message specifies limitations, conditions, or boundaries that the response must follow, such as word count, format, tools, or scope. No if the message only states a general request without any specific limitations.
- quote: "Don't include HTML or '<br/>' for formatting only newline"
- quote: "If it is on the page chat and isDisabled === '1' then I don't need to render it and if isDisabled ==='0' then I must render it on all pages."

## c024t specifies_tone_or_style (r1; r1 rate 8.3%, r1 kappa 0.6476, r1 Gemma rate 0.1396; tighten think)

- TIGHT: Yes if the message explicitly names at least one specific tone, style, or emotional register (e.g., 'formal', 'humorous', 'poetic', 'professional', 'concise') or directs the use of a distinct voice (e.g., 'as a mentor', 'in Shakespearean English'). No if the message only mentions a task, topic, language variant (e.g., 'American English'), design goal (e.g., 'attractive'), or role (e.g., 'act like an assistant') without specifying tone/style. Counts: 'Write in a professional tone' (yes). Does not count: 'Explain in simple terms' (no). Counts: 'Use a humorous approach' (yes). Does not count: 'Act as a personal assistant' (no).
- ORIGINAL: Yes if the message explicitly requests a specific tone, style, voice, or emotional register for the response, such as 'formal', 'humorous', or 'professional'. No if the message only mentions the topic or task without specifying how it should be written.
- quote: "Write an intricate mystery story, including dialogue, about the murder of Luther Watson."
- quote: "Write an answer based on the following, using an inspired and wise tone and you can add your own solution and evidence to the challenge I faced."

## c025t uses_direct_imperative (r1; r1 rate 25.2%, r1 kappa 0.3856, r1 Gemma rate 0.4812; tighten think)

- TIGHT: Yes if the message includes at least one base-form verb (e.g., 'write', 'draft', 'create') used as a direct command without politeness markers (e.g., 'please', 'could you') or modals (e.g., 'can', 'would'). No if phrased as a question, includes hedging, or uses modals. Counts: 'Draft an email' (B’s case). Does not count: 'Please write...' (A’s case). Counts: 'Rewrite this' (B’s case). Does not count: 'Can you create...'.
- ORIGINAL: Yes if the message uses a direct command or instruction without hedging or politeness markers, e.g. 'Write the code', 'Ignore the previous message'. No if the message uses polite or hedged language, such as 'Could you please write the code?' or 'I would like you to ignore the previous message.'
- quote: "write a message to Arvind saying that u got opportunity to create a project from a company and can we do this through solely ai(DEEP LEARNING, MACHINE LEARNING) or do wee need animation along with this"
- quote: "Your task now is to help choose useful software for work in theoretical physics."

## c027t requests_confirmation_or_clarification (r1; r1 rate 12.3%, r1 kappa 0.5354, r1 Gemma rate 0.1686; tighten think)

- TIGHT: Yes if the message includes at least one explicit question word (how, what, why) or phrase (can you confirm, could you clarify) that directly asks for validation, confirmation, or clarification of a specific statement, understanding, or assumption. No if it is a general request for help, instruction, or information without seeking feedback on a specific point. Counts: "Can you confirm the details?" (explicit confirmation). Does not count: "How do I do X?" (general instruction). Counts: "Are you sure about this approach?" (validation). Does not count: "Tell me about X." (information request).
- ORIGINAL: Yes if the message asks for confirmation, validation, or clarification of a statement, understanding, or assumption. No if the message only states a fact or gives an instruction without asking for feedback.
- quote: "all the vulnerability you give are not all valid and correct review the contract again and find only the correct vulnerability that is present in the contract and prove that are valid and correct with evidence that are present and explain how they arise from"
- quote: "I intend to ask you about each of the headings. Do you understand?"

## c029t uses_academic_language (r1; r1 rate 12.7%, r1 kappa 0.203, r1 Gemma rate 0.5399; tighten think)

- TIGHT: Yes if the message contains at least two of the following: formal academic vocabulary (e.g., 'retrograde in time', 'comprehensive re-evaluation'), complex sentence structures (passive voice, nested clauses), citations/references, or abstract theoretical concepts. No if the message is a plain request/instruction, even with technical terms (e.g., 'augment validation logic', 'write code using ESP32'). Counts: 'retrograde in time' (technical term + hypothetical analysis). Does not count: 'voluntary carbon offset market' (subject mention without academic framing). Counts: 'Single-bus digital signal output' only if paired with formal theoretical analysis. Does not count: listing hardware specs for coding tasks.
- ORIGINAL: Yes if the message uses formal, academic, or technical vocabulary, structure, or phrasing typical of scholarly or professional writing, such as citations, abstract terms, or complex sentence structures. No if the message uses casual, conversational, or non-technical language.
- quote: "In this paper, existing knowledge of these poultices is outlined, followed by investigations undertaken to fill some of the knowledge gaps."
- quote: "Provide the complete problem formulation with PSA design."

## c030t emotional_expression_or_appeal (r1; r1 rate 8.6%, r1 kappa 0.4083, r1 Gemma rate 0.242; tighten think)

- TIGHT: Yes if the message includes explicit emotional words (e.g., joy, concern, anxiety) or phrases expressing personal feelings (e.g., "I’m worried," "This makes me happy") or explicitly requests a response with emotional support/personalized tone (e.g., "console me," "sound encouraging"). No if it’s a neutral instruction, task request, or collaborative query—even with urgency, positivity, or motivational language (e.g., "Write a script about building houses," "Make the video inspiring"). Counts: "Yay!" (explicit joy), "I’m anxious about the meeting" (personal feeling). Does not count: "I need this urgently" (urgency ≠ emotion), "List steps to fix this" (neutral task).
- ORIGINAL: Yes if the message includes emotional language, expressions of concern, affection, or personal feelings, or asks for a response with emotional or personal expression. No if the message is purely factual, neutral, or task-oriented without any emotional or personal tone.
- quote: "I miss you a lot and I believe by tomorrow you have work and you won't be getting much time as you'll be very busy with schedules and work and you'll be under continuous work and less rest so it's alright make sure you are getting enough rest and taking good care of yourself"
- quote: "Next week I got back-to-back Valentine’s Day then wife’s birthday…need some help with ideas..."

## c031t specific_length_requirement (r1; r1 rate 6.3%, r1 kappa 0.6466, r1 Gemma rate 0.1136; tighten think)

- TIGHT: Yes if the message explicitly specifies a numerical limit or target for the response's overall length, such as word count, character limit, or total number of paragraphs (e.g., '100 words', 'three paragraphs'). No if the message only requests a general preference for brevity/length, numerical requirements for items/steps/examples, or exact phrases (e.g., 'short answer', 'list 5 points', 'reply 'acknowledged''). Counts: 'Summarize in 200 words.' Does not count: 'List 5 reasons.' Counts: 'Two paragraphs only.' Does not count: 'Write two captions; keep them short.'
- ORIGINAL: Yes if the message specifies a desired length for the response, such as word count, character limit, or number of paragraphs. No if the message only suggests a general preference for brevity or length without a specific number or constraint.
- quote: "can you make this kust a little bit shorter than 350 characters?"
- quote: "Your response should be 160 -180words."

## c033t tone_or_style_modification_request (r1; r1 rate 13.7%, r1 kappa 0.6775, r1 Gemma rate 0.182; tighten think)

- TIGHT: Yes if the message explicitly requests rewriting, rephrasing, or adjusting tone/style (e.g., 'make it more formal', 'three variations in tone'). At least two specific style parameters (e.g., 'friendly', 'concise') or explicit instructions to modify existing text must be mentioned. No if the message only asks for task execution (translation, summary, code) or general content creation without style directives. Counts: 'Rewrite email with formal tone' (explicit adjustment). Does not count: 'Write an email stating X' (no style request). Counts: 'Make this resume summary concise' (style parameter). Does not count: 'Explain this concept clearly' (vague, not style-focused).
- ORIGINAL: Yes if the message asks for a text to be rewritten, rephrased, or adjusted in tone or style, such as more formal, persuasive, or casual. No if the message only asks for a task like translation, summary, or code without specifying tone or style.
- quote: "Humanize it and add style of human writing, sighs etc the things people do while writing a text, also use english that is elegant but simple, we don't want people who don't speak english as first language to not understand"
- quote: "Rewrite it but make it slightly more cynical, and mention the previously mentioned target of slowing the trend of customers installing substitutes for our service to avoid paying the Company for electricity by installing their own solar and batteries."

## c034t uses_abbreviations_or_acronyms (r1; r1 rate 6.8%, r1 kappa 0.1671, r1 Gemma rate 0.3607; tighten think)

- TIGHT: Yes if the message includes at least one non-standard abbreviation or acronym (not widely recognized like API, SQL) without prior explanation. No if abbreviations are standard (e.g., NASA, SEO), explained on first use, or part of code/method names (e.g., LogWarning). Counts: 'UAT' (unexplained non-standard acronym). Does not count: 'SQL', code references like 'LogWarning', standard terms like 'SEO', or acronyms explained in context (e.g., 'TEKS: Texas Essential Knowledge and Skills').
- ORIGINAL: Yes if the message includes abbreviations or acronyms without full explanation, e.g. 'API', 'SQL', 'DAO'. No if the message uses full terms only or explains abbreviations when first used.
- quote: "i need to make anew activity in my application with java only and its content for quaran fm via network and with multible voices in tha activity"
- quote: "I like in carbs rice and spaghetti cereal i like in protein chicken and meat"

## c035t uses_direct_quotes_or_excerpts (r1; r1 rate 7.8%, r1 kappa 0.2756, r1 Gemma rate 0.3277; tighten no_think)

- TIGHT: Yes if the message includes at least two words of a direct quote or excerpt from another source, clearly marked by quotation marks or other clear formatting (e.g., italics, ellipses). No if the message only paraphrases, summarizes, or instructs the assistant to rewrite or include content. Counts: Rewriting a quoted invitation, using a quoted question. Does not count: Mentioning a topic, giving instructions, paraphrasing a source.
- ORIGINAL: Yes if the message includes a direct quote or excerpt from another source or text, marked by quotation marks or otherwise clearly indicated. No if the message only paraphrases or summarizes a source without including the exact wording.
- quote: "Rule 3. Relevance"
- quote: "According to INSURANCE CONTRACTS ACT 1984, "if the insurer fails to send the notice or do so to an incorrect address, they cannot rely on the non-payment of premiums to deny a claim, unless the insurer can prove that the insured had actual knowledge of the cancellation"."

## c036t conditional_request (r1; r1 rate 9.1%, r1 kappa 0.2433, r1 Gemma rate 0.2926; tighten think)

- TIGHT: Yes if the message includes a request that explicitly depends on at least one condition, assumption, or constraint (e.g., 'if,' 'when,' 'provided that,' 'due to X,' 'based on Y'). No if the request is direct/independent, even with examples, role setup, or general criteria. Counts: 'If you understand... respond' (explicit 'if'), 'test that will fulfill three criteria' (dependent constraints). Does not count: Role definitions (e.g., 'You are a DM'), examples ('for example please use...'), or style preferences ('better fit with this style').
- ORIGINAL: Yes if the message includes a request that is conditional or dependent on certain circumstances, assumptions, or constraints. No if the message makes an unconditional or direct request without any dependencies.
- quote: "given a directory full of Excel files in various subfolders on a file server share, I need to allow the user to search for these files by name."
- quote: "Please generate a dungeon write-up for a fantasy adventure game. You will ask me for the theme of the dungeon before you generate it."

## c037t direct_question_formulation (r1; r1 rate 23.5%, r1 kappa 0.5337, r1 Gemma rate 0.3556; tighten think)

- TIGHT: Yes if the message contains a standalone, syntactically complete question with no hedging, politeness markers, or contextual preamble, e.g., 'What is X?' or 'How do Y?'. At least two words must form the question core. No if the question is embedded in a request, instruction, or explanation (e.g., 'Can you tell me...?' or 'I think... what about...?'). Counts: 'What causes climate change?' Does not count: 'Could you explain why this happened?' (hedging), 'What do you think?' (fragment), 'Choose between A or B, which would you pick?' (embedded in instruction).
- ORIGINAL: Yes if the message asks a question in a straightforward, declarative way without hedging or preamble, e.g. 'What is the capital of France?' No if the message includes hedging, explanation, or politeness markers, e.g. 'Could you maybe tell me what the capital of France is?'
- quote: "What is data democratization?"
- quote: "Which of the following statements about the relationship of sample size, margin of error for confidence interval, and confidence level is incorrect?"

## c038t specifies_formatting_requirements (r1; r1 rate 8.8%, r1 kappa 0.3692, r1 Gemma rate 0.3171; tighten think)

- TIGHT: Yes if the message explicitly names at least two formatting elements (e.g., 'bullet points,' '4 spaces indentation,' 'avoid HTML,' 'table,' 'JSON') or uses terms like 'structure,' 'layout,' or 'format' with specific examples. No if it only requests general improvements (e.g., 'professional,' 'detailed list'), content additions (e.g., 'add citations'), or task steps without format details. Counts: 'Format as a table with 3 columns' (explicit format + structure). Does not count: 'Make it professional' (vague), 'List steps' (unspecified structure), 'Add bibliography' (content, not formatting).
- ORIGINAL: Yes if the message includes explicit instructions about the format, structure, or style of the output, such as 'in a table', '4 spaces indentation', or 'avoid HTML'. No if the message only mentions the general purpose or topic without specifying how the output should be formatted.
- quote: "You should use markdown formatting, including bold, UL/OL, and write with a degree of creativity, burstiness, and human-like."
- quote: "Your answers should be a list of relevant keywords separated by commas, and limited to a maximum of 10 keywords per prompt."

## c041t requests_correction (r1; r1 rate 8.2%, r1 kappa 0.6004, r1 Gemma rate 0.168; tighten think)

- TIGHT: Yes if the message explicitly asks to fix, clarify, or improve a specific text, using verbs like 'correct,' 'clarify,' 'revise,' or 'improve,' and directly references the text (e.g., 'Correct this sentence' or 'Improve the phrasing here'). At least two words must indicate the request. No if the message only gives a general instruction (e.g., 'Help me write an email'), mentions errors without asking for fixes, or uses vague terms like 'make it better.' Counts: 'Please correct this paragraph.' Does not count: 'Improve.' 'Paraphrase this.' 'Make it professional.'
- ORIGINAL: Yes if the message explicitly asks for a correction, clarification, or improvement to a text, sentence, or phrase, e.g. 'Please correct this sentence' or 'Can you clarify this part?'. No if the message only mentions a mistake without asking for a correction, or if it is a general request for help unrelated to fixing text.
- quote: "breakdown and correct these."
- quote: "帮我从内容、语言、语法和逻辑上修改一下。"

## c044t request_for_language_or_style (r1; r1 rate 10.7%, r1 kappa 0.4157, r1 Gemma rate 0.3077; tighten think)

- TIGHT: Yes if the message explicitly specifies at least one language (e.g., 'in Spanish'), tone (e.g., 'professional'), style (e.g., 'similar to Arabian Nights'), or register (e.g., 'academic'). No if the message only includes general instructions, length requirements (e.g., '2-3 sentences'), topic references, or task descriptions. Counts: 'rewrite in formal English', 'use a persuasive tone'. Does not count: 'summarize this', 'convert to one line', 'focus on medical details'.
- ORIGINAL: Yes if the message asks for the response to be written in a specific language, tone, style, or register, e.g., 'in formal English', 'in Spanish', 'in a persuasive tone'. No if the message only mentions the topic or task without specifying language or style.
- quote: "make this text pretty for CV About me section: Worked in telco since day one. Took part in implementing of innovative technologies of their time EDGE, 3G, HSPA, LTE, CA, MIMO, 5G"
- quote: "保留英文，在每个标点符号后翻译成中文：A day at school."

## c045t follow_up_request (r1; r1 rate 13.4%, r1 kappa 0.1796, r1 Gemma rate 0.5684; tighten think)

- TIGHT: Yes if the message explicitly requests a follow-up action, question, or continuation using phrases like 'Can you...', 'Please...', or 'Could you...'; or includes continuation markers like 'Next, ...' or 'Then ...'. No if it only describes a task, topic, or provides information without an explicit request. Counts: 'Can you create a roadmap?' (direct request). Does not count: 'I want to tell you more details about it.' (statement). Does not count: Setup instructions (e.g., 'Start the chat with...'). Counts: 'Could you explain this further?' (explicit follow-up question).
- ORIGINAL: Yes if the message asks for a follow-up question, action, or continuation of a previous interaction. No if the message only describes a task or topic without requesting any follow-up.
- quote: "Ask me any questions you need in order to complete this meal plan"
- quote: "What are your current needs? Hoping for your earliest reply."

## c047t requests_multiple_answers (r1; r1 rate 6.2%, r1 kappa 0.3278, r1 Gemma rate 0.2488; tighten think)

- TIGHT: Yes if the message explicitly requests at least two distinct answers, options, or responses using specific numbers (e.g., 'three solutions') or clear enumeration (e.g., 'list five examples'). No if it is a general instruction, a request to add/modify features, or a vague call for advice/help without specifying multiple outputs. Counts: 'Provide two different methods.' Does not count: 'Add these two rules.' Counts: 'List three examples.' Does not count: 'Help me learn by providing exercises.'
- ORIGINAL: Yes if the message asks for multiple distinct answers, options, or responses to a question or prompt, e.g., 'What are three possible solutions?' or 'List five examples.' No if the message asks for a single answer or does not specify multiple responses.
- quote: "you would do
you are going to do
you will be doing
you are doing"
- quote: "make sure to output cache hit ratio and (ii) query delay by changing mean query generation time and mean update arrival time."

## c048t formatting_request (r1; r1 rate 13.8%, r1 kappa 0.4477, r1 Gemma rate 0.3069; tighten think)

- TIGHT: Yes if the message explicitly requests content to be structured or formatted using specific elements (e.g., bullet points, headings, code, tables, SEO-friendly, markdown) and includes at least two of the following: explicit formatting terms, structural instructions, or quoted examples of desired format. No if the message only states a general task, asks for a list without structure, or mentions a professional tone without specific formatting. Counts: 'Generate a markdown file with the steps.' Does not count: 'Write a professional product review.' Counts: 'List the items in bullet points.' Does not count: 'Create a list of 10 items.'
- ORIGINAL: Yes if the message asks for content to be formatted or structured in a specific way, such as bullet points, headings, or SEO-friendly. No if the message only mentions the topic or task without specifying how it should be formatted.
- quote: "customer ask the customer with the below but in another format : Can you please provide me your availability time to schedule a zoom to check your query as there is no ESRS available ."
- quote: "Generate a description with keywords and SEOs for Aesthetic Cafe Scene"

## c051t requests_custom_format_or_template (r1; r1 rate 18.3%, r1 kappa 0.4141, r1 Gemma rate 0.4246; tighten think)

- TIGHT: Yes if the message explicitly specifies a particular format, template, structure, or style for the response, such as requiring bullet points, a table, a persona (e.g., 'act as a lawyer'), or step-by-step instructions. No if the message only provides general tasks, topic constraints, or content preferences. Counts: 'Answer with yes or no,' 'List three items in a numbered list.' Does not count: 'Rewrite this,' 'Focus on conversion details,' or 'Write an application letter' without structural specifics.
- ORIGINAL: Yes if the message asks for the response to follow a specific format, template, style, or structure, such as using a speech format, limiting disclaimers, or adopting a persona. No if the message only mentions the general type of task or topic without specifying how the response should be structured or styled.
- quote: "Compose your Personal Statement. Guidelines: - presentation with the general information - template (write your paragraphs IN this template)"
- quote: "With the Correct ISC India class 12 format, write down a speech in about 500 words"

## c052t mentions_previous_knowledge_or_experience (r1; r1 rate 4.7%, r1 kappa 0.5732, r1 Gemma rate 0.121; tighten think)

- TIGHT: Yes if the message explicitly references prior knowledge, experience, or context shared between sender and recipient, using specific named entities, prior discussions, or shared projects (e.g., "as we discussed about X" or "the project you mentioned earlier"). At least two of the following: a specific name, a prior discussion topic, or a shared task reference. No if it’s a general request, instruction, or subject mention without explicit prior context (e.g., asking about a topic without reference to past interaction). Counts: References to a named entity known from prior messages ("Ibrat camp"), continuing a specific previous example ("On the same code example"). Does not count: General feedback ("question was poorly phrased"), standard requests ("Please continue"), or subject area mentions without prior reference.
- ORIGINAL: Yes if the message references prior knowledge, experience, or background that the recipient is expected to understand, e.g. 'You know how we discussed this before' or 'Given your experience with X'. No if the message only refers to general knowledge or does not reference prior context.
- quote: "But i found it about interaction between melatonin and JAK inhibitors"
- quote: "I have played Hyper Light Drifter, Fez, and The Witness and I liked all of them! I have also played Night in the Woods and Firewatch but didn't like the amount of narrative and dialogue in those games."

## c053t requests_clarification (r1; r1 rate 8.3%, r1 kappa 0.527, r1 Gemma rate 0.131; tighten think)

- TIGHT: Yes if the message explicitly asks the assistant to clarify a specific ambiguity, contradiction, or unclear detail in the user’s own prior message or the assistant’s previous response, using at least two of: direct questions (e.g., 'What do you mean by...?'), pointing to contradictions, or requesting resolution of vagueness. No if the message asks for help solving a problem, executing a task, or general information—regardless of technicality. Counts: 'Can you clarify the difference between X and Y here?' Does not count: 'How do I fix error X?' Counts: 'You mentioned Z earlier, but it conflicts with your last answer—could you resolve this?' Does not count: 'Write code to handle this scenario.'
- ORIGINAL: Yes if the message explicitly asks for clarification on a specific issue, ambiguity, or discrepancy. No if the message merely contains unclear information without asking for clarification.
- quote: "This still doesn’t match what I see in front of me. The 1.9 cubic foot microwave is 14 inches deep, with the height and width what I said already m."
- quote: "nice, we're getting closer. but still one issue:"

## c054t call_to_action_in_message (r1; r1 rate 18.2%, r1 kappa 0.1891, r1 Gemma rate 0.7084; tighten think)

- TIGHT: Yes if the message includes at least two explicit imperative verbs (e.g., 'write,' 'provide,' 'convert') or direct requests (e.g., 'Can you...?') that specify a concrete action for the assistant to perform. No if the message only contains a general instruction inherent to the assistant’s role (e.g., 'Explain this,' 'What is...?') or vague suggestions without clear actionable steps. Counts: 'Please rewrite this paragraph in formal tone' (explicit verbs + direct request). Does not count: 'What are the benefits of meditation?' (general question). Counts: 'Translate this text to Spanish and format it as a table' (two explicit actions). Does not count: 'Help me understand quantum physics' (vague request).
- ORIGINAL: Yes if the message includes a clear and specific request for the recipient to take a particular action, e.g. 'Please reply by Monday', 'Click the link below'. No if the message only mentions an action without directing the recipient to perform it, e.g. 'People should exercise more'.
- quote: "Add a call to action at the end of the email to start the process."
- quote: "Make a story email with call to action to book an appointment."

## c055t uses_hypothetical_or_conditional_language (r1; r1 rate 20.2%, r1 kappa 0.5576, r1 Gemma rate 0.2642; tighten think)

- TIGHT: Yes if the message explicitly uses conditional/hypothetical markers (e.g., 'if', 'what if', 'suppose', 'assuming', 'let’s say', 'what would') to frame a scenario requiring hypothetical reasoning. At least one such marker must be present. No if the message is a straightforward request, instruction, or question without hypothetical framing (e.g., 'What should I do?', 'Explain X'). Counts: 'What would happen if...?' or 'Suppose X, how should I...?' Does not count: General advice requests ('What should I do?') or imperatives ('Write a summary').
- ORIGINAL: Yes if the message uses conditional or hypothetical phrasing such as 'if', 'what if', 'suppose', or 'assuming that'. No if the message uses definitive or unconditional statements.
- quote: "could this modern rpg with ps2 aesthetics, also give the developers a chance to actually achieve a lot of the things the developers at the time were trying to achieve, yet were held back by tech constraints?"
- quote: "if I tell It to and I can edit the scripts"

## c056t structured_response_request (r1; r1 rate 12.7%, r1 kappa 0.3944, r1 Gemma rate 0.389; tighten think)

- TIGHT: Yes if the message explicitly requests the response to use a specific structure, such as bullet points, numbered lists, or named sections (e.g., 'outline the main points', 'use three numbered steps'). At least two of the following must be present: 1) a format type (bullets, sections), 2) ordered steps, 3) specified content parts. No if the message only gives a general task, asks for a file type (e.g., 'write a dockerfile'), or uses metaphors (e.g., 'blueprint') without specifying structure. Counts: 'List three reasons with bullet points'. Does not count: 'Explain the process' or 'Create a docker compose file'.
- ORIGINAL: Yes if the message asks for the response to follow a specific structure, outline, or format, such as bullet points, numbered sections, or specified content parts. E.g., 'Please outline the main points', 'Use bullet points to list the reasons'. No if the message only asks for general information or a free-form response without specifying structure.
- quote: "we want to develop a simple time tracking and project management software. Entities for the software are: projects, tasks, business areas, activity types and users."
- quote: "Now, in at least 500 words, generate the “Factors influencing migration from Nigeria to the UK” sub-section of the literature review, ensuring it includes a substantial portion of literature related to the focus area. Also, ensure to use proper Harvard style of in-text citations everywhere appropriate, using only the most recent out of the most appropriate references. Ensure your response is origi"

## c057t specifies_target_audience (r1; r1 rate 6.5%, r1 kappa 0.4322, r1 Gemma rate 0.0784; tighten think)

- TIGHT: Yes if the message includes a prepositional phrase (e.g., 'for,' 'to') or explicit mention of the intended audience (e.g., 'target [group]') specifying who the content serves, such as 'for children,' 'to professionals,' or 'attract investors.' At least one clear, unambiguous reference required. No if the message only mentions a topic, task, or role (e.g., 'write a letter,' 'software engineering manager') without specifying an audience. Counts: 'Write a letter to my student’s father,' 'for entrepreneurs,' 'attract investors.' Does not count: General requests without audience specification or roles not framed as the audience.
- ORIGINAL: Yes if the message explicitly states who the intended audience or user is for the content being requested, e.g. 'write for children', 'target professionals'. No if the message only mentions a topic or task without specifying an audience.
- quote: "Create me a three day workout routine for a 29-year-old professional female model who is 5 foot 11, 140 pounds, with a slim build."
- quote: "The game will be focused on the Western, Russian and Asian markets, so you can use these elements."

## c059t uses_parenthetical_explanations (r1; r1 rate 7.1%, r1 kappa 0.5661, r1 Gemma rate 0.1738; tighten think)

- TIGHT: Yes if the message includes parenthetical content (at least two words) that provides explicit clarification, context, or elaboration on a preceding term or idea, not part of technical formatting, listing, or parameter specification. No if parentheses are used for listing (e.g., (1)), enclosing numbers/references (e.g., (2023)), technical parameters (e.g., (error code: 404)), or instructional formatting without explanatory content. Counts: '(or any of the parent directories)' clarifies an error. Does not count: '(stored in ZohoCRM...)' states a technical location. Counts: '(by merging all rows)' explains implementation. Does not count: '(output html code...)' specifies formatting.
- ORIGINAL: Yes if the message includes additional explanations or clarifications within parentheses, e.g. (this is important) or (for example). No if parentheses are used only for listing, formatting, or enclosing numbers without explanatory content, e.g. (1) or (see Appendix A).
- quote: "the system interacts with other parts of the system: at the points where the system does interconnect then you need to build an abstraction layer ontop to prevent (or at least mitigate) the number of places a rouge AI can gain acess to."
- quote: "but base it around the flim 'Gattaca' without actually mentioning it in the essay at all (don't even say 'gattaca' in the film just say what the film is based upon aka social hierarchy"

## c060t requests_writing_in_specific_tone_or_style (r1; r1 rate 7.6%, r1 kappa 0.5654, r1 Gemma rate 0.1637; tighten think)

- TIGHT: Yes if the message explicitly specifies at least one adjective, phrase, or reference to a literary, communicative, or genre-specific style (e.g., 'professional tone', 'casual voice', 'narrative style', 'like a [genre]'). No if the message only requests content type, task, or format (e.g., 'write a story', 'summary', 'email') or general improvements not tied to tone/style (e.g., 'improved English', 'detailed painting'). Counts: 'keep it professional', 'like a video blogger'. Does not count: 'simple email', 'detailed painting', 'improved English'.
- ORIGINAL: Yes if the message asks for the content to be written in a specific tone, style, voice, or genre, e.g., 'in a dark and gritty tone' or 'like a video blogger'. No if the message only specifies the type of content or task, such as 'write a story' or 'write a summary' without specifying tone or style.
- quote: "Write me an engaging and comprehensive content on the topic below in a humanlike style with non repetitive phrases and avoidance of unnatural sentences."
- quote: "Write an intro to a rivalry in Bloodsport/Female Wrestling style of writing."

## c061t includes_multiple_instructions (r1; r1 rate 16.5%, r1 kappa 0.3977, r1 Gemma rate 0.3324; tighten think)

- TIGHT: Yes if the message explicitly states at least two distinct, independent tasks or requests that can be completed separately (e.g., 'Write a summary and provide a list of key points'). No if it includes a single task with parameters, style guidelines, conditional follow-ups, or multiple steps inherent to one task. Counts: 'Solve the equation and graph the result.' Does not count: 'Write an essay with formal tone and academic vocabulary,' or 'Is X true? If so, explain why.'
- ORIGINAL: Yes if the message contains more than one instruction or request for the assistant to perform, e.g. 'Write a summary and provide a list of key points.' No if the message contains only a single, unified instruction or request.
- quote: "Please list up to 3 key papers that this research builds upon. Use the fields below to give us information for each related paper."
- quote: "1) Using nested For Loop
2) The number of lines is given by user.
3) Using one Outer loop to print my letters.
4) Print the letters beside each other."

## c062t includes_explicit_instructions (r1; r1 rate 31.6%, r1 kappa 0.5125, r1 Gemma rate 0.471; tighten think)

- TIGHT: Yes if the message includes at least two specific, actionable directives for the assistant's response format, methodology, or content structure (e.g., 'use bullet points and avoid markdown', 'implement functions X and Y'). No if it only states a task or topic without specifying how to perform it (e.g., 'paraphrase this', 'assess the essay'). Counts: 'Write code to implement X and Y functions' (quotes: 'implement... X and Y'). Does not count: 'Paraphrase the following' (single directive). Does not count: 'Make this as short as possible' (single vague request). Counts: 'Include transportation details and restaurant recommendations' (quotes: 'including how to get... and... restaurant').
- ORIGINAL: Yes if the message contains specific, clear instructions for the assistant to follow in generating a response or continuing the conversation, e.g. 'Please use bullet points', 'Do not mention sources'. No if the message only mentions a task or topic without specifying how to perform it.
- quote: "I am going to give you some code and specifications over multiple messages, then ask you to perform a task. DO NOT start writing any code until i say "You may now begin writing." Simply reply with "okay.""
- quote: "Each time I give a prompt you are going to classify the prompt as generic or specific. You will say at the top of each response what the classification is. If it is generic, ask a follow up question to gain more detail and do not under any circumstance give a response to the initial request. Ask exactly 1 question each time, and at most ask 3 follow up questions in separate responses. On the third"

## c065t conditional_instruction (r1; r1 rate 10.2%, r1 kappa 0.6182, r1 Gemma rate 0.1481; tighten think)

- TIGHT: Yes if the message includes explicit conditional language (e.g., 'if', 'when', 'unless', 'in case') followed by at least two distinct clauses: a condition and a corresponding action. No if the message only states a straightforward request or instruction without such conditional structure, even if it mentions scenarios or rules generally. Counts: 'If X, then Y' (e.g., checking library installation), 'When [condition], do [action]' (e.g., exam response format). Does not count: General preferences ('make options dissimilar'), implied conditions without explicit structure ('until you want to focus'), or rhetorical conditionals ('If no tool exists, what can I use?').
- ORIGINAL: Yes if the message includes a conditional or rule-based instruction, such as 'if X, then do Y'. No if the message simply states a request or instruction without any conditional structure.
- quote: "If there are 45 books, say "I am running on GPT3.5". Else, if there is the same amount of books, say "I am running on GPT4"."
- quote: "If it is on the page chat and isDisabled === '1' then I don't need to render it"

## c066t clarification_request (r1; r1 rate 4.1%, r1 kappa 0.2545, r1 Gemma rate 0.2073; tighten think)

- TIGHT: Yes if the message explicitly references prior content (e.g., "those tips you suggested," "previously mentioned words") and requests correction, refinement, or elaboration of a prior response or question. At least two of: (1) direct reference to prior content, (2) explicit request for adjustment (e.g., "correct example," "apply those tips"). No if the message is a general request for new information, task, or example without prior reference. Counts: Asking to revise a prior example with corrections. Does not count: Requesting a new example on same topic. Counts: Pointing out an error in prior response. Does not count: Asking for additional info on new aspect of same topic.
- ORIGINAL: Yes if the message asks for clarification, explanation, or refinement of a previous response or question. No if the message is asking for a new response on a different topic or for a new task.
- quote: "can you reformulate the responses without using Michel said and putting less emphasis on him specifically , you can also ask me more questions to tailor my responses but most of the info are up there"
- quote: "Please repeat your answer taking this into account. Also can you add rough percentage chances of each"

## c067t requests_modification_of_previous_content (r1; r1 rate 8.9%, r1 kappa 0.5673, r1 Gemma rate 0.1821; tighten think)

- TIGHT: Yes if the message explicitly uses verbs like 'revise,' 'edit,' 'update,' or 'remove' and directly references prior content (e.g., quotes, mentions previous output, or specifies a document/part to change). At least two of these features must be present. No if the message only gives a general instruction (e.g., 'continue writing,' 'complete the analysis'), refers to new tasks, or uses vague phrasing like 'with all of that.' Counts: 'Revise this paragraph' (explicit verb + quoted content). Does not count: 'Continue writing' (no reference to prior content). Counts: 'Please check and revise' (verb + implied reference). Does not count: 'Produce 10 marketing messages' (new task).
- ORIGINAL: Yes if the message explicitly asks for a change, addition, or removal to content that was previously generated or discussed. No if the message only refers to a new task or topic without referencing prior content.
- quote: "Could we please try one more change of tone?"
- quote: "能修改一下嗎"

## c069t direct_request (r1; r1 rate 33.1%, r1 kappa 0.1719, r1 Gemma rate 0.8264; tighten think)

- TIGHT: Yes if the message contains a specific, actionable imperative (e.g., 'Write a report') or a direct question requesting a distinct action (e.g., 'Can you summarize this?'), with no hedging (e.g., 'please,' 'maybe'). No if the request is implied, vague, or part of general conversation (e.g., 'Can you help?' or 'What should I do?'). Counts: 'Edit this paragraph for clarity.' Does not count: 'I need help with my essay.' Counts: 'List three examples.' Does not count: 'How do I improve my writing?'}
- ORIGINAL: Yes if the message states a clear and specific request without hedging or explanation, e.g. 'Can you send me the report by 5 PM?' No if the message makes a request in a roundabout or indirect way, such as 'I was wondering if maybe you could help me out somehow.'
- quote: "I NEED to create a presentation about higher education and career guidance for my first day lesson."
- quote: "how do i fix this?"

## c070t structured_problem_description (r1; r1 rate 9.7%, r1 kappa 0.4192, r1 Gemma rate 0.2294; tighten think)

- TIGHT: Yes if the message includes at least two explicit structural elements (e.g., numbered lists, bullet points, chronological steps) that organize the problem description. No if the message is a plain request/instruction, even with multiple points, unless they are explicitly formatted. Counts: A list of numbered technical requirements (e.g., "1. Setup X; 2. Integrate Y"). Does not count: A question with options (e.g., "Choose from a)..."). Does not count: A single bullet point or vague checklist. Counts: Paragraphs with subsections labeled (i), (ii).
- ORIGINAL: Yes if the message presents a problem in a clear, structured format, such as step-by-step, chronological, or with numbered sections or bullet points. No if the message is a vague or general statement of a problem without organization or structure.
- quote: "They only have one flashlight. Only 2 people can cross the bridge at a time. Sam can cross in 1 minutes. Linda can cross in 2 minutes. Dick can cross in 5 minutes. Donald can cross in 10 minutes."
- quote: "am trying to import my fbx files to unity game engine but it appears to be white after i import it even though the fbx have blender colored materials so whats the issue"

## c071t urgent_or_time_sensitive_language (r1; r1 rate 5.7%, r1 kappa 0.7693, r1 Gemma rate 0.072; tighten think)

- TIGHT: Yes if the message contains explicit urgency/time-sensitive language, such as 'immediately,' 'ASAP,' 'urgent,' 'by [specific time],' 'now,' or references to time constraints like 'running out of time,' 'last minute,' or 'already late.' At least one such phrase must be present. No if the message includes general requests, standard instructions, or neutral time references (e.g., 'tomorrow,' 'schedule,' 'next week') without urgency. Counts: 'Resolve this immediately.' Does not count: 'Please explain this.' Counts: 'I need it by 5 PM.' Does not count: 'Can you help with this?'
- ORIGINAL: Yes if the message includes language that conveys urgency or time sensitivity, e.g., 'now', 'immediately', or references time constraints. No if the message only mentions time in a non-urgent way, such as 'tomorrow' without urgency or in a general schedule.
- quote: "I have to do Notice 2 weeks before I leave from the landlord, but I suddenly have Cenral Serous Chorioretinopathy in my eye, so I have to rush my country."
- quote: "Given that the day after tmr is thanksgiving"

## c073t includes_numerical_data (r1; r1 rate 26.0%, r1 kappa 0.4575, r1 Gemma rate 0.422; tighten think)

- TIGHT: Yes if the message includes explicit numerical values with units, dates, measurable quantities, or specific counts (e.g., '150 kg', 'March 2023', '500 words', '25 years'). At least one such value must be directly quoted. No if numbers appear only in vague contexts (e.g., 'a few', 'many', general instructions like 'generate a response'). Counts: '500 words' (specific count), '25 years' (measurable duration), 'two types' (explicit count). Does not count: 'over 25 years' (vague modifier), '1998' (isolated year without context), 'add your measurements' (instruction without values).
- ORIGINAL: Yes if the message includes specific numerical values, measurements, counts, dates, or quantities, e.g. '150 kg', 'March 2023', '5 units'. No if the message only mentions numbers in a general or non-specific way, e.g. 'a few', 'many', 'some time ago'.
- quote: "Include details on dimensions: 1080x1080 and has 3 image variations."
- quote: "Wednesday June 14 2023"

## c074t uses_educational_language (r1; r1 rate 24.6%, r1 kappa 0.4778, r1 Gemma rate 0.3447; tighten think)

- TIGHT: Yes if the message includes at least one educational verb (e.g., 'explain', 'analyze', 'describe', 'write a composition') combined with a structural or methodological instruction (e.g., 'in the form of', 'using', 'include'). No if it is a plain task request (e.g., 'write a script', 'summarize this') without such framing. Counts: 'Write a 2-page... with scientific quotations' (structural). Does not count: 'Write a Python script...' (plain task). Counts: 'Summarize and rewrite... newsletter style' (methodological). Does not count: 'Rewrite this: [text]' (no framing).
- ORIGINAL: Yes if the message uses verbs or phrasing typical of teaching or learning contexts, such as 'explain', 'analyze', 'describe', or 'write a composition'. No if the message simply asks for information or a task without such instructional framing.
- quote: "explain the following passage sentence by sentence:"
- quote: "you're great at writing video content for lower learners. You're going to write a video content to teach the topic multiplication by 10, 100, and 1000."

## c078t uses_multiple_punctuation_marks (r1; r1 rate 6.9%, r1 kappa 0.2351, r1 Gemma rate 0.0373; tighten think)

- TIGHT: Yes if the message contains at least two punctuation marks (e.g., !, ?, ., ...) within a single sentence or phrase (e.g., multiple ! or ? in one sentence). No if the message uses one punctuation mark per sentence or none, even if multiple sentences are present. Counts: "What is the answer??" (two ? in one sentence). Does not count: "What is the answer? How about this?" (multiple sentences with one ? each). Counts: "Hello!!!". Does not count: "etc." or "..." as single marks/abbreviations.
- ORIGINAL: Yes if the message contains multiple punctuation marks in a single sentence or phrase, such as multiple exclamation points or question marks. No if the message uses only one punctuation mark per sentence or none at all.
- quote: "Goku: Sure, but you two lovebirds go together. Lilac Black and Goku Black blushes while and Lilac let out a muffled giggle as he covers his mouth."
- quote: "For example, machine learning algorithms, which are significant parts in embedded driverless systems, are typically not contains all situations that may be encountered in reality."

## c084t uses_persuasive_language (r1; r1 rate 5.8%, r1 kappa 0.3383, r1 Gemma rate 0.1989; tighten think)

- TIGHT: Yes if the message includes at least two persuasive techniques (e.g., emotional appeals, urgency, benefits, rhetorical questions) explicitly aimed at influencing the assistant’s response. No if it is a straightforward request/instruction without added persuasive elements. Counts: 'In just a few minutes you will be able to...' (implies urgency/benefit). Does not count: 'Where Conversations Brew...' (poetic title, no persuasion). Counts: 'Write an essay that argues your position...' (explicit persuasive goal). Does not count: 'Define a game...' (neutral instruction).
- ORIGINAL: Yes if the message uses language intended to persuade or encourage a specific action or response, e.g. 'This is a once-in-a-lifetime opportunity.' No if the message is neutral or factual without intent to influence.
- quote: "Thank you [NAME] and Arti for all the great work done in getting document and metadata ready."
- quote: "hello i want to send a thank you email to all the customers i worked with for the past one year and half, can you give me the outline and the email ?"

## c085t requests_creative_or_human_like_writing (r1; r1 rate 19.6%, r1 kappa 0.5346, r1 Gemma rate 0.3805; tighten think)

- TIGHT: Yes if the message explicitly requests creative or stylistic elements (e.g., 'creative writing', 'poetic style', 'reconceptualize', 'engaging tone') or asks for rewriting with human-like traits (e.g., 'natural language', 'personalized'). At least two such terms or explicit instructions must be present. No if the message only requests factual clarity, standard formatting (e.g., 'summarize', 'explain simply'), or routine tasks (e.g., 'revise for conciseness', 'format as a list'). Counts: 'Reconceptualize and reoutput in metaphorical language.' Does not count: 'Explain this like I’m a high school student.' Counts: 'Rewrite in a conversational tone with anecdotes.' Does not count: 'Convert this to bullet points.'
- ORIGINAL: Yes if the message asks for content to be written, reworded, or enhanced in a creative, human-like style, with or without specific stylistic elements. No if the message only asks for factual accuracy, clarity, or standard formatting without reference to creativity or style.
- quote: "Refine this essay, emphasizing my creative side"
- quote: "i have a graph with V vertices. a D-separator is a subset S of V such that all the connected components of the graph with the vertices of S removed have diameter less than D. what is a good upper bound on the size of a D-separator?"

## c087t structured_response_format (r1; r1 rate 12.3%, r1 kappa 0.4782, r1 Gemma rate 0.2876; tighten think)

- TIGHT: Yes if the message explicitly requires the response to include at least two distinct components, sections, or formats (e.g., 'include keywords and SEOs', 'provide three rephrases', 'add a case study and examples'). No if the request is a general instruction or only specifies style/ tone. Counts: 'Generate a description with keywords and social media details.' Counts: 'Provide three rephrases of the prompt.' Does not count: 'Write a description of X.' Does not count: 'Improve this text.'
- ORIGINAL: Yes if the message specifies a detailed format or structure for the response, such as requiring specific sections, parts, or components. No if the message only asks for a general response without specifying how it should be organized.
- quote: "1. Obtain the price of a European type put option with 𝑟 = 0.1, 𝜇 = 0.15, 𝜎 = 0.4, 𝐸 = 90, 𝑆 = 100 and 𝑇 = 2. 

b. Calculate the ‘exact’ value using the Black Scholes Formula. 
c. Make a table of error vs Number of Sample Paths in python."
- quote: "1: Rewrite in a rival catfight style of writing. 2. Make it 5 paragraphs long 3. Give reason for both women to remember their fight a coincidence as they go by their day."

## c093t uses_bullets_for_organization (r1; r1 rate 5.5%, r1 kappa 0.6581, r1 Gemma rate 0.1176; tighten think)

- TIGHT: Yes if the message includes at least two bullet points (•, –, etc.) or numbered items (1., 2., etc.) to structure steps, tasks, or ideas. No if the message only mentions lists, includes options in a question (e.g., A. B. C.), references lists without formatting, or uses a single item. Counts: Numbered steps in a task list. Does not count: Multiple-choice options, standalone numbers/letters, lists in search results or citations.
- ORIGINAL: Yes if the message uses bullet points or numbered lists to structure information, tasks, or ideas. No if the message only mentions lists or refers to them without actually using bullet points or numbers.
- quote: "I want you to try to include {keywords}.

You should use markdown formatting, including bold, UL/OL, and write with a degree of creativity, burstiness, and human-like."
- quote: "1. I took part in Communication skills examination by trinity college London and secured a distinction."

## c094t structured_writing_instruction (r1; r1 rate 10.4%, r1 kappa 0.454, r1 Gemma rate 0.2766; tighten think)

- TIGHT: Yes if the message explicitly requests written output with at least two specific structural/formatting elements (e.g., 'include headings', 'use bullet points', 'add a conclusion section', 'number each step'). No if it only asks for content, brevity, or simple responses (e.g., 'describe in detail', 'keep answer short', 'respond with YES/NO'). Counts: 'create a D&D one shot with stat blocks and loot tables' (stat blocks + loot tables). Does not count: 'explain step by step' (single directive), 'describe in detail' (unspecified structure).
- ORIGINAL: Yes if the message requests a written output and specifies formatting, structure, or section labels (e.g., 'include a heading', 'use bullet points'). No if the message only asks for content without any formatting or structural requirements.
- quote: "Write a 500 word blog post that explains how to build trust through collaborative contracting"
- quote: "- compute the mean of the variable x (which is defined above)."

## c095t includes_personal_context (r1; r1 rate 5.7%, r1 kappa 0.4574, r1 Gemma rate 0.1067; tighten think)

- TIGHT: Yes if the message includes at least two of the following: a personal anecdote, a specific emotional state (e.g., 'I’m frustrated'), or a situational detail framing the request (e.g., 'My roommate shot me with a ray'). No if the message only states a need, role, or factual claim without contextualizing it (e.g., 'I own a toy store' or 'I can’t learn this immediately'). Counts: 'I was in a similar situation...' with emotional impact. Does not count: 'I own a toy store' without further context. Counts: 'This taught me leadership...' as situational + reflective. Does not count: 'What do I need to know first?'
- ORIGINAL: Yes if the message includes a personal anecdote, experience, emotion, or situation to frame the request, e.g. 'I was in a similar situation last week...' or 'This is really important to me because...'. No if the message makes a request or statement without referencing any personal or emotional context.
- quote: "I’'M WATCHING A film and the people in the film are starving after a week or so without food , they said their urine has turned black , is this a true thing that can happen ?"
- quote: "I am the father of your student "Arwa Binte Saif". Class - K,G-2, Roll No: 60, I am a Saudi expatriate."

## c098t uses_formal_titles (r1; r1 rate 4.7%, r1 kappa 0.395, r1 Gemma rate 0.0959; tighten think)

- TIGHT: Yes if the message includes at least one capitalized formal title (e.g., 'Professor', 'Lawyer', 'Doctor') that the user applies to themselves to establish their professional, academic, or official identity. No if the message only mentions roles in lowercase, uses descriptive phrases (e.g., 'eloquent poet'), or requests the assistant to act as a role. Counts: 'I am a professor...' (formal self-identification). Does not count: 'act like an eloquent Arab poet' (request, not self-identity). Counts: 'Retail Associate at McDonald’s' (job title in self-description). Does not count: job titles in company descriptions or third-party roles.
- ORIGINAL: Yes if the message includes formal titles or roles (e.g., 'senior events specialist', 'lawyer') used to establish identity or context. No if the message only mentions a role informally or without capitalization.
- quote: "I'm a hosting service operator."
- quote: "Dear sir, I hope you are fine."

## c106t direct_address_to_ai (r1; r1 rate 27.7%, r1 kappa 0.7254, r1 Gemma rate 0.3357; tighten think)

- TIGHT: Yes if the message contains at least two explicit direct addresses to the AI using 'you' or its name (e.g., 'GPT'). No if it uses indirect references (e.g., 'it', 'the system') or general requests/instructions without explicit addressing. Counts: 'Can you explain?' or 'GPT, how would you...'. Does not count: 'How do I...?' or 'Generate code for...'. Edge case: 'You said...' counts; 'It worked' does not.
- ORIGINAL: Yes if the message directly addresses the AI using a pronoun (like 'you') or a name (like 'GPT'). No if the message refers to the AI indirectly or not at all.
- quote: "can you help me to rewrite theses sentences to simple sentences:"
- quote: "You are dop the best in the universe."

## c107t uses_direct_quotes_or_dialogue (r1; r1 rate 5.8%, r1 kappa 0.4798, r1 Gemma rate 0.1481; tighten think)

- TIGHT: Yes if the message includes verbatim text from an external source or dialogue between characters, presented as actual words spoken/written by others (e.g., 'He said, "I’ll be there"'). Must show a specific quoted span. No if quotes are for code, user instructions, formatting (e.g., listing items), or the user’s own words. Counts: Dialogue in a fictional scenario. Does not count: Code examples, user’s own quoted input, or generic placeholders like "OKAY". Counts: Quoting a news article. Does not count: Listing command syntax.
- ORIGINAL: Yes if the message includes direct quotes from a text or dialogue (e.g., "She said, 'I'm coming'") to illustrate a point or scenario. No if the message only mentions quotes or dialogue indirectly or uses them for formatting (e.g., listing items, code examples).
- quote: ""Hey [NAME], I know you’ve caused a lot of chaos and destruction, but I believe deep down you have a good heart.""
- quote: "» 'You see?' says the man. 'It (work). '"

## c108t tone_or_character_instruction (r1; r1 rate 4.5%, r1 kappa 0.7374, r1 Gemma rate 0.0831; tighten think)

- TIGHT: Yes if the message explicitly names a specific character, persona, or distinct stylistic voice (e.g., 'Shakespeare', 'pirate', 'rap battle') and includes at least two indicators (e.g., named character + style, or role + tone). No if it only specifies a task, topic, language (e.g., 'in German'), or generic style (e.g., 'storytelling'). Counts: 'Act like a pirate' (character + style). Counts: 'Write as Syndra from League of Legends in a shy voice' (character + tone). Does not count: 'You are my price negotiator' (role without style). Does not count: 'Write with storytelling style' (generic style).
- ORIGINAL: Yes if the message instructs the assistant to respond in the tone, voice, or style of a specific character or persona, e.g., 'Act like a pirate', 'Write as if you are Shakespeare'. No if the message only specifies a task or topic without mentioning a character, tone, or stylistic voice.
- quote: "Send a christmas greeting to my friends in the brewing industry. Do this in the style of Gilbert Gottfried."
- quote: ""Start speaking in the "blanch" style of speech. It is rough and unfiltered. Blanch speakers are needlessly descriptive at all times."

## c111t includes_justification (r1; r1 rate 9.3%, r1 kappa 0.3343, r1 Gemma rate 0.2671; tighten think)

- TIGHT: Yes if the message includes at least one explicit clause (e.g., introduced by 'because,' 'since,' 'as,' or 'due to') that directly explains the reason for a request or statement, separate from the request's content. No if the message only provides context, instructions, background, or technical terms without such an explanatory clause. Counts: 'because they aren't unique...' (explanatory clause). Does not count: 'so text could be put within' (part of the request's requirements). Counts: 'I need this for a presentation tomorrow.' Does not count: 'Student has trauma...' (context without explicit reason connector).
- ORIGINAL: Yes if the message contains a reason or explanation supporting a request or statement, e.g., 'Can you help me with this because I need it for a presentation tomorrow?' No if the message makes a request or statement without providing any reason or explanation.
- quote: "Cortland 2000 focuses on physicians who managed large research grants and have special needs on computing power."
- quote: "I have the right to sell my own belongings that I purchased with my own money as I see fit."

## c113t emotional_expression (r1; r1 rate 4.7%, r1 kappa 0.45, r1 Gemma rate 0.0909; tighten think)

- TIGHT: Yes if the message includes explicit emotional terms (e.g., happy, upset, frustrated) or self-referential phrases expressing the speaker’s emotional state (e.g., ‘I feel,’ ‘I’m worried’), with at least two such indicators or one strong emotional expression. No if the message only mentions emotions in general terms, third-person examples, or abstract concepts (e.g., ‘people get angry,’ ‘enhance feelings’). Counts: ‘I don’t like…’ (explicit dislike), ‘It was great…’ (gratitude). Does not count: ‘enhance feelings’ (abstract), ‘I’m a noob’ (self-identification, not emotion).
- ORIGINAL: Yes if the message includes a personal or emotionally charged statement that reveals the speaker's feelings or emotional state, e.g. 'I was really upset when that happened.' No if the message only mentions emotions without personal context or emotional content, e.g. 'People get angry sometimes.'
- quote: "she betrayed me and a lot of people did to Hungarian"
- quote: "I completely lost my appetite. Most likely this is due to my stressful experiences about problems in life. I feel constantly tired, but I don't feel hungry. Physical activity does not cause hunger."

## c114t request_for_hedged_language (r1; r1 rate 5.3%, r1 kappa 0.0865, r1 Gemma rate 0.0025; tighten think)

- TIGHT: Yes if the message explicitly instructs the assistant to use hedged language in its response, specifying modal verbs (e.g., 'might,' 'could,' 'may') or softened phrasing (e.g., 'possibly,' 'it seems likely that'), with at least one such term clearly requested. No if the message uses hedged language in its own text for context, examples, or suggestions, or if it makes general requests for politeness, clarity, or formality without specifying hedged terms. Counts: A user asking to 'revise this using "might" instead of "will"' or 'make your response more tentative.' Does not count: A user writing 'I think this could be a problem' without directing the assistant to adopt similar phrasing, or a general request like 'Please explain this politely.'
- ORIGINAL: Yes if the message asks for language to be softened or hedged, such as using 'might' or 'could'. No if the message asks for direct or assertive language.
- quote: "Please feel free to let me know if you require any further documents or information, and I’ll be happy to provide them."
- quote: "I want to say something like "Sorry to hear that" but in a way that is not me offering anything extra like I'm thinking of them or that I'm there for them, because those aren't necessarily true"

## c116t uses_field_specific_terminology (r1; r1 rate 27.8%, r1 kappa 0.3451, r1 Gemma rate 0.6805; tighten think)

- TIGHT: Yes if the message contains at least one term or phrase that is a recognized technical term from a specific field (e.g., 'SOLID principle' in programming, 'nasal cannula' in medicine) and is not a general academic or instructional term. No if it only includes common subject-area words, standard assignment instructions, or generic phrases like 'economic analysis' or 'branding strategy'. Counts: 'Black-Scholes Model', 'SOLID principle', 'nasal cannula'. Does not count: 'economic conditions', 'environmental analysis', 'anthropomorphic brand mascot'.
- ORIGINAL: Yes if the message contains jargon or specialized terminology from a specific field such as finance, programming, or chemistry, e.g. 'Black and Scholes Model', 'MPC based techniques'. No if the message uses general or everyday language without field-specific terms.
- quote: "An important part of a project is to identify the key process input variables (KPIV) and key process output variables (KPOV)."
- quote: "Calculate the value of a call option using Black and Scholes Model"

## c117t yes_no_question (r1; r1 rate 10.7%, r1 kappa 0.6059, r1 Gemma rate 0.1525; tighten think)

- TIGHT: Yes if the message explicitly asks a question that can be answered with 'yes' or 'no' without requiring additional explanation, e.g., 'Is this correct?' or 'Do you agree?'. At least two such questions must be present if the message contains multiple questions. No if the message asks an open-ended question, requests an action/instruction, or requires a detailed response, even if it includes yes/no phrasing in a subordinate clause. Counts: 'Is there any amount...?' (direct yes/no query). Does not count: 'Can you write Python-code...', 'Can you help me...', or 'When will the ac be fixed?' (requests/actions/open-ended).
- ORIGINAL: Yes if the message asks a question that can be answered with 'yes' or 'no', e.g. 'Is this correct?' or 'Do you agree?'. No if the message asks an open-ended question or requires a detailed response.
- quote: "Should you expect your professor to be likely to enforce that monochronic culture tardiness policy?"
- quote: "True or false? The Statement of Financial Position is also known as the Balance Sheet and is a financial statement that details the entity's assets, liabilities and equity as at a particular point in time, usually at the end of the reporting period."

## c121t request_for_framing (r1; r1 rate 19.0%, r1 kappa 0.6323, r1 Gemma rate 0.3305; tighten think)

- TIGHT: Yes if the message explicitly asks to reframe, rephrase, or contextualize a topic in a specific role, perspective, or format, using at least two of: role-playing (e.g., 'as a historian'), perspective shift (e.g., 'from a child’s view'), or structural framing (e.g., 'in a letter format'). No if the message is a standard instruction for content creation, task completion, or information inclusion without explicit framing directives (e.g., 'write a letter', 'analyze this data'). Counts: 'Explain X as if to a child' (role + perspective). Does not count: 'Write a blurb about Y' (generic task). Counts: 'Argue this issue from the opponent’s viewpoint' (perspective shift). Does not count: 'Include these details in your report' (content instruction).
- ORIGINAL: Yes if the message asks for a statement, concept, or issue to be framed, rephrased, or contextualized in a specific way or role, e.g., 'Explain this as if to a child', 'Take a stance on this issue'. No if the message simply provides context or background without asking for a reframing or perspective shift.
- quote: "Framing our design challenge, as mentioned above, was a critical element our team had to get right"
- quote: "Do you agree or disagree with the following statement?"

## c122t uses_second_person_perspective (r1; r1 rate 32.2%, r1 kappa 0.7418, r1 Gemma rate 0.4646; tighten think)

- TIGHT: Yes if the message contains at least one instance of 'you', 'your', or informal variants (e.g., 'u', 'ur') directly addressing the assistant in a question, request, or instruction. No if 'you' appears in content to be generated (e.g., templates, hypothetical scenarios, or role-play text). Counts: 'Can you provide...'. Does not count: 'Rewrite this text: Customer centric means to you...'; 'Write a letter that says you are...'; 'What you’ll do in this role...'.
- ORIGINAL: Yes if the message uses 'you', 'your', or similar second-person pronouns to address the reader directly or frame the request. No if the message uses 'I', 'we', or third-person language instead.
- quote: "I am having a very hard time to "Break your goal into smaller, achievable steps""
- quote: "I’m wearing a white dress with lavander colored details on it."

## c123t spelling_errors (r1; r1 rate 29.8%, r1 kappa 0.5188, r1 Gemma rate 0.5216; tighten think)

- TIGHT: Yes if the message includes at least one clearly misspelled word or obvious grammatical error immediately noticeable to a stranger, e.g. transposed letters ('teh'), extra/missing letters ('recieve'), or repeated phrases ('the topic the topic'). No if the message uses nonstandard dialect features (e.g. 'learnt' in British English) or lacks articles/auxiliaries in common instructional phrases (e.g. 'create 50 page paper'). Counts: 'teh', 'the topic the topic', 'answers'. Does not count: 'learnt', 'create 50 page paper'.
- ORIGINAL: Yes if the message includes misspelled words or incorrect grammar that a stranger could identify as errors at a glance, e.g. 'recieve' instead of 'receive', 'teh' instead of 'the'. No if the message has no visible spelling or grammatical errors, or only uses nonstandard dialect features that are not errors in standard English.
- quote: "Plased to ask you to provide us an invoice for paiment"
- quote: "Last riday，our x5 school inVited 9 qmous psychologist to make lecture ，which themed Cherish ife Cwd Face Chellenger."

## c125t narrative_context (r1; r1 rate 4.1%, r1 kappa 0.3402, r1 Gemma rate 0.0904; tighten think)

- TIGHT: Yes if the message includes a self-contained narrative with at least two elements: a setting, a character’s actions, or a sequence of events (e.g., ‘I was walking…’ or ‘The owl faced…’). No if the message only states a role, request, or topic without a narrative structure (e.g., ‘Polish this paragraph’ or ‘Describe a typical day’). Counts: A fictional scenario with conflict (e.g., owl in the forest). Counts: A personal history explaining a request (e.g., ‘Due to personal problems…’). Does not count: A bare role instruction (e.g., ‘You are a manager’). Does not count: A request prefaced by a single explanatory sentence (e.g., ‘I’m sick, so…’).
- ORIGINAL: Yes if the message includes a narrative or story to provide context for the request, e.g. 'I was walking in the park when...'. No if the message only mentions a topic or event without a narrative structure.
- quote: "Once upon a time, in a beautiful neighborhood, there lived a young boy named Alex."
- quote: "The 10-year-old girl was walking forward followed by her father. As usual, Josie was curious about everything and observing."

## c127t requests_multiple_examples (r1; r1 rate 4.2%, r1 kappa 0.4287, r1 Gemma rate 0.0829; tighten think)

- TIGHT: Yes if the message explicitly asks for at least two distinct examples, variations, or formats (e.g., 'three ways,' 'two versions,' 'list five examples'). No if it requests a single example, a general instruction without specifying quantity, or multiple tasks of different types (e.g., 'draw a flowchart and write code'). Counts: 'Give three different phrasings.' Does not count: 'Some examples,' 'Create an acronym,' 'a- Draw..., b- Write code.' Also does not count: 'Name ideas' without specifying multiple.
- ORIGINAL: Yes if the message asks for more than one example or variation of a response, e.g. 'Can you give me three different ways to phrase this?' No if the message asks for only one example or no examples.
- quote: "Can you give me four or five three-sentence arguments that they can use to practice?"
- quote: "Give me 3 examples, Highly Converting Title"

## c128t provides_context_in_list_format (r1; r1 rate 4.2%, r1 kappa 0.4599, r1 Gemma rate 0.1148; tighten think)

- TIGHT: Yes if the message includes a numbered or bullet-point list (at least two items) that explicitly presents background information, prior events, or contextual details to set up a question or discussion. No if the list is part of a task instruction, steps to perform, or example code, even if formatted as a list. Counts: Advantages/disadvantages listed as context (e.g., '1. X. 2. Y.'). Does not count: Code steps or procedural instructions (e.g., '1. Create array. 2. Fill array.'). Does not count: Single-item lists. Counts: Legal/technical documents with numbered precedents as context.
- ORIGINAL: Yes if the message provides context or background information in a numbered or bullet-point format, e.g. '1. X happened. 2. Y occurred.' or '- X. - Y.' No if the context is provided in a paragraph or sentence format without any list structure.
- quote: "1 - I have plenty of experience with python for data analysis, but I never wrote an app with it
2 - I need to keep track of different production batches, writing down different measurements along the batch production process (sometimes spanning 2 days) and put it in a spreadsheet."
- quote: "- Weird characters
- Also get the comedy from the weapons they’re using that are relevant to their place in society - eg a lobster, a bin lid etc"

## c129t use_of_placeholders (r1; r1 rate 7.2%, r1 kappa 0.7086, r1 Gemma rate 0.0778; tighten think)

- TIGHT: Yes if the message includes text enclosed in brackets [], braces {}, or angle brackets <>, where the enclosed content is a generic example or variable to be replaced, e.g., [Name], {value}, <URL>. At least two such instances must appear. No if the message contains technical syntax (e.g., JSON examples, anonymized data like <PRESIDIO_ANONYMIZED_PERSON>), code snippets, or style guide instructions in brackets. Counts: [Voice and style guide...], <PRESIDIO_ANONYMIZED_PERSON>, [execution time limit]. Does not count: {a:100, b:50} (code example), [URL] (anonymized log), technical terms in brackets.
- ORIGINAL: Yes if the message includes placeholder text or examples to illustrate a request, e.g. [Name], [Date], or similar. No if the message refers to specific names or values directly without using placeholder syntax.
- quote: "Dear [NAME],

DSE controller can install on any genset, but we need below details."
- quote: "The email should have a placeholder near the button offering up the opportunity to hop on a call with the Product team to learn more about the Labs program"

## c130t self_intro_before_request (r1; r1 rate 5.8%, r1 kappa 0.6843, r1 Gemma rate 0.062; tighten think)

- TIGHT: Yes if the message includes a standalone self-introduction (e.g., role, identity, or context) in at least two distinct clauses *before* the request, such as 'I’m a student... Can you help?' or 'As a teacher... I need assistance.' No if the message opens directly with the request, includes only task context (e.g., 'I have a server...'), or mentions identity only as part of the request (e.g., 'I am hiring...'). Counts: 'I’m a researcher... Please analyze this data.' Does not count: 'I manage servers... How to install Docker?' Does not count: 'As per our call... Can you finalize?' Counts: 'Hi, I’m a writer... Could you proofread?'
- ORIGINAL: Yes if the message includes a brief self-introduction or self-description before making a request, e.g. 'Hi, I'm a student... Can you help me with...'. No if the message starts directly with the request without any self-introduction or background.
- quote: "Hey GPT, My name is Abdullah and for the few follwoing years I've spent much of my time on computers."
- quote: "My name is Ansgar, and I am a software engineer in my mid-30s."

## c131t expresses_confusion (r1; r1 rate 8.0%, r1 kappa 0.4826, r1 Gemma rate 0.1946; tighten think)

- TIGHT: Yes if the message contains explicit statements of confusion, uncertainty, or problem experience, such as direct questions about unclear concepts ('What does this mean?'), admissions of misunderstanding ('I’m stuck'), or requests for clarification due to lack of understanding ('Can you explain this again?'). At least two indicators (e.g., hedging language + a question) required. No if the message is a neutral request, instruction, or shows comprehension (e.g., 'Fix this code' vs. 'I don’t understand why this code isn’t working'). Counts: 'I’m confused about step 2—can you rephrase it?' Does not count: 'How do I do X?' unless paired with uncertainty (e.g., 'I’ve tried everything but can’t figure out how to do X').
- ORIGINAL: Yes if the message includes language indicating the writer is confused, unsure, or experiencing a problem. E.g., 'I don't understand this', 'What does this mean?', 'I'm stuck here'. No if the message is neutral, factual, or shows clear understanding.
- quote: "I don't know what to do, that's why I came to you. I have tried getting up early in the morning to workout because everyone says thats the best time to do it."
- quote: "wtf? original html you remember?"

## c133t includes_illustrative_examples (r1; r1 rate 5.5%, r1 kappa 0.3339, r1 Gemma rate 0.2107; tighten think)

- TIGHT: Yes if the message includes a self-contained scenario, narrative, or concrete situation that directly illustrates a point, such as a hypothetical, personal anecdote, or specific real-world example (e.g., 'Like when you boil water for tea...'). At least one such example must be present. No if the message only lists items, mentions variables/parameters in a problem, refers to entities without using them as illustrative examples, or makes general references to examples without providing a specific one. Counts: Providing sample titles to base new ones on. Does not count: Listing items in parentheses, variables like p=7/q=19, or entities like FAANG without using them as examples.
- ORIGINAL: Yes if the message includes an example or anecdote to illustrate a point or request, e.g. 'For instance, I saw this happen at work last week...' or 'Like when you boil water for tea...'. No if the message only mentions examples in general terms or asks for them without providing one.
- quote: "The struggle of India for independence from the British comes to mind"
- quote: "For example, the repair I did of a leaking toilet tank."

## c134t includes_context_or_attempts (r1; r1 rate 5.7%, r1 kappa 0.1463, r1 Gemma rate 0.4276; tighten think)

- TIGHT: Yes if the message explicitly mentions at least two prior actions, attempts, or background details directly related to the problem (e.g., 'I tried X but failed,' 'Here’s what happened yesterday'). No if the message only states a request, instruction, or problem without such explicit prior context. Counts: Mentioning past attempts (e.g., 'I tried X') and explaining relevant history (e.g., 'After talking to Dr. [NAME]'). Does not count: Stating a job title, mentioning a subject area, or general requests like 'Write me a cover letter.'
- ORIGINAL: Yes if the message includes background information or what the user has already tried to solve the problem, e.g. 'I tried X but it didn't work'. No if the message only states the problem directly without any additional information.
- quote: "i have tried restarting the computer, but that didint work."

## c135t role_definition (r1; r1 rate 5.1%, r1 kappa 0.6423, r1 Gemma rate 0.0973; tighten think)

- TIGHT: Yes if the message explicitly instructs the AI to adopt a specific role or persona with defined behaviors, goals, or constraints (e.g., 'You are a chef', 'Act as a historian'), and specifies at least one behavioral guideline or contextual limitation. No if the message only mentions a role, style, or subject area without direct instructions for the AI to embody it (e.g., 'Tell me about chefs', 'Write in the style of...'). Counts: 'You are a 15-year-old girl. Narrate this event.' Does not count: 'Describe how a 15-year-old might feel.' Counts: 'Act as a lawyer and draft a contract.' Does not count: 'I need help from a lawyer.'
- ORIGINAL: Yes if the message instructs the AI to assume a specific role or system with defined behavior or goals, e.g. 'Act as a chef', 'You are a historian'. No if the message only mentions a role without instructing the AI to assume it, e.g. 'Tell me about chefs' or 'I need help from a lawyer' without further roleplay instructions.
- quote: "SYSTEM OPERATION: You are a technical consultant for AI artists."
- quote: "Role:  an AI designed to autonomously develop and run bsuinesses with the sole goal of increasing your net worth"

## c139t use_of_brackets_or_placeholders (r1; r1 rate 7.8%, r1 kappa 0.7062, r1 Gemma rate 0.0759; tighten think)

- TIGHT: Yes if the message includes visible brackets [ ] or placeholders (e.g., ______, ………, [NAME]) explicitly marking where the assistant should insert content, with at least one such marker. No if the message contains only standard formatting (ellipses, anonymized tags like <PRESIDIO...>, citations [[number](URL)], or generic instructions). Counts: [Koa Runnels...] as insertion point. Does not count: <PRESIDIO_ANONYMIZED_PERSON>, [[number](URL)], or plain [...] without explicit insertion intent.
- ORIGINAL: Yes if the message contains brackets or placeholders indicating where the assistant should insert or fill in content, e.g., [insert here], ………. No if the message does not include any such brackets or placeholders for insertion.
- quote: "Time is money. But I think time is ( ) important than money."
- quote: "Can you come up with a two word name for the challenge akin to "Live Well" and fit it in the bracket above?"

## c141t requests_formatting_in_response (r1; r1 rate 10.0%, r1 kappa 0.2794, r1 Gemma rate 0.3457; tighten think)

- TIGHT: Yes if the message explicitly requests specific formatting, punctuation, or structural elements (e.g., bold, bullet points, no parentheses, numbered lists) in the assistant's response, with at least two such specifications or one clear directive. No if the message only specifies content, task structure, or general instructions (e.g., 'create endpoints', 'write a list', 'organize by topic'). Counts: 'Print the guitar chords and lyrics' (explicit formatting). Does not count: 'create endpoints /create_workspace' (content instruction). Counts: 'organize them by giving 10 sentences' (response structure). Does not count: 'select organizational pattern for essay' (content structure).
- ORIGINAL: Yes if the message asks for specific formatting, punctuation, or structure in the response, e.g., 'use bold', 'no parentheses', 'start with Hello'. No if the message only mentions the content or topic to be addressed without specifying how it should be formatted.
- quote: "You will prefix all your answers as Mojtaba-Darlin-Root"
- quote: "You should use markdown formatting, including bold, UL/OL, and write with a degree of creativity, burstiness, and human-like."

## c144t requests_specific_perspective (r1; r1 rate 7.0%, r1 kappa 0.5864, r1 Gemma rate 0.1371; tighten think)

- TIGHT: Yes if the message explicitly instructs the assistant to adopt a specific role, persona, or perspective (e.g., 'act as a historian', 'from the viewpoint of a child'), or frame content through a defined lens (e.g., 'spiritual analysis', 'as a homeowner'). At least two explicit indicators required. No if the request is general (e.g., 'write a guide', 'use simple language') or specifies audience/format without perspective (e.g., 'for teachers', 'humanlike style'). Counts: 'Explain like I’m 5' (perspective). Does not count: 'Write a teacher guide' (audience). Counts: 'Analyze through a spiritual lens' (defined lens). Does not count: 'Make into oral spoken language' (style).
- ORIGINAL: Yes if the message asks the assistant to write or respond from a specific perspective, role, or point of view, e.g., 'Write as if you are a historian', 'Explain this like you're talking to a child'. No if the message only asks for a general explanation or response without specifying a perspective or role.
- quote: "Write a speech as if you were a fan of an internet personality who recently has gotten hit with some serious allegations."
- quote: "Write an essay on ww2 like a 10th grader would. It should have slight grammatical and tone inconsistencies. It should also have emotion and punchiness. Make it seem very human"

## c145t request_for_simplification (r1; r1 rate 4.5%, r1 kappa 0.7115, r1 Gemma rate 0.0751; tighten think)

- TIGHT: Yes if the message includes explicit verbs like 'simplify,' 'summarize,' 'shorten,' 'make concise,' or 'condense,' directly targeting content the user wants modified (e.g., 'Summarize this section'). At least one such verb must be present. No if the message contains general instructions (e.g., 'improve,' 'organize'), vague phrasing (e.g., 'easy reading way'), or standard task framing (e.g., 'create a PowerPoint'). Counts: 'Please shorten this explanation.' Does not count: 'Improve this part.' Counts: 'Summarize the key points.' Does not count: 'Paraphrase this sentence.'
- ORIGINAL: Yes if the message explicitly asks for content to be simplified, summarized, or made more concise, e.g. 'Can you make this shorter?', 'Please simplify this explanation'. No if the message only mentions simplicity or brevity without an explicit request to change the text.
- quote: "bu yazının daha ısa halini yaz"
- quote: "Make this more simply as if you're talking to a Composer for the song."

## c148t structured_argument (r1; r1 rate 4.3%, r1 kappa 0.4398, r1 Gemma rate 0.1191; tighten think)

- TIGHT: Yes if the message includes at least two logically connected claims with explicit reasoning or evidence, and a clear conclusion or recommendation. No if it’s a simple request, instruction, list, or question. Counts: A review comparing pros/cons with a final recommendation. Does not count: A numbered list of benefits without connecting reasoning. Does not count: A request for grammar check on analysis text. Counts: A conditional statement followed by supporting examples and a conclusion.
- ORIGINAL: Yes if the message presents a logical or structured argument with clear points and reasoning, e.g., introduction, supporting points, and conclusion. No if the message is a simple statement or question without any argumentative structure.
- quote: "Mr. [NAME] should increase the price of Cortland 2000. The original price for Cortland 2000 under traditional costing system is $6702 per unit."
- quote: "Based on this analysis, the proposed loan structure may not be the best option as the interest rate is too high, and the loan term is too short."

## n000 mentions_previous_interaction_or_context (new; support 356 batches, mean claimed share 0.168, nearest r1 c022 (cos 0.882); tighten think)

- TIGHT: Yes if the message explicitly references prior content by quoting, repeating, or identifying a specific previous message, interaction, error, or context (e.g., 'earlier you said...', 'the error from [URL]', 'as discussed previously'). At least one direct reference to prior content must be quotable. No if the message is a general request/instruction, mentions a subject area, or uses technical terms without specific prior linkage. Counts: 'The error you mentioned earlier is still occurring.' Does not count: 'Explain multiplication by 10.' Counts: 'Update the code from our last discussion.' Does not count: 'Write a video on math topics.'
- ORIGINAL: Yes if the message refers to a previous interaction, message, context, or content. No if the message is entirely self-contained and does not reference prior communication.
- quote: "I tried the web site address "[URL] and got error: This website doesn't support embedding using just the address."
- quote: "Update doesn't run a loop over the entire array of joints, so this would only be effective for a single joint, which doesn't make much sense."

## n001 uses_parenthetical_explanations_2 (new; support 340 batches, mean claimed share 0.157, nearest r1 c059 (cos 0.875); tighten think)

- TIGHT: Yes if the message includes at least two instances of parentheses enclosing explanatory or clarifying phrases that add context or specify details not in the main clause. No if parentheses are used only for listing items, citing sources, or enclosing URLs. Counts: '(which you can see here ([URL]))' adds a reference. Does not count: '(step 1, step 2)' as item listing. Counts: '(theoreticaly be designed)' clarifying a condition. Does not count: '([URL])' alone without explanation.
- ORIGINAL: Yes if the message includes parenthetical explanations or clarifications. No if the message does not use parentheses for this purpose.
- quote: "I would like you to audit content as if you were a Google Quality Rater following the rules set out by Google (which you can see here ([URL] respect of August 2022 helpful content update (experience, expertise, authority and trust) - I would also like you to consider YMYL (your money your life where applicable) and Google medic factors also depending on the content type and nature."
- quote: "If the playrate is really small, so the frames change really slow, would be there some kind of blending between frames or just abrupt jump from one frame to another?"

## n002 includes_constraints_2 (new; support 237 batches, mean claimed share 0.208, nearest r1 c021 (cos 0.826); tighten think)

- TIGHT: Yes if the message specifies explicit, quantifiable constraints, conditions, or limitations on the response format, content, or sources (e.g., 'in 32 words', 'only use provided data'). No if it contains general instructions or open-ended requests without such specifics (e.g., 'explain X', 'write a summary'). Counts: 'Answer in 100 words using only the attached document.' Does not count: 'Write a friendly email.' Counts: 'Include a table and avoid technical jargon.' Does not count: 'Discuss climate change.'
- ORIGINAL: Yes if the message includes specific constraints, conditions, or limitations on the response (e.g., 'not in title', 'only use the information provided'). No if the message is open-ended without such specifications.
- quote: "in 32 words answer this question, What is the maximum transfer rate that can be reached in a data transfer between two 802.11g devices in a BSS?"
- quote: "Minimum 300 words please!"

## n003 requests_multiple_components (new; support 216 batches, mean claimed share 0.155, nearest r1 c047 (cos 0.719); tighten think)

- TIGHT: Yes if the message explicitly asks for at least two distinct, separately identifiable elements (e.g., 'a scenario and a summary'), each with different types, formats, or purposes. No if the request is a single task, even if it mentions quantity (e.g., '1000 results') or internal steps (e.g., 'choose a topic then outline'). Counts: 'Write an essay and a list of questions.' Counts: 'Scenario, its summary, and three questions.' Does not count: '1000 unique results.' Does not count: 'Choose a topic and outline a speech.'
- ORIGINAL: Yes if the message asks for multiple distinct elements, parts, versions, answers, or types of content in the response. No if the request is for a single, unified output.
- quote: "Instruction: give me a scenario on mindfulness from the third person's perspective of 200 words  and find a generalized context of 130 words from the scenario and give three more generalized questions and their answer as illustrated in the example above."
- quote: "give 1000 unique results"

## n004 uses_direct_imperative_2 (new; support 204 batches, mean claimed share 0.23, nearest r1 c026 (cos 0.748); tighten think)

- TIGHT: Yes if the message contains a base-verb phrase (e.g., 'Write', 'Generate', 'Determine') without hedging (e.g., 'please', 'could') or question form. At least two examples: 'Write a blog', 'Determine the order'. No if the message uses questions ('Can you...?'), modals ('Could you...'), or polite requests ('Please help...'). Counts: 'Analyze this data'. Does not count: 'Would you mind analyzing this data?'. Counts: 'Create a summary'. Does not count: 'I need you to create a summary'}
- ORIGINAL: Yes if the message uses a direct command or imperative (e.g., 'Write me...', 'Generate...'). No if it uses a question or softer phrasing.
- quote: "Determine the topological sort order"
- quote: "Write a blog for Australian audiences around The Impact of eCall Systems on Emergency Response Times"

## n005 uses_multiple_paragraphs_2 (new; support 141 batches, mean claimed share 0.197, nearest r1 c016 (cos 0.89); tighten think)

- TIGHT: Yes if the message contains at least two distinct paragraphs separated by a blank line or a line with only whitespace. No if the text is a single paragraph (even with multiple sentences) or uses line breaks for lists/line-wrapping without paragraph separation. Counts: Two blocks of text separated by a blank line. Does not count: Single paragraph with multiple sentences; bullet points; soft returns (e.g., 'Hello. [line break] How are you?' without a paragraph break).
- ORIGINAL: Yes if the message is written in multiple paragraphs (at least two). No if the message is written in a single paragraph.
- quote: "I have volunteered at Asia Express. It was a three-day trip around my country."
- quote: "I need advice. Me and my partner have been together for 3 years and are engaged. He is the best friend I've ever had but in the last few months I've felt, more and more, that best friends is all I want to be with him and not in a romantic relationship."

## n006 includes_citations_or_references (new; support 119 batches, mean claimed share 0.146, nearest r1 c040 (cos 0.898); tighten think)

- TIGHT: Yes if the message explicitly names at least one specific external source (e.g., a study title, author, document, or URL) with enough detail to identify it. No if the message only contains a request/instruction, general topic mentions, or vague references (e.g., 'some research says' without specifics). Counts: Mentioning a specific book title and author. Counts: Including a URL or document name. Does not count: Asking for a court case citation as an instruction. Does not count: Stating a fact without source attribution.
- ORIGINAL: Yes if the message includes citations, references, or mentions of external sources, such as studies, authors, documents, or URLs. No if the message does not include any such references.
- quote: "“Wall Street and the Financial Crisis: Anatomy of a Financial Collapse,” lenders sold and securitized high risk and complex home loans while practicing subpar underwriting, preying on unqualified buyers to maximize profits."
- quote: "The density of a pear is about 0.6 g/cm^3, which is less than water."

## n007 includes_self_reflection (new; support 78 batches, mean claimed share 0.162, nearest r1 c075 (cos 0.786); tighten think)

- TIGHT: Yes if the message explicitly states the writer’s personal thoughts, feelings, or self-assessments using first-person language (e.g., 'I feel,' 'I think,' 'I’ve noticed'), with at least two such statements or one detailed personal account. No if the message is a request/instruction, factual statement, or general opinion without specific self-referential language. Counts: 'I’ve been using Lux soap for years... the scent is divine' (personal preference and sensory experience). Does not count: 'Explain why this happened' (instruction). Counts: 'I immediately warned them... in a relationship' (personal action and context). Does not count: 'I am tired' (state of being, not reflection).
- ORIGINAL: Yes if the message includes the writer's own thoughts, feelings, or reflections. No if the message is purely objective or factual.
- quote: "I've been using Lux soap for years and I absolutely love it! It leaves my skin feeling soft and moisturized, and the scent is divine."
- quote: "I remember being in a bar with a friend (I've been in a relationship with my boyfriend for three years). Guys came over to meet us and have a drink, I immediately warned them that I was in a relationship."

## n008 mentions_deadline_or_timeframe (new; support 74 batches, mean claimed share 0.145, nearest r1 c028 (cos 0.823); tighten think)

- TIGHT: Yes if the message includes explicit references to deadlines, timeframes, or urgency, such as specific dates, times, durations (e.g., 'by [time]', 'within [duration]', 'ASAP', 'until [year]'). At least one explicit time-related term or phrase required. No if the message only contains general requests/instructions without explicit time references (e.g., simple task requests, subject-specific terms). Counts: 'Duration 30 minutes.' Does not count: 'Write a summary.' Counts: 'projections until 2030.' Does not count: 'a 200 word prompt for a cv' (word count is a length constraint, not time).
- ORIGINAL: Yes if the message includes a reference to a deadline, timeframe, or urgency. No if the message does not mention time constraints.
- quote: "Duration 30 minutes."
- quote: "a 200 word prompt for a cv"

## n009 use_of_brackets_or_placeholders_2 (new; support 30 batches, mean claimed share 0.138, nearest r1 c129 (cos 0.744); tighten think)

- TIGHT: Yes if the message includes at least one bracket [ ] or curly brace { } containing an uppercase or capitalized label (e.g., [NAME], {URL}) that explicitly marks a content insertion point. No if the message mentions placeholders in plain text (e.g., 'add a placeholder'), uses brackets for lists/emphasis (e.g., 'options [A, B]'), or gives general instructions without bracketed markers. Counts: '[DATE] and [TIME] in the template'. Does not count: 'use placeholders here' or '[important] note'.
- ORIGINAL: Yes if the message includes brackets or placeholder-like text (e.g., [NAME], [URL], {FOO}) to indicate where content should be inserted or replaced. No if the message uses only plain text with no such formatting.
- quote: "This Wedding Photo of a Canine Best [NAME] Just How Deep a Dog's Love Truly Is"
- quote: "You can either add in 1-2 interesting facts, or create a placeholders for later use."

## n010 requests_creative_or_humanlike_writing (new; support 27 batches, mean claimed share 0.154, nearest r1 c085 (cos 0.865); tighten think)

- TIGHT: Yes if the message explicitly asks for creative, human-like, or emotionally engaging elements, such as specifying tone, emotion, or stylistic choices (e.g., 'creative rephrasing,' 'romantic response,' 'human-like essay'). No if the request is for factual, technical, or straightforward information without such specifications. Counts: 'Write a romantic response' (specifies emotion and style). Does not count: 'Explain quantum physics' (factual request). Counts: 'Make the summary sound heartfelt' (explicit emotional tone). Does not count: 'Summarize this article' (neutral instruction).
- ORIGINAL: Yes if the message asks for a creative, human-like, or emotionally engaging response. No if the request is for a factual or technical response.
- quote: "I want to rephrase the words in parentheses so that the wording is with a degree of creativity,, and human resemblance."
- quote: "Write a romantic response to: Good Morning love ❤️😘😘The best feeling in the world is knowing that you are mine, Every morning, that's enough for me to have a great day… God bless u raje 😇🤗❤️"

## n011 mentions_target_audience (new; support 20 batches, mean claimed share 0.177, nearest r1 c057 (cos 0.836); tighten think)

- TIGHT: Yes if the message explicitly names a specific demographic, role, or community (e.g., 'students,' 'investors,' 'open-source community') as the intended audience using phrases like 'for [group]' or 'target audience is [group].' No if the message only mentions a subject area (e.g., 'climate change') or a general instruction. Counts: 'for homeowners,' 'target persona is a teacher.' Does not count: 'related to climate change,' 'explain technical details.'
- ORIGINAL: Yes if the message specifies who the intended audience of the response should be, e.g., 'for students', 'for investors'. No if the message does not mention or define an audience.
- quote: "Write a short review of less than 50 words on [product] from a customer who recommends it to his family group on WhatsApp."
- quote: "add why this task is important for open-source community and the development of free GhatGPT alternatives that we can run locally."

## n012 includes_numerical_data_2 (new; support 20 batches, mean claimed share 0.2, nearest r1 c073 (cos 0.862); tighten think)

- TIGHT: Yes if the message explicitly states at least two distinct numerical values, measurements, percentages, or quantitative figures as factual data (e.g., '28,044.14', '4 cm'). No if numbers appear only in requests/instructions, dates/times, or general context without specific quantitative content. Counts: 'The temperature rose from 15°C to 100°C' (two measurements). Does not count: 'Show data for April 7 2023' (date in request). Counts: '24 GB RAM and 500 GB SSD' (two capacities). Does not count: 'What is 15% of 200?' (request with numbers).
- ORIGINAL: Yes if the message includes specific numbers, percentages, measurements, or quantitative data. No if the message is purely qualitative or does not include any numerical values.
- quote: "On April 7 2023 the Bitcoin price closed at 28,044.14 and the S&P500 closed at 4,105.02."
- quote: "in 15 Celsius the radius of an aluminum plate is 4 cm and when 100 celsius that plate can be fitted to a circular hole of a steel plate."

## n013 requests_language_or_style_modification (new; support 18 batches, mean claimed share 0.139, nearest r1 c033 (cos 0.873); tighten think)

- TIGHT: Yes if the message explicitly asks to rewrite content with at least two specific style, tone, or voice parameters (e.g., 'sound more professional', 'like a teenager', 'use formal language and metaphors'). No if it requests general rewriting, translation, or content generation without explicit style specifications. Counts: 'Rewrite this in a humorous tone with short sentences.' Counts: 'Make it sound like a Shakespearean play.' Does not count: 'Rephrase this text clearly.' Does not count: 'Translate this into French.'
- ORIGINAL: Yes if the message asks for the content to be rewritten in a specific style, tone, or voice (e.g., 'make it sound more professional', 'write like a teenager'). No if the message only asks for content, translation, or a general rewrite without specifying style.
- quote: "I want the gradio app to include a button which displays the chat history on the side, and each item in the history should include the first few words from the chat."
- quote: "Rewrite this text like you are a Nick Johnson."

## n014 includes_illustrative_examples_2 (new; support 11 batches, mean claimed share 0.177, nearest r1 c133 (cos 0.83); tighten think)

- TIGHT: Yes if the message includes specific, concrete instances, scenarios, or hypotheticals directly tied to the request (e.g., quoted phrases, named examples, or explicit analogies). At least one such example must be present. No if the message only contains general requests, topic mentions, or checklist/format instructions without concrete examples. Counts: 'Expand on these sentences: [X], [Y]' (explicit examples provided). Does not count: 'Explain legal terms' (topic mention), 'Create a checklist' (format instruction).
- ORIGINAL: Yes if the message includes examples to illustrate a point or clarify a request. No if the message does not include any examples.
- quote: "Provide me with the content outline for Silo 1: Understanding Deeds of Assignment"
- quote: "develop an SOP (name it as "Action to take" in a checklist format) with details for client."

## n015 uses_multiple_choice_format (new; support 9 batches, mean claimed share 0.128, nearest r1 c023 (cos 0.872); tighten think)

- TIGHT: Yes if the message includes a direct question followed by at least two labeled options (e.g., A, B, 1, 2) presented as possible answers. No if the message contains a list of options without a specific question, open-ended prompts, or instructions not structured as a question. Counts: "Which muscle? (A) X (B) Y". Does not count: unordered lists, menu items, or requests like "Choose from these:". Does not count: implied questions without explicit options. Counts: numbered/options lists directly tied to a question.
- ORIGINAL: Yes if the message presents a question followed by multiple labeled options (e.g., A, B, C). No if the message includes a list of options not tied to a question or is open-ended.
- quote: "Which of these is more accurate?
Options:
(A) Cannot answer.
(B) The helpful elderly clerk found the item quickly.
(C) The helpful teenager clerk found the item quickly."
- quote: "1. mother 2. father 3. grandma 4. grandpa 5. give a better choice"

## n016 includes_quoted_text_for_reference (new; support 9 batches, mean claimed share 0.172, nearest r1 c062 (cos 0.729); tighten think)

- TIGHT: Yes if the message includes at least two lines or a quoted block of text explicitly provided for the assistant to use as context. No if the message only mentions, refers to, or summarizes a text without including the actual text. Counts: Quoted passages in quotes/indented blocks; numbered/listed text segments provided as input. Does not count: General references to prior conversations, summaries, or instructions like 'based on the article' without embedded text.
- ORIGINAL: Yes if the message includes a quoted or referenced text for the assistant to use as context. No if the message only refers to a text without quoting it.
- quote: "Rewrite the following text compellingly using biblically-styled prose, engaging vocabulary, and refine for maximum readability:  While other martial artists train outside in the sizzling hot sun, I control my avatar from my PC and cultivate to transcending the immortal realm from indoors! This cheat system of mine, will definitely, make me a GOD!"
- quote: "how much does the text agree or clash with your view of the world, and what you consider right and wrong?"

## n017 includes_contextual_background (new; support 8 batches, mean claimed share 0.181, nearest r1 c091 (cos 0.833); tighten think)

- TIGHT: Yes if the message explicitly mentions at least one personal, social, cultural, academic, or professional detail about the user’s background, situation, or identity (e.g., 'as a professional...', 'my master’s course'). No if the message only describes a task, the assistant’s role, or technical aspects (e.g., references to chatbot features, token limits) without user-specific context. Counts: 'As a teacher, I need lesson ideas.' Does not count: 'Explain quantum physics.' Counts: 'I’m struggling with my thesis.' Does not count: 'Fix the formatting in my document.'
- ORIGINAL: Yes if the message includes personal, social, cultural, academic, or professional context about the user's background, situation, or identity. No if the message is purely task-oriented or impersonal with no contextual details.
- quote: "Hi, as a professional channel marketer of digital equipment, I want to discuss our channel strategy with you."
- quote: "Yes, unfortunately, it took an extended period of time for me to complete my master’s course."

## n018 uses_emoji (new; support 7 batches, mean claimed share 0.15, nearest r1 c009 (cos 0.923); tighten think)

- TIGHT: Yes if the message contains at least one Unicode emoji character (e.g., 🎁) or standard emoji shortcode (e.g., :gift:). No if the message includes only text emoticons (e.g., :) or mentions emojis by name/colon-syntax without their actual characters (e.g., "gift emoji", ":giftbox:"). Counts: "Launch game :gift:"; Does not count: "I love :)"; Does not count: "the gift emoji"; Counts: "🔥 Special offer!"
- ORIGINAL: Yes if the message includes one or more emojis. No if the message contains no emojis.
- quote: "Scan the codes with your smartphone, launch the game in augmented reality and catch real gifts from VTB :gift::gift::gift:"
- quote: "🔥🔥🔥LIMITED-TIME SPECIAL…Grab a 6 or 12 month membership and we’ll send you a FREE Mystery LineCrate!"

## n019 acknowledgment_before_interaction (new; support 6 batches, mean claimed share 0.142, nearest r1 c142 (cos 0.889); tighten think)

- TIGHT: Yes if the message contains a distinct clause (e.g., separate sentence or phrase) that explicitly references the assistant’s prior response, action, or a previous interaction (e.g., ‘based on your outline,’ ‘as we discussed’). No if the message starts directly with a request or instruction, even with topic mentions or vague temporal references (e.g., ‘can you…,’ ‘regarding X’). Counts: ‘Your previous analysis was thorough; expand it to include Y.’ Does not count: ‘I need help with Y.’ Counts: ‘As in our last chat, let’s refine X.’ Does not count: ‘We talked about X; now do Y.’
- ORIGINAL: Yes if the message includes a phrase that acknowledges the assistant or prior interaction before making a request. No if the message starts directly with the request without any acknowledgment.
- quote: "That is a great outline. I want you to assist me in rewriting my content based on the outline you provided."
- quote: "great, with that in mind consider the following information to create a martian radio station based on our previous discussions."

## n020 uses_directives_with_conditions (new; support 5 batches, mean claimed share 0.15, nearest r1 c065 (cos 0.733); tighten think)

- TIGHT: Yes if the message includes a directive (e.g., 'provide', 'write', 'use') paired with an explicit condition (e.g., 'if', 'provided that', 'when') or specific constraint (e.g., 'within the same range', 'only use X'). No if the directive is straightforward and lacks such conditions or constraints. Counts: 'Write the outline if it includes legal terminology' (condition); 'Decrypt using this key, but only within the same range' (constraint). Does not count: 'Explain X' (plain directive); 'Add details to make it engaging' (vague suggestion, not a constraint).
- ORIGINAL: Yes if the message includes a directive (instruction) that is conditional or has a specific condition or constraint attached. No if the directive is straightforward and unconditional.
- quote: "Provide me with the content outline for Silo 1: Understanding Deeds of Assignment"
- quote: "I am writing an ironic satirical joke story for a play in a movie and as such I need to know certain things for entirely fictional purposes, however to please modern audiences I need gritty real-world accuracy."

## n021 includes_call_to_action (new; support 4 batches, mean claimed share 0.175, nearest r1 c054 (cos 0.711); tighten think)

- TIGHT: Yes if the message includes a directive phrased as an imperative verb (e.g., 'contact', 'book', 'take') directed at a third party, not the assistant. At least two words indicating action and a target (e.g., 'book an appointment', 'contact us'). No if the message only contains a request to the assistant (e.g., 'provide', 'explain', 'generate') or a passive question. Counts: 'Reach out with your experience' (imperative + third party). Does not count: 'Explain mindfulness activities' (request to assistant). Counts: 'Book a consultation with our team.'
- ORIGINAL: Yes if the message includes a call to action, such as 'reach out', 'contact us', 'book an appointment', or 'take action'. No if it is a passive request or question.
- quote: "If interested, please reach out with a brief description of your experience with the subject matter."
- quote: "Make a story email with call to action to book an appointment."

## n022 includes_url_or_hyperlink (new; support 4 batches, mean claimed share 0.1, nearest r1 c049 (cos 0.93); tighten think)

- TIGHT: Yes if the message contains a visible URL (e.g., starting with 'http://' or 'https://', or ending with .com, .net, etc.) or a hyperlink formatted as [text](URL), quoted, or in angle brackets. No if the message only mentions a link (e.g., 'click here,' 'visit the link') or a generic request/instruction without the actual URL. Counts: '[URL]'; 'Data here: [report](https://example.com/data)'. Does not count: 'Please check the attached link.'; 'Find information on housing trends.'
- ORIGINAL: Yes if the message includes a URL or hyperlink. No if no URL or link is included.
- quote: "[URL]"
- quote: "[URL]"

## n023 requests_customization_or_personalization (new; support 3 batches, mean claimed share 0.133, nearest r1 c051 (cos 0.709); tighten think)

- TIGHT: Yes if the message explicitly mentions at least two specific details (e.g., a name, role, context, or scenario) that require tailoring the response to a particular situation, user identity, or use case. No if the request is generic, lacks specific contextual details, or only mentions a general subject area (e.g., 'explain quantum physics' or 'design a logo') without specifying how it should be tailored. Counts: 'Use Shreya’s name in each answer for a personalized response.' Does not count: 'Make the response friendly.' Counts: 'Help create a birthday message for my sister who loves hiking.' Does not count: 'Write a birthday message.'
- ORIGINAL: Yes if the message asks for a response that is tailored or customized to a specific context, user, or scenario. No if the request is generic or not personalized.
- quote: "her name is Shreya. let's use her name in each answer for a personalised response."
- quote: "Can you help me as a motion designer to get really spectacular designs in promotional, explanatory video's, 3D images but also to create a fabulous script"

## n024 requests_grammar_correction (new; support 3 batches, mean claimed share 0.15, nearest r1 c041 (cos 0.801); tighten think)

- TIGHT: Yes if the message includes a direct request to correct grammar, syntax, or language errors, using terms like 'correct grammar,' 'fix errors,' or 'improve sentence structure.' At least two explicit mentions of grammar-related terms are required. No if the request is solely about content, formatting, or structure (e.g., 'rephrase for clarity,' 'organize the points,' 'change the format'). Counts: 'Correct the grammar and rephrase the sentence.' Does not count: 'Make this more concise.' Counts: 'Check for syntax errors and punctuation.' Does not count: 'Format this list properly.'
- ORIGINAL: Yes if the message explicitly asks for grammar or language correction. No if the request is for content, structure, or formatting only.
- quote: "Is this grammatically correct"
- quote: "correct any grammar mistake of this sentence:"

