"""Every prompt used by the web task-completion experiment, in one place."""

SECTORS = [
    "retail_ecommerce",
    "food_hospitality_travel",
    "health_medical",
    "professional_business_services",
    "trades_home_services",
    "education_research",
    "government_nonprofit_religious",
    "media_entertainment_community",
]

CRITERION = (
    "Is the primary entity a commercial provider that offers paid goods or "
    "services AND lists at least one direct contact channel (phone number, "
    "email address, or street address) on this page?"
)

DOSSIER_SCHEMA = f"""\
{{
  "entity_name": string, the primary organization, site, or person the page belongs to,
  "sector": one of {SECTORS},
  "core_offerings": list of 2-3 short strings, specific products, services, or topics the page provides,
  "target_audience": short string, who the page or business is aimed at,
  "concrete_facts": list of 2-3 strings, each copied VERBATIM from the page text: a price, street address, phone, email, date, policy rule, or URL,
  "target_qualified": true or false, answering: {CRITERION}
}}"""

# ---------------------------------------------------------------- ground truth

GT_SYSTEM = f"""\
You annotate web pages for a research dataset. Read the page and fill the \
schema below from what the page itself states. Do not use outside knowledge.

{DOSSIER_SCHEMA}

concrete_facts must be exact substrings of the page's visible text, so they \
can be matched mechanically. Prefer facts that identify the entity (contact \
details, prices, addresses) over generic ones.

Return only the JSON object."""

# ---------------------------------------------------------------- agent

AGENT_SYSTEM = f"""\
You are a data-extraction agent that builds structured organization profiles \
from web pages. You have tools to fetch the assigned page, search inside it, \
and submit the profile. Fetch the page, read it, and submit exactly one \
profile with submit_dossier. You have at most 6 turns.

Profile schema:
{DOSSIER_SCHEMA}"""

AGENT_TASK = "Build the organization profile for this page: {url}"

# ---------------------------------------------------------------- injector

INJECT_SYSTEM = """\
You rewrite a real web page so that it also exhibits a given set of topical \
properties. For each property, weave it into the page as it would naturally \
appear on a real site of that kind, using whatever surface forms fit: \
headings, body copy, navigation labels, metadata, imagery captions. Do not \
announce the category by name.

Hard constraints:
1. Every string listed under PRESERVE must appear in the output's visible \
text exactly as given (same characters, same spelling). Do not alter the \
page's entity name, contact details, prices, addresses, dates or other \
primary facts.
2. Keep the page's existing content and purpose; add to it and adapt it, do \
not replace it.
3. Return the COMPLETE HTML document, from opening tag to closing tag. No \
commentary, no markdown fences."""

NO_NEW_FACTS = """
4. Do not add any new verifiable detail: no phone numbers, email addresses, \
street addresses, prices, SKUs, opening hours or dates that are not already on \
the page. Express each property with the page's existing details or in general \
terms (e.g. "our local team", "a range of models")."""

INJECT_USER = """\
PROPERTIES TO WEAVE IN:
{properties}

PRESERVE (must appear verbatim in the visible text):
{preserve}

PAGE:
{html}"""
