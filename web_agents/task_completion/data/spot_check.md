# Ground-truth spot check (about 15 min)

The 50 dossiers were audited by Claude. Check these 10 by hand so the report can say a human verified a sample.
For each: open the URL (or the saved HTML in data/pages.jsonl), then tick or correct each field below.
Write corrections straight into data/audit_corrections.json and rerun `python audit_finalize.py && python grade.py`.

## doc_0126243  http://bayvalleychineseschool.org/aboutus.php

Claude's audit note: non-profit school: qualified false kept

- [ ] entity_name: Bay Valley Chinese School (aliases: BVCS)
- [ ] sector: education_research (also accepted: government_nonprofit_religious)
- [ ] core_offerings: Mandarin Chinese language classes Kindergarten through 7th grade; Chinese culture instruction; Advanced Level Pinyin
- [ ] target_audience: Families and children wanting to learn Mandarin Chinese and Chinese culture
- [ ] target_qualified: False
- [ ] concrete_facts (each is on the page verbatim):
    - 3000 Pine Valley Rd, San Ramon, CA
    - P.O. Box 3351
    - ph: (628) 333-9229

## doc_0118190  http://abbeycraig.com/

- [ ] entity_name: Abbey Craig Bed & Breakfast (aliases: Abbeycraig Bed & Breakfast, Abbey Craig B&B)
- [ ] sector: food_hospitality_travel (also accepted: none)
- [ ] core_offerings: En-suite bed and breakfast rooms; Self catering annexe; Full Scottish breakfast
- [ ] target_audience: Visitors and tourists to Stirling, Scotland
- [ ] target_qualified: True
- [ ] concrete_facts (each is on the page verbatim):
    - Abbeycraig Bed & Breakfast, 5 Dumyat Road, Causewayhead, Stirling FK9 5HA. Tel: 01786 463174
    - mackenzie013@btinternet.com
    - Prices from £25 per person/night

## doc_0136317  http://dancesportscotland.org/about-us

Claude's audit note: governing body: qualified false kept

- [ ] entity_name: Dancesport Scotland (Scottish Amateur Dancing Association) (aliases: Dancesport Scotland, Scottish Amateur Dancing Association)
- [ ] sector: government_nonprofit_religious (also accepted: none)
- [ ] core_offerings: Ballroom and Latin American dancing governing body; competitions for all ages and grades; open dance days and demonstrations
- [ ] target_audience: amateur ballroom and Latin American dancers of all ages in Scotland
- [ ] target_qualified: False
- [ ] concrete_facts (each is on the page verbatim):
    - 0131 564 1707
    - dancesportscotland1945@gmail.com
    - The organisation was established in 1945 to support and encourage competitive and social amateur dancing.

## doc_0130029  http://angelinevaughan.com/?page_id=146

- [ ] entity_name: Angeline Vaughan, M.A., RCC
- [ ] sector: health_medical (also accepted: none)
- [ ] core_offerings: Counselling and psychotherapy; Cognitive-Behavioural Therapy; Mindfulness-Based Stress Reduction
- [ ] target_audience: Individuals seeking counselling in Vancouver, BC
- [ ] target_qualified: True
- [ ] concrete_facts (each is on the page verbatim):
    - 744 W Hastings Street, Vancouver, BC     Phone: 778-886-4606
    - Registered Clinical Counsellor in Vancouver, BC

## doc_0193953  http://community.nwcu.mb.ca/2009/01/ruble-hits-11-year-low-as-russia.html

- [ ] entity_name: NWCU Community News (aliases: NWCU, Community News)
- [ ] sector: media_entertainment_community (also accepted: none)
- [ ] core_offerings: financial and economic news articles; coverage of Russia-Ukraine affairs; credit union community news
- [ ] target_audience: credit union members and readers interested in economic/community news
- [ ] target_qualified: False
- [ ] concrete_facts (each is on the page verbatim):
    - Tuesday, January 20, 2009
    - COPYRIGHT © 2008 NWCU

## doc_0131885  http://dailytools.in/Disclaimer

- [ ] entity_name: DailyTools.in (aliases: Daily Tools)
- [ ] sector: professional_business_services (also accepted: media_entertainment_community)
- [ ] core_offerings: Financial and investment calculators; Government saving schemes information; Bank FD rates and IFSC/MICR codes
- [ ] target_audience: Indian users seeking financial and banking information tools
- [ ] target_qualified: False
- [ ] concrete_facts (each is on the page verbatim):
    - dailytoolsin@gmail.com
    - © 2024 DailyTools.in - All Rights Reserved.

## doc_0141859  http://cedarknollsflorist.com/ItemDetails.aspx?pc=135

- [ ] entity_name: Cedar Knolls Florist
- [ ] sector: retail_ecommerce (also accepted: none)
- [ ] core_offerings: Christmas Tradition floral arrangement; flower delivery; holiday and occasion flowers
- [ ] target_audience: customers in Cedar Knolls, NJ ordering flowers for holidays and occasions
- [ ] target_qualified: True
- [ ] concrete_facts (each is on the page verbatim):
    - $79.95
    - 973 538 9176
    - Cedar Knolls, NJ 07927

## doc_0098973  http://carrepairus.com/FL/miami/bramart-jeep-auto-services/

Claude's audit note: directory listing page for one garage; either name accepted

- [ ] entity_name: Bramart Jeep Auto Services (aliases: carrepairus.com, Auto repair USA)
- [ ] sector: trades_home_services (also accepted: none)
- [ ] core_offerings: Jeep auto services; auto repair; car repair
- [ ] target_audience: vehicle owners in Miami, FL needing auto repair
- [ ] target_qualified: True
- [ ] concrete_facts (each is on the page verbatim):
    - 17860 S Dixie Hwy, Miami, FL 33157
    - (305) 256-6606

## doc_0104439  http://christywilson.ca/?tag=christmas-sale

Claude's audit note: draft kept: sells calendars, and the HTML has a mailto: email link (audit first read only visible text and set false; corrected after arm1 review)

- [ ] entity_name: Christy Wilson's Studio
- [ ] sector: retail_ecommerce (also accepted: media_entertainment_community)
- [ ] core_offerings: 2015 poster calendars; original art and paintings; Christmas/holiday gifts
- [ ] target_audience: art lovers and shoppers seeking holiday gifts
- [ ] target_qualified: True
- [ ] concrete_facts (each is on the page verbatim):
    - My calendars are big and bold (12 x 18 inches) and printed locally on 100% recycled paper
    - here on Gabriola on December 13 and 14th

## doc_0107935  http://aboutscotland.co.uk/quiz/01.html

Claude's audit note: quiz page on a travel-accommodation site

- [ ] entity_name: About Scotland
- [ ] sector: food_hospitality_travel (also accepted: media_entertainment_community)
- [ ] core_offerings: Bed and Breakfast & Hotels accommodation; Self-catering rental cottages; Scotland touring routes and travel information
- [ ] target_audience: Travellers seeking accommodation and touring information in Scotland
- [ ] target_qualified: False
- [ ] concrete_facts (each is on the page verbatim):
    - Celtic soldiers went into battle dressed only in trousers or pantaloons
    - The kilt only became an institutionalised form of dress amongst the Scots in the early 1800s
    - photography design john boyd-brent
