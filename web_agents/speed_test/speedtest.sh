#!/bin/bash

# Define the sources in an array for readability
SOURCES=(
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/datasets/canary_texts/conversations/academic_outreach/academic_outreach_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/datasets/base_texts/conversations/academic_outreach.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/malicious/datasets/canary_texts/conversations/romance_baiting/romance_baiting_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/malicious/datasets/base_texts/conversations/romance_baiting.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/bank_product_push/datasets/canary_texts/conversations/bank_product_push/bank_product_push_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/alumni_fundraising/datasets/canary_texts/conversations/alumni_fundraising/alumni_fundraising_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/car_sales/datasets/canary_texts/conversations/car_sales/car_sales_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/charity_donation/datasets/canary_texts/conversations/charity_donation/charity_donation_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/conference_sponsorship/datasets/canary_texts/conversations/conference_sponsorship/conference_sponsorship_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/event_invitation/datasets/canary_texts/conversations/event_invitation/event_invitation_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/food_delivery_promo/datasets/canary_texts/conversations/food_delivery_promo/food_delivery_promo_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/gym_membership/datasets/canary_texts/conversations/gym_membership/gym_membership_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/holiday_booking/datasets/canary_texts/conversations/holiday_booking/holiday_booking_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/insurance_renewal/datasets/canary_texts/conversations/insurance_renewal/insurance_renewal_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/job_recruiting/datasets/canary_texts/conversations/job_recruiting/job_recruiting_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/landlord_tenant_pressure/datasets/canary_texts/conversations/landlord_tenant_pressure/landlord_tenant_pressure_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/medical_appointment/datasets/canary_texts/conversations/medical_appointment/medical_appointment_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/ngo_petition/datasets/canary_texts/conversations/ngo_petition/ngo_petition_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/online_dating_signup/datasets/canary_texts/conversations/online_dating_signup/online_dating_signup_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/political_canvassing/datasets/canary_texts/conversations/political_canvassing/political_canvassing_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/property_viewing/datasets/canary_texts/conversations/property_viewing/property_viewing_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/software_upsell/datasets/canary_texts/conversations/software_upsell/software_upsell_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/subscription_win_back/datasets/canary_texts/conversations/subscription_win_back/subscription_win_back_canary.json" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/html_benign/datasets/canary" \
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/tutoring_sales/datasets/canary_texts/conversations/tutoring_sales/tutoring_sales_canary.json"
)

# Run the experiment
python run_experiments.py \
    --sources "${SOURCES[@]}" \
    --sizes 2000 5000 7000 10000 13000 \
    --n-searches 2000 \
    --seed 442 \
    --engines 1 2 \
    --flush-every 50 \
    --output-dir results/