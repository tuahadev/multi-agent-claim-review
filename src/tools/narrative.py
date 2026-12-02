"""Turn a claim's fields into a short written description for the agents to read.

Template-based (no LLM): deterministic, free, and guaranteed never to read the fraud
label. It also does not editorialise: every sentence is a restatement of a field.
"""
import pandas as pd

UNKNOWN_PHRASES = {
    "police_report_available": "It is not recorded whether a police report exists.",
    "property_damage": "It is not recorded whether third-party property was damaged.",
}


AUTHORITY_PHRASES = {
    "Police": "The police were contacted.",
    "Fire": "The fire service was contacted.",
    "Ambulance": "An ambulance was called.",
    "Other": "An authority other than police, fire or ambulance was contacted.",
    "none_contacted": "No authorities were contacted.",
}


def _money(x) -> str:
    return f"${x:,.0f}"


def generate_narrative(claim: dict) -> str:
    incident = pd.Timestamp(claim["incident_date"])
    filed = pd.Timestamp(claim["filed_date"])
    bind = pd.Timestamp(claim["policy_bind_date"])
    s = []

    what = claim["incident_type"].lower()
    if claim["collision_type"] != "unknown":
        what += f" ({claim['collision_type'].lower()})"
    s.append(
        f"On {incident:%d %B %Y} at around {claim['incident_hour_of_the_day']}:00, the insured's "
        f"{claim['auto_year']} {claim['auto_make']} {claim['auto_model']} was involved in a {what} "
        f"in {claim['incident_city']}, {claim['incident_state']}, involving "
        f"{claim['number_of_vehicles_involved']} vehicle(s). The damage was rated "
        f"{claim['incident_severity'].lower()}."
    )

    s.append(AUTHORITY_PHRASES.get(claim["authorities_contacted"],
                                   f"Authorities contacted: {claim['authorities_contacted']}."))
    report = claim["police_report_available"]
    s.append(UNKNOWN_PHRASES["police_report_available"] if report == "unknown"
             else "A police report is available." if report == "YES" else "There is no police report.")
    s.append(f"There were {claim['witnesses']} witness(es) and {claim['bodily_injuries']} third-party "
             f"bodily injur{'y' if claim['bodily_injuries'] == 1 else 'ies'}.")
    pd_ = claim["property_damage"]
    s.append(UNKNOWN_PHRASES["property_damage"] if pd_ == "unknown"
             else f"Third-party property {'was' if pd_ == 'YES' else 'was not'} damaged.")

    s.append(
        f"The insured claims {_money(claim['total_claim_amount'])} in total: "
        f"{_money(claim['injury_claim'])} for injuries, {_money(claim['property_claim'])} for property, "
        f"and {_money(claim['vehicle_claim'])} for the vehicle."
    )
    s.append(
        f"The claim was filed on {filed:%d %B %Y}, {(filed - incident).days} days after the incident. "
        f"The policy ({claim['policy_csl']} limits, {_money(claim['policy_deductable'])} deductible) was "
        f"bound on {bind:%d %B %Y}, and the insured, aged {claim['age']}, has been a customer for "
        f"{claim['months_as_customer']} months."
    )
    return " ".join(s)
