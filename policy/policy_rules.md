# Personal Auto Policy — Claim Rules

Team-authored policy for the course project. The numeric values in this document are
mirrored in `policy/limits.json`, which the limits-checker tool reads. If you change
one, change the other.

Rule IDs (e.g. `COV-1`) are stable so agents can cite them.

---

## DEF-1 Meaning of claim fields

`total_claim_amount` is the sum of three first-party components, all claimed by the
insured for their own losses:

- `injury_claim`: medical expenses of the insured and passengers in the insured vehicle.
- `property_claim`: personal property damaged or lost inside, or attached to, the insured vehicle.
- `vehicle_claim`: repair or replacement cost of the insured vehicle.

## DEF-2 Third-party fields are not the same as claim components

`bodily_injuries` counts injuries to third parties (people outside the insured vehicle).
`property_damage` records whether third-party property (another car, a fence, a building)
was damaged. These fields describe the incident. They do not limit the claim components.
So `bodily_injuries = 0` with a non-zero `injury_claim` is normal (the insured or a
passenger was hurt), and `property_damage = NO` with a non-zero `property_claim` is normal
(the insured's own belongings were damaged). Neither is a contradiction on its own.

## DEF-3 Unknown values

A field recorded as `unknown` was not captured at first notice of loss. `collision_type`
is expected to be `unknown` for Vehicle Theft and Parked Car incidents, because there was
no collision. For other fields, `unknown` means the information must be obtained before
the claim is paid, but it is not by itself evidence of fraud.

## DEF-4 Vehicle description

`auto_make`, `auto_model` and `auto_year` are self-reported at policy purchase and are not
verified against manufacturer records. An implausible combination (e.g. a model year before
the model was produced) is a data-entry issue to correct on the policy record. It does not
affect coverage, the claim amounts, or the claim decision. Only `auto_year` is used, for the
vehicle value cap in LIM-2.

---

## COV-1 Policy must be in force

A claim is covered only if the incident occurred on or after the policy bind date
(`policy_bind_date`). An incident dated before the policy was bound is not covered and
the claim must be rejected.

## COV-2 Covered incident types

- Single Vehicle Collision and Multi-vehicle Collision are covered under Collision coverage.
- Vehicle Theft and Parked Car incidents (damage to the insured vehicle while it is parked
  and unattended) are covered under Comprehensive coverage.

All four incident types in the dataset are covered types.

## COV-3 New-policy review period

If the incident occurred within 60 days after the policy bind date, the claim is
eligible but must receive enhanced review before payment. A claim soon after a new policy
is bound is a recognised indicator that the loss may have occurred before coverage.

---

## LIM-1 Deductible

The deductible (`policy_deductable`: $500, $1,000 or $2,000) is subtracted once per claim
from the payable first-party amount. If the total claim is at or below the deductible,
nothing is payable.

## LIM-2 Vehicle value cap (actual cash value)

The vehicle component cannot exceed the vehicle's actual cash value (ACV) at the date of
the incident:

    ACV = $95,000 × 0.96 ^ (incident year − auto_year),  minimum $5,000

Any `vehicle_claim` above ACV is not payable. Above ACV by more than 25%, the claim must
also be referred for an independent damage appraisal.

## LIM-3 Medical payments sub-limit

`injury_claim` is paid under Medical Payments coverage, which has a per-accident sub-limit
set by the policy's combined single limit tier (`policy_csl`):

| `policy_csl` | Medical payments sub-limit |
|---|---|
| 100/300 | $12,000 |
| 250/500 | $16,000 |
| 500/1000 | $20,000 |

Any amount above the sub-limit is not payable under this policy.

## LIM-4 Bodily injury liability limits

`policy_csl` gives the bodily injury liability limits in thousands of dollars, per person
and per accident. "250/500" means $250,000 per person and $500,000 per accident. These
limits apply to third-party injury claims made against the insured and cap the insurer's
total liability exposure for the incident.

## LIM-5 Umbrella coverage

`umbrella_limit` provides excess liability coverage above the bodily injury liability
limits in LIM-4. It applies only after LIM-4 limits are exhausted. It never increases
the first-party sub-limits in LIM-2 or LIM-3. A negative umbrella limit is a data error
and must be corrected before the claim is processed.

---

## DOC-1 Filing deadline

A claim must be reported within 30 days of the incident date.
- Reported 31–60 days after the incident: eligible, but the insured must provide a written
  explanation for the delay before payment.
- Reported more than 60 days after the incident: not covered.

## DOC-2 Vehicle theft documentation

A Vehicle Theft claim requires both a police report (`police_report_available = YES`)
and that the police were contacted (`authorities_contacted = Police`). If either is
missing, payment is withheld until the documentation is provided.

## DOC-3 Injury claim documentation

An `injury_claim` above $15,000 requires a police report. If
`police_report_available` is NO or unknown, payment of the injury component is withheld
until a police report or equivalent medical documentation is provided.

## DOC-4 Witnesses

Witness statements are not required. When `witnesses` is 0 on a Multi-vehicle Collision,
the adjuster requests statements from the other drivers involved as a routine step. This
request does not delay payment and is not by itself a reason to investigate the claim.

---

## DEC-1 Possible outcomes

- **Approve:** covered, documentation complete or not required, no fraud indicators.
  Limits are applied when paying: amounts above the deductible, vehicle value or medical
  sub-limit (LIM-1 to LIM-3) are simply not paid. Exceeding a limit is not by itself a reason
  to investigate. Routine steps that do not delay payment (e.g. DOC-4 driver statements) may
  be noted alongside an approval.
- **Request documents:** covered and no fraud indicators, but payment is on hold until the
  insured provides a required document: the written delay explanation (DOC-1, 31–60 days),
  theft documentation (DOC-2) or a police report for a large injury claim (DOC-3). No
  investigation is opened; the claim is paid once the document arrives.
- **Investigate further:** fraud indicators are present, amounts look inflated for the
  incident, or a review rule needs an adjuster (COV-3 new-policy review, LIM-2 appraisal
  when the vehicle claim exceeds ACV by more than 25%).
- **Reject:** not covered (COV-1 or DOC-1 over 60 days), or fraud is established.

A policy rule alone never establishes fraud. Rejection for suspected fraud requires
supporting evidence beyond a documentation gap.
