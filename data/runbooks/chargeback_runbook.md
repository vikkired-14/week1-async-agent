# Chargeback and Dispute Operations Runbook

## Duplicate Charge Dispute Triage
Error codes: CHARGEBACK_DUPLICATE_DEBIT, DISPUTE_EVIDENCE_REQUIRED, REASON_CODE_4834

Use this procedure when a cardholder files a duplicate-processing dispute after a retried capture or settlement batch conflict.
1. Pull the original authorization and capture ledger entries to confirm whether two settled debits exist on the card network.
2. If only one settlement cleared and the second was a pending auth hold, attach the void confirmation to satisfy DISPUTE_EVIDENCE_REQUIRED under REASON_CODE_4834.
3. If two settled debits occurred, issue an immediate refund on the duplicate transaction and accept the CHARGEBACK_DUPLICATE_DEBIT claim to avoid network arbitration fees.

## Representment Evidence Submission Window
Error codes: REPRESENTMENT_SLA_BREACH, ISSUER_REJECTED_PROOF, DISPUTE_EXPIRED

Card networks enforce strict 7-to-10 day deadlines for submitting merchant representment packets.
1. Verify the dispute cutoff timestamp; any packet uploaded past the deadline triggers REPRESENTMENT_SLA_BREACH and automatic loss via DISPUTE_EXPIRED.
2. If the issuing bank returns ISSUER_REJECTED_PROOF, confirm that delivery tracking, AVS match logs, and signed terms are bundled as a single PDF under 10 MB.
3. Escalate high-value representment failures to the dispute ops queue 24 hours before SLA expiration.

## Fraudulent Card-Not-Present Chargeback Containment
Error codes: FRAUD_CNP_SPIKE, REASON_CODE_10_4, MERCHANT_RISK_HOLD

Follow this runbook when unauthorized card-not-present claims surge for a specific merchant account.
1. Check whether the merchant's monthly fraud ratio crossed 0.9% and triggered FRAUD_CNP_SPIKE under Visa REASON_CODE_10_4.
2. Place an immediate MERCHANT_RISK_HOLD on rolling payout reserves while reviewing 3DS authentication bypass rates.
3. Enforce step-up 3DS verification and block compromised BIN ranges before releasing held funds.
