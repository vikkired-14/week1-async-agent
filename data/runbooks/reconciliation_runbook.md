## Duplicate Idempotency Key During Reconciliation
Error Codes: DUPLICATE_IDEMPOTENCY_KEY, RECON_BATCH_CONFLICT

When an upstream payment processor retries a settlement webhook after a timeout,
the reconciliation worker may reject the replay with DUPLICATE_IDEMPOTENCY_KEY.
Verify whether the original ledger posting already reached SETTLED status.
If settled, mark the duplicate reconciliation event as SKIPPED_DUPLICATE and do
not re-post. Never delete the original idempotency key from the ledger table.

## Gateway Settlement Timeout Recovery
Error Codes: GATEWAY_SETTLEMENT_TIMEOUT, UPSTREAM_503

When card network or bank settlement calls exceed the 15-second SLA, transactions
stall in PENDING_SETTLEMENT. First inspect read-replica lag and upstream status
pages. Query the acquiring bank's status endpoint using the external reference ID
before initiating a replay—blind retries risk double-charging the customer.

## Ledger Balance Drift Investigation
Error Codes: LEDGER_BALANCE_MISMATCH, DOUBLE_ENTRY_IMBALANCE

Daily end-of-day close asserts that sum(debits) equals sum(credits) per currency.
If a mismatch is detected, freeze automated payout sweeps immediately, isolate
the offending journal batch ID, and escalate to Finance Operations with a
reversing journal entry proposal requiring dual human approval.