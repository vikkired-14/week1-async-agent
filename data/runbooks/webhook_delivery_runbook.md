# Webhook Delivery and Event Replay Runbook

## Webhook Signature Verification Failures
Error codes: WEBHOOK_INVALID_HMAC, SIGNING_SECRET_ROTATED, ERR_401_WEBHOOK_AUTH

Use this procedure when a merchant integration rejects payment event notifications with HTTP 401 authentication errors.
1. Check whether the webhook signing key was recently rotated (SIGNING_SECRET_ROTATED) and confirm the merchant is reading the active HMAC-SHA256 header.
2. Verify the merchant verifies the signature against the raw request body bytes before JSON parsing; re-serialized payloads cause WEBHOOK_INVALID_HMAC and ERR_401_WEBHOOK_AUTH.
3. Re-enable dual-secret grace period signing for 24 hours while the merchant deploys the updated key.

## Merchant Endpoint Timeout and Dead-Letter Queue Replay
Error codes: WEBHOOK_DELIVERY_TIMEOUT, DLQ_MAX_RETRIES_EXCEEDED, WEBHOOK_504_MERCHANT

Use this procedure when outbound payment notifications fail because a merchant's receiving server is slow or unreachable.
1. Inspect delivery latency metrics; responses taking longer than 10 seconds trigger WEBHOOK_DELIVERY_TIMEOUT or WEBHOOK_504_MERCHANT.
2. Once exponential backoff exhausts all attempts, events move to the dead-letter queue with DLQ_MAX_RETRIES_EXCEEDED.
3. Confirm the merchant endpoint returns HTTP 200 within 2 seconds before initiating a rate-limited DLQ replay batch.

## Out-of-Order Webhook Event Replay Handling
Error codes: WEBHOOK_STALE_EVENT, STATE_TRANSITION_REJECTED, OUT_OF_ORDER_DELIVERY

Follow this runbook when network retries or DLQ replays deliver older payment lifecycle events after newer states have already been processed.
1. Compare the event sequence timestamp against the merchant's latest applied version; older payloads should be acknowledged and dropped as WEBHOOK_STALE_EVENT.
2. If an integration throws STATE_TRANSITION_REJECTED (for example, receiving `payment.authorized` after `payment.captured`), verify idempotent state-machine guards are enabled.
3. Log OUT_OF_ORDER_DELIVERY alerts and instruct the merchant to fetch authoritative payment state from the status API rather than trusting raw arrival order.
