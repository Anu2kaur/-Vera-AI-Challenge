"""
Vera - Magicpin AI Challenge candidate bot.

Run:
    source .venv/bin/activate
    pip install -r requirements.txt
    uvicorn bot:app --host 0.0.0.0 --port 8080

"""

from __future__ import annotations

import re
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict


app = FastAPI(title="Vera - Magicpin AI Assistant", version="1.0.0")
START_TIME = time.time()
LOCK = RLock()

SCOPES = {"category", "merchant", "customer", "trigger"}

# Keyed by (scope, context_id), as specified in the challenge contract.
contexts: dict[tuple[str, str], dict[str, Any]] = {}

# Conversation state is kept for the duration of the judge run.
conversations: dict[str, dict[str, Any]] = {}

# Suppression is keyed by the trigger's explicit suppression_key.
sent_suppressions: set[str] = set()


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def parse_datetime(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (ValueError, TypeError):
        return None


def iso_now() -> str:
    return now_utc().isoformat().replace("+00:00", "Z")


def get_nested(data: Any, *path: str, default: Any = None) -> Any:
    current = data
    for key in path:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
    return default if current is None else current


def first_present(data: dict[str, Any], *paths: str, default: Any = None) -> Any:
    for path in paths:
        value = get_nested(data, *path.split("."))
        if value is not None and value != "" and value != [] and value != {}:
            return value
    return default


def text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, (str, int, float)):
        return str(value).strip()
    return default


def pct(value: Any) -> Optional[float]:
    try:
        return float(value) * 100
    except (TypeError, ValueError):
        return None


def get_context(scope: str, context_id: Optional[str]) -> Optional[dict[str, Any]]:
    if not context_id:
        return None
    record = contexts.get((scope, str(context_id)))
    return record.get("payload") if record else None


def get_owner_name(merchant: dict[str, Any]) -> str:
    identity = merchant.get("identity", {})
    return text(identity.get("owner_first_name")) or text(identity.get("name")) or "there"


def get_business_name(merchant: dict[str, Any]) -> str:
    return text(get_nested(merchant, "identity", "name")) or text(merchant.get("name")) or "your business"


def get_salutation(category: dict[str, Any], merchant: dict[str, Any]) -> str:
    owner = get_owner_name(merchant)
    slug = text(category.get("slug")).lower()
    if slug == "dentists":
        return f"Dr. {owner}" if not owner.lower().startswith("dr.") else owner
    examples = get_nested(category, "voice", "salutation_examples", default=[])
    if examples and isinstance(examples, list):
        first = text(examples[0])
        if "{first_name}" in first:
            return first.replace("{first_name}", owner)
        if first.lower() == "doc":
            return "Doc"
    return owner


def digest_for_trigger(category: dict[str, Any], trigger: dict[str, Any]) -> Optional[dict[str, Any]]:
    payload = trigger.get("payload", {}) if isinstance(trigger.get("payload"), dict) else {}
    digest_id = (
        payload.get("top_item_id")
        or payload.get("digest_item_id")
        or payload.get("item_id")
    )
    digest = category.get("digest", [])
    if not isinstance(digest, list):
        return None
    if digest_id:
        return next((item for item in digest if item.get("id") == digest_id), None)
    return None


def customer_has_consent(customer: dict[str, Any], trigger: dict[str, Any]) -> bool:
    """
    Fail closed for customer-initiated outreach: require explicit opt-in and
    a scope matching the trigger. Consent is not inferred from a saved phone
    number or prior visit.
    """
    consent = customer.get("consent")
    if not isinstance(consent, dict) or not consent.get("opted_in_at"):
        return False

    scopes = consent.get("scope", [])
    if isinstance(scopes, str):
        scopes = [scopes]
    if not isinstance(scopes, list):
        return False

    kind = text(trigger.get("kind")).lower()
    required_by_kind = {
        "recall_due": {"recall_reminders", "appointment_reminders"},
        "trial_followup": {"appointment_reminders", "service_followups"},
        "wedding_package_followup": {"marketing", "service_followups"},
        "customer_lapsed_hard": {"marketing", "winback_messages"},
        "chronic_refill_due": {"refill_reminders", "medication_reminders"},
    }
    required = required_by_kind.get(kind, set())
    return bool(required.intersection({text(item) for item in scopes}))


def customer_name(customer: dict[str, Any]) -> str:
    return (
        text(get_nested(customer, "identity", "name"))
        or text(customer.get("name"))
        or "there"
    )


def compose_customer_message(
    category: dict[str, Any],
    merchant: dict[str, Any],
    customer: dict[str, Any],
    trigger: dict[str, Any],
) -> str:
    payload = trigger.get("payload", {})
    kind = text(trigger.get("kind")).lower()
    name = customer_name(customer)
    business = get_business_name(merchant)
    slots = payload.get("available_slots") or payload.get("next_session_options") or []
    slot = text(slots[0].get("label")) if slots and isinstance(slots[0], dict) else ""

    if kind == "recall_due":
        services = get_nested(customer, "relationship", "services_received", default=[])
        last_service = text(services[-1]) if isinstance(services, list) and services else "your previous service"
        body = f"Hi {name}, a reminder from {business}: it may be time to plan your next visit after {last_service}."
        if slot:
            body += f" One available option is {slot}."
        return body + " Would you like us to check availability?"

    if kind == "wedding_package_followup":
        return (
            f"Hi {name}, following up on your earlier consultation with {business}. "
            "Would you like to discuss the next step in your preparation plan?"
        )

    if kind == "customer_lapsed_hard":
        days = payload.get("days_since_last_visit")
        time_phrase = f" It has been {days} days since your last visit." if isinstance(days, int) else ""
        return (
            f"Hi {name}, we hope you're doing well.{time_phrase} "
            f"If you'd like to return to {business}, we can help you explore a suitable option. "
            "Would you like to hear more?"
        )

    if kind == "trial_followup":
        body = f"Hi {name}, we hope you enjoyed your recent trial at {business}."
        if slot:
            body += f" The next session option is {slot}."
        return body + " Would you like to know more?"

    if kind == "chronic_refill_due":
        return (
            f"Hi {name}, a refill reminder from {business}. "
            "Please check with the pharmacist whether your regular refill is due. "
            "Would you like to confirm availability?"
        )

    return (
        f"Hi {name}, this is {business}. "
        "Would you like assistance with your next visit?"
    )


def compose_merchant_message(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
) -> tuple[str, str, list[str], str]:
    """Return body, template name, template params, rationale."""
    payload = trigger.get("payload", {})
    kind = text(trigger.get("kind")).lower()
    owner = get_salutation(category, merchant)
    business = get_business_name(merchant)
    performance = merchant.get("performance", {})
    subscription = merchant.get("subscription", {})
    signals = merchant.get("signals", [])
    signals = signals if isinstance(signals, list) else []

    digest = digest_for_trigger(category, trigger)
    source = text(digest.get("source")) if digest else ""

    if kind in {"research_digest", "regulation_change", "cde_opportunity"} and digest:
        title = text(digest.get("title"))
        summary = text(digest.get("summary"))
        actionable = text(digest.get("actionable"))
        parts = [f"{owner}, {title}."]
        if summary:
            parts.append(summary)
        if actionable:
            parts.append(f"Practical next step: {actionable}.")
        if source:
            parts.append(f"Source: {source}.")
        if kind == "cde_opportunity":
            credits = payload.get("credits", digest.get("credits"))
            if credits is not None:
                parts.append(f"This opportunity offers {credits} CDE credits.")
        if kind == "regulation_change" and payload.get("deadline_iso"):
            parts.append(f"Deadline: {payload['deadline_iso']}.")
        parts.append("Would you like me to help prepare the next step?")
        return " ".join(parts), f"vera_{kind}_v1", [owner, title, summary], (
            f"Matched {kind} trigger to category digest item {digest.get('id')} and included its source."
        )

    if kind in {"perf_dip", "seasonal_perf_dip"}:
        metric = text(payload.get("metric"), "performance")
        delta = pct(payload.get("delta_pct"))
        if delta is None:
            return "", "", [], "Trigger lacks a valid percentage change; abstaining."
        amount = abs(delta)
        if payload.get("is_expected_seasonal"):
            body = (
                f"{owner}, {metric} are down {amount:.0f}% in the recent period. "
                f"The trigger marks this as an expected seasonal pattern ({text(payload.get('season_note'))}). "
                "Rather than overreacting, would you like to consider a season-appropriate campaign?"
            )
        else:
            window = text(payload.get("window"), "recent period")
            baseline = payload.get("vs_baseline")
            baseline_text = f" The stated baseline is {baseline}." if baseline is not None else ""
            body = (
                f"{owner}, {metric} are down {amount:.0f}% over {window}.{baseline_text} "
                "Would you like me to review the available context and suggest one practical improvement?"
            )
        return body, "vera_performance_v1", [owner, metric, f"{amount:.0f}%"], (
            "Used the trigger's metric, percentage change and seasonal flag without inventing a cause."
        )

    if kind == "renewal_due":
        days = payload.get("days_remaining", subscription.get("days_remaining"))
        plan = text(payload.get("plan"), text(subscription.get("plan"), ""))
        amount = payload.get("renewal_amount")
        amount_text = f" The stated renewal amount is ₹{amount:,}." if isinstance(amount, (int, float)) else ""
        days_text = f"{days} days" if isinstance(days, int) else "soon"
        body = (
            f"{owner}, your {plan} subscription for {business} is due for renewal in {days_text}."
            f"{amount_text} Would you like to review the renewal options?"
        )
        return body, "vera_renewal_v1", [owner, plan, days_text], "Used renewal details from the trigger and merchant subscription."

    if kind == "festival_upcoming":
        festival = text(payload.get("festival"), "upcoming festival")
        return (
            f"{owner}, {festival} is approaching. It may be a useful moment for {business} "
            "to prepare a relevant seasonal offer. Would you like me to draft one campaign idea?"
        ), "vera_seasonal_v1", [owner, festival], "Matched a relevant festival trigger to the merchant."

    if kind == "active_planning_intent":
        topic = text(payload.get("intent_topic"), "your planned initiative").replace("_", " ")
        previous = text(payload.get("merchant_last_message"))
        body = (
            f"{owner}, let's turn your {topic} idea into a concrete plan. "
            "I can outline the audience, offer and first customer-facing draft."
        )
        if previous:
            body += f" You had mentioned: “{previous}”."
        body += " I'll start with a short draft."
        return body, "vera_planning_v1", [owner, topic], "Recognised an active planning intent and advanced toward execution."

    if kind == "winback_eligible":
        days = payload.get("days_since_expiry")
        days_text = f"{days} days ago" if isinstance(days, int) else "earlier"
        return (
            f"{owner}, {business}'s subscription expired {days_text}. "
            "If you're considering returning, I can help review the current options and what has changed since expiry. "
            "Would you like to take a look?"
        ), "vera_winback_v1", [owner, business], "Used the win-back trigger; did not assume an unprovided renewal price."

    if kind == "review_theme_emerged":
        theme = text(payload.get("theme"), "customer feedback").replace("_", " ")
        count = payload.get("occurrences_30d")
        count_text = f"{count} mentions" if isinstance(count, int) else "recent mentions"
        return (
            f"{owner}, recent reviews mention {theme} ({count_text}). "
            "A small operational change may help address the experience behind that feedback. "
            "Would you like to review a practical response?"
        ), "vera_review_theme_v1", [owner, theme], "Used the review theme and occurrence count supplied by the trigger."

    if kind == "milestone_reached":
        current = payload.get("value_now")
        target = payload.get("milestone_value")
        if current is None or target is None:
            return "", "", [], "Milestone trigger is missing current or target value; abstaining."
        return (
            f"{owner}, {business} is close to a review milestone: {current} against a target of {target}. "
            "Would you like a short thank-you message for customers?"
        ), "vera_milestone_v1", [owner, str(current), str(target)], "Celebrated a source-provided milestone without overstating completion."

    if kind == "competitor_opened":
        competitor = text(payload.get("competitor_name"), "A nearby competitor")
        distance = payload.get("distance_km")
        distance_text = f"{distance} km away" if isinstance(distance, (int, float)) else "nearby"
        offer = text(payload.get("their_offer"))
        offer_text = f" Their listed offer is {offer}." if offer else ""
        return (
            f"{owner}, {competitor} has opened {distance_text}.{offer_text} "
            "Rather than matching prices immediately, would you like to review how to differentiate your offer?"
        ), "vera_competitor_v1", [owner, competitor], "Used competitor details from the trigger and avoided recommending an automatic price cut."

    if kind == "gbp_unverified":
        return (
            f"{owner}, {business}'s business profile is marked unverified. "
            f"The trigger lists {text(payload.get('verification_path'), 'the available verification process')} as the verification route. "
            "Would you like a short checklist?"
        ), "vera_profile_verification_v1", [owner, business], "Used the supplied profile verification status and route."

    if kind == "supply_alert":
        molecule = text(payload.get("molecule"), "the affected product")
        batches = payload.get("affected_batches", [])
        batch_text = ", ".join(text(item) for item in batches if text(item))
        if batch_text:
            batch_text = f" The affected batches listed are {batch_text}."
        manufacturer = text(payload.get("manufacturer"))
        manufacturer_text = f" Manufacturer: {manufacturer}." if manufacturer else ""
        return (
            f"{owner}, a supply alert has been raised for {molecule}.{batch_text}{manufacturer_text} "
            "Please verify the official notice and affected stock before taking action. "
            "Would a batch-review checklist help?"
        ), "vera_supply_alert_v1", [owner, molecule], "Surfaced the supplied alert details and directed the pharmacy to verify the official notice."

    if kind == "category_seasonal":
        trends = payload.get("trends", [])
        trend_text = ", ".join(text(item) for item in trends[:3] if text(item))
        if not trend_text:
            return "", "", [], "Seasonal trigger has no trend details; abstaining."
        return (
            f"{owner}, current seasonal category signals include {trend_text}. "
            "Would you like to review whether these trends are relevant to your stock and local demand?"
        ), "vera_category_seasonal_v1", [owner, trend_text], "Used only the seasonal trends supplied by the trigger."

    if kind == "dormant_with_vera":
        days = payload.get("days_since_last_merchant_message")
        days_text = f"{days} days" if isinstance(days, int) else "a while"
        return (
            f"{owner}, it's been {days_text} since our last conversation about {business}. "
            "Is there one business priority you'd like help with this week?"
        ), "vera_reengagement_v1", [owner, business], "Re-engaged a dormant merchant with a low-friction question."

    if kind == "perf_spike":
        metric = text(payload.get("metric"), "engagement")
        delta = pct(payload.get("delta_pct"))
        if delta is None:
            return "", "", [], "Performance-spike trigger lacks a valid percentage; abstaining."
        driver = text(payload.get("likely_driver"))
        driver_text = f" The trigger associates this with {driver.replace('_', ' ')}." if driver else ""
        return (
            f"{owner}, {metric} are up {delta:.0f}% over {text(payload.get('window'), 'the recent period')}."
            f"{driver_text} Would you like to build on this momentum with a follow-up campaign?"
        ), "vera_performance_spike_v1", [owner, metric, f"{delta:.0f}%"], "Acknowledged a positive performance signal and suggested a relevant next step."

    if kind == "curious_ask_due":
        return (
            f"{owner}, which service or business priority would you most like to grow this week? "
            "I can help turn that into a focused customer-engagement idea."
        ), "vera_discovery_v1", [owner], "Asked one focused discovery question as requested by the trigger."

    if kind == "ipl_match_today":
        match = text(payload.get("match"), "today's match")
        city = text(payload.get("city"), text(get_nested(merchant, "identity", "city"), "your city"))
        time_value = text(payload.get("match_time_iso"))
        time_note = f" The listed match time is {time_value}." if time_value else ""
        return (
            f"{owner}, {match} is listed for {city}.{time_note} "
            "Would you like to prepare a match-day offer that fits your restaurant?"
        ), "vera_match_day_v1", [owner, match], "Used the match and location details provided by the trigger."

    # A category-level research trigger with an unexpected kind should not
    # produce a fabricated generic clinical claim.
    if digest:
        title = text(digest.get("title"))
        summary = text(digest.get("summary"))
        source = text(digest.get("source"))
        body = f"{owner}, {title}."
        if summary:
            body += f" {summary}"
        if source:
            body += f" Source: {source}."
        body += " Would you like to review whether this is relevant to your business?"
        return body, "vera_digest_update_v1", [owner, title], "Used the matching category digest item."

    # Use real merchant signals as a restrained fallback.
    if "stale_posts:22d" in signals:
        return (
            f"{owner}, your recent profile activity suggests your posts may need a refresh. "
            "Would you like two post ideas based on your active services?"
        ), "vera_profile_activity_v1", [owner], "Used the merchant's stale-post signal."

    # No meaningful trigger-specific context: choose restraint.
    return "", "", [], "No sufficiently relevant context for a proactive message; abstaining."


def validate_message(body: str, category: dict[str, Any]) -> str:
    """Remove URLs and category-taboo phrases before returning a body."""
    body = re.sub(r"https?://\S+", "", body or "").strip()
    voice = category.get("voice", {}) if isinstance(category.get("voice"), dict) else {}
    taboo = voice.get("vocab_taboo", voice.get("taboos", []))
    for phrase in taboo if isinstance(taboo, list) else []:
        if phrase and phrase.lower() in body.lower():
            # Do not attempt to silently rewrite clinical/compliance claims.
            return ""
    return body


def required_customer_scope(kind: str) -> str:
    mapping = {
        "recall_due": "recall_reminders",
        "trial_followup": "appointment_reminders",
        "wedding_package_followup": "service_followups",
        "customer_lapsed_hard": "marketing",
        "chronic_refill_due": "refill_reminders",
    }
    return mapping.get(kind, "")


# ----------------------------- API models -----------------------------

class ContextRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    scope: str
    context_id: str
    version: int = Field(ge=1)
    payload: dict[str, Any]
    delivered_at: Optional[str] = None


class TickRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: Optional[str] = None
    turn_number: int = Field(ge=1)


# ----------------------------- Endpoints -----------------------------

@app.get("/v1/healthz")
def healthz() -> dict[str, Any]:
    counts = {scope: 0 for scope in SCOPES}
    with LOCK:
        for (scope, _context_id) in contexts:
            counts[scope] += 1
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": counts,
    }


@app.get("/v1/metadata")
def metadata() -> dict[str, Any]:
    # Replace the contact email with a real monitored team email before submission.
    return {
        "team_name": "Vera AI Team",
        "team_members": ["Anudeep Kaur"],
        "model": "deterministic-context-composer-v1",
        "approach": "Context-grounded trigger routing, category-aware composition, and stateful conversation handling",
        "contact_email": "REPLACE_WITH_YOUR_EMAIL",
        "version": "1.0.0",
        "submitted_at": iso_now(),
    }


@app.post("/v1/context")
def receive_context(data: ContextRequest) -> dict[str, Any]:
    if data.scope not in SCOPES:
        raise HTTPException(
            status_code=400,
            detail={"accepted": False, "reason": "invalid_scope", "details": f"scope must be one of {sorted(SCOPES)}"},
        )

    key = (data.scope, data.context_id)
    with LOCK:
        existing = contexts.get(key)
        if existing:
            old_version = existing["version"]
            if data.version < old_version:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "accepted": False,
                        "reason": "stale_version",
                        "current_version": old_version,
                    },
                )
            if data.version == old_version:
                # Idempotent duplicate: do not overwrite or mutate.
                return {
                    "accepted": True,
                    "ack_id": f"ack_{data.context_id}_v{data.version}",
                    "stored_at": existing["stored_at"],
                }

        stored_at = iso_now()
        contexts[key] = {
            "version": data.version,
            "payload": data.payload,
            "stored_at": stored_at,
        }

    return {
        "accepted": True,
        "ack_id": f"ack_{data.context_id}_v{data.version}",
        "stored_at": stored_at,
    }


@app.post("/v1/tick")
def tick(data: TickRequest) -> dict[str, Any]:
    simulated_now = parse_datetime(data.now)
    if simulated_now is None:
        raise HTTPException(status_code=400, detail="now must be a valid ISO-8601 datetime")

    actions: list[dict[str, Any]] = []
    seen_this_tick: set[str] = set()

    # Limit output to the judge's documented maximum of 20 actions per tick.
    for trigger_id in data.available_triggers:
        if len(actions) >= 20:
            break

        trigger = get_context("trigger", trigger_id)
        if not trigger:
            continue

        # The trigger context_id is the key; payload contains the TriggerContext.
        scope = text(trigger.get("scope")).lower()
        if scope not in {"merchant", "customer"}:
            continue

        merchant_id = text(trigger.get("merchant_id"))
        customer_id = text(trigger.get("customer_id")) or None
        if not merchant_id:
            continue

        merchant = get_context("merchant", merchant_id)
        if not merchant:
            continue

        # Validate trigger expiry against simulated time, not machine wall clock.
        expires_at = parse_datetime(trigger.get("expires_at"))
        if expires_at and simulated_now > expires_at:
            continue

        # Category ID is the merchant's category_slug (e.g. dentists).
        category_id = text(merchant.get("category_slug")) or text(
            get_nested(merchant, "identity", "category_slug")
        )
        category = get_context("category", category_id)
        if not category:
            continue

        customer = None
        if scope == "customer":
            if not customer_id:
                continue
            customer = get_context("customer", customer_id)
            if not customer:
                continue

            # Ensure the customer context belongs to this merchant when specified.
            customer_merchant_id = text(customer.get("merchant_id"))
            if customer_merchant_id and customer_merchant_id != merchant_id:
                continue

            # Require explicit consent for the relevant communication purpose.
            if not customer_has_consent(customer, trigger):
                continue

        elif customer_id:
            # Merchant-scoped triggers must not accidentally become customer sends.
            customer_id = None

        suppression_key = text(trigger.get("suppression_key")) or trigger_id
        if suppression_key in sent_suppressions or suppression_key in seen_this_tick:
            continue

        if scope == "customer":
            body = compose_customer_message(category, merchant, customer, trigger)
            template_name = f"vera_customer_{text(trigger.get('kind'), 'message')}_v1"
            template_params = [customer_name(customer), get_business_name(merchant), body]
            rationale = (
                f"Customer-scoped {text(trigger.get('kind'))} trigger; "
                "checked customer-to-merchant association and explicit consent."
            )
            send_as = "merchant_on_behalf"
        else:
            body, template_name, template_params, rationale = compose_merchant_message(
                category, merchant, trigger
            )
            send_as = "vera"

        body = validate_message(body, category)
        if not body:
            continue

        conversation_id = f"conv_{uuid.uuid4().hex[:16]}"
        action = {
            "conversation_id": conversation_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "send_as": send_as,
            "trigger_id": trigger_id,
            "template_name": template_name or "vera_contextual_v1",
            "template_params": template_params,
            "body": body,
            "cta": "open_ended",
            "suppression_key": suppression_key,
            "rationale": rationale,
        }

        actions.append(action)
        seen_this_tick.add(suppression_key)

        with LOCK:
            sent_suppressions.add(suppression_key)
            conversations[conversation_id] = {
                "merchant_id": merchant_id,
                "customer_id": customer_id,
                "trigger_id": trigger_id,
                "trigger_kind": text(trigger.get("kind")),
                "scope": scope,
                "send_as": send_as,
                "category_id": category_id,
                "last_body": body,
                "last_action": "send",
                "turns": [{"role": "vera", "message": body}],
                "auto_reply_count": 0,
                "closed": False,
            }

    return {"actions": actions}


def normalise_message(message: str) -> str:
    return re.sub(r"\s+", " ", message.strip().lower())


def is_stop_request(message: str) -> bool:
    patterns = [
        r"\bstop\b",
        r"\bunsubscribe\b",
        r"\bdo not contact\b",
        r"\bdon't contact\b",
        r"\bstop messaging\b",
        r"\bno more messages\b",
        r"\bleave me alone\b",
    ]
    return any(re.search(pattern, message) for pattern in patterns)


def is_hostile(message: str) -> bool:
    patterns = [
        "useless", "idiot", "stupid", "annoying", "irritating",
        "bothering me", "shut up", "nonsense",
    ]
    return any(term in message for term in patterns)


def is_auto_reply(message: str) -> bool:
    patterns = [
        "thank you for contacting",
        "thanks for contacting",
        "will respond shortly",
        "we will get back to you",
        "currently unavailable",
        "outside our business hours",
        "during business hours",
        "automatic reply",
        "auto-reply",
        "this is an automated message",
        "our working hours",
    ]
    return any(term in message for term in patterns)


def classify_positive_intent(message: str) -> bool:
    # Avoid matching bare "yes"/"ok" inside longer unrelated messages.
    patterns = [
        r"\b(okay|ok),?\s*(let'?s do it|go ahead|proceed)\b",
        r"\blet'?s do it\b",
        r"\bgo ahead\b",
        r"\bplease proceed\b",
        r"\bproceed with it\b",
        r"\byes[, ]+(send|draft|prepare|share|create|make|do)\b",
        r"\b(send|draft|prepare|share|create|make) it\b",
        r"\bsounds good\b",
        r"\bi am interested\b",
        r"\bi'm interested\b",
        r"\bthat works\b",
        r"\bdo that\b",
    ]
    return any(re.search(pattern, message) for pattern in patterns)


def classify_wait(message: str) -> bool:
    patterns = [
        r"\bnot now\b", r"\blater\b", r"\btomorrow\b",
        r"\bnext week\b", r"\bi am busy\b", r"\bi'm busy\b",
        r"\bgive me some time\b", r"\bremind me\b",
    ]
    return any(re.search(pattern, message) for pattern in patterns)


def next_step_for_conversation(state: dict[str, Any]) -> str:
    kind = state.get("trigger_kind", "")
    merchant_id = state.get("merchant_id")
    customer_id = state.get("customer_id")
    merchant = get_context("merchant", merchant_id) or {}
    category = get_context("category", state.get("category_id")) or {}
    owner = get_salutation(category, merchant) if merchant else "there"
    business = get_business_name(merchant) if merchant else "your business"
    trigger = get_context("trigger", state.get("trigger_id")) or {}
    payload = trigger.get("payload", {}) if isinstance(trigger.get("payload"), dict) else {}

    if kind == "research_digest":
        digest = digest_for_trigger(category, trigger)
        title = text(digest.get("title")) if digest else "the research update"
        source = text(digest.get("source")) if digest else ""
        source_part = f" Source: {source}." if source else ""
        return (
            f"Absolutely. Here's the item to review: {title}.{source_part} "
            "I can also turn its practical takeaway into a short patient-education draft for your review."
        )

    if kind == "regulation_change":
        digest = digest_for_trigger(category, trigger)
        actionable = text(digest.get("actionable")) if digest else ""
        return (
            f"I'll outline a compliance review checklist for {business}. "
            f"{actionable} Please verify the final requirements against the official circular before implementation."
        )

    if kind == "active_planning_intent":
        topic = text(payload.get("intent_topic"), "your idea").replace("_", " ")
        return (
            f"Here's a starting plan for {topic}: define the target audience, choose one clear offer, "
            "set the schedule and capacity, then prepare a short listing post. "
            "I can draft the customer-facing copy next."
        )

    if kind == "cde_opportunity":
        digest = digest_for_trigger(category, trigger)
        title = text(digest.get("title")) if digest else "the CDE opportunity"
        return f"Here are the details to review: {title}. Check the organiser's current schedule and eligibility before registering."

    if kind == "renewal_due":
        return "I can summarise the plan, remaining validity and the renewal amount supplied in your account context so you can review them before deciding."

    if kind == "recall_due":
        slots = payload.get("available_slots", [])
        options = ", ".join(text(item.get("label")) for item in slots[:2] if isinstance(item, dict))
        return f"The available appointment options are {options}. Please confirm which, if either, you would prefer." if options else "I can help check appointment availability with the clinic."

    return (
        f"Great. I'll prepare a first draft for {business} using the details already shared. "
        "Please review it before anything is published or sent to customers."
    )


@app.post("/v1/reply")
def reply(data: ReplyRequest) -> dict[str, Any]:
    conversation_id = data.conversation_id
    message = normalise_message(data.message)
    if not message:
        return {"action": "wait", "wait_seconds": 300, "rationale": "Received an empty message; waiting for a meaningful reply."}

    with LOCK:
        state = conversations.get(conversation_id)
        if state is None:
            # The judge may replay a conversation; do not invent its context.
            state = {
                "merchant_id": data.merchant_id,
                "customer_id": data.customer_id,
                "trigger_kind": "",
                "turns": [],
                "auto_reply_count": 0,
                "closed": False,
                "last_body": "",
            }
            conversations[conversation_id] = state

        if state.get("closed"):
            return {"action": "end", "rationale": "Conversation is already closed."}

        state["turns"].append({
            "role": data.from_role,
            "message": data.message,
            "turn_number": data.turn_number,
        })

    if is_stop_request(message):
        with LOCK:
            state["closed"] = True
        return {"action": "end", "rationale": "Recipient explicitly requested no further contact; respecting the request."}

    if is_auto_reply(message):
        with LOCK:
            state["auto_reply_count"] = state.get("auto_reply_count", 0) + 1
            count = state["auto_reply_count"]
        if count >= 4:
            with LOCK:
                state["closed"] = True
            return {"action": "end", "rationale": "Repeated automated replies detected; ending without further messages."}
        wait_seconds = 4 * 60 * 60 if count == 1 else 24 * 60 * 60
        return {
            "action": "wait",
            "wait_seconds": wait_seconds,
            "rationale": "Likely automated business reply; backing off and waiting for a human response.",
        }

    # Reset the auto-reply streak after a human-looking reply.
    with LOCK:
        state["auto_reply_count"] = 0

    if classify_wait(message):
        return {
            "action": "wait",
            "wait_seconds": 24 * 60 * 60,
            "rationale": "Recipient asked to continue later; respecting their timing.",
        }

    if classify_positive_intent(message):
        body = next_step_for_conversation(state)
        return {
            "action": "send",
            "body": body,
            "cta": "open_ended",
            "rationale": "Positive intent detected; moved directly to a concrete next step instead of asking another qualification question.",
        }

    if is_hostile(message):
        return {
            "action": "send",
            "body": "I understand this isn't a good time. I'll keep this brief and won't send repeated follow-ups. If you'd like help with the business engagement topic later, you can tell me.",
            "cta": "open_ended",
            "rationale": "Acknowledged frustration calmly, avoided escalation and left control with the recipient.",
        }

    out_of_scope_patterns = [
        "gst", "tax return", "file my taxes", "personal loan",
        "legal case", "write a legal notice",
    ]
    if any(term in message for term in out_of_scope_patterns):
        return {
            "action": "send",
            "body": "I can't help with tax or legal filing. I can help with your merchant profile, offers, customer engagement and business communications. Is there one of those you'd like to work on?",
            "cta": "open_ended",
            "rationale": "Politely declined an unrelated request and redirected to Vera's merchant-engagement scope.",
        }

    # A plain yes/ok is only treated as acceptance when there is an active
    # prior offer/question from Vera. Do not treat every 'yes' as consent.
    if message in {"yes", "yes please", "ok", "okay", "sure"}:
        last_body = normalise_message(text(state.get("last_body")))
        if any(word in last_body for word in ["would you like", "shall we", "want me to", "should i"]):
            body = next_step_for_conversation(state)
            return {
                "action": "send",
                "body": body,
                "cta": "open_ended",
                "rationale": "Short affirmative reply interpreted in the context of Vera's immediately preceding offer; proceeding with the next step.",
            }

    # Avoid repetitive generic replies; ask a focused question tied to context.
    kind = state.get("trigger_kind", "")
    if kind == "active_planning_intent":
        body = "Which audience should the first draft target: existing customers, new customers, or both?"
    elif kind in {"research_digest", "regulation_change", "cde_opportunity"}:
        body = "Would you prefer a concise summary of the key finding or a practical checklist for your team?"
    else:
        body = "Thanks for clarifying. What outcome would be most useful to you from this: more enquiries, repeat visits, or a stronger business profile?"

    with LOCK:
        state["last_body"] = body
    return {
        "action": "send",
        "body": body,
        "cta": "open_ended",
        "rationale": "Responded to the message with one focused, context-relevant follow-up question.",
    }


@app.post("/v1/teardown")
def teardown() -> dict[str, str]:
    """Optional judge cleanup endpoint: clear all in-memory test data."""
    with LOCK:
        contexts.clear()
        conversations.clear()
        sent_suppressions.clear()
    return {"status": "cleared"}
