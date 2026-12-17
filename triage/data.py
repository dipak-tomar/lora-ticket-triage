"""Synthetic support-ticket data for the LoRA triage demo.

Each ticket is free text; the target is a small JSON object:
    {"category": ..., "priority": ..., "product": ...}

Everything is generated from templates with a seeded RNG, so runs are
reproducible. Evaluation uses templates the model never sees in training, so
the score measures generalisation to new phrasing, not memorisation.
"""
from __future__ import annotations

import json
import random

CATEGORIES = ["billing", "bug", "feature_request", "account_access", "shipping"]
PRIORITIES = ["low", "medium", "high", "urgent"]
PRODUCTS = ["Atlas CRM", "Pulse Analytics", "Nimbus Storage", "Relay Chat", "Forge CI"]

# (category -> list of sentence templates). {p} is the product name.
SUBJECTS = {
    "billing": [
        "I was charged twice for {p} this month.",
        "My invoice for {p} shows the wrong amount.",
        "Please refund the last payment for {p}.",
        "The {p} subscription renewed even though I cancelled it.",
        "I need a GST invoice for my {p} plan.",
        "My card was declined when upgrading {p}.",
        "Why is there an unexpected line item on my {p} bill?",
        "The discount code was not applied to my {p} order.",
        "Please update the billing address on my {p} account.",
        "I was billed in USD but my {p} plan is in INR.",
    ],
    "bug": [
        "{p} crashes every time I open the dashboard.",
        "Exporting a report in {p} gives a blank file.",
        "The save button in {p} does nothing.",
        "{p} shows a 500 error after the latest update.",
        "Search in {p} returns results from the wrong workspace.",
        "Notifications from {p} arrive twice.",
        "Uploading a file to {p} fails with a timeout.",
        "The {p} mobile app freezes on the home screen.",
        "Filters in {p} reset every time I switch tabs.",
        "{p} is sending emails with broken links.",
    ],
    "feature_request": [
        "Could {p} support dark mode?",
        "It would be great if {p} had a bulk import option.",
        "Please add SSO login to {p}.",
        "We would love an API webhook for {p} events.",
        "Can {p} get a mobile widget for quick access?",
        "Please add CSV scheduling to {p}.",
        "Would you consider adding a Slack integration to {p}?",
        "Please let {p} export data as Parquet.",
        "We need role-based permissions in {p}.",
        "Can {p} remember my last used view?",
    ],
    "account_access": [
        "I cannot log in to {p}; the password reset email never arrives.",
        "My {p} account is locked after too many attempts.",
        "Two-factor codes for {p} are rejected.",
        "I need to change the owner email on my {p} workspace.",
        "A teammate lost access to {p} after we changed roles.",
        "I was logged out of {p} and the magic link has expired.",
        "I never received the verification email for {p}.",
        "My {p} login says the account does not exist.",
        "Please remove a former employee from our {p} workspace.",
        "The SSO redirect for {p} loops forever.",
    ],
    "shipping": [
        "The {p} hardware kit has not arrived after two weeks.",
        "Tracking for my {p} order has not updated in days.",
        "My {p} package arrived damaged.",
        "The {p} order shipped to my old address.",
        "I received the wrong item with my {p} order.",
        "Customs is holding my {p} parcel; what documents do you need?",
        "My {p} starter kit is stuck at the courier depot.",
        "The delivery for {p} was marked complete but nothing arrived.",
        "Please reroute my {p} shipment to the office.",
        "The {p} box was missing the power adapter.",
    ],
}

# Templates held out of training (used for evaluation only).
HELD_OUT = {
    "billing": ["Why does {p} bill me more than the price on your site?", "The {p} charge on my statement does not match my plan.", "Can you explain the extra fee I paid for {p}?"],
    "bug": ["Every attachment I upload to {p} disappears after a refresh.", "After the update, {p} throws an error whenever I click Reports.", "Some of my data in {p} is missing since yesterday."],
    "feature_request": ["Is there a plan for {p} to offer an offline mode?", "I wish {p} could sync with Google Calendar.", "Any chance {p} will add keyboard shortcuts?"],
    "account_access": ["{p} keeps telling me my session is invalid when I sign in.", "I am locked out of {p} and the recovery code does nothing.", "{p} will not accept my new password."],
    "shipping": ["Still waiting on the {p} delivery that was promised last week.", "The courier says my {p} parcel was delivered but I never got it.", "When will the {p} replacement unit be dispatched?"],
}

# priority -> phrases that signal it
PRIORITY_CUES = {
    "urgent": ["This is blocking our whole team and production is down.", "Urgent: our customers are affected right now.", "Critical outage, we need help immediately.", "ASAP please, nothing works for anyone."],
    "high": ["We have a deadline tomorrow, please prioritise this.", "This is affecting several users on my team.", "A client demo depends on this, so please be quick.", "Several people are stuck because of this."],
    "medium": ["It is affecting my work, but I found a workaround.", "Please look into it this week.", "Annoying but not blocking me.", "Would like this fixed in the next few days."],
    "low": ["No rush at all, whenever you get a chance.", "Just a minor thing, nothing urgent.", "Only mentioning it for the record, low priority.", "Not important, handle it when the queue is quiet."],
}
HELD_OUT_CUES = {
    "urgent": ["Everything has stopped and we are losing money by the minute."],
    "high": ["Our release is tomorrow and this is in the way."],
    "medium": ["Slowing me down a little, can wait a few days."],
    "low": ["Purely cosmetic, so take your time."],
}

OPENERS = ["Hi,", "Hello team,", "Hey,", "", "Good morning,"]
CLOSERS = ["Thanks.", "Regards, Sam", "Thank you!", "", "Cheers"]


def _make(rng: random.Random, subjects: dict, cues: dict) -> dict:
    category = rng.choice(CATEGORIES)
    priority = rng.choice(PRIORITIES)
    product = rng.choice(PRODUCTS)
    parts = [rng.choice(OPENERS), rng.choice(subjects[category]).format(p=product), rng.choice(cues[priority]), rng.choice(CLOSERS)]
    text = " ".join(p for p in parts if p)
    return {"text": text, "label": {"category": category, "priority": priority, "product": product}}


def build(n_train: int = 600, n_eval: int = 100, seed: int = 7) -> tuple[list, list]:
    rng = random.Random(seed)
    train = [_make(rng, SUBJECTS, PRIORITY_CUES) for _ in range(n_train)]
    evalset = [_make(rng, HELD_OUT, HELD_OUT_CUES) for _ in range(n_eval)]
    return train, evalset


def prompt(text: str) -> str:
    return (
        "Classify the support ticket. Reply with JSON only, keys: category, priority, product.\n"
        f"Ticket: {text}\nJSON:"
    )


def target(label: dict) -> str:
    return " " + json.dumps(label, separators=(",", ":"))
