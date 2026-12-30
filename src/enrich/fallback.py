"""Rule-based fallback enrichment for language and topics.

Used when AI enrichment (Gemini/DziriBERT) is not available for all reviews.
Provides baseline language detection and topic classification using heuristics.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import pandas as pd

logger = logging.getLogger("enrich.fallback")

# TEL sector topic keywords (multilingual: Darija, Arabic, French, English)
TOPIC_KEYWORDS = {
    "network": [
        # English
        "network", "signal", "coverage", "4g", "5g", "3g", "internet", "data",
        "connection", "wifi", "slow", "speed", "outage", "roaming",
        # French
        "reseau", "couverture", "connexion", "debit", "lent", "panne", "itinerance",
        # Arabic/Darija
        "شبكة", "تغطية", "إنترنت", "اتصال", "بطيء",
    ],
    "billing": [
        # English
        "bill", "billing", "charge", "payment", "price", "cost", "fee", "refund",
        "recharge", "credit", "balance", "tariff", "package", "subscription",
        # French
        "facture", "paiement", "prix", "frais", "remboursement",
        "rechargement", "credit", "solde", "tarif", "forfait", "abonnement",
        # Arabic/Darija
        "فاتورة", "دفع", "سعر", "تكلفة", "رسوم", "استرجاع", "شحن",
        "رصيد", "باقة", "اشتراك",
    ],
    "ui_ux": [
        # English
        "app", "interface", "design", "crash", "bug", "freeze", "lag",
        "update", "version", "ui", "ux", "navigation", "menu", "button",
        "screen", "display", "layout",
        # French
        "application", "interface", "design", "plantage", "bug", "gel",
        "mise a jour", "version", "navigation", "menu", "bouton", "ecran",
        # Arabic/Darija
        "تطبيق", "تصميم", "تعطل", "خطأ", "تحديث", "نسخة", "واجهة", "قائمة",
    ],
    "customer_service": [
        # English
        "support", "help", "customer service", "call center", "agent", "reply",
        "response", "complaint", "problem", "issue", "assistance",
        # French
        "support", "aide", "service client", "centre d'appel", "agent",
        "reponse", "plainte", "probleme", "assistance",
        # Arabic/Darija
        "دعم", "مساعدة", "خدمة العملاء", "رد", "مشكلة", "شكوى",
    ],
    "features": [
        # English
        "feature", "function", "option", "feature request", "add", "new",
        "improvement", "enhancement", "capability", "tool",
        # French
        "fonctionnalite", "fonction", "option", "ajouter", "nouveau",
        "amelioration", "outil",
        # Arabic/Darija
        "خاصية", "وظيفة", "إضافة", "جديد", "تحسين",
    ],
    "other": [],
}

# Arabic script detection
ARABIC_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")

# French indicator words
FRENCH_WORDS = re.compile(
    r"\b(le|la|les|un|une|des|et|ou|est|sont|pas|tres|bien|pour|sur|avec|dans|chez|a|du|de|ce|cette|ces|mon|ma|mes|son|sa|ses|notre|votre|leur|quel|quelle|quels|quelles|quoi|comment|pourquoi|quand|ou|qui|que|ne|n|l|d|j|c|qu|m|t|s|nous|vous|ils|elles|je|tu|il|elle|on|y|en)\b",
    re.IGNORECASE,
)

# English indicator words
ENGLISH_WORDS = re.compile(
    r"\b(the|a|an|and|or|is|are|was|were|not|very|good|bad|for|on|with|in|at|to|of|this|that|these|those|my|your|his|her|its|our|their|which|what|how|why|when|where|who|that|i|you|he|she|it|we|they|me|him|her|us|them|be|been|being|have|has|had|do|does|did|will|would|could|should|may|might|must|shall|can|need|want|like|love|hate|app|application|phone|mobile|number|account|password|login|email|message|call|text|time|day|week|month|year|now|today|tomorrow|yesterday|here|there|yes|no|please|thanks|thank|sorry|hello|hi|bye|goodbye)\b",
    re.IGNORECASE,
)


def detect_language(text: str) -> str:
    """Detect language: darija_ar, darija_lat, ar_msa, fr, en."""
    if not text or not text.strip():
        return "other"

    # Check for Arabic script
    if ARABIC_SCRIPT_RE.search(text):
        return "darija_ar"

    # Latin script - check French vs English vs Darija Latin
    french_count = len(FRENCH_WORDS.findall(text))
    english_count = len(ENGLISH_WORDS.findall(text))

    if french_count > english_count:
        return "fr"
    elif english_count > french_count:
        return "en"
    else:
        return "darija_lat"


def classify_topics(text: str) -> list[str]:
    """Classify review text into TEL topics using keyword matching."""
    if not text or not text.strip():
        return ["other"]

    text_lower = text.lower()
    found_topics = []

    for topic, keywords in TOPIC_KEYWORDS.items():
        if topic == "other":
            continue
        for kw in keywords:
            if kw.lower() in text_lower:
                found_topics.append(topic)
                break

    if not found_topics:
        found_topics.append("other")

    return found_topics


def apply_fallback_enrichment(
    df: pd.DataFrame,
    text_column: str = "content",
) -> pd.DataFrame:
    """Apply rule-based language and topic enrichment to a DataFrame."""
    df = df.copy()

    df["language"] = df[text_column].apply(detect_language)
    df["topics"] = df[text_column].apply(classify_topics)
    df["language_confidence"] = 0.7  # Heuristic confidence
    df["topics_confidence"] = 0.7
    df["model"] = "fallback_rule_based"
    df["status"] = "valid"

    return df
