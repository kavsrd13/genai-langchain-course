"""Generate all synthetic datasets and policy documents for the Northwind Retail course.

Uses a fixed random seed (42) so instructors and students get identical data.
Run from the course root:
    python data/generate_data.py
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

SEED = 42
DATA_DIR = Path(__file__).resolve().parent
POLICIES_DIR = DATA_DIR / "policies"


def generate_messages_spam() -> Path:
    """Create data/messages_spam.csv for M1 spam detection demos and labs."""
    spam_messages = [
        "CONGRATULATIONS! You have been selected to WIN a $1,000 Northwind gift card. Click here to claim now!",
        "FREE iPhone 16 Pro! Limited offer ends tonight. Reply YES to claim your prize.",
        "URGENT: Your bank account has been suspended. Verify your PIN immediately at http://verify-now.example",
        "Make $5,000 a week working from home! No experience needed. Click here to start today.",
        "You have won 2 free VIP concert tickets! Text CLAIM to 88421 within 10 minutes.",
        "Exclusive deal: 90% OFF designer watches! Buy now before stock runs out!",
        "Final notice: Your package delivery failed. Pay $2.99 redelivery fee at http://parcel-fix.example",
        "Get instant loan approval up to $25,000 with zero credit check. Apply now!",
        "Hot singles in your area want to meet tonight! Click to view profiles.",
        "Your crypto wallet requires urgent KYC synchronization to avoid permanent freeze.",
        "Claim your complimentary vacation voucher worth $1,500! Call 1-800-555-0199 now.",
        "Lowest mortgage rates in history! Refinance today and save $600/month guaranteed.",
        "You are today's lucky visitor #1000! Tap to spin the prize wheel.",
        "Earn passive income effortlessly with our AI trading bot. 400% monthly returns!",
        "Act fast! Prescription meds delivered discreetly without a doctor visit.",
        "We noticed suspicious activity on your tax refund. Submit SSN to release funds.",
        "Winner alert: Your mobile number matched our weekly sweepstakes draw!",
        "Double your deposit in 24 hours! Limited VIP slots available.",
        "Complimentary luxury cruise for two—just pay port taxes at link below!",
        "Alert: Your cloud storage is full and files will be deleted. Upgrade via unknown-link.example",
        "Flash giveaway! Forward this message to 5 friends to unlock a $500 reward.",
        "Pre-approved platinum credit card with 0% APR forever. Confirm DOB now.",
        "Lose 20 pounds in 7 days with this miracle berry extract. Order now!",
        "Notice: Unclaimed inheritance funds await your confirmation.",
        "Special insider stock tip guaranteed to 10x by Friday. Join private group!",
        "Your streaming subscription payment failed; update billing at billing-check.example",
        "Free gift waiting at checkout! Complete our 30-second survey to unlock.",
        "Attention homeowner: Government solar grant expires midnight. Register immediately.",
        "Reply STOP or win a bonus mystery box valued at $300!",
        "Exclusive VIP casino bonus: 500 free spins on signup today!",
    ]

    ham_messages = [
        "Hi team, feel free to review the Q3 product roadmap before tomorrow's 10am sync.",
        "Your Northwind Retail order #1042 has shipped and is expected to arrive tomorrow.",
        "Hey Sarah, are we still meeting for lunch at 12:30 near the office?",
        "Reminder: Our dentist appointment is scheduled for Thursday at 3:00 PM.",
        "Thanks for sending the invoice! Finance confirmed payment was processed this morning.",
        "Can you please share the link to the updated onboarding slides?",
        "Northwind Retail: Your return for order #1039 has been received. Refund issued in 3-5 days.",
        "Happy birthday, Dad! Hope you have a wonderful dinner tonight.",
        "The server maintenance window is Sunday 2:00 AM - 4:00 AM UTC; no action needed.",
        "Could you pick up milk and coffee beans on your way home?",
        "We offer a 30-day return window on all Northwind electronics with your receipt.",
        "Great job on the presentation today! The client loved the live demo.",
        "Your library book 'Designing Data-Intensive Applications' is due back on Friday.",
        "Meeting notes and action items from the engineering standup are attached.",
        "Hi Alex, I updated the pricing table in the spreadsheet. Let me know if it looks right.",
        "Flight UA412 is on time and departing from Gate B14 at 5:45 PM.",
        "Please remember to submit your quarterly travel expenses by Friday afternoon.",
        "Thank you for contacting Northwind Support. Ticket #T-104 is assigned to Priya.",
        "Mom called to ask if we are hosting Thanksgiving dinner this year.",
        "Here is the Python notebook from today's LangChain workshop—enjoy!",
        "Your two-factor authentication code is 492817. Do not share it with anyone.",
        "Let's grab coffee after the gym if you're free around 6 PM.",
        "The warranty replacement keyboard will ship via Express Courier tomorrow morning.",
        "Our annual company town hall starts in 15 minutes in Main Auditorium B.",
        "I left the spare house keys under the blue flower pot by the side door.",
        "Can you double-check whether order #1045 includes the USB-C charging cable?",
        "Congrats on finishing the marathon! How are your legs feeling today?",
        "Weather forecast says heavy rain tonight, so bring an umbrella.",
        "The pull request passed all 42 pytest checks and is ready for review.",
        "See you at the Northwind customer workshop on Wednesday morning!",
    ]

    rows = [{"text": msg, "label": "spam"} for msg in spam_messages] + [
        {"text": msg, "label": "ham"} for msg in ham_messages
    ]
    rng = random.Random(SEED)
    rng.shuffle(rows)

    out_path = DATA_DIR / "messages_spam.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "text", "label"])
        writer.writeheader()
        for idx, row in enumerate(rows, start=1):
            writer.writerow({"id": f"MSG-{idx:03d}", "text": row["text"], "label": row["label"]})
    return out_path


def generate_customer_churn() -> Path:
    """Create data/customer_churn.csv (300 rows) for M2 supervised/unsupervised/lifecycle demos."""
    rng = np.random.default_rng(SEED)
    n = 300

    tenure_months = rng.integers(1, 61, size=n)
    monthly_spend = np.round(rng.normal(loc=110.0, scale=45.0, size=n).clip(15.0, 320.0), 2)
    support_tickets = rng.poisson(lam=1.8, size=n).clip(0, 10)
    days_since_last_order = rng.integers(1, 120, size=n)
    loyalty_member = rng.choice([0, 1], size=n, p=[0.45, 0.55])

    # Underlying churn probability driven by low tenure, many tickets, inactivity, non-loyalty
    logit = (
        -0.6
        - 0.045 * tenure_months
        + 0.48 * support_tickets
        + 0.025 * days_since_last_order
        - 0.008 * monthly_spend
        - 0.75 * loyalty_member
        + rng.normal(0, 0.35, size=n)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churned = (prob > 0.5).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:04d}" for i in range(1, n + 1)],
            "tenure_months": tenure_months,
            "monthly_spend": monthly_spend,
            "support_tickets": support_tickets,
            "days_since_last_order": days_since_last_order,
            "loyalty_member": loyalty_member,
            "churned": churned,
        }
    )
    out_path = DATA_DIR / "customer_churn.csv"
    df.to_csv(out_path, index=False)
    return out_path


def generate_support_tickets() -> Path:
    """Create data/support_tickets.csv (~50 synthetic Northwind Retail support tickets)."""
    rng = random.Random(SEED)
    first_names = ["Maya", "Liam", "Priya", "Noah", "Elena", "Marcus", "Chloe", "Ethan", "Zara", "Daniel"]
    channels = ["Email", "Web Chat", "Phone", "Mobile App"]

    templates = [
        ("Billing", "High", "Charged twice for order #{oid}", "I checked my credit card statement today and noticed two identical charges for order #{oid}. Please refund the duplicate charge."),
        ("Billing", "Medium", "Invoice needed for order #{oid}", "Can you email me an itemized PDF invoice for order #{oid} for my company expense report?"),
        ("Shipping", "Medium", "Where is order #{oid}?", "Order #{oid} was supposed to arrive yesterday, and the tracking page hasn't updated in 48 hours. When will it arrive?"),
        ("Shipping", "High", "Delivered to wrong address", "Tracking shows order #{oid} was delivered, but nothing is on my porch. Can you check with the carrier?"),
        ("Returns & Warranty", "High", "Damaged item in order #{oid}", "My Northwind wireless speaker in order #{oid} arrived with a cracked casing and won't power on. How do I return it for a replacement?"),
        ("Returns & Warranty", "Low", "How do I start a return?", "I bought headphones in order #{oid} 10 days ago and want to return them for a refund. Do I pay return shipping?"),
        ("Account", "Medium", "Locked out of Northwind account", "I reset my password twice but still cannot log in to view order #{oid}. Please help unlock my account."),
        ("Account", "Low", "Update loyalty email address", "I changed my email address and want to link my previous purchases like order #{oid} to my loyalty profile."),
        ("General", "Low", "Question about warranty coverage", "Does the 1-year warranty cover accidental water spills on the Northwind mechanical keyboard?"),
        ("Billing", "High", "Promo code not applied on #{oid}", "I entered promo code SAVE15 at checkout for order #{oid}, but I was billed the full amount of $120."),
    ]

    rows = []
    for idx in range(1, 51):
        cat, prio, subj_t, body_t = templates[(idx - 1) % len(templates)]
        oid = 1030 + (idx % 20)
        name = first_names[(idx - 1) % len(first_names)]
        rows.append(
            {
                "ticket_id": f"T-{1000 + idx}",
                "customer_name": name,
                "order_id": str(oid),
                "subject": subj_t.format(oid=oid),
                "body": body_t.format(oid=oid),
                "category": cat,
                "priority": prio,
                "channel": rng.choice(channels),
            }
        )

    out_path = DATA_DIR / "support_tickets.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["ticket_id", "customer_name", "order_id", "subject", "body", "category", "priority", "channel"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def generate_orders_json() -> Path:
    """Create data/orders.json for M6 tool-calling agent demos and labs."""
    orders = [
        {
            "order_id": "1042",
            "customer_name": "Maya Patel",
            "items": [
                {"sku": "NW-SPK-01", "name": "Northwind Studio Bluetooth Speaker", "qty": 1, "price": 120.00},
                {"sku": "NW-CBL-03", "name": "Braided USB-C Cable (2m)", "qty": 1, "price": 18.00},
            ],
            "total_amount": 138.00,
            "order_date": "2026-12-22",
            "status": "In Transit",
            "carrier": "Northwind Express",
            "tracking_number": "NWE-88421042",
            "estimated_delivery": "2026-12-28",
            "delivered_date": None,
        },
        {
            "order_id": "1043",
            "customer_name": "Liam Chen",
            "items": [
                {"sku": "NW-KBD-09", "name": "Northwind Tactile Mechanical Keyboard", "qty": 1, "price": 149.00}
            ],
            "total_amount": 149.00,
            "order_date": "2026-12-12",
            "status": "Delivered",
            "carrier": "UPS Ground",
            "tracking_number": "1Z999AA1012345",
            "estimated_delivery": "2026-12-16",
            "delivered_date": "2026-12-15",
        },
        {
            "order_id": "1044",
            "customer_name": "Priya Nair",
            "items": [
                {"sku": "NW-HD-04", "name": "Northwind Noise-Canceling Headphones", "qty": 1, "price": 220.00}
            ],
            "total_amount": 220.00,
            "order_date": "2026-12-24",
            "status": "Processing",
            "carrier": "Northwind Express",
            "tracking_number": "PENDING",
            "estimated_delivery": "2026-12-30",
            "delivered_date": None,
        },
        {
            "order_id": "1045",
            "customer_name": "Noah Brooks",
            "items": [
                {"sku": "NW-MON-27", "name": "Northwind 27-inch 4K USB-C Monitor", "qty": 1, "price": 399.00}
            ],
            "total_amount": 399.00,
            "order_date": "2026-11-10",
            "status": "Delivered",
            "carrier": "FedEx Home",
            "tracking_number": "FX-7710923",
            "estimated_delivery": "2026-11-15",
            "delivered_date": "2026-11-14",
        },
        {
            "order_id": "1046",
            "customer_name": "Elena Rostova",
            "items": [
                {"sku": "NW-MSE-02", "name": "Northwind Ergonomic Wireless Mouse", "qty": 2, "price": 45.00}
            ],
            "total_amount": 90.00,
            "order_date": "2026-12-20",
            "status": "Delayed - Weather Hold",
            "carrier": "Northwind Express",
            "tracking_number": "NWE-88421046",
            "estimated_delivery": "2026-12-29",
            "delivered_date": None,
        },
        {
            "order_id": "1047",
            "customer_name": "Marcus Vance",
            "items": [
                {"sku": "NW-DOCK-1", "name": "Northwind Thunderbolt 4 Dock", "qty": 1, "price": 185.00}
            ],
            "total_amount": 185.00,
            "order_date": "2026-12-18",
            "status": "Return Initiated",
            "carrier": "UPS Ground",
            "tracking_number": "1Z999AA1099881",
            "estimated_delivery": "2026-12-21",
            "delivered_date": "2026-12-21",
        },
    ]
    out_path = DATA_DIR / "orders.json"
    out_path.write_text(json.dumps({"orders": orders}, indent=2), encoding="utf-8")
    return out_path


def _write_policy_pdf(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    """Render a clean, readable synthetic policy PDF using ReportLab."""
    doc = SimpleDocTemplate(str(path), pagesize=LETTER, title=title)
    styles = getSampleStyleSheet()
    story = [
        Paragraph(f"Northwind Retail — {title}", styles["Title"]),
        Spacer(1, 12),
    ]
    for heading, body in sections:
        story.append(Paragraph(heading, styles["Heading2"]))
        story.append(Paragraph(body, styles["BodyText"]))
        story.append(Spacer(1, 10))
    doc.build(story)


def generate_policies() -> list[Path]:
    """Create 7 synthetic Northwind Retail policy docs (mix of Markdown and PDF) in data/policies/."""
    POLICIES_DIR.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    md_docs: dict[str, str] = {
        "returns_policy.md": """# Northwind Retail — Returns & Refunds Policy (POL-RET-01)

## 1. 30-Day Standard Return Window
Customers may return most unused items in original packaging within **30 calendar days** of delivery for a full refund to the original payment method. A valid order number or receipt is required.

## 2. Return Shipping & Restocking Fees
- **Damaged, defective, or wrong item:** Return shipping is **free** via a prepaid Northwind label, and 100% of the purchase price (including original shipping) is refunded.
- **Change of mind (within 30 days):** A flat **$8.00 return shipping fee** is deducted from the refund unless the customer holds Northwind Gold Loyalty status (free returns).
- **Opened software or digital gift cards:** Non-refundable once redeemed or unsealed.

## 3. Late Returns & Exchanges
Items returned between **31 and 45 days** after delivery are eligible only for Northwind Store Credit minus a 15% restocking fee. Returns after 45 days cannot be accepted unless covered by warranty.

## 4. Refund Processing Time
Once our warehouse receives and inspects the returned package, refunds are issued within **3 to 5 business days**. Credit card statements may take up to 2 additional billing cycles depending on your bank.
""",
        "shipping_policy.md": """# Northwind Retail — Shipping & Delivery Policy (POL-SHP-02)

## 1. Domestic Shipping Tiers
- **Standard Shipping (3–5 business days):** **$6.99** flat rate, or **FREE on orders of $50.00 or more** before tax.
- **Express Shipping (1–2 business days):** **$14.99** flat rate for orders placed before 2:00 PM local warehouse time.
- **Same-Day Courier (Select Metro Areas):** **$24.99** for eligible orders placed before 11:00 AM.

## 2. Order Processing & Cutoffs
Orders are processed Monday through Friday (excluding federal holidays). Orders placed after 2:00 PM ship on the next business day.

## 3. Delayed or Missing Packages
If a package shows no carrier scan for more than **48 hours** past its estimated delivery date, contact HelpDesk with your order ID. Northwind Retail will open a carrier trace and either reship or refund lost packages after **5 business days** of investigation.

## 4. International Shipping
Northwind currently ships to the US, Canada, and the UK. Customs duties and VAT are calculated at checkout.
""",
        "hr_leave_policy.md": """# Northwind Retail — Employee HR Leave & Time Off Policy (POL-HR-05)

## 1. Paid Time Off (PTO)
Full-time Northwind Retail employees accrue **20 days (160 hours)** of Paid Time Off per calendar year, accrued biweekly. Up to **5 unused PTO days** may roll over into the next calendar year.

## 2. Sick & Wellness Leave
Employees receive **10 paid sick days** per year for personal illness, medical appointments, or caring for an immediate family member. No rollover applies to sick days.

## 3. Parental Leave
Primary and secondary caregivers are eligible for **12 weeks of 100% paid parental leave** following birth, adoption, or foster placement after 90 days of employment.

## 4. Public Holidays & Floating Holidays
Northwind observes **10 paid public holidays** annually plus **2 personal floating holidays** that employees can schedule with manager approval at least 5 business days in advance.
""",
        "loyalty_rewards_policy.md": """# Northwind Retail — Loyalty & Rewards Program Policy (POL-LOY-07)

## 1. Membership Tiers
- **Silver Tier (Free):** Earn **1 point per $1 spent**; birthday $10 credit.
- **Gold Tier ($500+ annual spend):** Earn **2 points per $1 spent**, **free return shipping** on all eligible returns, and priority HelpDesk queue access.

## 2. Redeeming Points
Every **100 points equals $5.00** in Northwind Rewards credit. Points expire after **12 months of account inactivity**.
""",
    }

    for filename, content in md_docs.items():
        path = POLICIES_DIR / filename
        path.write_text(content.strip() + "\n", encoding="utf-8")
        created.append(path)

    pdf_docs: list[tuple[str, str, list[tuple[str, str]]]] = [
        (
            "warranty_policy.pdf",
            "Hardware & Electronics Warranty Policy (POL-WAR-03)",
            [
                (
                    "1. Standard 1-Year Limited Warranty",
                    "All Northwind-branded electronics (speakers, keyboards, headphones, monitors, and docks) include a 1-year limited manufacturer warranty starting on the delivery date. This covers hardware defects in materials and workmanship under normal use.",
                ),
                (
                    "2. What Is Not Covered",
                    "The limited warranty does not cover accidental drops, liquid spills, unauthorized repairs, cosmetic scratches, or normal battery wear beyond 12 months. Customers seeking spill or drop coverage may purchase Northwind Care+ within 14 days of purchase.",
                ),
                (
                    "3. Warranty Claim Process",
                    "To file a warranty claim, provide your order ID and serial number to Northwind HelpDesk. Approved claims receive a prepaid shipping label and a repaired or replacement unit within 7 business days.",
                ),
            ],
        ),
        (
            "privacy_policy.pdf",
            "Customer Data & Privacy Policy (POL-PRV-04)",
            [
                (
                    "1. Data Collection & Encryption",
                    "Northwind Retail collects only the contact, shipping, and payment token details necessary to fulfill orders and provide support. All customer personal data is encrypted at rest using AES-256 and in transit via TLS 1.3.",
                ),
                (
                    "2. Zero Data Selling Guarantee",
                    "Northwind Retail never sells, rents, or trades customer personal information or purchase history to third-party data brokers or advertisers.",
                ),
                (
                    "3. Access, Export & Deletion Rights",
                    "Customers may request a copy of their stored personal data or request complete account deletion at privacy@northwindretail.example. Verified deletion requests are completed within 30 calendar days.",
                ),
            ],
        ),
        (
            "it_security_policy.pdf",
            "Corporate IT & Information Security Policy (POL-SEC-06)",
            [
                (
                    "1. Passwords & Multi-Factor Authentication (MFA)",
                    "All employees and contractors must use passwords of at least 14 characters managed in the approved password vault. Hardware or app-based Multi-Factor Authentication (MFA) is mandatory for email, cloud consoles, and internal HelpDesk tools.",
                ),
                (
                    "2. Customer Data Handling in AI Tools",
                    "Employees must never paste raw customer credit card numbers, government IDs, or unredacted PII into unapproved public AI websites. Only approved enterprise LLM endpoints configured via Northwind's internal gateway may process ticket text.",
                ),
                (
                    "3. Incident Reporting",
                    "Suspected phishing emails, lost laptops, or credential leaks must be reported to security@northwindretail.example within 1 hour of discovery.",
                ),
            ],
        ),
    ]

    for filename, title, sections in pdf_docs:
        path = POLICIES_DIR / filename
        _write_policy_pdf(path, title, sections)
        created.append(path)

    return created


def main() -> None:
    p1 = generate_messages_spam()
    p2 = generate_customer_churn()
    p3 = generate_support_tickets()
    p4 = generate_orders_json()
    p5 = generate_policies()
    print(f"Generated: {p1.name}, {p2.name}, {p3.name}, {p4.name}, and {len(p5)} policy docs in {POLICIES_DIR}")


if __name__ == "__main__":
    main()
