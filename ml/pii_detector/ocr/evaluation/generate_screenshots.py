"""Generate fictional browser screenshots with planted PII and a ground-truth file.

Every PII value is wrapped in <span data-pii="TYPE" data-id="..."> so the real
on-screen bounding box is read back from the browser. Nothing here uses real
personal data: all names, emails, phones and card numbers are invented.

Usage:
    python generate_screenshots.py            # writes screenshots/ + ground_truth.json
    python generate_screenshots.py --seed 7   # different fake values
"""
import argparse
import json
import random
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
SHOTS = HERE / "screenshots"

FIRST = ["Aarav", "Meera", "Rohan", "Isha", "Kabir", "Ananya", "Vikram", "Diya", "Arjun", "Nisha"]
LAST = ["Sharma", "Iyer", "Menon", "Kapoor", "Reddy", "Nair", "Bose", "Patel", "Das", "Joshi"]
STREETS = ["12 MG Road", "48 Lake View Lane", "7 Residency Cross", "203 Park Street", "91 Temple Avenue"]
CITIES = ["Bengaluru 560001", "Mysuru 570001", "Chennai 600001", "Pune 411001", "Hyderabad 500001"]
DOMAINS = ["example.com", "mailtest.org", "demo-mail.net"]


def fake_person(rng):
    first, last = rng.choice(FIRST), rng.choice(LAST)
    return {
        "NAME": f"{first} {last}",
        "EMAIL": f"{first.lower()}.{last.lower()}{rng.randint(1, 99)}@{rng.choice(DOMAINS)}",
        # five formats: plain, +91 spaced, hyphenated, bare 10-digit, grouped
        "PHONE": rng.choice([
            f"9{rng.randint(100000000, 999999999)}",
            f"+91 9{rng.randint(1000, 9999)} {rng.randint(10000, 99999)}",
            f"98{rng.randint(10, 99)}-{rng.randint(100, 999)}-{rng.randint(100, 999)}",
            f"8{rng.randint(100000000, 999999999)}",
            f"+91-7{rng.randint(100000000, 999999999)}",
        ]),
        # 4111-style test numbers in plain and grouped formats
        "CARD": rng.choice([
            "4111 1111 1111 1111", "5555-5555-5555-4444", "4242424242424242", "3782 822463 10005",
        ]),
        "ADDRESS": f"{rng.choice(STREETS)}, {rng.choice(CITIES)}",
    }


def pii(kind, value, pid):
    return f'<span data-pii="{kind}" data-id="{pid}">{value}</span>'


# Each template: (name, builder(person, ids) -> html body, options)
def t_checkout(p):
    return f"""
    <h2>Checkout</h2>
    <div class=row><label>Full name</label><div class=field>{pii('NAME', p['NAME'], 'n1')}</div></div>
    <div class=row><label>Email</label><div class=field>{pii('EMAIL', p['EMAIL'], 'e1')}</div></div>
    <div class=row><label>Phone</label><div class=field>{pii('PHONE', p['PHONE'], 'p1')}</div></div>
    <div class=row><label>Card number</label><div class=field>{pii('CARD', p['CARD'], 'c1')}</div></div>
    <div class=row><label>Shipping address</label><div class=field>{pii('ADDRESS', p['ADDRESS'], 'a1')}</div></div>
    <button>Place order</button> <button class=ghost>Cancel</button>"""


def t_profile(p):
    return f"""
    <h2>Account settings</h2>
    <p>Signed in as {pii('EMAIL', p['EMAIL'], 'e1')}</p>
    <table><tr><th>Field</th><th>Value</th></tr>
    <tr><td>Name</td><td>{pii('NAME', p['NAME'], 'n1')}</td></tr>
    <tr><td>Mobile</td><td>{pii('PHONE', p['PHONE'], 'p1')}</td></tr>
    <tr><td>Address</td><td>{pii('ADDRESS', p['ADDRESS'], 'a1')}</td></tr></table>
    <button>Save changes</button>"""


def t_inbox(p):
    # a second fake sender; seeded from the person's name so output is reproducible across runs
    q = fake_person(random.Random(sum(map(ord, p['NAME']))))
    return f"""
    <h2>Inbox (3)</h2>
    <div class=mail><b>{pii('NAME', q['NAME'], 'n1')}</b> &lt;{pii('EMAIL', q['EMAIL'], 'e1')}&gt;<br>
    Re: your delivery - please call me on {pii('PHONE', q['PHONE'], 'p1')} before 6pm.</div>
    <div class=mail><b>Shop Support</b><br>Your order has shipped. Track it from the orders page.</div>
    <div class=mail><b>Newsletter</b><br>Ten tips for faster mornings. Unsubscribe any time.</div>"""


def t_invoice(p):
    return f"""
    <h2>Invoice #20481</h2>
    <p>Billed to: {pii('NAME', p['NAME'], 'n1')}<br>{pii('ADDRESS', p['ADDRESS'], 'a1')}</p>
    <p>Paid with card {pii('CARD', p['CARD'], 'c1')}</p>
    <table><tr><th>Item</th><th>Qty</th><th>Price</th></tr>
    <tr><td>Notebook</td><td>2</td><td>240.00</td></tr>
    <tr><td>Pen set</td><td>1</td><td>120.00</td></tr></table>
    <p>Questions? Write to {pii('EMAIL', p['EMAIL'], 'e1')}</p>"""


def t_article(p):
    return f"""
    <h2>Ten tips for a quieter commute</h2>
    <p>Commuting does not have to be stressful. Plan your route the night before, keep a book handy,
    and leave a few minutes early so you are never rushing.</p>
    <p>Reader tip from {pii('NAME', p['NAME'], 'n1')}: "I keep a thermos ready." Contact the editor at
    {pii('EMAIL', p['EMAIL'], 'e1')} to share yours.</p>
    <p class=small>Posted in Lifestyle. 14 comments. Share. Save for later.</p>"""


def t_clean(p):
    # no PII at all: measures false redactions and unnecessary blocking
    return """
    <h2>Weekly menu</h2>
    <ul><li>Monday: vegetable pulao and raita</li><li>Tuesday: dal tadka with rice</li>
    <li>Wednesday: masala dosa</li><li>Thursday: pasta primavera</li></ul>
    <button>Print menu</button> <button class=ghost>Share</button>"""


TEMPLATES = [t_checkout, t_profile, t_inbox, t_invoice, t_article, t_clean]

# Conditions vary appearance, not content, to stress OCR.
CONDITIONS = [
    {"tag": "normal", "font_px": 18, "zoom": 1.0, "dark": False, "low_contrast": False},
    {"tag": "small", "font_px": 12, "zoom": 1.0, "dark": False, "low_contrast": False},
    {"tag": "dark", "font_px": 18, "zoom": 1.0, "dark": True, "low_contrast": False},
    {"tag": "lowcontrast", "font_px": 16, "zoom": 1.0, "dark": False, "low_contrast": True},
    {"tag": "zoomout", "font_px": 18, "zoom": 0.7, "dark": False, "low_contrast": False},
]

CSS = """
body{margin:0;padding:32px;font-family:Arial,Helvetica,sans-serif;width:760px;background:%(bg)s;color:%(fg)s;font-size:%(px)dpx}
h2{margin:0 0 16px}
.row{display:flex;gap:16px;margin:10px 0;align-items:center}
label{width:170px;opacity:.85}
.field{border:1px solid %(border)s;padding:8px 12px;flex:1;border-radius:4px}
button{background:#2563eb;color:#fff;border:0;padding:10px 18px;border-radius:4px;font-size:inherit;margin-top:14px}
button.ghost{background:transparent;color:%(fg)s;border:1px solid %(border)s}
table{border-collapse:collapse;margin:12px 0;width:100%%}
td,th{border:1px solid %(border)s;padding:8px 12px;text-align:left}
.mail{border-bottom:1px solid %(border)s;padding:12px 0}
.small{font-size:.8em;opacity:.7}
"""


def page_html(body, cond):
    bg, fg, border = ("#14161a", "#e8e8e8", "#444") if cond["dark"] else ("#ffffff", "#1a1a1a", "#c8c8c8")
    if cond["low_contrast"]:
        bg, fg = ("#f2f2f2", "#9a9a9a")
    css = CSS % {"bg": bg, "fg": fg, "border": border, "px": cond["font_px"]}
    return f"<html><head><style>{css}</style></head><body>{body}</body></html>"


def build(seed):
    rng = random.Random(seed)
    SHOTS.mkdir(exist_ok=True)
    ground_truth = {"seed": seed, "screenshots": []}
    plan = []
    # 15 screenshots: cycle templates and conditions so every template meets several conditions
    for i in range(15):
        plan.append((TEMPLATES[i % len(TEMPLATES)], CONDITIONS[(i * 2) % len(CONDITIONS)]))
    # Split: first 9 for development (tune on these), last 6 held out for the final report
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for i, (tmpl, cond) in enumerate(plan):
            person = fake_person(rng)
            html = page_html(tmpl(person), cond)
            page = browser.new_page(viewport={"width": 840, "height": 640},
                                    device_scale_factor=cond["zoom"])
            page.set_content(html)
            items = page.evaluate("""() => [...document.querySelectorAll('[data-pii]')].map(e => {
                const r = e.getBoundingClientRect();
                return {id: e.dataset.id, type: e.dataset.pii, text: e.textContent,
                        x: r.x, y: r.y, w: r.width, h: r.height};
            })""")
            name = f"shot_{i + 1:02d}_{tmpl.__name__[2:]}_{cond['tag']}.png"
            page.screenshot(path=str(SHOTS / name))
            scale = cond["zoom"]
            ground_truth["screenshots"].append({
                "file": name,
                "split": "dev" if i < 9 else "test",
                "condition": cond["tag"],
                "pii": [{
                    "id": it["id"], "type": it["type"], "text": it["text"],
                    # pixel coordinates in the saved PNG: x, y, width, height
                    "bbox": [round(it["x"] * scale), round(it["y"] * scale),
                             round(it["w"] * scale), round(it["h"] * scale)],
                } for it in items],
            })
            page.close()
        browser.close()
    (HERE / "ground_truth.json").write_text(json.dumps(ground_truth, indent=2))
    total = sum(len(s["pii"]) for s in ground_truth["screenshots"])
    print(f"Wrote {len(plan)} screenshots and {total} planted PII items.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    build(ap.parse_args().seed)
