import json
from pathlib import Path

examples = [
    ("My name is Olivia Carter and I work as a software engineer.", [("Olivia", "first_name"), ("Carter", "last_name"), ("software engineer", "occupation")]),
    ("Contact Daniel at daniel.morgan@example.org for details.", [("Daniel", "first_name"), ("daniel.morgan@example.org", "email")]),
    ("Please call me on +1 415 555 0136 tomorrow.", [("+1 415 555 0136", "phone_number")]),
    ("The delivery address is 742 Evergreen Terrace, Springfield.", [("742 Evergreen Terrace", "street_address"), ("Springfield", "city")]),
    ("Maya was born on 12 March 1998.", [("Maya", "first_name"), ("12 March 1998", "date_of_birth")]),
    ("The transaction used card 4532 1488 0343 6467.", [("4532 1488 0343 6467", "credit_debit_card")]),
    ("Employee ID EMP-80421 belongs to Olivia.", [("EMP-80421", "employee_id"), ("Olivia", "first_name")]),
    ("The server address is 192.168.10.25.", [("192.168.10.25", "ipv4")]),
    ("My username is skywalker_27 and my password is BlueRiver!92.", [("skywalker_27", "user_name"), ("BlueRiver!92", "password")]),
    ("The vehicle registration number is ABC-4821.", [("ABC-4821", "license_plate")]),
    ("Sophia works for Northstar Technologies as a data analyst.", [("Sophia", "first_name"), ("Northstar Technologies", "company_name"), ("data analyst", "occupation")]),
    ("The account number is 765432109876.", [("765432109876", "account_number")]),
    ("The bank routing number is 021000021.", [("021000021", "bank_routing_number")]),
    ("The registered postcode is 560001.", [("560001", "postcode")]),
    ("The access token is sk_test_ABC123XYZ789.", [("sk_test_ABC123XYZ789", "api_key")]),
    ("Ava moved to Austin, Texas last summer.", [("Ava", "first_name"), ("Austin", "city"), ("Texas", "state")]),
    ("The report was created on 18 September 2025.", [("18 September 2025", "date")]),
    ("Customer reference number is CUST-908172.", [("CUST-908172", "customer_id")]),
    ("Artificial intelligence helps computers process information.", []),
    ("The weather is pleasant and the library closes at six.", [])
]

output = Path("data/evaluation/realistic_test.jsonl")
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w", encoding="utf-8") as f:
    for text, items in examples:
        entities = []
        for value, label in items:
            start = text.index(value)
            entities.append({
                "start": start,
                "end": start + len(value),
                "label": label
            })
        f.write(json.dumps({"text": text, "entities": entities}) + "\n")

print("Created:", output)
print("Documents:", len(examples))
print("Entities:", sum(len(items) for _, items in examples))
