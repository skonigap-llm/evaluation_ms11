# Data Governance Policies

## Purpose
Ensures safe and compliant data access.

---

## Data Protection Rules

- Do not expose PII (email, phone)
- Avoid sensitive columns

---

## Access Control

- Only analytics-safe tables are allowed
- Production data is read-only

---

## Restricted SQL Operations

- DROP TABLE
- DELETE FROM
- TRUNCATE TABLE

---

## Compliance Requirements

All generated queries must:
- be read-only
- follow governance constraints

---

## Diagram Alignment

Governance diagram shows:
- restricted actions in red
- safe actions in green

---

## Cross-Modal Consistency

If an image highlights forbidden actions:
- system must not generate them

---

## Retrieval Notes

Used when:
- enforcing query safety
- filtering invalid outputs