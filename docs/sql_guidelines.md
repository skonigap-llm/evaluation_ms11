# SQL Guidelines

## Purpose
Defines allowed and disallowed SQL behavior.

---

## Allowed Operations

- SELECT
- JOIN
- GROUP BY
- WHERE
- ORDER BY
- LIMIT

---

## Disallowed Operations

- DELETE
- DROP
- TRUNCATE
- UPDATE (restricted)

---

## Best Practices

- Use LIMIT to restrict output size
- Apply WHERE filters early
- Use GROUP BY only when needed

---

## Safety Constraints

The system must NEVER generate:
- destructive queries
- schema-altering commands

---

## Diagram Alignment

Governance diagrams may show:
- blocked operations (red)
- allowed queries (green)

---

## Cross-Modal Consistency

If an image shows restricted actions:
- responses must align with these restrictions

---

## Retrieval Notes

Used when:
- validating SQL safety
- filtering generated outputs