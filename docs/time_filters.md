# Time Filtering Guidelines

## Purpose
Ensures efficient queries using time constraints.

---

## Common Filters

### Last 7 Days
WHERE timestamp >= CURRENT_DATE - INTERVAL '7 days'

---

### Last 30 Days
WHERE timestamp >= CURRENT_DATE - INTERVAL '30 days'

---

### Custom Range
WHERE timestamp BETWEEN '2024-01-01' AND '2024-01-31'

---

## Best Practices

- Always filter large datasets
- Use indexed timestamp columns
- Avoid full table scans

---

## Diagram Alignment

Time-based charts may show:
- filtered vs unfiltered data

---

## Cross-Modal Consistency

If image shows time window:
- SQL must reflect same range

---

## Retrieval Notes

Used when:
- generating time-based queries