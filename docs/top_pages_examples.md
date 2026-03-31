# Example Queries

## Purpose
Provides reference SQL queries for analytics.

---

## Top Pages by Views

SELECT page_url, COUNT(*) AS views
FROM pageviews
GROUP BY page_url
ORDER BY views DESC
LIMIT 10;

---

## Top Products by Sales

SELECT p.product_name, SUM(oi.quantity) AS total_sold
FROM order_items oi
JOIN products p ON oi.product_id = p.product_id
GROUP BY p.product_name
ORDER BY total_sold DESC
LIMIT 10;

---

## Explanation

- COUNT(*) counts page visits
- SUM(quantity) calculates sales volume

---

## Diagram Alignment

Images may show:
- ranking charts
- top items visualization

---

## Cross-Modal Consistency

If an image shows "Top Pages":
- query must match ranking logic

---

## Retrieval Notes

Used when:
- answering analytical queries
- generating SQL examples