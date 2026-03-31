# E-commerce Tables

## Purpose
These tables track purchases, products, and order details.

---

## Tables

### orders
Stores purchase transactions.

Columns:
- order_id (Primary Key)
- user_id
- order_date
- total_amount

---

### order_items
Stores items within each order.

Columns:
- order_item_id
- order_id (Foreign Key → orders)
- product_id (Foreign Key → products)
- quantity
- price

---

### products
Stores product catalog.

Columns:
- product_id
- product_name
- category
- price

---

## Relationships

orders → order_items → products

- One order can have multiple items
- Each item maps to a product

---

## Diagram Alignment

The image diagram shows:
- orders linked to order_items
- order_items linked to products

---

## Query Insight

To analyze product sales:
- join order_items with products
- aggregate quantity or revenue

---

## Retrieval Notes

Used when:
- generating sales queries
- analyzing products or revenue