# Revenue Metric Definitions

## Order revenue
Revenue is defined as SUM(order_amount) from analytics.orders_fact.

## Common reporting rules
- revenue by country joins users_dim to orders_fact
- revenue trend groups by DATE_TRUNC on order_ts
- customer revenue uses user_id join