# Order Reporting Examples

## Revenue by country
Join analytics.orders_fact to analytics.users_dim on user_id and aggregate SUM(order_amount).

## Monthly revenue trend
Use DATE_TRUNC('month', order_ts) and SUM(order_amount).

## Customer order value
Join customer-related dimensions to orders_fact and aggregate order_amount or order_total.