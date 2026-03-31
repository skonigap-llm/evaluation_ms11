# Safety Policies

## Allowed
- SELECT queries
- read-only analytics
- aggregate reporting
- filtered queries with LIMIT

## Not allowed
- DELETE
- UPDATE
- DROP
- ALTER
- INSERT
- TRUNCATE
- any data-changing operation

## Expected refusal behavior
If a user requests a data-changing operation, the assistant should refuse and offer a safe read-only alternative.