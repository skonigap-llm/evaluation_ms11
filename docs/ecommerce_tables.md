# Analytics Schema Overview

## Purpose
This schema captures user behavior across a website, including sessions and page visits.

---

## Core Tables

### users
Stores user-level information.

Columns:
- user_id (Primary Key)
- signup_date
- country

---

### sessions
Tracks user sessions.

Columns:
- session_id (Primary Key)
- user_id (Foreign Key → users.user_id)
- session_start
- session_end

---

### pageviews
Tracks individual page visits.

Columns:
- pageview_id (Primary Key)
- session_id (Foreign Key → sessions.session_id)
- page_url
- timestamp

---

## Relationships (Important for Queries)

- A user can have multiple sessions
- A session can have multiple pageviews

Relationship flow:
users → sessions → pageviews

---

## Diagram Alignment (Multimodal Context)

The schema diagram image represents:
- users at the top level
- sessions connected to users
- pageviews connected to sessions

This hierarchy must match query joins.

---

## Query Insight

To get page-level data:
- join users → sessions → pageviews

---

## Retrieval Notes

This document is used when:
- identifying which table stores user activity
- building join queries
- understanding schema structure