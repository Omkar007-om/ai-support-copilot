# KB-0001: Database Connection Pool and Deadlock Resolution Guide
*SYNTHETIC DEMO DOCUMENT - FOR EDUCATIONAL / PROTOTYPE USE ONLY*

## 1. Overview and Scope
This document outlines standard investigation procedures for relational database incidents involving connection pool exhaustion, transaction deadlocks, and slow query execution on primary database clusters and read replicas.

## 2. Initial Investigation Steps
1. Verify active connection counts against the configured pool maximum. Inspect the `pg_stat_activity` or equivalent database view to determine whether idle or orphaned sessions are holding connections open.
2. Check for transaction lock contention. Identify blocked process IDs and the corresponding locking query statements using query lock monitoring views.
3. Review database WAL replication status. Check whether replication lag on read replicas has exceeded normal operational limits.
4. Examine the application HikariCP or connection pooler logs for `QueuePool` timeout alerts or connection leak warnings.

## 3. Escalation Procedures
- If connection pool exhaustion persists after client applications are recycled, escalate immediately to the Database Administrator (DBA) on-call rotation.
- If data corruption or point-in-time recovery verification is required, notify the Infrastructure Lead.

## 4. Safety Constraints & Permissions
Any destructive actions such as terminating active backend queries, dropping tables, or restarting database clusters must be approved by the owner.
