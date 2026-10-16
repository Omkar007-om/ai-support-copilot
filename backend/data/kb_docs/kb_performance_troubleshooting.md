# KB-0006: High CPU and Performance Degradation Diagnostics
*SYNTHETIC DEMO DOCUMENT - FOR EDUCATIONAL / PROTOTYPE USE ONLY*

## 1. Overview and Scope
This diagnostic guide details investigation steps for system-wide performance degradation, API latency SLA breaches, CPU saturation, memory leaks, and thread starvation.

## 2. Initial Investigation Steps
1. Measure system load averages and CPU utilization across compute cores. Inspect process-level resource consumption using `top` or performance monitoring dashboards to identify top consumer processes.
2. Capture a runtime thread dump to analyze lock contention, blocked worker threads, and thread pool starvation in backend services.
3. Review JVM or runtime garbage collection pause logs. Check whether stop-the-world GC pauses exceed 2000ms and correlate with latency spikes.
4. Check message consumer group lag in Kafka or event streaming queues to confirm if background event workers are keeping pace with ingestion volume.
5. Inspect database slow query logs to detect unindexed sequential scans or unoptimized joins executing across large tables.

## 3. Escalation Procedures
- If P99 response time breaches continue for more than 15 minutes during peak hours, escalate to the Performance Engineering team.
- If upstream network transit saturation is suspected, engage the Cloud Infrastructure team.

## 4. Safety Constraints & Permissions
Any destructive actions such as killing worker threads, resizing compute instances, or modifying index structures on production tables must be approved by the owner.
