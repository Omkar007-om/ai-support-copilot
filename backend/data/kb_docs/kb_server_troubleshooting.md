# KB-0005: Linux Host Infrastructure and Storage Exhaustion
*SYNTHETIC DEMO DOCUMENT - FOR EDUCATIONAL / PROTOTYPE USE ONLY*

## 1. Overview and Scope
This runbook guides engineers through server infrastructure failures, including root filesystem disk space exhaustion, kernel out-of-memory (OOM) events, degraded RAID storage arrays, and unresponsive compute hosts.

## 2. Initial Investigation Steps
1. Check filesystem capacity and inode utilization using standard diagnostics (`df -h` and `df -i`). Identify partitions operating near or at 100 percent capacity.
2. Review system journal logging directories (`/var/log/journal`) to identify runaway log generation or uncompressed log archives.
3. Inspect kernel ring buffer messages (`dmesg -T`) for Out of Memory (OOM) killer invocations and identify the terminated process identifier and virtual memory footprint.
4. Check hardware RAID controller status to detect degraded disk arrays or physical drive failures in storage enclosures.
5. Review Kubernetes kubelet supervisor logs for Pod Lifecycle Event Generator (PLEG) health check timeouts on worker nodes.

## 3. Escalation Procedures
- If hardware memory faults (ECC uncorrected multi-bit errors) or disk controller errors occur, escalate immediately to the Data Center Operations team.
- For cluster-wide node unresponsiveness, page the Site Reliability Engineering (SRE) incident commander.

## 4. Safety Constraints & Permissions
Any destructive actions such as deleting journal archives, forcibly rebooting hypervisor hosts, or unmounting stale network file storage must be approved by the owner.
