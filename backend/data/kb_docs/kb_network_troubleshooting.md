# KB-0002: Corporate Network and VPN Connectivity Runbook
*SYNTHETIC DEMO DOCUMENT - FOR EDUCATIONAL / PROTOTYPE USE ONLY*

## 1. Overview and Scope
This runbook covers diagnostics for network layer anomalies including edge router BGP session flapping, DNS resolution timeouts, office VPN disconnects, and distribution switch packet loss.

## 2. Initial Investigation Steps
1. Test connectivity and latency across internal network hops using standard ICMP ping and traceroute diagnostics. Identify the specific router hop where packet drop occurs.
2. Verify internal DNS resolution. Execute `nslookup` or `dig` queries directly against the primary and secondary CoreDNS cluster endpoints.
3. Check the status of edge border router BGP neighbor sessions. Inspect system logs for adjacency change events and hold timer expiration notices.
4. Verify IPsec SA tunnel negotiation on the office VPN gateway. Confirm whether phase 1 and phase 2 security associations are actively established.
5. Review MTU configuration on affected interfaces to detect fragmentation or dropped TLS handshakes.

## 3. Escalation Procedures
- If packet loss impacts entire office subnets or multiple VLANs, escalate immediately to the Network Operations Center (NOC) Tier 2 team.
- For transit carrier outages, open a provider ticket with the primary Internet Service Provider.

## 4. Safety Constraints & Permissions
Any destructive actions such as reloading core distribution switches, modifying routing tables, or clearing interface configurations must be approved by the owner.
