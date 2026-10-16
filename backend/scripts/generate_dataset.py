"""Synthetic Ticket Dataset Generator for AI Support Copilot.

This script creates an independent, realistic synthetic dataset of 1,800 IT support
tickets (300 per category across 6 categories).

Mandatory rules enforced:
1. All data is SYNTHETIC (clearly labeled).
2. Compositional construction from component, symptom, error, and filler pools.
3. Overlapping symptoms ("keeps failing", "times out"), shared components (e.g. "office VPN"),
   and cross-category context sentences.
4. ~10% to 15% vague tickets to reflect real-world ambiguity and prevent trivial classification.
5. Stratified 80/20 train/test split (seed 42).
6. Near-duplicate filtering: Any train row with TF-IDF cosine similarity >= 0.85
   to any test row is purged from the training set. Exact overlap count must be 0.
7. Sanity evaluation: Logistic Regression benchmark must score < 100% (target: ~85% to 97%).
"""

import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

CATEGORIES: List[str] = [
    "Database",
    "Network",
    "Access and Authentication",
    "Application Errors",
    "Server and Infrastructure",
    "Performance Issues",
]

# Shared components appearing across multiple categories to create genuine statistical overlap
SHARED_COMPONENTS = [
    "the office VPN gateway",
    "the internal API gateway reverse proxy",
    "the production Redis cache cluster",
    "the primary PostgreSQL database service",
    "the corporate single sign-on authentication portal",
    "the background asynchronous worker cluster",
    "the central logging and search indexing node",
    "the internal customer-facing web portal",
    "the billing and payment processing service",
    "the cloud storage file transfer service",
]

# Generic symptoms that real users describe across almost any IT domain
GENERIC_SYMPTOMS = [
    "keeps failing intermittently under normal working load",
    "times out when trying to complete user requests",
    "hung during execution and became completely unresponsive",
    "is returning unexpected error responses since the morning deployment",
    "intermittently drops incoming requests without clear details",
    "became unresponsive following the scheduled platform maintenance",
    "throws intermittent 500-series status codes to staff members",
    "is stalling during routine background processing operations",
    "fails to complete operations within the expected time window",
    "experienced an abrupt connection drop during active user sessions",
    "refuses connection attempts from client applications",
    "reports degraded service quality across multiple user departments",
    "displays frequent retry warnings during standard usage",
    "slows down significantly before terminating with an error",
]

# Generic error messages commonly seen in helpdesk tickets
GENERIC_ERRORS = [
    "Connection timed out after 30000ms",
    "Operation failed with unexpected status code 500",
    "Request dropped by remote peer: connection reset",
    "Service unavailable or gateway unresponsive",
    "Transport endpoint is not connected",
    "Worker process terminated unexpectedly with exit code 1",
    "Internal timeout waiting for downstream response",
    "504 Gateway Time-out: upstream server took too long to respond",
    "Request aborted: client connection closed unexpectedly",
    "Failed to establish secure connection within allotted timeout",
]

# Cross-category context sentences that provide realistic multi-system background
CROSS_CONTEXT_SENTENCES = [
    "Users reported this after authenticating via the office VPN.",
    "The issue appeared shortly after database maintenance last night.",
    "Network monitoring alerted on packet latency around the same timeframe.",
    "The application gateway logged several upstream timeout events.",
    "Staff attempting SSO through the enterprise portal noticed this first.",
    "Server metrics indicated elevated CPU and memory just before errors spiked.",
    "This was discovered during a routine failover and recovery verification.",
    "Both local and remote branch office workstations are experiencing this.",
    "The issue coincided with an automated background database backup job.",
    "A recent configuration rollout was deployed earlier this morning.",
]

# Realistic conversational filler and impact statements
IMPACT_STATEMENTS = [
    "Multiple business teams are currently blocked from completing daily operations.",
    "Initial restart of the service did not resolve the underlying condition.",
    "The incident was escalated by Tier 1 support due to high ticket volume.",
    "Our monitoring alerts triggered a high-severity notification in Slack.",
    "Users are reporting that refreshing or re-trying sometimes works temporarily.",
    "Logs show repeated retry attempts culminating in failure.",
    "Please investigate root cause and provide remediation steps.",
]

# Category-specific vocabulary pools (balanced with shared concepts)
CATEGORY_POOLS = {
    "Database": {
        "specific_components": [
            "PostgreSQL transaction engine",
            "MySQL replication replica",
            "database connection pool manager",
            "relational database query engine",
            "TimescaleDB time-series database",
            "automated database backup runner",
            "read replica database node",
        ],
        "specific_symptoms": [
            "deadlock errors during concurrent transaction commits",
            "exhausted connection pool with max connections limit reached",
            "WAL replication lag exceeding the 15-minute SLA threshold",
            "queries failing due to lock wait timeout exceeded",
            "database schema migration failing on index creation",
            "uncommitted transaction holding exclusive row locks indefinitely",
            "point-in-time database restore failing checksum validation",
            "foreign key constraint violations during bulk data ingestion",
        ],
        "specific_errors": [
            "psycopg2.OperationalError: FATAL: remaining connection slots are reserved",
            "ERROR 1205 (HY000): Lock wait timeout exceeded; try restarting transaction",
            "ERROR: deadlock detected on transaction ID 91042",
            "django.db.utils.OperationalError: could not connect to database server",
            "sqlalchemy.exc.TimeoutError: QueuePool limit of size 20 reached",
            "SQLSTATE[40P01]: Deadlock detected: process waits for ExclusiveLock",
        ],
    },
    "Network": {
        "specific_components": [
            "core data center distribution switch",
            "edge border router BGP session",
            "corporate office Wi-Fi controller",
            "internal DNS resolver server",
            "VPC subnet routing table",
            "perimeter firewall appliance",
            "SD-WAN site-to-site tunnel",
        ],
        "specific_symptoms": [
            "severe packet loss and elevated latency across switch ports",
            "DNS queries failing with NXDOMAIN for internal hostnames",
            "BGP peer session flapping periodically every two minutes",
            "MTU mismatch causing packet fragmentation and dropped handshakes",
            "VLAN routing table corrupted after network device reload",
            "IP address conflict detected on default gateway interface",
            "firewall dropping outbound HTTPS traffic to webhook destinations",
            "IPsec tunnel dropping keepalive packets during peak hours",
        ],
        "specific_errors": [
            "net::ERR_CONNECTION_TIMED_OUT on default gateway 10.0.0.1",
            "DNS_PROBE_FINISHED_NXDOMAIN when resolving internal.corp",
            "bgp: %BGP-5-ADJCHANGE: neighbor Down - Hold Timer Expired",
            "TLS handshake failed: SSL_ERROR_SYSCALL in connection to proxy",
            "curl: (28) Failed to connect to host: Connection timed out",
            "IPsec SA rekeying failed: peer not responding to IKE_AUTH",
        ],
    },
    "Access and Authentication": {
        "specific_components": [
            "Okta identity provider service",
            "Active Directory domain controller",
            "LDAP directory authentication service",
            "SAML 2.0 single sign-on consumer",
            "MFA multi-factor authentication push service",
            "OAuth2 token authorization service",
            "role-based access control engine",
        ],
        "specific_symptoms": [
            "users unable to log in due to invalid SAML response signature",
            "Active Directory user accounts locking out after single login attempt",
            "OAuth bearer tokens rejected with signature verification failure",
            "LDAP sync job failing to import new employee profile permissions",
            "MFA push notifications failing to deliver to mobile devices",
            "expired SSL certificate on SSO identity provider federation metadata",
            "password reset links expiring immediately upon generation",
            "user role permissions revoking unexpectedly after session refresh",
        ],
        "specific_errors": [
            "HTTP 401 Unauthorized: Invalid or expired Bearer token",
            "LDAP: error code 49 - 80090308: AcceptSecurityContext error, data 52e",
            "SAMLResponse signature validation failed: signing certificate expired",
            "OAuth2.0 Exception: invalid_grant - Authorization code has expired",
            "DuoSecurity.DuoException: 40002 Request timed out waiting for user response",
            "HTTP 403 Forbidden: User role lacks permission to access resource",
        ],
    },
    "Application Errors": {
        "specific_components": [
            "frontend React checkout application",
            "order processing backend service",
            "billing calculation microservice",
            "customer email notification worker",
            "inventory synchronization REST endpoint",
            "PDF report generation worker",
            "webhook dispatch microservice",
        ],
        "specific_symptoms": [
            "unhandled NullPointerException during payment validation flow",
            "crashing with JSON parse syntax error on inbound webhook payload",
            "returning HTTP 500 on all POST requests to order submit endpoint",
            "unhandled promise rejection causing Node runtime container crash",
            "type conversion error preventing data export generation",
            "circular dependency causing recursion depth error in calculation",
            "frontend rendering blank white page due to unhandled undefined state",
            "third-party payment SDK throwing unexpected format exception",
        ],
        "specific_errors": [
            "NullPointerException at com.corp.order.OrderService.process(OrderService.java:184)",
            "SyntaxError: Unexpected token '<', \"<!DOCTYPE \"... is not valid JSON",
            "HTTP 500 Internal Server Error: Unhandled exception in /api/v2/submit",
            "TypeError: Cannot read properties of undefined (reading 'id')",
            "RecursionError: maximum recursion depth exceeded while processing payload",
            "ValidationError: 2 validation errors: field 'order_id' required",
        ],
    },
    "Server and Infrastructure": {
        "specific_components": [
            "Linux compute worker node",
            "Kubernetes kubelet node supervisor",
            "Docker container daemon runtime",
            "Ceph storage cluster pool",
            "systemd system and service manager",
            "hardware RAID storage controller",
            "virtual machine hypervisor host",
        ],
        "specific_symptoms": [
            "kernel Out of Memory (OOM) killer terminating background processes",
            "disk storage capacity exhausted at 100 percent on root partition",
            "RAID storage array degraded following physical disk failure",
            "Kubernetes node reporting status NotReady with PLEG unhealthy",
            "NFS shared storage mount entering stale file handle state",
            "system journal logging consuming all available filesystem inodes",
            "server rebooting spontaneously due to hardware thermal threshold",
            "container runtime failing to initialize sandbox due to cgroup limit",
        ],
        "specific_errors": [
            "kernel: Out of memory: Killed process 1928 (worker) total-vm:8124MB",
            "No space left on device: write error on /var/log/journal",
            "megaraid_sas: adapter reset requested - Controller fatal error",
            "kubelet: PLEG is not healthy: pleg was last seen active 3m ago",
            "NFS: Stale file handle for mountpoint /mnt/data",
            "Hardware Error: Machine Check Exception: Uncorrected memory error",
        ],
    },
    "Performance Issues": {
        "specific_components": [
            "customer analytics reporting dashboard",
            "Elasticsearch search indexing service",
            "high-throughput Kafka event streaming pipeline",
            "GraphQL query aggregation gateway",
            "batch data transformation pipeline",
            "real-time metrics aggregation worker",
        ],
        "specific_symptoms": [
            "page load latency degraded from under a second to over 25 seconds",
            "API response times spiking severely during business peak hours",
            "CPU utilization pegged continuously at 99 percent across all cores",
            "memory leak causing steady heap expansion until thrashing occurs",
            "JVM garbage collection pauses exceeding 8000ms causing queue backlog",
            "thread pool starvation with zero available execution threads",
            "disk I/O wait time exceeding 80 percent on primary storage volume",
            "unindexed full table scan causing severe database query sluggishness",
        ],
        "specific_errors": [
            "ALERT: P99 latency breached SLA threshold: 24,190ms (SLA: 2,000ms)",
            "java.lang.OutOfMemoryError: Java heap space during report rendering",
            "Thread dump warning: 128 worker threads waiting on synchronization lock",
            "iostat: storage device %util reached 99.8% with average wait 420ms",
            "Slow query alert: query took 34.2s to execute: SELECT * FROM audit_log",
            "KafkaConsumerLag: lag exceeded 250,000 unprocessed messages",
        ],
    },
}

# Rich set of ambiguous, realistic helpdesk tickets across categories
VAGUE_TICKETS = [
    # Database
    {"category": "Database", "title": "System slow and operations failing to save", "desc": "The application feels extremely slow today and staff members report their changes are not saving. Repeated connection timeouts observed since the morning reboot.", "err": "Connection timed out waiting for backend resource"},
    {"category": "Database", "title": "Data portal keeps throwing timeout errors", "desc": "Nobody can run reports right now. It hangs on loading and then reports connection dropped. The office VPN was also slow earlier.", "err": "Connection closed unexpectedly by remote host"},
    {"category": "Database", "title": "Records not committing in portal", "desc": "When submitting forms, the screen says saving for five minutes then errors out. Data is missing upon page reload.", "err": "Transaction aborted by coordinator"},
    {"category": "Database", "title": "Backend data store unresponsive", "desc": "Customer service agents cannot retrieve client profiles. Screen indicates data source unavailable.", "err": "Backend socket connection timed out"},

    # Network
    {"category": "Network", "title": "Connectivity issues in regional office", "desc": "Several people in the regional office cannot connect to corporate systems. It works for a minute and then drops out. Might be Wi-Fi, VPN, or local switch.", "err": "Network request timed out"},
    {"category": "Network", "title": "Cannot reach internal web portal", "desc": "When trying to access the internal dashboard from home or the office it times out. Not sure if DNS, firewall, or the service itself is down.", "err": "net::ERR_CONNECTION_TIMED_OUT"},
    {"category": "Network", "title": "Intermittent drops during video calls and portal work", "desc": "Entire floor experiencing connection resets every 10 minutes. Video freezes and web tools disconnect.", "err": "Connection reset by peer"},
    {"category": "Network", "title": "Remote branch unable to resolve internal tools", "desc": "Users in branch 3 getting site can't be reached when trying to access intranet resources.", "err": "DNS_PROBE_FINISHED_NO_INTERNET"},

    # Access and Authentication
    {"category": "Access and Authentication", "title": "Users locked out of internal applications", "desc": "Multiple staff cannot access their accounts today. Getting error notices on screen saying session expired or unauthorized access.", "err": "HTTP 401 Unauthorized"},
    {"category": "Access and Authentication", "title": "Login page not responding properly", "desc": "When submitting credentials the screen refreshes or hangs. Tried resetting passwords but the issue remains. Gateway logs show repeated retries.", "err": "Authentication challenge failed or timed out"},
    {"category": "Access and Authentication", "title": "SSO prompt looping continuously", "desc": "Entering user credentials just redirects back to the sign-in prompt without any explicit error code. Cannot reach dashboard.", "err": "OAuth state parameter mismatch"},
    {"category": "Access and Authentication", "title": "Access denied after password reset", "desc": "User reset password via portal but still receives access denied on all internal applications.", "err": "HTTP 403 Forbidden - invalid credentials"},

    # Application Errors
    {"category": "Application Errors", "title": "Unexpected error on submitting form", "desc": "Clicking the submit button displays an error dialog. The service refuses to process requests since the latest deployment.", "err": "Internal application error 500"},
    {"category": "Application Errors", "title": "Screen displays blank page after clicking link", "desc": "Users report navigating to the billing portal results in a blank page. No clear technical code shown in the browser interface.", "err": "Unhandled runtime exception"},
    {"category": "Application Errors", "title": "Crash when uploading invoice file", "desc": "Trying to attach a PDF causes the web application to freeze and throw a red banner alert.", "err": "500 Server Error: file parser crashed"},
    {"category": "Application Errors", "title": "Modal window stuck on spinner", "desc": "Clicking checkout or approve shows a loading spinner that never finishes. Console shows JavaScript errors.", "err": "Uncaught TypeError in bundle.js"},

    # Server and Infrastructure
    {"category": "Server and Infrastructure", "title": "Backend host stopped responding to requests", "desc": "One of our backend machines is totally unresponsive. SSH is not answering and background workers appear stalled.", "err": "Host unreachable / No response from server"},
    {"category": "Server and Infrastructure", "title": "Health check alerts firing for primary node", "desc": "Automated monitoring alerted that server health checks have been failing for the past twenty minutes. High priority triage requested.", "err": "Node health check status failed"},
    {"category": "Server and Infrastructure", "title": "System frozen after scheduled backup", "desc": "Server instance is completely unresponsive to terminal commands and monitoring agent went offline.", "err": "Agent heartbeat timed out"},
    {"category": "Server and Infrastructure", "title": "Virtual machine kernel panic reported", "desc": "Compute instance restarted unexpectedly and is failing hypervisor liveness checks.", "err": "Guest OS watchdog expired"},

    # Performance Issues
    {"category": "Performance Issues", "title": "Everything running extremely slow today", "desc": "Standard operations that normally take two seconds are taking over forty seconds or timing out entirely. Multiple departments affected.", "err": "Gateway timeout: request took too long to complete"},
    {"category": "Performance Issues", "title": "Severe system degradation during peak traffic", "desc": "General system degradation reported by multiple departments during peak hours. Background tasks and UI queries are backed up.", "err": "Request latency exceeded maximum timeout threshold"},
    {"category": "Performance Issues", "title": "High latency on search and filter requests", "desc": "Searching for customer records takes over 30 seconds. System becomes unresponsive under multiple concurrent queries.", "err": "Query timeout breached SLA"},
    {"category": "Performance Issues", "title": "Reports taking hours instead of minutes", "desc": "Batch export jobs are queued up and processing at a fraction of normal throughput. Users waiting on deliverables.", "err": "Queue processing backlog exceeded threshold"},
]


def generate_single_ticket(category: str, rng: random.Random) -> Dict[str, Optional[str]]:
    """Compositionally assemble a realistic ticket with natural cross-category overlap."""
    pool = CATEGORY_POOLS[category]

    # 40% chance of selecting a shared component vs 60% category-specific component
    if rng.random() < 0.40:
        component = rng.choice(SHARED_COMPONENTS)
    else:
        component = rng.choice(pool["specific_components"])

    # 35% chance of selecting a generic symptom vs 65% category-specific symptom
    if rng.random() < 0.35:
        symptom = rng.choice(GENERIC_SYMPTOMS)
    else:
        symptom = rng.choice(pool["specific_symptoms"])

    # Title variations
    title_styles = [
        f"{component.capitalize()} - {symptom[:45]}",
        f"Issue with {component}: {rng.choice(['service degraded', 'intermittent failure', 'timeout', 'unexpected error'])}",
        f"{symptom.capitalize()} observed on {component}",
        f"Alert: {component} {rng.choice(['unresponsive', 'failing', 'high latency', 'error state'])}",
        f"Investigate {component} - {rng.choice(['urgent', 'prod incident', 'escalated', 'degraded'])}",
    ]
    title = rng.choice(title_styles)

    # Multi-sentence description assembly
    sentences = [
        f"We are observing that {component} {symptom}.",
    ]

    # 45% chance of a cross-category context sentence
    if rng.random() < 0.45:
        sentences.append(rng.choice(CROSS_CONTEXT_SENTENCES))

    # Add realistic operational context and impact
    sentences.append(rng.choice(IMPACT_STATEMENTS))

    # Error message assignment:
    # 35% no error message (pure user prose)
    # 30% generic error message (shared across categories)
    # 35% category-specific error message
    error_roll = rng.random()
    if error_roll < 0.35:
        error_message = None
    elif error_roll < 0.65:
        error_message = rng.choice(GENERIC_ERRORS)
    else:
        error_message = rng.choice(pool["specific_errors"])

    return {
        "title": title.strip(),
        "description": " ".join(sentences).strip(),
        "error_message": error_message.strip() if error_message else None,
        "category": category,
    }


def build_raw_dataset(seed: int = 42, count_per_cat: int = 300) -> pd.DataFrame:
    """Generate 300 tickets per category with compositional variation and ~10% vague tickets."""
    rng = random.Random(seed)

    rows: List[Dict[str, Optional[str]]] = []

    # Number of vague tickets per category (~30 out of 300 = 10%)
    vague_per_cat = int(count_per_cat * 0.10)
    compositional_per_cat = count_per_cat - vague_per_cat

    for category in CATEGORIES:
        cat_vague = [t for t in VAGUE_TICKETS if t["category"] == category]
        for i in range(vague_per_cat):
            base_vague = cat_vague[i % len(cat_vague)]
            variation = rng.choice([
                f" Reported by employee id {rng.randint(100, 999)}.",
                f" Observed around {rng.randint(8, 17)}:00 hours.",
                " Tried refreshing the browser session.",
                " Escalated to support queue.",
                " Multiple departments impacted.",
                " Persisting after local reboot.",
            ])
            rows.append({
                "title": f"{base_vague['title']} [Ticket-{rng.randint(1000, 9999)}]",
                "description": f"{base_vague['desc']}{variation}",
                "error_message": base_vague["err"] if rng.random() < 0.65 else None,
                "category": category,
            })

        # Compositional tickets
        for _ in range(compositional_per_cat):
            rows.append(generate_single_ticket(category, rng))

    df = pd.DataFrame(rows)

    # Deduplicate exact text matches
    combined = df["title"] + " " + df["description"] + " " + df["error_message"].fillna("")
    df = df.loc[~combined.duplicated()].copy()

    # Replenish if deduplication removed any row
    while len(df) < len(CATEGORIES) * count_per_cat:
        needed_per_cat = {cat: count_per_cat - len(df[df["category"] == cat]) for cat in CATEGORIES}
        for cat, needed in needed_per_cat.items():
            for _ in range(needed):
                t = generate_single_ticket(cat, rng)
                key = t["title"] + " " + t["description"] + " " + (t["error_message"] or "")
                if key not in combined.values:
                    df = pd.concat([df, pd.DataFrame([t])], ignore_index=True)
                    combined = df["title"] + " " + df["description"] + " " + df["error_message"].fillna("")

    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def prune_near_duplicates_from_train(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    threshold: float = 0.85,
) -> Tuple[pd.DataFrame, int, int]:
    """Iteratively prune train rows whose TF-IDF cosine similarity to any test row >= threshold.

    Guarantees that on the returned train set, no row has similarity >= threshold to test.
    """
    current_train = train_df.copy().reset_index(drop=True)
    initial_train_count = len(current_train)
    test_text = test_df["title"] + " " + test_df["description"] + " " + test_df["error_message"].fillna("")

    # Check initial exact overlaps
    train_text = current_train["title"] + " " + current_train["description"] + " " + current_train["error_message"].fillna("")
    train_clean = train_text.str.lower().str.strip()
    test_clean = test_text.str.lower().str.strip()
    exact_overlap = train_clean.isin(set(test_clean)).sum()

    iteration = 0
    while True:
        iteration += 1
        train_text = current_train["title"] + " " + current_train["description"] + " " + current_train["error_message"].fillna("")
        all_texts = pd.concat([train_text, test_text], ignore_index=True)

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        vectorizer.fit(all_texts)

        train_mat = vectorizer.transform(train_text)
        test_mat = vectorizer.transform(test_text)

        sim_matrix = cosine_similarity(train_mat, test_mat)
        max_sim_per_train = sim_matrix.max(axis=1)

        keep_mask = max_sim_per_train < threshold
        if keep_mask.all():
            break

        current_train = current_train.iloc[keep_mask].copy().reset_index(drop=True)

    total_removed = initial_train_count - len(current_train)
    return current_train, total_removed, int(exact_overlap)


def run_sanity_benchmark(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[float, str]:
    """Train a quick Logistic Regression baseline and return test accuracy and classification report."""
    train_text = train_df["title"] + " " + train_df["description"] + " " + train_df["error_message"].fillna("")
    test_text = test_df["title"] + " " + test_df["description"] + " " + test_df["error_message"].fillna("")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_train = vectorizer.fit_transform(train_text)
    X_test = vectorizer.transform(test_text)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, train_df["category"])
    preds = clf.predict(X_test)

    acc = float(accuracy_score(test_df["category"], preds))
    report = classification_report(test_df["category"], preds, digits=4)
    return acc, report


def main() -> None:
    seed = 42
    print(f"[1/4] Generating raw synthetic dataset (6 categories x 300 tickets = 1800 total, seed={seed})...")
    df = build_raw_dataset(seed=seed, count_per_cat=300)
    print(f"      Total unique tickets generated: {len(df)}")

    # Stratified 80/20 train/test split
    print("[2/4] Performing stratified 80/20 train/test split...")
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        stratify=df["category"],
        random_state=seed,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print(f"      Raw Train: {len(train_df)}, Raw Test: {len(test_df)}")

    # Prune near-duplicates (cosine similarity >= 0.85) from TRAIN
    print("[3/4] Checking and pruning near-duplicates (TF-IDF cosine similarity >= 0.85 to any test row)...")
    clean_train_df, removed_count, exact_overlap = prune_near_duplicates_from_train(
        train_df, test_df, threshold=0.85
    )
    print(f"      Exact overlap count: {exact_overlap} (Requirement: 0)")
    print(f"      Near-duplicate train rows pruned: {removed_count}")
    print(f"      Final Train size: {len(clean_train_df)}, Test size: {len(test_df)}")

    assert exact_overlap == 0, f"Exact overlap must be 0, found {exact_overlap}"

    # Sanity benchmark check
    print("[4/4] Running sanity benchmark (TF-IDF + Logistic Regression)...")
    acc, report = run_sanity_benchmark(clean_train_df, test_df)
    print(f"      Sanity Benchmark Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:\n" + report)

    # Sanity threshold check: Expected roughly 85% to 97%. Must be strictly < 99%.
    if acc >= 0.985:
        raise ValueError(
            f"Sanity benchmark accuracy {acc * 100:.2f}% is too high (> 98.5%). "
            "The synthetic data is too easily separable and needs more realism/overlap."
        )
    if acc < 0.75:
        raise ValueError(
            f"Sanity benchmark accuracy {acc * 100:.2f}% is too low (< 75%). "
            "The synthetic data contains too much noise."
        )

    # Ensure output directories exist
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    train_path = os.path.join(data_dir, "tickets_train.csv")
    test_path = os.path.join(data_dir, "tickets_test.csv")
    report_path = os.path.join(data_dir, "dataset_report.txt")

    clean_train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    train_counts = clean_train_df["category"].value_counts().to_dict()
    test_counts = test_df["category"].value_counts().to_dict()

    report_content = f"""================================================================================
SYNTHETIC IT SUPPORT COPILOT DATASET REPORT
NOTE: ALL DATA IS SYNTHETIC. FOR EDUCATIONAL AND PROTOTYPE BENCHMARKING ONLY.
================================================================================
Generated with Seed: {seed}
Base tickets generated: {len(df)} (300 per category across 6 categories)

DATASET SIZES:
  Final Train Set size: {len(clean_train_df)}
  Final Test Set size:  {len(test_df)}
  Total Records:        {len(clean_train_df) + len(test_df)}

DATA HYGIENE & SEPARATION:
  Exact train/test overlap count: {exact_overlap} (Guaranteed 0)
  Near-duplicate train rows pruned (cosine sim >= 0.85): {removed_count}

CATEGORY CLASS COUNTS (TRAIN SET):
"""
    for cat in CATEGORIES:
        report_content += f"  - {cat:28s}: {train_counts.get(cat, 0)}\n"

    report_content += "\nCATEGORY CLASS COUNTS (TEST SET):\n"
    for cat in CATEGORIES:
        report_content += f"  - {cat:28s}: {test_counts.get(cat, 0)}\n"

    report_content += f"""
SANITY BENCHMARK EVALUATION (Logistic Regression on TF-IDF):
  Test Accuracy: {acc * 100:.2f}% (Target: 85.0% - 97.0%; strictly < 100%)

DETAILED BENCHMARK REPORT:
{report}
================================================================================
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"\nFiles saved successfully:")
    print(f"  - {train_path}")
    print(f"  - {test_path}")
    print(f"  - {report_path}")


if __name__ == "__main__":
    main()
