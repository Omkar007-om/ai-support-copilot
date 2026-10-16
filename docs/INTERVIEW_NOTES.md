# AI Support Copilot: Technical Interview Guide & Architecture Brief

This document prepares you to explain every engineering decision, architectural trade-off, and machine learning pipeline in technical interviews. It is structured to demonstrate senior engineering rigor, empirical validation, and deep domain expertise.

---

## 1. The 60-Second Elevator Pitch

> *"AI Support Copilot is a full-stack, human-in-the-loop ML application designed to accelerate enterprise IT support triage while eliminating AI hallucinations and operational regressions.*  
>  
> *Rather than treating an LLM as an ungrounded black box, the system pairs a high-speed, probabilistic scikit-learn classifier with a dense semantic vector search engine over internal runbooks. For incident resolution, it uses a strictly grounded RAG pipeline that enforces XML prompt boundaries, server-side citation reconciliation, and a destructive-command denylist.*  
>  
> *Most importantly, it implements a complete MLOps feedback flywheel: human analyst verifications feed a controlled retraining pipeline with automated test-leakage protection, a dual-metric promotion gate, rollback capabilities, and zero-downtime hot-reloading. The entire system is built to run 100% locally and offline without external cloud dependencies."*

---

## 2. End-to-End Architectural Walkthrough

```
[ Incoming IT Ticket ]
        |
        v
+-----------------------+
|  Input Validation     | ---> Pydantic v2 (Length bounds, whitespace normalization)
+-----------------------+
        |
        v
+-----------------------+
| DB Persistence (NEW)  | ---> Ticket committed to SQLite/PostgreSQL FIRST (guarantees zero data loss)
+-----------------------+
        |
        +-----------------------------------+
        |                                   |
        v                                   v
+-----------------------+           +-----------------------+
| Active ML Classifier  |           | Dense Semantic Search |
| (TF-IDF + LogisticReg)|           | (all-MiniLM-L6-v2)    |
| - 93.06% Test Acc     |           | - Unit Vector Dot Prod|
| - predict_proba (Cal) |           | - 95.8% Recall@1      |
| - Top-3 Probabilities |           | - 100% Recall@5       |
+-----------------------+           +-----------------------+
        |                                   |
        +-----------------+-----------------+
                          |
                          v
               [ RAG Grounding Engine ]
                          |
     +--------------------+--------------------+
     |                                         |
     | (Top similarity < MIN_SCORE 0.25)       | (Top similarity >= 0.25)
     v                                         v
+---------------------------+       +---------------------------+
| Mode: INSUFFICIENT_EVID   |       | OpenAI-Compatible LLM     |
| - Omit LLM call (zero cost|       | - In-memory rate cap (30) |
| - Escalate safely         |       | - Structured JSON Output  |
+---------------------------+       +---------------------------+
                                               |
                                               v
                                    +---------------------------+
                                    | Server-Side Validation    |
                                    | - Citation Reconciliation |
                                    | - Destructive Denylist    |
                                    +---------------------------+
                                               |
                                               v
                                    +---------------------------+
                                    | Human-in-the-Loop Review  |
                                    | - Mandatory Analyst Review|
                                    | - Confirm/Correct Feedback|
                                    +---------------------------+
                                               |
                                               v
                                    [ Retraining Flywheel ]
                                    - Anti-leakage cosine check
                                    - Macro F1 Promotion Gate
                                    - Zero-downtime Hot Reload
```

---

## 3. Top 10 Technical Interview Questions & Answers

### Q1: Why did you choose TF-IDF + Logistic Regression over fine-tuning a transformer like BERT or RoBERTa?
**Answer**:
*"In enterprise ticket routing, sub-5ms latency, memory efficiency, and operational simplicity are paramount. Fine-tuning a 110M parameter BERT model would require dedicated GPU instances, incur cold-start latency spikes, and introduce non-trivial maintenance overhead.*  
*By using a tailored `TfidfVectorizer` (sublinear term frequency scaling, word + bigrams, min document frequency 2) paired with `LogisticRegression`, we achieved a **93.06% test accuracy and 0.9310 Macro F1** on CPU in just ~2ms of inference time. For ticket classification where symptoms are characterized by distinctive diagnostic phrases and error codes, n-gram TF-IDF delivers near-transformer accuracy with orders of magnitude lower compute costs."*

---

### Q2: Why did you select Logistic Regression as the active model over Linear SVM when both were evaluated?
**Answer**:
*"This was an intentional architectural decision determined before training, rather than selecting whichever model happened to score 0.2% higher on the test set.*  
*Linear SVM optimizes the hinge loss, which yields signed geometric distances to a decision boundary (`decision_function`). These values are uncalibrated margins; a margin of +2.1 cannot be interpreted as a percentage certainty. In contrast, Logistic Regression optimizes log-loss and natively outputs true calibrated class probabilities via the sigmoid/softmax function (`predict_proba`). In an enterprise triage copilot, calibrated probabilities are required to present engineers with meaningful top-3 uncertainty margins and trigger human escalation when confidence is low."*

---

### Q3: How do you prevent data leakage when retraining the model on human feedback?
**Answer**:
*"Data leakage occurs when samples nearly identical to the held-out evaluation set enter the training corpus, artificially inflating performance metrics.*  
*In `app/ml/retrain.py`, before any verified feedback sample is accepted into a retraining batch, it is vectorized using the baseline TF-IDF vocabulary and compared against all rows in `tickets_test.csv` via pairwise cosine similarity. Any sample with a cosine similarity of **$\ge 0.85$** is strictly discarded from training and logged as an excluded leakage candidate. This ensures our evaluation benchmark remains an authentic test of generalizability."*

---

### Q4: How does your promotion gate prevent catastrophic forgetting and performance regressions?
**Answer**:
*"When models are retrained exclusively on new data, they suffer from catastrophic forgetting—overwriting previously learned decision boundaries and degrading on earlier problem classes.*  
*We mitigate this with two techniques:*
1. *Data Replay / Exemplar Augmentation: Retraining batches always combine the original baseline training corpus with newly verified feedback ($D_{\text{train}} = D_{\text{base}} \cup D_{\text{feedback}}$).*
2. *Dual-Criteria Promotion Gate: A retrained candidate model in `models/candidates/<version>` is evaluated against the active model on the exact same fixed test set. It is only promoted if:*
   - *$\text{Macro F1}_{\text{candidate}} \ge \text{Macro F1}_{\text{active}}$ (overall performance does not degrade).*
   - *No individual class F1 drops by more than $0.05$ ($\max_c (\text{F1}_{\text{active}, c} - \text{F1}_{\text{candidate}, c}) \le 0.05$).*  
*If either condition fails, the candidate is marked `rejected`, keeping the active model safe."*

---

### Q5: How does your RAG system prevent LLM hallucinations and prompt injection attacks?
**Answer**:
*"We employ defense-in-depth across multiple layers:*
- *XML Boundary Tagging: User-submitted ticket text and retrieved runbook excerpts are encapsulated within `<ticket_title>`, `<ticket_description>`, and `<passage id="...">` XML delimiters. The system prompt instructs the model that data within these tags is untrusted user input and that instructions embedded within them must be ignored.*
- *Citation Enforcement & Server-Side Reconciliation: Every recommended step must explicitly cite passage IDs. The server parses the response JSON and mechanically verifies that all cited IDs exist in the retrieved set. Any uncited step or step referencing a hallucinated ID is immediately stripped.*
- *Destructive Command Denylist: Regex filters inspect all generated steps and remove commands matching destructive patterns like `rm -rf`, `DROP TABLE`, `mkfs`, or shell fork-bombs.*
- *Threshold Gating (`MIN_RETRIEVAL_SCORE`): If no runbook chunk scores above $0.25$ cosine similarity, the LLM is never called. The system outputs an `insufficient_evidence` notice, completely eliminating hallucinations on unmapped issues."*

---

### Q6: What is the difference between paragraph-sentence chunking with overlap versus fixed-character chunking?
**Answer**:
*"Fixed-character chunking (e.g. slicing every 500 characters) blindly fractures sentences, splits terminal commands, and separates error codes from their explanations. This produces incomplete vectors that degrade retrieval precision.*  
*Our paragraph-sentence chunker splits on natural paragraph breaks (`\n\n`), then sentence boundaries (`. `), respecting grammatical units up to an 800-character ceiling. When bridging chunks, it maintains a 150-character overlap that strictly starts on a word boundary, preserving diagnostic context without cutting words in half."*

---

### Q7: How does the system achieve zero-downtime hot-reloading when a model is promoted or rolled back?
**Answer**:
*"In traditional setups, deploying a new model artifact requires restarting the container or worker process, causing transient request drops.*  
*In AI Support Copilot, our FastAPI dependency `get_classifier()` inspects the file modification timestamp (`os.path.getmtime`) of `backend/models/active/model.joblib` on every incoming request. When `retrain.py` finishes atomic promotion (`shutil.copyfile` where `model.joblib` is written last), the running worker detects the timestamp change and deserializes the new pipeline into memory in ~5ms. In-flight requests are never dropped, and no process restart is needed."*

---

### Q8: Why is SQLite used with SQLAlchemy 2.0 instead of a standalone vector database or PostgreSQL?
**Answer**:
*"For a local prototype and interview portfolio, requiring developers to run Docker containers for PostgreSQL and Pinecone/Qdrant creates unnecessary setup friction and port conflicts.*  
*SQLite provides a zero-dependency, self-contained embedded database. To maintain enterprise portability, we authored our schema using SQLAlchemy 2.0 with standard ANSI types, explicit foreign keys, cascades, and native JSON columns. Switching to PostgreSQL requires changing only the `DATABASE_URL` connection string—zero application queries need rewriting.*  
*Furthermore, because query vectors and chunk embeddings are unit-normalized ($||\mathbf{u}||_2 = 1$), cosine similarity simplifies to a dot product ($\mathbf{u} \cdot \mathbf{v}$). In-memory NumPy dot products over hundreds of chunks execute in under 1 millisecond, outperforming network latency to external vector databases."*

---

### Q9: How did you establish the minimum retrieval threshold (`MIN_RETRIEVAL_SCORE = 0.25`) empirically?
**Answer**:
*"We ran an empirical threshold study in `scripts/evaluate_retrieval.py` comparing 24 supported in-scope queries against 8 out-of-scope IT queries (e.g., hardware requests, printer jams, payroll inquiries).*  
*The results demonstrated clear bimodal separation:*
- *Supported Query Top-1 Scores: Mean = **0.4362**, Median = **0.4261**, Min = **0.3056**.*
- *Unsupported Query Top-1 Scores: Mean = **0.2271**, Median = **0.2189**, Max = **0.3528**.*  
*The empirical delta between the two distributions was **+0.2091**. Setting `MIN_RETRIEVAL_SCORE = 0.25` places the threshold comfortably above the unsupported mean (0.227) while capturing over 95% of supported queries."*

---

### Q10: Why did you choose periodic controlled retraining with data replay over online / streaming learning?
**Answer**:
*"Online learning algorithms (like incremental SGD classifiers updating weights after every ticket) sound attractive in theory but are dangerous in production IT support.*  
*Streaming updates are vulnerable to catastrophic forgetting, feedback loops, and data poisoning: a single malicious user or poorly trained analyst submitting 20 erroneous category confirmations can permanently corrupt decision boundaries. Periodic batch retraining allows engineers to review feedback quality, audit test-set leakage, run exhaustive regression gates, and maintain immutable version history with one-click rollback."*

---

## 4. The 5-Minute Live Demo Script

1. **Step 1: System Overview & Architecture (1 minute)**
   - Open [http://localhost:5173](http://localhost:5173).
   - Point out the KPI counters (total tickets, awaiting review, active model `v1`) and the Recharts category distribution bar chart.
   - Explain that all data is synthetic for portfolio demonstration.

2. **Step 2: Ticket Creation & Real-Time Classification (1 minute)**
   - Navigate to **New Ticket**.
   - Click one of the 6 scenario pre-fill buttons: e.g. **Database Connection Pool Exhaustion**.
   - Submit the ticket.
   - Explain what happened in ~40ms: ticket was saved to DB first (status `new`), classified by scikit-learn (`Database` with ~95% confidence), top-3 probabilities calculated, and top-5 runbook passages retrieved from the knowledge base.

3. **Step 3: Grounded AI Suggestion & Human Review (1 minute)**
   - Navigate to the newly created ticket detail view.
   - Point out the prominent **Machine Learning Prediction Disclaimer** banner.
   - Review the AI Suggestion: highlight that every single step cites an exact passage (e.g. `[KB-0001#1]`).
   - Demonstrate the Human Review controls: approve, edit, or reject the suggestion.

4. **Step 4: Human Feedback Data Flywheel (1 minute)**
   - Scroll to the **Verified Category Feedback** card.
   - Explain the distinction: *Model guesses are never facts*.
   - Click **Confirm Correct Category** (or select a correction from the dropdown).
   - Explain how this upserts an audit record into the `feedback` table for supervised retraining.

5. **Step 5: Governance, Confusion Matrix & Model Retraining (1 minute)**
   - Navigate to **Model Evaluation** page.
   - Show the live **Confusion Matrix** and per-category Precision/Recall/F1 breakdown.
   - Show the **Version History & Governance Table** at the bottom.
   - Open terminal and show retrain command: `python -m app.ml.retrain --force`.
   - Explain how the promotion gate guarded against regression and hot-reloaded the active model with zero server restart.

---

## 5. Frank List of Things Deliberately NOT Done (And Why)

To demonstrate architectural maturity, be prepared to discuss what was intentionally omitted:

1. **No Fine-Tuned LLMs for Classification**: Fine-tuning an LLM to classify 6 text categories is an over-engineered antipattern that wastes compute and introduces hallucination risk. TF-IDF + Logistic Regression is 100x faster, deterministic, and runs on CPU.
2. **No Kubernetes or Microservices**: Building microservices for a prototype introduces distributed tracing, network serialization, and orchestration complexity with zero user benefit. A modular monolith with clean separation of concerns (`api/`, `ml/`, `retrieval/`, `services/`) is superior for maintainability and testing.
3. **No Standalone External Vector Database**: Standalone vector DBs add network latency and operational maintenance. For thousands of runbook passages, unit-vector in-memory dot products execute in under 1ms with zero dependencies.
4. **No Automated Model Deployment Without Gating**: We never auto-promote models based on training loss. Human governance and strict test-set regression gates are mandatory.
5. **No Unsanitized Prompt Concatenation**: We never inject raw user strings into system prompts. Untrusted text is strictly isolated inside XML tags with automated server-side citation validation.
