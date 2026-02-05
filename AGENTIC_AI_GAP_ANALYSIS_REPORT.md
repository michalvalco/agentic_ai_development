# Production-Ready Agentic AI Framework: Gap Analysis and Recommendations

Your 5-capability agentic framework (Prompt Routing, Query Writing, Data Processing, Tool Orchestration, Decision Support) targeting hundreds of users with accuracy prioritized over cost has **significant implementation gaps** in four critical areas: tool orchestration, testing infrastructure, security hardening, and observability. This analysis synthesizes November 2025 best practices to provide actionable recommendations with clear prioritization.

## Executive summary: Critical gaps and priorities

Your partially implemented system requires immediate attention in three areas before production deployment. **Tool Orchestration** (not yet implemented) represents your largest functional gap—modern frameworks like LangGraph or Anthropic's Claude tool SDK now provide battle-tested patterns that would take months to build from scratch. **Testing infrastructure** gaps (no integration tests with real LLMs, no security tests) create deployment risk; the 2025 testing ecosystem offers VCR-style recording and specialized evaluation frameworks that make comprehensive testing cost-effective. **Query Writing security** needs defense-in-depth beyond basic SQL generation, as P2SQL (Prompt-to-SQL) injection attacks represent a novel attack vector that traditional SQL injection defenses don't address.

The good news: your routing implementation can leverage the semantic-router library for **50-100ms latency** versus 1-5 seconds for LLM classification, and emerging tools like SeekDB's unified data model could significantly simplify your architecture—though SeekDB is too new (released November 18, 2025) for production adoption.

## Production agentic patterns your PKB likely misses

### Memory persistence has standardized around PostgreSQL

Production systems have converged on a dual-memory architecture that your PKB should document. **Short-term memory** uses LangGraph's PostgresSaver checkpointer for session state, while **long-term memory** combines PostgreSQL with vector stores (Qdrant, Pinecone) for semantic retrieval. Jit's production agentic AppSec platform demonstrates the pattern: fact extraction runs post-session to identify learnable information, embeddings are stored with user/run metadata, and summarization triggers after **20+ messages or 10k+ tokens**.

For your scale (hundreds of users), PostgreSQL handles both checkpointing and relational storage efficiently—Redis becomes necessary only if you need sub-millisecond latency for high-throughput scenarios. The key insight from McKinsey's analysis of 50+ production deployments: **90% of agentic systems never escape pilot phase**, often because teams underestimate memory management complexity.

### Failure handling patterns have matured significantly

Production systems now implement three layers of resilience. **Exponential backoff with jitter** (2-3 attempts, 1s-60s range) handles transient failures. **Circuit breakers** proactively remove unhealthy providers from routing pools when failure rates exceed thresholds—Portkey's implementation monitors failure rates and response times, with fixed cooldown periods before re-enabling. **Self-correcting chains** pass tool errors back to the LLM with context: "The last tool call raised an exception. Try again with corrected arguments."

The Shopify Sidekick case study (ICML 2025) reveals a critical production insight: **system prompts become unwieldy at 50+ tools**. Their solution—Just-in-Time Instructions that return relevant guidance only when needed—improved cache efficiency and maintainability. For your 5 capabilities, you're safely below this threshold, but the pattern is worth documenting.

### Observability beyond LangSmith now has strong alternatives

| Tool | Self-Hostable | Best For | Free Tier |
|------|---------------|----------|-----------|
| **Langfuse** | Yes (MIT) | Prompt engineering, detailed tracing | 50K events/month |
| **Helicone** | Yes | Cost tracking, one-line proxy setup | 100K requests/month |
| **Phoenix** | Yes | Evaluation, drift detection | Unlimited self-hosted |
| **OpenLLMetry** | Yes | OpenTelemetry standardization | Free |

For hundreds of users prioritizing accuracy, **Langfuse self-hosted** provides comprehensive tracing and evaluation capabilities with native LangChain/LangGraph integration. Infrastructure cost estimate: **$50-200/month**. Teams report cost tracking alone saves "hundreds to thousands" through token usage visibility.

## Semantic routing state of the art

### The semantic-router library dominates production deployments

Aurelio AI's semantic-router library (MIT licensed) has emerged as the standard for fast intent routing. It achieves **~10ms routing decisions** versus 100-500ms for LLM classification, using embedding similarity against predefined utterances. The vLLM project's Semantic Router (August 2025) adds production-grade features: ModernBERT classifier, Rust implementation for high concurrency, and Kubernetes/Envoy integration.

For your 5 capabilities, the implementation pattern is straightforward:

```python
from semantic_router import Route, RouteLayer
from semantic_router.encoders import OpenAIEncoder

query_writing = Route(
    name="query_writing",
    utterances=["write a SQL query", "generate database query", "search query for..."]
)
# Define routes for all 5 capabilities with 15-20 utterances each
routes = [prompt_routing, query_writing, data_processing, tool_orchestration, decision_support]
layer = RouteLayer(encoder=OpenAIEncoder(), routes=routes)
```

### Hybrid routing is the production-recommended pattern

The highest-accuracy production systems use a cascading approach: **keyword filter → semantic router → LLM fallback**. Semantic routing handles ~85% of queries at 10ms latency; queries with confidence scores below threshold (typically **0.55-0.75**) escalate to LLM classification.

Published benchmarks show semantic routing achieves **92-96% accuracy** with tuned examples, while hybrid approaches reach **95-98% accuracy** at 10-100ms latency and ~$0.10-0.30 per 1000 routes. The key failure mode to design for: **multi-intent queries** like "My bill is wrong because a feature I promised isn't working" that touch multiple capabilities.

### Embedding model selection matters for routing accuracy

Counter-intuitively, **mistral-embed achieved 77.8% accuracy** (highest) on Amazon review classification benchmarks, while OpenAI's text-embedding-3-large and Cohere embed-v4.0 underperformed relative to price. For routing specifically, sentence-transformers (all-MiniLM-L6-v2) provides a strong self-hosted option with zero ongoing cost.

## SeekDB assessment: Promising but premature

SeekDB (released November 18, 2025 by OceanBase) offers an architecturally compelling unified data model combining vector, full-text, relational, JSON, and GIS data in one engine. Its in-database AI functions (`AI_EMBED`, `AI_RERANK`, `AI_COMPLETE`) could theoretically simplify your tool orchestration by keeping RAG operations in-database.

**Current status (9 days post-release):**
- GitHub: 629 stars, 52 forks, **15+ open issues** including several bugs
- No independent benchmarks available
- No standalone LangChain/LlamaIndex packages yet
- Golang SDK requested but not available
- Single-node only (distributed requires full OceanBase)

**Recommendation:** Evaluate in sandbox now for potential Q2 2026 production adoption. For immediate needs, **pgvector + PostgreSQL** remains the proven choice for your scale.

## Query writing security requires defense-in-depth

### P2SQL attacks represent a novel threat your PKB should cover

Academic research (arxiv.org/abs/2308.01990) documented Prompt-to-SQL injection attacks where malicious prompts cause LLMs to generate harmful SQL. Testing found LangChain and LlamaIndex frameworks **"highly susceptible"** to these attacks. The ToxicSQL framework (arxiv.org/abs/2503.05445) demonstrated backdoor attacks using semantic triggers that remain covert while generating SQL injection payloads.

OWASP's Top 10 for LLMs 2025 ranks **Prompt Injection as the #1 risk**, with Insecure Output Handling (SQL injection from LLM outputs) as a specific concern.

### Implement this 6-layer security architecture

1. **Input validation**: Sanitize user prompts, check for attack patterns, apply rate limiting
2. **Constrained LLM generation**: System prompts requiring SELECT-only, parameterized placeholders, schema-restricted output
3. **AST-based validation** (sqlglot): Parse SQL, verify allowed tables/columns, detect dangerous patterns
4. **Parameterization**: Convert any remaining literals to prepared statement parameters
5. **Database-level enforcement**: Read-only user, Row-Level Security policies, query timeouts (5-30s)
6. **Result handling**: PII detection/masking, result size limits, audit logging

**sqlglot** is the recommended tool for AST parsing—it supports 31+ SQL dialects with full query manipulation capabilities. The template-based approach (LLM selects from predefined query templates + parameters) provides the strongest security when accuracy requirements permit.

## Tool orchestration: Build vs. buy analysis

### The framework landscape has consolidated

Your unimplemented Tool Orchestration capability benefits from significant framework maturation in 2025:

| Framework | Architecture | Learning Curve | Best For |
|-----------|-------------|----------------|----------|
| **LangGraph** | Graph-based DAG | High | Complex workflows, human-in-loop |
| **Anthropic Claude SDK** | Server tools | Low | Claude deployments, tool search |
| **Semantic Kernel** | Plugin/skills | Medium | .NET/Microsoft ecosystem |
| **CrewAI** | Role-based teams | Low-Medium | Rapid prototyping |
| **DSPy** | Programmatic | Medium-High | Prompt optimization research |

### Recommended approach: LangGraph with custom reliability layers

For your requirements (hundreds of users, accuracy priority), **LangGraph provides the most comprehensive stateful workflow support** with built-in checkpointing, human-in-the-loop capabilities, and LangSmith integration. However, documented pain points include steep learning curve, debugging complexity in graph structures, and noted instability from fast-evolving codebase.

**Hybrid recommendation:**
- **Buy**: LangGraph for core orchestration, Portkey/LiteLLM for rate limiting and provider failover
- **Build**: Domain-specific tools, custom guardrails, integration layer, circuit breaker tuning

### Native tool calling has advanced significantly

Anthropic's November 2025 release introduced **Tool Search Tool**—Claude can dynamically discover tools from thousands available, solving the context window bloat problem (previously 50K-134K+ tokens for tool definitions at scale). OpenAI's structured outputs (`strict: true`) guarantee schema validation but aren't compatible with parallel function calls.

## Testing non-deterministic systems: Filling your gaps

### VCR-style recording solves the cost problem

Your integration testing gap can be addressed cost-effectively using vcr-langchain:

```python
import vcr_langchain as vcr
from langchain.llms import OpenAI

@vcr.use_cassette()
def test_langchain_pipeline():
    llm = OpenAI(model_name="text-ada-001")
    result = llm("Generate SQL for user lookup")
    # First run: real API call, records response
    # Subsequent runs: FREE replay from cassette
```

First test execution costs real API calls; all subsequent CI runs replay recorded responses at **zero API cost** with deterministic behavior.

### Assertion strategies for non-deterministic outputs

Three patterns have emerged for validating LLM outputs:

1. **Semantic similarity**: Compute cosine similarity between embedded generation and target (SemScore approach correlates highly with human judgment)
2. **LLM-as-judge**: GPT-4 evaluates responses using chain-of-thought reasoning before scoring; requires `reasoning_steps` BEFORE score in structured output
3. **Structured validation**: JSON schema validation with Pydantic, behavioral assertions ("does output contain customer name?")

### Recommended evaluation framework stack

| Use Case | Tool | Why |
|----------|------|-----|
| Pytest-style unit testing | **DeepEval** | 30+ built-in metrics, CI/CD native |
| RAG evaluation | **RAGAS** | Research-backed precision/recall/faithfulness |
| Security scanning | **Promptfoo + Garak** | Red teaming, prompt injection testing |
| Observability + evals | **Phoenix** | Open-source, self-hostable, OpenTelemetry |

### Security testing is non-negotiable

**Garak** (NVIDIA) provides comprehensive security vulnerability scanning:
```bash
garak --model_type huggingface --model_name gpt2 --probes promptinject
```

Promptfoo's red teaming generates attacks automatically:
```bash
npx promptfoo@latest redteam generate --plugins harmful,pii --strategies jailbreak,prompt-injection
```

Run security scans **daily or weekly on schedule** in CI/CD pipelines.

## Prioritized implementation roadmap

### Phase 1: Critical gaps (Weeks 1-4)

| Priority | Item | Effort | Impact |
|----------|------|--------|--------|
| **P0** | Query Writing security layers (sqlglot validation, RLS, read-only users) | 1 week | Prevents production incidents |
| **P0** | Tool Orchestration foundation (LangGraph setup, basic reliability) | 2 weeks | Enables core functionality |
| **P0** | Integration testing with VCR recording | 1 week | Enables safe deployments |

### Phase 2: Production hardening (Weeks 5-8)

| Priority | Item | Effort | Impact |
|----------|------|--------|--------|
| **P1** | Semantic routing implementation (semantic-router + LLM fallback) | 1 week | 50x latency improvement |
| **P1** | Observability setup (Langfuse self-hosted) | 3 days | Debugging capability |
| **P1** | Rate limiting and budget enforcement (Portkey/LiteLLM) | 1 week | Cost control |
| **P1** | Security testing in CI/CD (Garak, Promptfoo red team) | 3 days | Attack surface coverage |

### Phase 3: Optimization (Weeks 9-12)

| Priority | Item | Effort | Impact |
|----------|------|--------|--------|
| **P2** | Memory persistence (PostgresSaver + long-term memory) | 1 week | Session continuity |
| **P2** | Circuit breakers and fallback chains | 1 week | Resilience |
| **P2** | Evaluation framework setup (DeepEval + RAGAS) | 1 week | Quality metrics |
| **P3** | SeekDB evaluation for unified data model | 1 week | Future architecture |

## Maturity assessment of recommendations

### Well-established (safe to adopt now)

- **LangGraph** for orchestration (thousands of production deployments)
- **semantic-router** library (MIT, production-proven)
- **sqlglot** for SQL parsing (widely used in Apache Superset, Databricks)
- **PostgreSQL + pgvector** for vector storage
- **VCR-style recording** for integration tests
- **OWASP Top 10 for LLMs** security guidance
- **DeepEval, RAGAS, Promptfoo** evaluation frameworks

### Emerging (adopt with caution)

- **Anthropic Tool Search Tool** (beta: advanced-tool-use-2025-11-20)
- **vLLM Semantic Router** (August 2025, 2000+ stars but newer)
- **Microsoft Agent Framework** (recently unified Semantic Kernel + AutoGen)
- **LLM-as-judge patterns** (strong correlation with human judgment, but expensive)

### Experimental (monitor, don't adopt yet)

- **SeekDB** (released November 18, 2025—too new for production)
- **In-database LLM inference** (interesting but unproven at scale)
- **DSPy for production** (excellent for research, production patterns still emerging)

## Key resources for your PKB

### Must-read production case studies
- Shopify Sidekick (ICML 2025): Production lessons at scale
- McKinsey "One Year of Agentic AI": 50+ deployment analysis
- Jit memory architecture: Dual memory implementation

### Essential documentation
- LangGraph: langchain-ai.github.io/langgraph
- semantic-router: github.com/aurelio-labs/semantic-router
- sqlglot: github.com/tobymao/sqlglot
- OWASP Top 10 for LLMs: genai.owasp.org/llm-top-10

### Evaluation frameworks
- DeepEval: deepeval.com
- RAGAS: docs.ragas.io
- Promptfoo: promptfoo.dev
- Phoenix: docs.arize.com/phoenix
- Garak (security): github.com/NVIDIA/garak

### Observability platforms
- Langfuse: langfuse.com
- Helicone: helicone.ai

The agentic AI landscape has matured significantly in 2025, with clear patterns emerging for memory, routing, reliability, and testing. Your 13 PKB documents likely cover theoretical foundations well—these recommendations focus on the production-specific patterns and tools that have emerged from real deployments at scale.