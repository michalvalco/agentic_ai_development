# SeekDB: AI-Native Hybrid Search Database

**Primary Sources:**
- GitHub Repository: https://github.com/oceanbase/seekdb
- Official Website: https://www.oceanbase.ai/
- Python SDK: https://github.com/oceanbase/pyseekdb
- OceanBase Documentation: https://www.oceanbase.com/

**Date Accessed:** November 27, 2025
**Release Date:** November 18, 2025 (OceanBase Annual Conference)
**License:** Apache 2.0

---

## Relevance Statement

SeekDB represents a paradigm shift in how we approach data infrastructure for AI applications. Rather than stitching together multiple systems (PostgreSQL + pgvector + Elasticsearch + application-layer embedding), SeekDB unifies vector, text, structured, and semi-structured data in a single engine with native AI workflows.

**Why SeekDB Matters for agentic_ai_development:**

This directly addresses pain points we've documented elsewhere in our PKB:

1. **Query Writing** → Generate SQL that targets SeekDB's hybrid search syntax, vector operations, and AI function calls. The database handles complexity; agents generate queries.

2. **Data Processing** → SeekDB can serve as the transformation layer—documents in, structured searchable data out, with embeddings generated automatically inside the database.

3. **Tool Orchestration** → In-database AI functions simplify tool chains. Instead of orchestrating embedding service → vector store → reranker → LLM separately, SeekDB handles the pipeline internally. Fewer moving parts, fewer failure modes.

4. **Decision Support** → Hybrid search (semantic + keyword + structured) provides better context retrieval for multi-step reasoning. More precise recall with less prompt engineering.

5. **Prompt Routing** → SeekDB as memory/context layer can inform routing decisions based on historical queries, document clustering, and user patterns.

**The Hard Truth:** Most enterprise AI pilots fail not because of model limitations but because of fragmented multimodal data, overly complex systems, and difficulties in access control. SeekDB is designed specifically to address these infrastructure problems.

**Critical Understanding:** SeekDB is brand new (released November 18, 2025). Early-adopter territory. The core OceanBase engine is battle-tested at Alibaba scale, but SeekDB-specific features need real-world validation.

---

## Key Concepts

### What Makes SeekDB "AI-Native"?

Traditional databases store data. AI-native databases *understand* data semantics. The distinction is constitutive, not decorative:

**Traditional Approach:**
```
Application → Embedding API → Vector DB → Search Results → 
Reranker API → LLM API → Response
```

**SeekDB Approach:**
```
Application → SeekDB (handles embedding, search, reranking, inference) → Response
```

SeekDB runs embedding, reranking, LLM inference, and prompt management *inside the database*, supporting a complete document-in/data-out RAG workflow.

### Unified Data Model

SeekDB unifies five data types in a single engine:

| Data Type | Use Case | Traditional Solution |
|-----------|----------|---------------------|
| Relational | Structured business data | PostgreSQL, MySQL |
| Vector | Semantic similarity search | Pinecone, Milvus, Chroma |
| Full-Text | Keyword search, BM25 | Elasticsearch, OpenSearch |
| JSON | Semi-structured documents | MongoDB, PostgreSQL JSONB |
| GIS | Geospatial queries | PostGIS, specialized systems |

**Why Unification Matters:**

Hybrid search that combines these types in a single query is where the real value emerges. Consider a product search:

```sql
-- Single query combining vector similarity, keyword match, and structured filters
SELECT product_name, price, description,
       l2_distance(embedding, '[query_vector]') AS semantic_score,
       MATCH(description) AGAINST('search terms') AS text_score
FROM products
WHERE category = 'electronics'
  AND price BETWEEN 100 AND 500
  AND MATCH(description) AGAINST('search terms')
ORDER BY semantic_score APPROXIMATE
LIMIT 10;
```

Without unification, this requires application-layer orchestration of multiple database calls with result merging.

### Hybrid Search Architecture

SeekDB supports multi-path retrieval in a single SQL query:

**Vector Search:** Semantic similarity using embeddings (cosine, L2, inner product)
**Full-Text Search:** BM25-based keyword matching with IK parser support
**Structured Filters:** Standard SQL WHERE clauses
**Combined Ranking:** Weighted scores, Reciprocal Rank Fusion (RRF), or LLM-based reranking

**Reciprocal Rank Fusion (RRF) Explained:**

RRF combines multiple ranked lists without requiring score normalization:

```
RRF_score(d) = Σ 1 / (k + rank_i(d))
```

Where `k` is a constant (typically 60) and `rank_i(d)` is document d's rank in result list i. This is surprisingly robust—it outperforms simple score averaging in most hybrid search scenarios.

---

## Technical Specifications

### System Requirements

| Deployment Mode | CPU | Memory | Storage |
|-----------------|-----|--------|---------|
| Embedded (minimum) | 1 core | 2 GB | Variable |
| Single-Node (recommended) | 4+ cores | 8+ GB | SSD |
| Production | 8+ cores | 16+ GB | NVMe SSD |

**Critical Note:** 1C2G is functional for prototyping but not production workloads.

### Deployment Modes

**1. Embedded Mode** (Local Development, Edge Devices)
```python
import pyseekdb

client = pyseekdb.Client(
    path="./seekdb.db",
    database="test"
)
```
- Single pip install
- No separate server process
- Ideal for agents, local applications, prototyping
- SQLite-like simplicity with vector capabilities

**2. Client/Server Mode** (Production)
```python
client = pyseekdb.Client(
    host="127.0.0.1",
    port=2881,
    database="test",
    user="root",
    password=""
)
```
- Separate server process
- Multi-client support
- Production-grade reliability

**3. OceanBase Cloud Mode** (Enterprise Scale)
```python
client = pyseekdb.Client(
    host="your-instance.oceanbase.com",
    port=2881,
    tenant="your_tenant",
    database="your_db",
    user="your_user",
    password="your_password"
)
```
- Managed service
- Distributed architecture
- Enterprise features (backup, monitoring, etc.)

### Feature Comparison Matrix

| Feature | SeekDB | Chroma | Milvus | PostgreSQL +pgvector | Elasticsearch |
|---------|--------|--------|--------|---------------------|---------------|
| Embedded | ✅ | ✅ | ✅ | ❌ | ❌ |
| Single-Node | ✅ | ✅ | ✅ | ✅ | ✅ |
| Distributed | ❌* | ❌ | ✅ | ❌ | ✅ |
| MySQL Compatible | ✅ | ❌ | ❌ | ❌ | ❌ |
| Vector Search | ✅ | ✅ | ✅ | ✅ | ✅ |
| Full-Text Search | ✅ | ✅ | ✅ | ✅ | ✅✅ |
| Hybrid Search | ✅ | ✅ | ✅ | ⚠️ | ⚠️ |
| OLTP | ✅ | ❌ | ❌ | ✅ | ❌ |
| OLAP | ✅ | ❌ | ❌ | ✅ | ⚠️ |
| In-DB AI Functions | ✅ | ❌ | ❌ | ❌ | ❌ |
| License | Apache 2.0 | Apache 2.0 | Apache 2.0 | PostgreSQL | AGPL/SSPL/Elastic |

*Distributed mode available via OceanBase proper, not yet in SeekDB standalone

---

## Implementation Patterns

### Pattern 1: Basic Collection (ChromaDB-like API)

SeekDB provides a high-level Python API familiar to ChromaDB users:

```python
import pyseekdb
from pyseekdb import DefaultEmbeddingFunction

# Create client (embedded mode)
client = pyseekdb.Client(
    path="./seekdb.db",
    database="test"
)

# Create collection with automatic embedding
collection = client.create_collection(
    name="documents",
    embedding_function=DefaultEmbeddingFunction()  # 384 dimensions by default
)

# Add documents (embeddings generated automatically)
documents = [
    "Machine learning is a subset of artificial intelligence",
    "Python is a popular programming language",
    "Vector databases enable semantic search"
]
ids = ["doc1", "doc2", "doc3"]

collection.add(
    ids=ids,
    documents=documents,
    metadatas=[
        {"category": "AI", "priority": 1},
        {"category": "Programming", "priority": 2},
        {"category": "Database", "priority": 1}
    ]
)

# Query with text (embedding generated automatically)
results = collection.query(
    query_texts="artificial intelligence applications",
    n_results=3
)

# Results include ids, distances, documents, metadatas
for i, doc_id in enumerate(results['ids'][0]):
    print(f"ID: {doc_id}, Distance: {results['distances'][0][i]:.4f}")
    print(f"Document: {results['documents'][0][i]}")
    print(f"Metadata: {results['metadatas'][0][i]}")
```

**Key Insight:** The `DefaultEmbeddingFunction()` uses a built-in model. For production, you'll want to specify your embedding model explicitly for consistency with your broader system.

### Pattern 2: SQL-Based Hybrid Search

For more control, use SQL directly:

```python
from sqlalchemy import create_engine, text

# Connect via MySQL protocol
engine = create_engine("mysql+pymysql://root:@127.0.0.1:2881/test")

with engine.connect() as conn:
    # Create table with vector column
    conn.execute(text("""
        CREATE TABLE IF NOT EXISTS articles (
            id INT PRIMARY KEY AUTO_INCREMENT,
            title VARCHAR(255),
            content TEXT,
            embedding VECTOR(384),
            category VARCHAR(50),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FULLTEXT INDEX idx_fts(content) WITH PARSER ik,
            VECTOR INDEX idx_vec (embedding) WITH(DISTANCE=l2, TYPE=hnsw, LIB=vsag)
        ) ORGANIZATION = HEAP
    """))
    
    # Hybrid search: vector + full-text + structured filter
    results = conn.execute(text("""
        SELECT 
            id, title, content,
            l2_distance(embedding, :query_embedding) AS vector_score,
            MATCH(content) AGAINST(:keywords IN NATURAL LANGUAGE MODE) AS text_score
        FROM articles
        WHERE category = :category
          AND MATCH(content) AGAINST(:keywords IN NATURAL LANGUAGE MODE)
        ORDER BY vector_score APPROXIMATE
        LIMIT 10
    """), {
        "query_embedding": query_vector_as_string,
        "keywords": "machine learning AI",
        "category": "technology"
    })
```

**Critical Implementation Details:**

1. `ORGANIZATION = HEAP` — Required for vector columns
2. `VECTOR INDEX ... WITH(DISTANCE=l2, TYPE=hnsw, LIB=vsag)` — Specifies HNSW index with VSAG library
3. `ORDER BY ... APPROXIMATE` — Uses ANN search for speed vs exact search
4. `WITH PARSER ik` — IK parser for CJK text; use default parser for English

### Pattern 3: In-Database RAG Pipeline

SeekDB can run the complete RAG pipeline internally:

```sql
-- Theoretical pattern (verify against current documentation)
-- This represents the in-database AI workflow capability

-- 1. Document ingestion with automatic embedding
INSERT INTO knowledge_base (content, metadata)
VALUES ('Your document content here', '{"source": "manual", "date": "2025-11-27"}');
-- Embedding can be generated via trigger or AI function

-- 2. Query with built-in reranking
SELECT 
    content,
    metadata,
    vector_score,
    text_score,
    RERANK(content, 'user query', 'model_name') AS rerank_score
FROM knowledge_base
WHERE /* hybrid search conditions */
ORDER BY rerank_score DESC
LIMIT 5;

-- 3. In-database LLM inference (if configured)
SELECT 
    LLM_GENERATE(
        'Answer based on context: ' || GROUP_CONCAT(content),
        'model_name'
    ) AS answer
FROM (
    SELECT content FROM knowledge_base
    WHERE /* retrieval logic */
    LIMIT 5
) contexts;
```

**Important Caveat:** The in-database AI functions are a key selling point but documentation is still emerging. Verify exact syntax and available models against the current pyseekdb and SeekDB documentation.

### Pattern 4: Agent Memory System

SeekDB is explicitly designed for agentic AI memory:

```python
import pyseekdb
from datetime import datetime
import json

class AgentMemory:
    """
    Persistent memory system for AI agents using SeekDB.
    Supports semantic search over conversation history and facts.
    """
    
    def __init__(self, db_path: str = "./agent_memory.db"):
        self.client = pyseekdb.Client(path=db_path, database="memory")
        self._init_collections()
    
    def _init_collections(self):
        # Short-term: Recent conversation turns
        self.conversations = self.client.get_or_create_collection(
            name="conversations",
            metadata={"type": "episodic"}
        )
        
        # Long-term: Extracted facts and preferences
        self.facts = self.client.get_or_create_collection(
            name="facts",
            metadata={"type": "semantic"}
        )
        
        # Working: Current task context
        self.working = self.client.get_or_create_collection(
            name="working_memory",
            metadata={"type": "working"}
        )
    
    def add_conversation_turn(
        self, 
        role: str, 
        content: str, 
        metadata: dict = None
    ):
        """Store a conversation turn with timestamp."""
        turn_id = f"turn_{datetime.now().isoformat()}"
        meta = {
            "role": role,
            "timestamp": datetime.now().isoformat(),
            **(metadata or {})
        }
        self.conversations.add(
            ids=[turn_id],
            documents=[content],
            metadatas=[meta]
        )
        return turn_id
    
    def add_fact(self, fact: str, source: str, confidence: float = 1.0):
        """Store an extracted fact for long-term memory."""
        fact_id = f"fact_{hash(fact)}"
        self.facts.upsert(
            ids=[fact_id],
            documents=[fact],
            metadatas=[{
                "source": source,
                "confidence": confidence,
                "created": datetime.now().isoformat()
            }]
        )
        return fact_id
    
    def recall_relevant(
        self, 
        query: str, 
        n_conversations: int = 5,
        n_facts: int = 3
    ) -> dict:
        """Retrieve relevant memories for current context."""
        conv_results = self.conversations.query(
            query_texts=query,
            n_results=n_conversations
        )
        
        fact_results = self.facts.query(
            query_texts=query,
            n_results=n_facts
        )
        
        return {
            "recent_context": self._format_results(conv_results),
            "relevant_facts": self._format_results(fact_results)
        }
    
    def _format_results(self, results: dict) -> list:
        """Format query results for prompt injection."""
        formatted = []
        for i, doc_id in enumerate(results['ids'][0]):
            formatted.append({
                "id": doc_id,
                "content": results['documents'][0][i],
                "metadata": results['metadatas'][0][i],
                "relevance": 1 - results['distances'][0][i]  # Convert distance to similarity
            })
        return formatted
    
    def clear_working_memory(self):
        """Reset working memory for new task."""
        self.client.delete_collection("working_memory")
        self.working = self.client.create_collection(
            name="working_memory",
            metadata={"type": "working"}
        )
```

**Usage in Agent Loop:**

```python
memory = AgentMemory()

# During conversation
memory.add_conversation_turn("user", "What's the weather like in Paris?")
memory.add_conversation_turn("assistant", "Currently 15°C and partly cloudy in Paris.")

# Extract and store facts
memory.add_fact(
    fact="User is interested in Paris weather",
    source="conversation_inference",
    confidence=0.8
)

# Before generating response, recall context
context = memory.recall_relevant("Paris travel recommendations")
# Inject context['recent_context'] and context['relevant_facts'] into prompt
```

---

## Integration Patterns

### LangChain Integration

SeekDB integrates with LangChain's vector store abstraction:

```python
# Note: Verify against current langchain-community package
from langchain_community.vectorstores import SeekDB
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()

# Create vector store
vectorstore = SeekDB.from_documents(
    documents=docs,
    embedding=embeddings,
    connection_string="mysql://root:@127.0.0.1:2881/langchain_db"
)

# Use as retriever
retriever = vectorstore.as_retriever(
    search_type="hybrid",  # If supported
    search_kwargs={"k": 5}
)
```

**Caveat:** LangChain integration may be through `langchain-community` or a dedicated `langchain-seekdb` package. Check PyPI and LangChain docs for current status.

### LlamaIndex Integration

```python
# Note: Verify against current llama-index package
from llama_index.vector_stores.seekdb import SeekDBVectorStore
from llama_index.core import VectorStoreIndex, StorageContext

vector_store = SeekDBVectorStore(
    host="127.0.0.1",
    port=2881,
    database="llamaindex_db"
)

storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex.from_documents(
    documents,
    storage_context=storage_context
)
```

### MCP (Model Context Protocol) Integration

SeekDB supports MCP for LLM tool integration:

```json
{
  "name": "seekdb_search",
  "description": "Search the knowledge base using hybrid semantic and keyword search",
  "parameters": {
    "type": "object",
    "properties": {
      "query": {
        "type": "string",
        "description": "The search query"
      },
      "collection": {
        "type": "string",
        "description": "Collection to search"
      },
      "n_results": {
        "type": "integer",
        "default": 5
      }
    },
    "required": ["query", "collection"]
  }
}
```

This enables agents to use SeekDB as a tool directly through function calling.

---

## Production Considerations

### Indexing Strategy

**Vector Index Options:**

```sql
-- HNSW (Hierarchical Navigable Small World) - Recommended for most cases
VECTOR INDEX idx_vec (embedding) WITH(
    DISTANCE=l2,        -- l2, cosine, or inner_product
    TYPE=hnsw,          -- Index type
    LIB=vsag,           -- Library implementation
    M=16,               -- Number of connections per layer (default: 16)
    EF_CONSTRUCTION=200 -- Build-time search width (default: 200)
)

-- IVF (Inverted File) - Better for very large datasets
VECTOR INDEX idx_vec (embedding) WITH(
    DISTANCE=cosine,
    TYPE=ivf,
    NLIST=1024          -- Number of clusters
)
```

**Full-Text Index Options:**

```sql
-- Standard parser (English, European languages)
FULLTEXT INDEX idx_fts(content)

-- IK parser (Chinese, Japanese, Korean)
FULLTEXT INDEX idx_fts(content) WITH PARSER ik
```

### Performance Tuning

**Query-Time Parameters:**

```sql
-- Control ANN search precision vs speed
SET @ef_search = 100;  -- Higher = more accurate, slower

SELECT * FROM documents
WHERE /* conditions */
ORDER BY l2_distance(embedding, @query_vec) APPROXIMATE
LIMIT 10;
```

**Batch Operations:**

```python
# Batch insert for bulk loading
collection.add(
    ids=batch_ids,          # List of 1000+ IDs
    documents=batch_docs,   # Corresponding documents
    metadatas=batch_meta,
    batch_size=500          # Process in chunks
)
```

### Monitoring and Observability

```sql
-- Check index status
SHOW INDEX FROM your_table;

-- Query execution plan
EXPLAIN SELECT * FROM documents
WHERE MATCH(content) AGAINST('search terms')
ORDER BY l2_distance(embedding, @vec) APPROXIMATE
LIMIT 10;

-- Table statistics
ANALYZE TABLE your_table;
```

### Backup and Recovery

```bash
# Logical backup (MySQL compatible)
mysqldump -h 127.0.0.1 -P 2881 -u root your_database > backup.sql

# For embedded mode, the database file can be copied directly
cp ./seekdb.db ./backup/seekdb_$(date +%Y%m%d).db
```

---

## Use Case Implementations

### Use Case 1: Enterprise Knowledge Base

```python
"""
Complete implementation of a searchable knowledge base
with document ingestion, chunking, and hybrid search.
"""

import pyseekdb
from typing import List, Dict, Any
import hashlib

class KnowledgeBase:
    def __init__(self, db_path: str, chunk_size: int = 500, chunk_overlap: int = 50):
        self.client = pyseekdb.Client(path=db_path, database="kb")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self.documents = self.client.get_or_create_collection(
            name="documents",
            metadata={"description": "Chunked document content"}
        )
    
    def _chunk_text(self, text: str) -> List[str]:
        """Simple character-based chunking with overlap."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - self.chunk_overlap
        return chunks
    
    def _generate_chunk_id(self, doc_id: str, chunk_idx: int) -> str:
        """Generate deterministic chunk ID."""
        return hashlib.md5(f"{doc_id}_{chunk_idx}".encode()).hexdigest()[:16]
    
    def ingest_document(
        self, 
        doc_id: str, 
        content: str, 
        metadata: Dict[str, Any] = None
    ) -> int:
        """Ingest a document by chunking and storing."""
        chunks = self._chunk_text(content)
        
        chunk_ids = []
        chunk_docs = []
        chunk_metas = []
        
        for idx, chunk in enumerate(chunks):
            chunk_ids.append(self._generate_chunk_id(doc_id, idx))
            chunk_docs.append(chunk)
            chunk_metas.append({
                "doc_id": doc_id,
                "chunk_index": idx,
                "total_chunks": len(chunks),
                **(metadata or {})
            })
        
        self.documents.add(
            ids=chunk_ids,
            documents=chunk_docs,
            metadatas=chunk_metas
        )
        
        return len(chunks)
    
    def search(
        self, 
        query: str, 
        n_results: int = 5,
        filter_metadata: Dict[str, Any] = None
    ) -> List[Dict]:
        """Search knowledge base with optional metadata filtering."""
        results = self.documents.query(
            query_texts=query,
            n_results=n_results,
            where=filter_metadata
        )
        
        formatted = []
        for i in range(len(results['ids'][0])):
            formatted.append({
                "chunk_id": results['ids'][0][i],
                "content": results['documents'][0][i],
                "metadata": results['metadatas'][0][i],
                "relevance_score": 1 - results['distances'][0][i]
            })
        
        return formatted
    
    def get_document_chunks(self, doc_id: str) -> List[Dict]:
        """Retrieve all chunks for a specific document."""
        results = self.documents.get(
            where={"doc_id": doc_id}
        )
        
        # Sort by chunk index
        chunks = []
        for i in range(len(results['ids'])):
            chunks.append({
                "chunk_id": results['ids'][i],
                "content": results['documents'][i],
                "metadata": results['metadatas'][i]
            })
        
        return sorted(chunks, key=lambda x: x['metadata']['chunk_index'])


# Usage
kb = KnowledgeBase("./knowledge.db")

# Ingest documents
kb.ingest_document(
    doc_id="policy_001",
    content="Your long document content here...",
    metadata={"type": "policy", "department": "HR", "year": 2025}
)

# Search
results = kb.search(
    query="vacation policy for employees",
    n_results=5,
    filter_metadata={"department": "HR"}
)
```

### Use Case 2: Semantic Code Search

```python
"""
Code search system using SeekDB for semantic understanding
of code snippets and documentation.
"""

import pyseekdb
import ast
from typing import Optional

class CodeSearchEngine:
    def __init__(self, db_path: str):
        self.client = pyseekdb.Client(path=db_path, database="code")
        
        self.functions = self.client.get_or_create_collection(
            name="functions",
            metadata={"description": "Function definitions with docstrings"}
        )
        
        self.classes = self.client.get_or_create_collection(
            name="classes",
            metadata={"description": "Class definitions"}
        )
    
    def index_python_file(self, filepath: str, content: str):
        """Parse and index a Python file."""
        try:
            tree = ast.parse(content)
        except SyntaxError:
            return 0
        
        indexed = 0
        
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                docstring = ast.get_docstring(node) or ""
                signature = f"def {node.name}({self._get_args(node)})"
                
                self.functions.add(
                    ids=[f"{filepath}::{node.name}"],
                    documents=[f"{signature}\n{docstring}"],
                    metadatas=[{
                        "filepath": filepath,
                        "name": node.name,
                        "lineno": node.lineno,
                        "type": "function"
                    }]
                )
                indexed += 1
                
            elif isinstance(node, ast.ClassDef):
                docstring = ast.get_docstring(node) or ""
                methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
                
                self.classes.add(
                    ids=[f"{filepath}::{node.name}"],
                    documents=[f"class {node.name}\n{docstring}\nMethods: {', '.join(methods)}"],
                    metadatas=[{
                        "filepath": filepath,
                        "name": node.name,
                        "lineno": node.lineno,
                        "type": "class",
                        "methods": methods
                    }]
                )
                indexed += 1
        
        return indexed
    
    def _get_args(self, node: ast.FunctionDef) -> str:
        """Extract function arguments as string."""
        args = []
        for arg in node.args.args:
            args.append(arg.arg)
        return ", ".join(args)
    
    def search_functions(self, query: str, n_results: int = 5):
        """Search for functions by semantic meaning."""
        return self.functions.query(
            query_texts=query,
            n_results=n_results
        )
    
    def search_classes(self, query: str, n_results: int = 5):
        """Search for classes by semantic meaning."""
        return self.classes.query(
            query_texts=query,
            n_results=n_results
        )
    
    def search_all(self, query: str, n_results: int = 10):
        """Search across all code elements."""
        func_results = self.search_functions(query, n_results // 2)
        class_results = self.search_classes(query, n_results // 2)
        
        # Merge and sort by distance
        all_results = []
        
        for i in range(len(func_results['ids'][0])):
            all_results.append({
                "id": func_results['ids'][0][i],
                "content": func_results['documents'][0][i],
                "metadata": func_results['metadatas'][0][i],
                "distance": func_results['distances'][0][i]
            })
        
        for i in range(len(class_results['ids'][0])):
            all_results.append({
                "id": class_results['ids'][0][i],
                "content": class_results['documents'][0][i],
                "metadata": class_results['metadatas'][0][i],
                "distance": class_results['distances'][0][i]
            })
        
        return sorted(all_results, key=lambda x: x['distance'])[:n_results]
```

---

## Comparison with Alternatives

### SeekDB vs ChromaDB

| Aspect | SeekDB | ChromaDB |
|--------|--------|----------|
| **Sweet Spot** | Production hybrid search | Quick prototyping |
| **Data Types** | Vector + Text + SQL + JSON + GIS | Vector + Metadata |
| **SQL Support** | Full MySQL compatibility | No SQL |
| **Hybrid Search** | Native, single query | Application-layer |
| **Scale** | Billions (via OceanBase) | Millions |
| **Maturity** | New (Nov 2025) | Established |
| **Community** | Emerging | Large |

**When to Choose SeekDB:** You need hybrid search, SQL compatibility, or plan to scale beyond Chroma's limits.

**When to Choose ChromaDB:** Rapid prototyping, pure vector use cases, or need mature community support.

### SeekDB vs PostgreSQL + pgvector

| Aspect | SeekDB | PostgreSQL + pgvector |
|--------|--------|----------------------|
| **Setup** | Single install | PostgreSQL + extension |
| **Hybrid Search** | Native, optimized | Manual join/merge |
| **Full-Text** | Built-in with IK parser | Built-in (English-focused) |
| **AI Functions** | In-database | External services |
| **Embedded Mode** | Yes | No |
| **Ecosystem** | Growing | Massive |

**When to Choose SeekDB:** AI-native workflows, need embedded mode, or building from scratch.

**When to Choose pgvector:** Existing PostgreSQL investment, need proven ecosystem, or complex relational requirements.

### SeekDB vs Elasticsearch

| Aspect | SeekDB | Elasticsearch |
|--------|--------|---------------|
| **Primary Strength** | Unified AI database | Text search at scale |
| **Vector Search** | Native | Added (dense_vector) |
| **ACID Transactions** | Yes | No |
| **License** | Apache 2.0 | AGPL/SSPL/Elastic |
| **Complexity** | Lower | Higher |
| **Full-Text Quality** | Good | Excellent |

**When to Choose SeekDB:** Need transactions, prefer simpler stack, or want AI-native features.

**When to Choose Elasticsearch:** Pure search workloads, need Elasticsearch's advanced text features, or existing ELK investment.

---

## Limitations and Caveats

### Current Limitations (as of November 2025)

1. **Brand New Release** — Released November 18, 2025. Limited production validation. Expect edge cases and documentation gaps.

2. **Distributed Mode** — SeekDB standalone doesn't support distributed deployment yet. For distributed scale, need full OceanBase deployment.

3. **Community Size** — Small community compared to established alternatives. Fewer Stack Overflow answers, tutorials, third-party tools.

4. **Documentation** — Some documentation may be Chinese-first. English docs are improving but not comprehensive.

5. **Framework Integrations** — While 30+ frameworks claimed, verify specific integration status for your stack.

6. **In-Database AI** — The in-database embedding/inference features are powerful but least documented. Verify before relying on them.

### Risk Mitigation

1. **Start with Embedded Mode** — Low commitment way to evaluate.

2. **Abstract the Interface** — Use repository pattern so you can swap implementations if needed.

3. **Benchmark Your Use Case** — Don't trust marketing numbers; test with your data and queries.

4. **Keep Alternatives in Mind** — Design so you could migrate to pgvector or Milvus if necessary.

5. **Monitor the GitHub** — Watch for issues, releases, and community activity.

---

## Resources

### Official Resources
- **GitHub:** https://github.com/oceanbase/seekdb
- **Python SDK:** https://github.com/oceanbase/pyseekdb
- **Website:** https://www.oceanbase.ai/
- **OceanBase Docs:** https://www.oceanbase.com/docs

### Related PKB Documents
- `rag_and_embeddings.md` — RAG patterns and embedding strategies
- `langchain_tools.md` — LangChain integration patterns
- `llamaindex_query_engines.md` — LlamaIndex integration patterns

### Learning Path

1. **Day 1:** Install pyseekdb, run embedded mode examples
2. **Day 2:** Build simple knowledge base with chunking
3. **Day 3:** Implement hybrid search (vector + full-text)
4. **Day 4:** Test SQL interface with SQLAlchemy
5. **Day 5:** Benchmark against your current solution

---

## Version History

| Date | Version | Changes |
|------|---------|---------|
| 2025-11-27 | 1.0 | Initial PKB document created |

---

## Key Takeaways

1. **SeekDB unifies vector, text, structured, and semi-structured data** in a single engine—eliminating the need to orchestrate multiple databases.

2. **Hybrid search is native**, combining semantic similarity with keyword matching in single SQL queries.

3. **In-database AI functions** can run embedding, reranking, and inference without external API calls.

4. **Embedded mode** enables local/edge deployment with minimal resources (1 CPU, 2GB RAM).

5. **MySQL compatibility** means existing SQL skills and tools transfer directly.

6. **Apache 2.0 license** allows commercial use without copyleft concerns.

7. **Brand new release** means early-adopter territory—powerful but less battle-tested than alternatives.

8. **Strategic fit for agentic AI** — designed explicitly for RAG, semantic search, and agent memory systems.

The question isn't whether SeekDB is technically impressive—it is. The question is whether the benefits of unification outweigh the risks of adopting a week-old database for your production systems. For prototyping and development, the answer is almost certainly yes. For production, evaluate carefully against your specific requirements and risk tolerance.
