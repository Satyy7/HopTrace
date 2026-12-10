# Answer accuracy against API cost (dev split, held-out half, n=895)

Source: `pareto-dev-held-out-20261210T054934Z`. Every answering system evaluated on dev, scored on the half the router's rules were not written on.

Accuracy is judged, with a bootstrap 95% interval. Bounds count the answers the rules left to the judge as all wrong and all right. Cost is the API list price per 1,000 queries; local compute is not priced.

| System | Frontier | Cost / 1k queries | Accuracy [95% CI] | Bounds | Run |
|---|---|---|---|---|---|
| Closed-book (no retrieval) | yes | $0.0046 | 0.497 [0.464, 0.531] | 0.489-0.562 | `closed-book-judged-20261209T105009Z` |
| + outlet quota | yes | $0.0874 | 0.766 [0.739, 0.793] | 0.750-0.784 | `rag-dense-bge-outlet-quota-judged-20261209T105010Z` |
| Naive RAG (BGE) |  | $0.0874 | 0.693 [0.663, 0.723] | 0.675-0.704 | `rag-dense-bge-judged-20261209T105009Z` |
| + date quota | yes | $0.0882 | 0.822 [0.797, 0.847] | 0.809-0.842 | `rag-dense-qwen3-outlet-date-quota-judged-20261209T112425Z` |
| Hybrid, 1 chunk per article |  | $0.0883 | 0.794 [0.768, 0.820] | 0.779-0.815 | `rag-qwen3-odq-hybrid-cap1-judged-20261209T112427Z` |
| + hybrid search | yes | $0.0883 | 0.832 [0.808, 0.856] | 0.816-0.849 | `rag-qwen3-odq-hybrid-judged-20261209T112427Z` |
| + Qwen3 embeddings |  | $0.0886 | 0.797 [0.770, 0.822] | 0.783-0.816 | `rag-dense-qwen3-outlet-quota-judged-20261209T112425Z` |
| Date quota, prompt v2 |  | $0.0905 | 0.811 [0.785, 0.837] | 0.801-0.828 | `rag-dense-qwen3-outlet-date-quota-v2-judged-20261209T112426Z` |
| Router | yes | $0.0986 | 0.844 [0.819, 0.867] | 0.826-0.867 | `rag-routed-judged-20261210T050113Z` |
| Agent, round-robin merge |  | $0.0993 | 0.836 [0.810, 0.859] | 0.817-0.856 | `rag-agent-decompose-hybrid-judged-20261209T112428Z` |
| Date quota, 128-token chunks |  | $0.0999 | 0.839 [0.813, 0.863] | 0.821-0.855 | `rag-dense-qwen3-outlet-date-quota-c128-judged-20261209T112426Z` |
| Agent |  | $0.1007 | 0.834 [0.809, 0.857] | 0.817-0.851 | `rag-agent-decompose-hybrid-lead8-judged-20261209T112428Z` |
| Agent with notes |  | $0.1135 | 0.838 [0.813, 0.861] | 0.821-0.870 | `rag-agent-decompose-hybrid-lead8-v4-judged-20261209T112429Z` |

Labels starting with + add one change to the system before: naive RAG, outlet quota, Qwen3, date quota, hybrid.

The router's lead over hybrid search and over the agent is not statistically significant (Holm p = 0.53).
