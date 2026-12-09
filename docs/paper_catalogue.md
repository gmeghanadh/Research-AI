# Paper catalogue

**Topic:** Advanced Retrieval-Augmented Generation  
**Papers:** 10  
**Sources used:** ACL Anthology, arXiv  
**Date range:** 2025-08 to 2026-11  
**PDFs:** not committed; `python scripts/fetch_papers.py` downloads them locally.

| # | Title | Authors | Year | Venue | Source | Identifier | Licence | Local file |
|---|---|---|---|---|---|---|---|---|
| 1 | [Balancing the Blend: An Experimental Analysis of Trade-offs in Hybrid Search](https://arxiv.org/abs/2508.01405v2) | Mengzhao Wang, Boyu Tan, Yunjun Gao et al. | 2025 | arXiv preprint (cs.DB) | arXiv | `arXiv:2508.01405v2` | arXiv non-exclusive licence (author retains copyright) | `2508.01405v2.pdf` |
| 2 | [Rethinking Retrieval: From Traditional Retrieval Augmented Generation to Agentic and Non-Vector Reasoning Systems in the Financial Domain for Large Language Models](https://arxiv.org/abs/2511.18177v1) | Elias Lumer, Matt Melich, Olivia Zino et al. | 2025 | arXiv preprint (cs.CL) | arXiv | `arXiv:2511.18177v1` | CC BY 4.0 | `2511.18177v1.pdf` |
| 3 | [Vis-Poison: Poisoning Visual Knowledge in Multimodal Retrieval-Augmented Generation](https://aclanthology.org/2026.findings-emnlp.348/) | Rujin Liang, Zhongpu Chen, Yuhao Lei et al. | 2026 | Findings of EMNLP 2026 (ACL Anthology) | ACL Anthology | `2026.findings-emnlp.348` | CC BY 4.0 (ACL Anthology) | `2026.findings-emnlp.348.pdf` |
| 4 | [MCite-RL: Towards Reliable Multimodal RAG via Citation-enhanced Agentic Reinforcement Learning](https://arxiv.org/abs/2608.21808v1) | Suifeng Zhao, Zida Liu, Xinyu Lei et al. | 2026 | arXiv preprint (cs.CL) | arXiv | `arXiv:2608.21808v1` | CC BY 4.0 | `2608.21808v1.pdf` |
| 5 | [GraphRAG-LTM: A Layered Threat Modeling Framework for Attacks on Graph Retrieval-Augmented Generation](https://arxiv.org/abs/2610.19549v1) | Yining Tang, Junyu Zhang, Haomiao Qiu et al. | 2026 | arXiv preprint (cs.CR) | arXiv | `arXiv:2610.19549v1` | CC BY 4.0 | `2610.19549v1.pdf` |
| 6 | [When Is Additional Retrieval Worthwhile? A Cost-Aware Study of Evidence Gain and Answer Reliability in RAG](https://arxiv.org/abs/2610.37358v2) | Zhouting Zhao | 2026 | arXiv preprint (cs.IR) | arXiv | `arXiv:2610.37358v2` | CC BY-NC-ND 4.0 | `2610.37358v2.pdf` |
| 7 | [Pix2Evidence: A Multimodal RAG System for Text and Visual Evidence](https://arxiv.org/abs/2610.41335v1) | Ziniu Liu, Xiaoyang Chen, Dezhi Ye et al. | 2026 | arXiv preprint (cs.CL) | arXiv | `arXiv:2610.41335v1` | CC BY 4.0 | `2610.41335v1.pdf` |
| 8 | [Yuanbao-Reranker: Document-Grounded Synthesis and Preference Distillation for Text Reranking](https://arxiv.org/abs/2611.10405v1) | Hongyuan Xu, Dezhi Ye, Jiahao Cao et al. | 2026 | arXiv preprint (cs.IR) | arXiv | `arXiv:2611.10405v1` | arXiv non-exclusive licence (author retains copyright) | `2611.10405v1.pdf` |
| 9 | [Faithful in Steps: Improving Generalization and Citation in RAG via Query Decomposition](https://arxiv.org/abs/2611.15538v1) | Yue Liu, Zhongying Ru, Shimin Di et al. | 2026 | AAAI 2026 | arXiv | `arXiv:2611.15538v1` | CC BY 4.0 | `2611.15538v1.pdf` |
| 10 | [UniCoRn: A Benchmark for Unified Compression and Reranking](https://arxiv.org/abs/2611.35302v1) | Grace Byun, Clifton Poth, Carlos Lassance et al. | 2026 | Findings of EACL 2027 | arXiv | `arXiv:2611.35302v1` | CC BY 4.0 | `2611.35302v1.pdf` |

## Selection rule check

| Requirement | Status |
|---|---|
| Exactly one topic | ✅ Advanced Retrieval-Augmented Generation |
| 8–10 papers | ✅ 10 |
| Published/preprint Jan 2025 – Nov 2026 | ✅ 2025-08 – 2026-11 |
| At least two recommended open-access websites | ✅ arXiv + ACL Anthology |
| At least 5 papers with meaningful visual material | ✅ all 10 contain figures and/or tables |
| At least 3 original research papers with method + experiments | ✅ 8 of 10 |
| No fabricated/AI-generated papers | ✅ every entry resolves to a real DOI/arXiv/ACL page |
| Catalogue fields complete | ✅ title, authors, year, source, identifier, filename, licence |

## Notes

- 2026.findings-emnlp.348: Version of record; pages 7280-7294. The arXiv preprint is 2608.20756v2.
- Licences were read from each paper's source page. CC BY papers could be redistributed with attribution, but the repository deliberately ships no PDFs so the licence position is unambiguous for the non-redistributable ones (arXiv non-exclusive, CC BY-NC-ND).

## Topic rationale

The collection covers the full advanced-RAG stack: hybrid lexical+dense search and reranking (Balancing the Blend, Yuanbao-Reranker), adaptive retrieval and context compression (When Is Additional Retrieval Worthwhile, UniCoRn), multimodal/visual RAG (Pix2Evidence, MCite-RL, Vis-Poison), graph-based retrieval and its attack surface (GraphRAG-LTM), query decomposition for faithful citation (QDRAG), and a field-level review of vector vs. non-vector architectures (Rethinking Retrieval).
