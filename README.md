# ResearchMate – AI-Powered Multi-Agent Literature Review Assistant

ResearchMate is an AI-powered academic research assistant designed to automate and simplify the literature review process. It uses a multi-agent architecture to analyze research papers, compare existing methodologies, identify research gaps, verify generated claims against source evidence, and generate structured literature reviews.

The system uses specialized AI agents coordinated through LangGraph, with Google Gemini API for intelligent analysis and content generation.

## 🚀 Key Features

- **Automated Paper Analysis:** Extracts research objectives, methodologies, datasets, evaluation metrics, findings, and limitations from research papers.
- **Research Synthesis:** Compares multiple papers and identifies similarities, differences, and research trends.
- **Research Gap Detection:** Identifies limitations and unexplored research opportunities based on the uploaded papers and project theme.
- **Evidence Verification:** Checks whether generated claims are supported by the original research papers.
- **Literature Review Generation:** Produces a structured literature review draft with IEEE-style references.
- **PDF Processing:** Extracts text from research PDFs using PyMuPDF.
- **OCR Support:** Handles scanned and image-based PDFs using Tesseract OCR or Gemini Vision, depending on availability and configuration.
- **Multi-Agent Workflow:** Coordinates five specialized agents using LangGraph.

## 🏗️ System Architecture

ResearchMate follows a sequential multi-agent workflow:

1. **Document Processing:** Accepts research PDFs or ZIP files, extracts text, and performs OCR when required.
2. **Paper Analyzer Agent:** Extracts important research information from each paper.
3. **Research Synthesizer Agent:** Compares the analyzed papers and generates a comparative summary.
4. **Research Gap Detector Agent:** Identifies research gaps and limitations.
5. **Evidence Verifier Agent:** Checks generated claims against source evidence.
6. **Literature Review Writer Agent:** Generates the final literature review and references.

### Workflow

User Input (Research PDFs + Project Theme)  
↓  
PDF Text Extraction / OCR  
↓  
Paper Analyzer  
↓  
Research Synthesizer  
↓  
Research Gap Detector  
↓  
Evidence Verifier  
↓  
Literature Review Writer  
↓  
Final Research Report

## 🧰 Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| LLM | Google Gemini API |
| Agent Orchestration | LangGraph |
| PDF Processing | PyMuPDF |
| OCR | Tesseract OCR, Gemini Vision |
| Data Validation | Pydantic |
| Data Processing | Pandas |
| Embeddings / Retrieval | Sentence Transformers, ChromaDB (where configured) |
| Visualization | NetworkX, PyVis (where configured) |
| Testing | Pytest |

## 📁 Project Structure

```text
ResearchMate/
│
├── app.py
├── agents/
│   ├── paper_analyzer.py
│   ├── research_synthesizer.py
│   ├── gap_detector.py
│   ├── evidence_verifier.py
│   └── literature_writer.py
│
├── processing/
│   └── ocr_processor.py
│
├── workflow/
│   ├── graph.py
│   └── state.py
│
├── utils/
│   ├── llm_client.py
│   └── prompts.py
│
├── visualization/
│   └── citation_graph.py
│
├── tests/
│
