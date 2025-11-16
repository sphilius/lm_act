# LMAct Repository Status Report

**Generated:** 2025-11-16
**Branch:** claude/document-repo-status-018GQxTKuSZi99LyJe1zfRDS
**Last Commit:** 66563bb - "Update the repository for the ICML 2025 paper"

---

## Executive Summary

LMAct is a research benchmark developed by Google DeepMind for evaluating in-context imitation learning capabilities of large language models in the very long-context regime (up to 1 million tokens). The repository is a complete, functional research prototype that has been published as an ICML 2025 paper. While the core functionality is implemented and working, the repository lacks automated testing, CI/CD infrastructure, and production-grade tooling.

**Maturity Level:** Research Prototype - Functional for academic research and benchmarking, not production-ready.

---

## Repository Purpose

### Primary Objective
Pressure-test frontier language models' multimodal decision-making capabilities by evaluating whether they can learn from large numbers of expert demonstrations (0 to 512 episodes) presented in their context.

### Research Context
- **Paper:** "LMAct: A Benchmark for In-Context Imitation Learning with Long Multimodal Demonstrations"
- **Conference:** ICML 2025
- **ArXiv:** https://arxiv.org/abs/2412.01441
- **Authors:** Anian Ruoss, Fabio Pardo, Harris Chan, Bonnie Li, Volodymyr Mnih, Tim Genewein

### Models Evaluated
- Claude 3.5 Sonnet
- Gemini 1.5 Flash/Pro
- Gemini 2.0 Flash Experimental
- GPT-4o
- o1-mini, o1-preview, o1

### Key Finding
Models rarely reach expert performance. Presenting more demonstrations often has little effect, though some models show steady improvement on certain tasks.

---

## Repository Contents

### Directory Structure

```
lm_act/
├── .git/                          # Git repository
├── .gitignore                     # Python build artifacts
├── CONTRIBUTING.md                # Contribution guidelines (CLA required)
├── LICENSE                        # Apache License 2.0
├── README.md                      # Main documentation
├── overview.svg                   # Visual overview diagram (1.4MB)
├── requirements.txt               # 14 Python dependencies
├── data/
│   └── download.sh               # Downloads expert demonstrations from GCS
└── src/
    ├── agents/                   # 5 agent implementations (435 lines)
    │   ├── chess.py             # Stockfish expert
    │   ├── crossword.py         # Oracle expert
    │   ├── grid_world.py        # Shortest path expert
    │   ├── random.py            # Random baseline
    │   └── tic_tac_toe.py       # Minimax expert
    ├── environments/             # 5 environment implementations (1,004 lines)
    │   ├── chess.py             # Chess vs Stockfish
    │   ├── crossword.py         # Crossword puzzles
    │   ├── dm_control.py        # DM Control Suite (cheetah/hopper/point_mass)
    │   ├── grid_world.py        # 2D navigation
    │   └── tic_tac_toe.py       # Tic-tac-toe vs random
    ├── bagz.py                   # Custom .bag/.bagz file format (293 lines)
    ├── config.py                 # Configuration dataclasses (66 lines)
    ├── constants.py              # Project constants (83 lines)
    ├── evaluate.py               # Main evaluation loop (396 lines)
    ├── interfaces.py             # Abstract base classes (82 lines)
    ├── main.py                   # Entry point script (176 lines)
    └── prompts.py                # Prompt building logic (84 lines)
```

**Total Python Code:** 2,512 lines across 17 files

### Technologies & Dependencies

**Core Framework:**
- Python 3.11 (required)
- dm-env (DeepMind environment interface)
- absl-py (flags and logging)

**Environments:**
- chess (python-chess library)
- dm-control (DeepMind Control Suite)
- jax (numerical computing for grid world rendering)

**Data & Utilities:**
- zstandard (compression for demonstration files)
- numpy (arrays)
- imageio (image I/O)
- matplotlib (coordinate rendering)
- tqdm (progress bars)

**External Dependencies (not in requirements.txt):**
- Stockfish (chess engine - requires manual compilation)
- Crafter (grid world sprites - requires git clone)
- Expert demonstrations (requires download from Google Cloud Storage)

---

## What's Been Done

### Implemented Features ✓

#### 1. Complete Evaluation Framework
- Main evaluation loop in `src/evaluate.py:396`
- Episode replay functionality for validation
- Comprehensive metrics tracking:
  - Episode score
  - Number of steps
  - Invalid actions (malformed)
  - Illegal actions (against game rules)
  - Empty actions
- Support for 0 to 512 demonstrations in context

#### 2. Five Working Environments
1. **Tic-Tac-Toe** (`src/environments/tic_tac_toe.py:293`)
   - Play against random policy
   - Observation types: txt, png
   - 293 lines of implementation

2. **Chess** (`src/environments/chess.py:179`)
   - Play against Stockfish
   - Observation types: fen, pgn, txt, png
   - Action types: txt, san
   - 179 lines of implementation

3. **Grid World** (`src/environments/grid_world.py:184`)
   - Navigate to target in 2D grid
   - Observation types: rgb, txt, coords
   - Uses Crafter sprites for rendering
   - 184 lines of implementation

4. **Crossword** (`src/environments/crossword.py:178`)
   - Solve crossword puzzles
   - Observation types: txt
   - 178 lines of implementation

5. **DM Control** (`src/environments/dm_control.py:170`)
   - Continuous control tasks: cheetah, hopper, point_mass
   - Observation types: dict (state vectors)
   - 170 lines of implementation

#### 3. Five Agent Implementations
1. **Random Agent** - Baseline (46 lines)
2. **Stockfish Agent** - Chess expert (75 lines)
3. **Oracle Agent** - Crossword expert (50 lines)
4. **Shortest Path Agent** - Grid world expert (62 lines)
5. **Minimax Agent** - Tic-tac-toe expert (102 lines)

#### 4. Data Infrastructure
- Custom `.bag`/`.bagz` file format for demonstrations
- Compressed storage with zstandard
- Fast index-based lookup
- Memory-mapped for efficiency
- 293 lines in `src/bagz.py`

#### 5. Prompt Engineering
- Flexible prompt construction with demonstrations
- Support for chain-of-thought prompting
- Optional legal action listing
- Multiple observation encoding formats (text vs images)
- 84 lines in `src/prompts.py`

#### 6. Configuration System
- Dataclass-based configuration (`src/config.py`)
- Command-line flag interface via absl-py
- Configurable per experiment:
  - Number of demonstrations
  - Number of evaluation episodes/steps
  - Agent type and parameters
  - Environment and observation type
  - Prompt settings (show_legal_actions, use_chain_of_thought)

#### 7. Documentation
- Comprehensive README.md (181 lines)
- Installation instructions for conda environment
- Stockfish compilation guide
- Crafter setup guide
- Data download instructions
- Citation information
- Apache 2.0 license headers on all files
- Function-level docstrings throughout codebase
- Type hints on all functions

---

## What's Working

### Strengths ✓

1. **Clean, Well-Organized Codebase**
   - Clear separation of concerns (agents, environments, evaluation)
   - Consistent coding style
   - Comprehensive type hints
   - Good documentation coverage

2. **Modular Architecture**
   - Abstract interfaces (`src/interfaces.py`)
   - Easy to add new environments or agents
   - Pluggable observation/action types

3. **Published Research**
   - ICML 2025 acceptance
   - Open-source under Apache 2.0 license
   - Reproducible benchmark

4. **Multiple Observation Formats**
   - Text representations (FEN, PGN, txt, coords, dict)
   - Image representations (PNG, RGB arrays)
   - Flexible encoding per environment

5. **Robust Data Format**
   - Custom .bag format with compression
   - Efficient storage and retrieval
   - Handles large demonstration sets

---

## What's Not Working / Missing

### Critical Gaps ⚠️

#### 1. No Automated Testing
- **Zero test files** - No unit tests, integration tests, or end-to-end tests
- No test framework configured (pytest, unittest, etc.)
- No test coverage measurement
- No continuous testing infrastructure
- **Risk:** Changes could break functionality without detection

#### 2. No CI/CD Pipeline
- No GitHub Actions workflows
- No automated linting or formatting checks
- No automated builds
- No deployment automation
- **Impact:** Manual verification required for all changes

#### 3. Incomplete Atari Support
- Location: `src/constants.py:70`
- Raises `NotImplementedError` for Atari environments
- RGB shape defined but no implementation
- Mentioned in paper abstract but not available
- **Impact:** Benchmark incomplete as described in paper

#### 4. No Example Scripts or Tutorials
- No Jupyter notebooks
- No step-by-step examples beyond basic README usage
- No visualization scripts for results
- No analysis tools for demonstration data
- **Impact:** High barrier to entry for new users

#### 5. External Dependencies Require Manual Setup
- Stockfish: Manual git clone and compilation required
- Crafter: Manual git clone required
- Expert demonstrations: Manual download via shell script
- Hardcoded paths: `../Stockfish/src/stockfish` and `../crafter/crafter/assets`
- **Impact:** Complex setup process, potential path errors

#### 6. Limited Error Handling
- No validation for downloaded data
- No checks for missing external dependencies
- Hardcoded paths could fail silently
- No user-friendly error messages for common issues

#### 7. No Performance Benchmarks
- No timing data
- No memory usage metrics
- No optimization documentation
- Unknown scalability limits

---

## What's Left to Do

### High Priority

1. **Add Automated Testing**
   - Unit tests for each environment
   - Unit tests for each agent
   - Integration tests for evaluation loop
   - Tests for .bag file format
   - Tests for prompt building
   - Target: >80% code coverage

2. **Implement Atari Environments**
   - Complete the NotImplementedError at `src/constants.py:70`
   - Add Atari-specific observation handling
   - Integrate with existing evaluation framework
   - Add Atari expert agents
   - Generate/download Atari demonstrations

3. **Set Up CI/CD Pipeline**
   - GitHub Actions workflow for testing
   - Automated linting (pylint, flake8, or ruff)
   - Automated formatting checks (black)
   - Type checking (mypy)
   - Automated builds on PRs

4. **Improve External Dependency Management**
   - Add setup.py or pyproject.toml
   - Automate Stockfish download/compilation
   - Automate Crafter download
   - Add dependency validation checks
   - Make paths configurable via flags or environment variables

### Medium Priority

5. **Create Example Scripts**
   - Jupyter notebook walkthrough
   - Visualization scripts for results
   - Analysis tools for comparing models
   - Demo script showing full workflow
   - Tutorial for adding new environments

6. **Add Data Validation**
   - Verify demonstration file integrity
   - Check external dependencies on startup
   - Validate configuration combinations
   - Add informative error messages

7. **Documentation Improvements**
   - API documentation (Sphinx)
   - Architecture diagrams
   - Configuration guide
   - Troubleshooting section
   - Performance optimization tips

### Low Priority

8. **Code Quality**
   - Add pre-commit hooks
   - Set up automated code formatting
   - Add complexity metrics
   - Profile and optimize hot paths

9. **Enhanced Features**
   - Parallel evaluation across episodes
   - Result caching and resume capability
   - Real-time monitoring dashboard
   - Export results to common formats (CSV, JSON)

10. **Community Support**
    - Issue templates for GitHub
    - Pull request template
    - Contribution examples
    - FAQ document

---

## What to Do Next

### Immediate Actions (Next Session)

1. **Add Basic Testing Infrastructure**
   - Create `tests/` directory
   - Add pytest configuration
   - Write tests for one environment (e.g., tic-tac-toe)
   - Write tests for random agent
   - Set up test runner

2. **Create Setup Script**
   - Add `setup.py` or `pyproject.toml`
   - Make package installable via pip
   - Add dependency validation script
   - Document dependency installation process

3. **Add GitHub Actions Workflow**
   - Create `.github/workflows/tests.yml`
   - Run tests on push and PR
   - Add linting checks
   - Add type checking

### Short Term (Next Few Sessions)

4. **Create Example Notebook**
   - Basic usage walkthrough
   - Visualization of results
   - Comparison of different configurations

5. **Improve Error Handling**
   - Add dependency checks at startup
   - Better error messages for missing files
   - Validate configuration before running

6. **Document Current State**
   - Add performance benchmarks
   - Document known limitations
   - Create troubleshooting guide

### Long Term (Future Work)

7. **Complete Atari Implementation**
   - Research Atari observation encoding
   - Implement Atari environments
   - Generate/obtain Atari demonstrations
   - Add Atari expert agents

8. **Optimize for Scale**
   - Profile evaluation loop
   - Optimize .bag file access
   - Add parallel evaluation
   - Memory optimization for large contexts

9. **Expand Benchmark**
   - Add more environments
   - Support more LLM APIs
   - Add more analysis tools
   - Create leaderboard infrastructure

---

## Project Health Metrics

| Metric | Status | Notes |
|--------|--------|-------|
| **Code Quality** | ✓ Good | Clean, well-documented, type-hinted |
| **Testing** | ✗ None | Zero test coverage |
| **Documentation** | ✓ Good | README, docstrings, but no API docs |
| **CI/CD** | ✗ None | No automation |
| **Dependencies** | ⚠️ Manual | Requires manual setup |
| **Completeness** | ⚠️ Partial | Atari not implemented |
| **Maintainability** | ✓ Good | Modular, extensible design |
| **Production Ready** | ✗ No | Research prototype only |

**Legend:** ✓ = Good, ⚠️ = Needs Improvement, ✗ = Critical Gap

---

## Technical Debt

1. **Hardcoded Paths**
   - `../Stockfish/src/stockfish` in chess agent
   - `../crafter/crafter/assets` in grid world
   - Should be configurable via flags or environment variables

2. **No Error Recovery**
   - Evaluation loop doesn't handle agent failures gracefully
   - No retry logic for transient errors
   - No checkpointing for long runs

3. **Limited Extensibility**
   - Adding new observation types requires code changes
   - No plugin system for environments/agents
   - Prompt templates are hardcoded

4. **Performance Unknown**
   - No profiling data
   - No benchmarks for large context sizes
   - Memory usage not measured

---

## Contribution Guidelines

From `CONTRIBUTING.md`:
- Google CLA required for contributions
- Code review via GitHub pull requests
- Follow Google's Open Source Community Guidelines

---

## License

- **Software:** Apache License 2.0
- **Materials:** Creative Commons Attribution 4.0 International License (CC-BY)
- Not an official Google product

---

## Conclusion

LMAct is a **well-implemented research prototype** that successfully delivers on its core objective: benchmarking in-context imitation learning for LLMs. The codebase is clean, well-documented, and modular. However, it lacks the testing infrastructure, automation, and tooling expected of production-grade software.

**Recommended First Steps:**
1. Add pytest-based testing infrastructure
2. Set up GitHub Actions for CI/CD
3. Create example notebooks for users
4. Improve external dependency management

The repository is in excellent shape for research use but would benefit significantly from testing and automation improvements for broader adoption and maintenance.
