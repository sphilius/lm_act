# CLAUDE.md - AI Assistant Guide for LMAct

**Last Updated:** 2025-11-16
**Repository:** LMAct - A Benchmark for In-Context Imitation Learning with Long Multimodal Demonstrations

This document provides comprehensive guidance for AI assistants (like Claude) working with the LMAct codebase. It covers architecture, conventions, workflows, and best practices.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Codebase Structure](#codebase-structure)
3. [Key Conventions](#key-conventions)
4. [Development Workflows](#development-workflows)
5. [Architecture Deep Dive](#architecture-deep-dive)
6. [Common Tasks](#common-tasks)
7. [Testing Guidelines](#testing-guidelines)
8. [Known Issues & Limitations](#known-issues--limitations)
9. [External Dependencies](#external-dependencies)
10. [Best Practices](#best-practices)

---

## Project Overview

### What is LMAct?

LMAct is a research benchmark for evaluating in-context imitation learning capabilities of large language models in the very long-context regime (up to 1 million tokens). It was developed by Google DeepMind and published at ICML 2025.

**Key Concept:** Can LLMs learn to perform decision-making tasks by observing expert demonstrations in their context, without any parameter updates?

### Research Questions

1. How well can frontier LLMs perform interactive decision-making tasks?
2. Does providing more expert demonstrations (0 to 512 episodes) improve performance?
3. How does observation encoding (text vs images) affect learning?
4. Does chain-of-thought prompting help?

### Models Tested

- Claude 3.5 Sonnet
- Gemini 1.5 Flash/Pro, 2.0 Flash Experimental
- GPT-4o, o1-mini, o1-preview, o1

### Technology Stack

- **Language:** Python 3.11
- **Framework:** dm-env (DeepMind environment interface)
- **CLI:** absl-py (flags and logging)
- **Data:** Custom .bag/.bagz format with zstandard compression
- **Dependencies:** See `requirements.txt` (14 packages)

---

## Codebase Structure

### Directory Layout

```
lm_act/
├── src/
│   ├── agents/              # Agent implementations (experts + baseline)
│   ├── environments/        # Environment implementations
│   ├── bagz.py             # Data file format reader/writer
│   ├── config.py           # Configuration dataclasses
│   ├── constants.py        # Project-wide constants
│   ├── evaluate.py         # Main evaluation loop
│   ├── interfaces.py       # Abstract base classes
│   ├── main.py             # Entry point
│   └── prompts.py          # Prompt construction
├── data/                    # Expert demonstrations (downloaded)
├── crafter/                # Crafter sprites (git clone)
├── Stockfish/              # Stockfish chess engine (git clone)
├── requirements.txt        # Python dependencies
└── README.md              # User documentation
```

### File Responsibilities

| File | Lines | Purpose |
|------|-------|---------|
| `src/main.py` | 176 | Entry point, CLI flags, experiment runner |
| `src/evaluate.py` | 396 | Evaluation loop, episode execution, metrics |
| `src/bagz.py` | 293 | Custom file format for demonstrations |
| `src/interfaces.py` | 82 | Abstract `Agent` and `Environment` classes |
| `src/config.py` | 66 | Configuration dataclasses |
| `src/constants.py` | 83 | Constants, builders, RGB shape mappings |
| `src/prompts.py` | 84 | Prompt construction with demonstrations |

### Module Dependency Graph

```
main.py
  └─> evaluate.py
       ├─> interfaces.py (Agent, Environment)
       ├─> config.py (Experiment, Prompt)
       ├─> bagz.py (load demonstrations)
       ├─> prompts.py (build prompts)
       ├─> constants.py (builders)
       ├─> environments/*.py (specific envs)
       └─> agents/*.py (specific agents)
```

---

## Key Conventions

### Code Style

#### License Headers

**CRITICAL:** Every Python file MUST start with the Apache 2.0 license header:

```python
# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
```

#### Import Order

1. Standard library (e.g., `typing`, `abc`)
2. Third-party packages (e.g., `numpy`, `dm_env`)
3. Local imports from `lm_act.src`

Example from `src/main.py:18-38`:
```python
from collections.abc import Sequence
import logging

from absl import app
from absl import flags
import immutabledict
import numpy as np
import tqdm

from lm_act.src import config as config_lib
from lm_act.src import evaluate
```

#### Type Hints

**REQUIRED:** All functions must have type hints for parameters and return values.

```python
def evaluate_episode(
    episode_idx: int,
    config: config_lib.Experiment,
) -> tuple[float, int, int, int, int]:
  """Evaluates a single episode."""
```

#### Docstrings

**REQUIRED:** Module-level and function-level docstrings.

Format:
```python
"""Brief one-line description.

Longer description if needed, explaining purpose, behavior, and any
important details.

Args:
  param1: Description.
  param2: Description.

Returns:
  Description of return value.
"""
```

#### Naming Conventions

- **Classes:** PascalCase (e.g., `TicTacToe`, `RandomAgent`)
- **Functions:** snake_case (e.g., `evaluate_episode`, `get_agent_builder`)
- **Constants:** UPPER_SNAKE_CASE (e.g., `_ENVIRONMENT`, `_NUM_DEMONSTRATIONS`)
- **Private members:** Leading underscore (e.g., `_CONFIG_BY_ENVIRONMENT`)
- **Module aliases:** Use descriptive aliases (e.g., `config as config_lib`)

### Configuration Pattern

#### Using Dataclasses

All configuration is done via Python dataclasses with frozen=True for immutability:

```python
@dataclasses.dataclass(frozen=True)
class Prompt:
  """Configuration for prompting."""
  show_legal_actions: bool | None
  use_chain_of_thought: bool | None
```

#### Command-Line Flags

Use absl-py flags with SCREAMING_SNAKE_CASE with leading underscore:

```python
_ENVIRONMENT = flags.DEFINE_enum(
    name='environment',
    default='tic_tac_toe',
    enum_values=['chess', 'crossword', 'dm_control', 'grid_world', 'tic_tac_toe'],
    help='The environment to evaluate.',
)
```

### Abstract Interfaces

#### Base Classes

Located in `src/interfaces.py`:

```python
class Environment(dm_env.Environment, abc.ABC):
  """Abstract base class for environments."""

  @abc.abstractmethod
  def get_observation(self, observation_type: str) -> str:
    """Returns the observation as a string."""

  # observation_spec() and action_spec() return NotImplementedError
  # They exist for dm_env compatibility but are not used
```

```python
class Agent(abc.ABC):
  """Abstract base class for agents."""

  @abc.abstractmethod
  def get_action(self, observation: str) -> str:
    """Returns the action as a string."""
```

#### Implementation Pattern

1. Inherit from abstract base
2. Implement all abstract methods
3. Add environment/agent-specific logic
4. Use match statements for type dispatch

---

## Development Workflows

### Running Experiments

#### Basic Usage

```bash
# Activate environment
conda activate lm_act
export PYTHONPATH=$(pwd)/..

# Run evaluation
python src/main.py \
  --environment=tic_tac_toe \
  --observation_type=txt \
  --agent=random \
  --num_demonstrations=0 \
  --num_evaluation_episodes=100 \
  --num_evaluation_steps=100
```

#### Available Flags

| Flag | Type | Options | Default | Description |
|------|------|---------|---------|-------------|
| `--environment` | enum | chess, crossword, dm_control, grid_world, tic_tac_toe | tic_tac_toe | Environment to evaluate |
| `--observation_type` | enum | coords, dict, fen, pgn, png, rgb, txt | txt | Observation representation |
| `--action_type` | enum | txt, san | txt | Action representation |
| `--agent` | enum | random, chess_stockfish, crossword_oracle, grid_world_shortest_path, tic_tac_toe_minimax | random | Agent to evaluate |
| `--num_demonstrations` | int | 0-512 | 0 | Number of demonstrations in context |
| `--num_evaluation_episodes` | int | Any | 100 | Number of episodes to run |
| `--num_evaluation_steps` | int | Any | 100 | Max steps per episode |

#### Environment-Observation Compatibility

Not all observation types work with all environments:

| Environment | Supported Observations |
|-------------|----------------------|
| tic_tac_toe | txt, png |
| chess | fen, pgn, txt, png |
| grid_world | rgb, txt, coords |
| crossword | txt |
| dm_control | dict |

### Data Management

#### Downloading Expert Demonstrations

```bash
cd data
./download.sh  # Downloads lm_act.zip from Google Cloud Storage
cd ..
```

This creates demonstration files in `.bag` format under `data/`.

#### .bag File Format

Custom format defined in `src/bagz.py`:

- **Structure:** Header + Episodes
- **Compression:** zstandard (.bagz)
- **Access:** Index-based, memory-mapped
- **Contents:** Timesteps with observations, actions, rewards

Reading demonstrations:
```python
from lm_act.src import bagz

with bagz.BagReader('data/environment_name/config.bag') as reader:
  for episode in reader:
    for timestep in episode:
      observation = timestep.observation
      action = timestep.action
      reward = timestep.reward
```

### Git Workflow

#### Branching

- **Current branch:** `claude/document-repo-status-018GQxTKuSZi99LyJe1zfRDS`
- **Pattern:** `claude/<description>-<session-id>`
- **CRITICAL:** Branch must start with `claude/` and end with session ID or push will fail with 403

#### Commit Messages

Follow conventional commit style:
- **feat:** New feature
- **fix:** Bug fix
- **docs:** Documentation changes
- **refactor:** Code refactoring
- **test:** Adding tests
- **chore:** Maintenance tasks

#### Push Requirements

```bash
# MUST use -u flag and correct branch name
git push -u origin claude/document-repo-status-018GQxTKuSZi99LyJe1zfRDS

# If network errors occur, retry up to 4 times with exponential backoff
# 2s, 4s, 8s, 16s
```

---

## Architecture Deep Dive

### Evaluation Loop

**Location:** `src/evaluate.py`

#### Main Function: `evaluate_episode()`

```python
def evaluate_episode(
    episode_idx: int,
    config: config_lib.Experiment,
) -> tuple[float, int, int, int, int]:
  """Evaluates a single episode.

  Returns:
    (score, num_steps, num_invalid_actions, num_illegal_actions, num_empty_actions)
  """
```

**Flow:**
1. Load demonstrations from .bag files
2. Build environment and agent
3. Reset environment
4. For each step:
   - Get current observation
   - Build prompt with demonstrations + trajectory
   - Agent selects action
   - Validate action (invalid vs illegal)
   - Step environment
   - Track metrics
5. Return episode metrics

#### Validation Types

- **Invalid action:** Malformed, doesn't match expected format
- **Illegal action:** Well-formed but violates game rules
- **Empty action:** Agent returns empty string

### Environment Architecture

#### Interface Contract

All environments must implement:

```python
class MyEnvironment(interfaces.Environment):
  def reset(self) -> dm_env.TimeStep:
    """Resets the environment."""

  def step(self, action) -> dm_env.TimeStep:
    """Applies action and returns new timestep."""

  def get_observation(self, observation_type: str) -> str:
    """Returns observation as string in specified format."""

  def get_legal_actions(self) -> list[str]:
    """Returns list of legal actions as strings."""
```

#### Observation Types

Each environment defines supported observation types:

**Text-based:**
- `txt`: Human-readable text description
- `fen`: Chess position notation
- `pgn`: Chess move history
- `coords`: Grid coordinates
- `dict`: Dictionary representation (DM Control)

**Image-based:**
- `png`: Base64-encoded PNG image
- `rgb`: Numpy array (converted to PNG)

### Agent Architecture

#### Interface Contract

```python
class MyAgent(interfaces.Agent):
  def get_action(self, observation: str) -> str:
    """Returns action as string given observation."""
```

#### Expert Agents

All expert agents are **deterministic** and achieve **perfect or near-perfect** performance:

| Agent | Environment | Algorithm | Location |
|-------|-------------|-----------|----------|
| MinimaxAgent | tic_tac_toe | Minimax search | `src/agents/tic_tac_toe.py:102` |
| StockfishAgent | chess | Stockfish engine | `src/agents/chess.py:75` |
| ShortestPathAgent | grid_world | Shortest path | `src/agents/grid_world.py:62` |
| OracleAgent | crossword | Access to solution | `src/agents/crossword.py:50` |
| RandomAgent | all | Random sampling | `src/agents/random.py:46` |

### Prompt Construction

**Location:** `src/prompts.py`

#### Structure

```
[System Instructions]
[Observation/Action Format Definitions]
[Legal Actions if show_legal_actions=True]
[Chain of Thought if use_chain_of_thought=True]

# Demonstrations
[Episode 1]
  Observation 0: ...
  Action 0: ...
  Observation 1: ...
  ...

[Episode N]
  ...

# Current Episode
Observation 0: ...
Action 0: ...
...
Observation T: ...
Action T: ?
```

#### Configuration

```python
Prompt(
  show_legal_actions=True,    # Include legal actions in prompt
  use_chain_of_thought=True,  # Request reasoning before action
)
```

---

## Common Tasks

### Adding a New Environment

1. **Create environment file:** `src/environments/my_env.py`

```python
# Copyright 2025 Google LLC [full license header]

"""My custom environment."""

import dataclasses
from lm_act.src import interfaces
import dm_env

@dataclasses.dataclass(frozen=True)
class EnvironmentConfig:
  observation_type: str
  action_type: str = 'txt'

class MyEnvironment(interfaces.Environment):
  def __init__(self, config: EnvironmentConfig):
    self._config = config
    # Initialize environment

  def reset(self) -> dm_env.TimeStep:
    # Reset logic

  def step(self, action) -> dm_env.TimeStep:
    # Step logic

  def get_observation(self, observation_type: str) -> str:
    # Return observation as string

  def get_legal_actions(self) -> list[str]:
    # Return legal actions
```

2. **Register in constants:** Add to `src/constants.py`

```python
def get_environment_builder(environment_name: str) -> type[Environment]:
  if environment_name == 'my_env':
    return my_env.MyEnvironment
  # ...
```

3. **Add to main.py flags:**

```python
_ENVIRONMENT = flags.DEFINE_enum(
    name='environment',
    enum_values=['chess', 'crossword', 'dm_control', 'grid_world', 'tic_tac_toe', 'my_env'],
    # ...
)
```

4. **Generate demonstrations:** Create expert agent and run to collect data

5. **Test:** Run evaluation with random agent first

### Adding a New Agent

1. **Create agent file:** `src/agents/my_agent.py`

```python
# Copyright 2025 Google LLC [full license header]

"""My custom agent."""

import dataclasses
from lm_act.src import interfaces

@dataclasses.dataclass(frozen=True)
class MyAgentConfig:
  action_type: str = 'txt'
  # Additional config

class MyAgent(interfaces.Agent):
  def __init__(self, config: MyAgentConfig, environment_name: str):
    self._config = config
    self._environment_name = environment_name

  def get_action(self, observation: str) -> str:
    # Agent logic
    return action_string
```

2. **Register in constants:** Add to `src/constants.py`

```python
def get_agent_builder(agent_name: str) -> type[Agent]:
  match agent_name:
    case 'my_agent':
      return my_agent.MyAgent
    # ...
```

3. **Add to main.py:**

```python
_AGENT = flags.DEFINE_enum(
    name='agent',
    enum_values=['random', 'chess_stockfish', 'my_agent', ...],
    # ...
)

_CONFIG_BY_AGENT = immutabledict.immutabledict({
    'my_agent': my_agent.MyAgentConfig,
    # ...
})
```

### Replaying Demonstrations

Use `evaluate_episode_replay()` to verify demonstration accuracy:

```python
from lm_act.src import evaluate

metrics = evaluate.evaluate_episode_replay(
    episode_idx=0,
    config=experiment_config,
)
```

This replays stored actions to verify they produce expected observations and rewards.

---

## Testing Guidelines

### Current State

**WARNING:** This repository currently has **ZERO tests**. No test files, no test framework, no CI/CD.

### Recommended Testing Strategy

When adding tests, follow this structure:

```
tests/
├── __init__.py
├── conftest.py                    # pytest fixtures
├── test_environments/
│   ├── test_chess.py
│   ├── test_crossword.py
│   ├── test_dm_control.py
│   ├── test_grid_world.py
│   └── test_tic_tac_toe.py
├── test_agents/
│   ├── test_chess_agent.py
│   ├── test_crossword_agent.py
│   ├── test_grid_world_agent.py
│   ├── test_random_agent.py
│   └── test_tic_tac_toe_agent.py
├── test_bagz.py
├── test_evaluate.py
├── test_prompts.py
└── test_integration.py
```

#### Example Test Structure

```python
"""Tests for tic-tac-toe environment."""

import pytest
from lm_act.src.environments import tic_tac_toe

class TestTicTacToe:
  def test_reset(self):
    """Test environment resets correctly."""
    config = tic_tac_toe.EnvironmentConfig(observation_type='txt')
    env = tic_tac_toe.TicTacToe(config)
    timestep = env.reset()
    assert timestep.first()

  def test_legal_actions(self):
    """Test legal actions are correct."""
    config = tic_tac_toe.EnvironmentConfig(observation_type='txt')
    env = tic_tac_toe.TicTacToe(config)
    env.reset()
    actions = env.get_legal_actions()
    assert len(actions) == 9  # Empty board

  def test_win_condition(self):
    """Test win detection works."""
    # Test implementation
```

#### pytest Configuration

Create `pytest.ini`:
```ini
[pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
```

#### Running Tests

```bash
# Install pytest
pip install pytest pytest-cov

# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_environments/test_tic_tac_toe.py
```

---

## Known Issues & Limitations

### Critical Issues

#### 1. Atari Not Implemented

**Location:** `src/constants.py:70`

```python
if environment_name.startswith('atari'):
  raise NotImplementedError('atari environments are not yet supported.')
```

**Impact:** Paper mentions Atari but it's not available in the codebase.

**Workaround:** None. Feature incomplete.

#### 2. Hardcoded External Paths

**Stockfish:** `../Stockfish/src/stockfish` in `src/agents/chess.py`
**Crafter:** `../crafter/crafter/assets` in `src/environments/grid_world.py`

**Impact:** Fails if dependencies installed in different locations.

**Workaround:** Edit paths directly or ensure standard installation locations.

#### 3. No Test Coverage

**Impact:** Changes could break functionality without detection.

**Workaround:** Manual testing required for all changes.

### Minor Issues

#### 4. observation_spec() and action_spec() Not Implemented

**Location:** `src/interfaces.py:61,64`

These methods raise `NotImplementedError` with message "Unnecessary for this interface."

**Impact:** Not compatible with some dm_env utilities.

**Workaround:** These methods aren't used in the evaluation loop, so it's safe to ignore.

#### 5. No Validation of Downloaded Data

**Impact:** Corrupted downloads might not be detected.

**Workaround:** Re-run `data/download.sh` if issues occur.

---

## External Dependencies

### Manual Setup Required

#### 1. Stockfish (Chess Engine)

**Purpose:** Expert agent for chess

**Installation:**
```bash
git clone https://github.com/official-stockfish/Stockfish.git
cd Stockfish/src
make -j profile-build ARCH=x86-64-avx2
cd ../..
```

**Expected Location:** `../Stockfish/src/stockfish` relative to repo root

**Usage:** `src/agents/chess.py:75`

#### 2. Crafter (Sprite Assets)

**Purpose:** Grid world visual rendering

**Installation:**
```bash
git clone https://github.com/danijar/crafter.git
```

**Expected Location:** `../crafter/crafter/assets` relative to repo root

**Usage:** `src/environments/grid_world.py`

#### 3. Expert Demonstrations

**Purpose:** In-context demonstrations for evaluation

**Installation:**
```bash
cd data
./download.sh
cd ..
```

**Source:** Google Cloud Storage (lm_act.zip)

**Location:** `data/` directory

---

## Best Practices

### When Writing Code

1. **Always add license headers** to new files
2. **Use type hints** for all function parameters and return values
3. **Write docstrings** for all modules, classes, and functions
4. **Follow import order** (stdlib, third-party, local)
5. **Use dataclasses** for configuration with `frozen=True`
6. **Prefer immutable data structures** where possible
7. **Use abc.ABC** for abstract base classes
8. **Use match statements** for type dispatch (Python 3.10+)

### When Adding Features

1. **Check existing patterns** before implementing
2. **Update constants.py** if adding new environments/agents
3. **Update main.py flags** if exposing new options
4. **Document observation type compatibility** in comments
5. **Test with random agent first** before expert agents
6. **Generate demonstrations** if adding new environment

### When Debugging

1. **Set logging level:**
   ```python
   logging.getLogger().setLevel(logging.INFO)  # or DEBUG
   ```

2. **Check observation/action format** matches environment expectations

3. **Verify external dependencies:**
   ```bash
   ls ../Stockfish/src/stockfish  # Should exist
   ls ../crafter/crafter/assets   # Should exist
   ls data/                       # Should have .bag files
   ```

4. **Test with num_demonstrations=0** first to isolate issues

5. **Use replay functionality** to verify demonstrations:
   ```python
   evaluate.evaluate_episode_replay(episode_idx=0, config=config)
   ```

### When Contributing

1. **Sign Google CLA** (required for external contributors)
2. **Follow contribution guidelines** in CONTRIBUTING.md
3. **Submit via pull request** for code review
4. **Write tests** for new features (once testing framework exists)
5. **Update documentation** including this CLAUDE.md file

---

## Useful Code Patterns

### Building an Experiment Configuration

```python
from lm_act.src import config as config_lib
from lm_act.src.environments import tic_tac_toe
from lm_act.src.agents import random

experiment_config = config_lib.Experiment(
    num_demonstrations=4,
    num_evaluation_steps=100,
    agent=random.RandomAgentConfig(action_type='txt'),
    environment=tic_tac_toe.EnvironmentConfig(
        observation_type='txt',
        action_type='txt',
    ),
    prompt=config_lib.Prompt(
        show_legal_actions=True,
        use_chain_of_thought=False,
    ),
)
```

### Loading and Iterating Demonstrations

```python
from lm_act.src import bagz
import etils.epath as epath

demonstrations_path = epath.Path('data/tic_tac_toe/txt.bag')
with bagz.BagReader(demonstrations_path) as reader:
  for episode_idx, episode in enumerate(reader):
    print(f"Episode {episode_idx}")
    for step_idx, timestep in enumerate(episode):
      print(f"  Step {step_idx}: {timestep.observation}")
```

### Accessing Environment-Specific Config

```python
from lm_act.src.environments import chess

# Each environment has its own config
chess_config = chess.EnvironmentConfig(
    observation_type='fen',  # or 'pgn', 'txt', 'png'
    action_type='san',        # or 'txt'
)

env = chess.Chess(chess_config)
```

### Using Constants and Builders

```python
from lm_act.src import constants

# Get environment class
env_class = constants.get_environment_builder('tic_tac_toe')

# Get agent class
agent_class = constants.get_agent_builder('random')

# Get RGB shape for rendering
rgb_shape = constants.get_rgb_shape('grid_world')  # (192, 192, 3)
```

---

## Quick Reference

### File Size Reference

| Component | Lines of Code |
|-----------|--------------|
| **Environments** | 1,004 lines |
| - chess.py | 179 |
| - crossword.py | 178 |
| - dm_control.py | 170 |
| - grid_world.py | 184 |
| - tic_tac_toe.py | 293 |
| **Agents** | 435 lines |
| - chess.py | 75 |
| - crossword.py | 50 |
| - grid_world.py | 62 |
| - random.py | 46 |
| - tic_tac_toe.py | 102 |
| **Core** | 1,073 lines |
| - evaluate.py | 396 |
| - bagz.py | 293 |
| - main.py | 176 |
| - prompts.py | 84 |
| - constants.py | 83 |
| - config.py | 66 |
| - interfaces.py | 82 |
| **TOTAL** | 2,512 lines |

### Command Quick Reference

```bash
# Setup
conda create --name lm_act python=3.11
conda activate lm_act
pip install -r requirements.txt

# Download data
cd data && ./download.sh && cd ..

# Setup Stockfish
git clone https://github.com/official-stockfish/Stockfish.git
cd Stockfish/src && make -j profile-build ARCH=x86-64-avx2 && cd ../..

# Setup Crafter
git clone https://github.com/danijar/crafter.git

# Run evaluation
export PYTHONPATH=$(pwd)/..
python src/main.py \
  --environment=tic_tac_toe \
  --observation_type=txt \
  --agent=random \
  --num_demonstrations=0

# Git operations
git add .
git commit -m "feat: add new feature"
git push -u origin claude/document-repo-status-018GQxTKuSZi99LyJe1zfRDS
```

---

## Conclusion

This codebase is well-structured, thoroughly documented, and follows consistent conventions. The main areas for improvement are:

1. **Add comprehensive testing**
2. **Set up CI/CD pipeline**
3. **Complete Atari implementation**
4. **Make external dependencies configurable**
5. **Add example scripts and tutorials**

When working with this codebase:
- Follow the established patterns
- Maintain type hints and docstrings
- Add license headers to new files
- Test manually until test framework exists
- Document changes in this CLAUDE.md file

For questions or issues, refer to:
- **README.md** for user documentation
- **CONTRIBUTING.md** for contribution guidelines
- **UPDATES.md** for current status and roadmap
- **This file (CLAUDE.md)** for development guidance

---

**Last Updated:** 2025-11-16
**Maintainer:** Google DeepMind
**License:** Apache 2.0 (code), CC-BY 4.0 (materials)
