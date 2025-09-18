# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

This repository contains two large JSON datasets:

- `dct_epf.json` (2.5MB, 180 entries) - Mathematical problem solving dataset with detailed responses
- `dct_pf.json` (1.3MB, 180 entries) - Related mathematical problem dataset

Each JSON file contains an array of objects with:
- `unique_id`: Numerical identifier for each entry
- `response`: Detailed mathematical problem solutions and explanations

## Data Structure

The JSON files are single-line format without line terminators. Each entry contains comprehensive mathematical solutions with step-by-step reasoning for complex problems including:
- Calculus and optimization problems
- Number theory and modular arithmetic
- Geometry and combinatorics
- Complex analysis

## Working with the Data

Since the JSON files are large (>1MB each), use appropriate tools:
- Use `jq` for JSON parsing and querying
- Use `head`/`tail` with line limits when reading portions
- Consider memory constraints when loading full datasets

## Common Operations

```bash
# Get number of entries
jq length dct_epf.json

# Get specific entry by index
jq '.[0]' dct_epf.json

# Get entry keys/structure
jq '.[0] | keys' dct_epf.json

# Search for specific unique_id
jq '.[] | select(.unique_id == 29)' dct_epf.json
```