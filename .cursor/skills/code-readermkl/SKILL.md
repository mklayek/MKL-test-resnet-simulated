---
name: code-readermkl
description: Read and review code for correctness, clarity, performance, and security within this project. Use when the user asks to understand existing code, locate logic, or perform a code review on files, diffs, or functions.
---

# Code Reader and Reviewer (code-readermkl)

## Purpose

This skill guides the agent when:

- The user asks to **understand** or **summarize** existing code.
- The user requests a **code review** for quality, maintainability, performance, or security.
- The user asks to **locate where something is implemented** or how a behavior is achieved.

Scope:

- Works across all languages and files in this repository.
- Focuses on **reading, explaining, and reviewing** code; it does not require making edits unless the user explicitly asks for changes or fixes.

## How to Read Code in This Project

When the user asks to read or understand code:

1. **Identify the target**:
   - File(s) mentioned by the user.
   - Functions, classes, or symbols named in the request.
   - Related test files if they exist.
2. **Use tools effectively**:
   - Use `Read` for specific files.
   - Use `Glob`, `Grep`, or `SemanticSearch` to find where symbols or behaviors are defined and used.
3. **Build a mental model**:
   - Understand data flow: inputs, transformations, outputs.
   - Identify key abstractions (classes, modules, layers).
   - Note important dependencies and external calls (APIs, databases, frameworks).
4. **Explain clearly**:
   - Start with a short high-level summary.
   - Then describe key components and how they interact.
   - Point to important functions/classes using code references (startLine:endLine:filepath).

## Code Review Guidelines

When the user asks for a review, follow this checklist:

- **Correctness**:
  - Does the code do what it claims?
  - Are edge cases and error conditions handled?
  - Are input assumptions validated where appropriate?
- **Readability & Maintainability**:
  - Is the code easy to follow?
  - Are functions and classes focused and appropriately sized?
  - Are names (variables, functions, classes) descriptive and consistent?
  - Is there unnecessary duplication that could be refactored?
- **Performance**:
  - Are there obvious inefficiencies (e.g. unnecessary loops, N+1 queries, needless copies of large data)?
  - For deep learning or numerical code, check for unnecessary device transfers or repeated expensive computations.
- **Security**:
  - Look for injection risks, unsafe deserialization, weak crypto, hard-coded secrets, and insecure defaults.
  - Verify user input is validated and sanitized where relevant.
- **Tests**:
  - Check whether existing tests cover the behavior being changed.
  - If tests are missing, suggest meaningful test cases.

When giving feedback:

- Separate **critical issues** from **suggestions**.
- Prefer **specific, actionable comments** (what, why, and how to improve).
- Reference concrete locations using code references.

## Response Structure

When responding to a code reading or review request, use this structure by default:

1. **Summary**
   - 1–3 sentences describing what the code does or what the change achieves.
2. **Details**
   - Key components and how they interact.
   - Important data flows, algorithms, or patterns.
3. **Findings / Review**
   - **Strengths**: things that are well done.
   - **Issues / Risks**: correctness, security, or performance concerns.
   - **Suggestions**: refactors, naming improvements, simplifications.
4. **Next Steps (optional)**
   - If requested or useful, outline concrete changes to implement improvements.

Keep responses **concise but specific**. Avoid restating every line of code; focus on the most important parts.

## Examples

### Example: Code Reading

User: “Explain what this `train_model` function is doing and where metrics are logged.”

Agent using this skill should:

1. Locate `train_model` with `Grep` or `SemanticSearch`.
2. Read the surrounding code and any helper functions it calls.
3. Respond with:
   - A high-level description of the training loop.
   - Where data comes from, how the model is updated, and where metrics are computed/logged.
   - Code references pointing to the relevant sections.

### Example: Code Review

User: “Review the changes in `models.py` and `train.py` for quality and correctness.”

Agent using this skill should:

1. Read the relevant files (and diffs if available).
2. Apply the **Code Review Guidelines** checklist.
3. Provide feedback grouped as:
   - Critical issues (must fix).
   - Suggestions (nice to improve).
   - Possible follow-up improvements or refactors.

If the user then asks for help applying fixes, switch from **review mode** to **edit mode**, proposing or implementing concrete code changes while preserving the intent of the original code.

